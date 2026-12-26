# -*- coding: utf-8 -*-
"""asyncio 编排器：VAD → ASR → 翻译 → 语气标签 → TTS → 变速播放。

设计要点
--------
1. **8GB 显存的账要算在进程粒度上**：ASR 与 TTS 都是独立子进程，
   `vram_policy=serial` 时先把 ASR 子进程关掉、再启动 TTS 子进程，
   保证任一时刻只有一个大模型驻留；卸载是 kill 子进程，显存真正归还。
2. **降级链是数据不是代码分支**：TTSChain 里按 tts.chain 顺序试，
   失败即记录事件并顺位；工作台的「降级/恢复」只是 set_primary + 卸载/重载。
3. **语气标签永不阻断**：tag 失败 → neutral；provider 不支持 → 静默丢弃。
4. **所有延迟以段为单位记账**，e2e 中位数/p95 是滚动统计，不是单次快照。
"""
from __future__ import annotations

import asyncio
import collections
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .audio import (Segment, audio_stats, cut_segment, energy_vad,
                    estimate_wpm, estimate_wpm_from_timestamps, find_ffmpeg,
                    speed_for_wpm, to_wav16k)
from .config import AppConfig
from .monitor import ResourceMonitor
from .player import Cue, PlaybackController, write_srt
from .providers import (build_asr, build_mt, build_tagger, build_tts_chain,
                        map_tags_to_params)
from .providers.base import AudioFeatures, ProviderError, ProviderUnavailable

logger = logging.getLogger(__name__)


class Engine:
    def __init__(self, cfg: Optional[AppConfig] = None):
        self.cfg = cfg or AppConfig()
        self.status = "idle"                 # idle | running | error
        self.monitor = ResourceMonitor()
        self.playback = PlaybackController(
            self.cfg.get("mpv.path", ""),
            find_ffmpeg(self.cfg.get("audio.ffmpeg", "")),
            bool(self.cfg.get("mpv.pitch_correction", True)))
        self._subs: list[asyncio.Queue] = []
        self.logs: collections.deque = collections.deque(maxlen=400)
        self.history: collections.deque = collections.deque(maxlen=200)
        self.degrade_events: collections.deque = collections.deque(maxlen=100)
        self.task: dict = {}
        self.asr_loaded = False
        self.tts_loaded: set[str] = set()
        self._busy = asyncio.Lock()
        self.asr = None
        self.tts = None
        self.mt = None
        self.tagger = None
        self.rebuilt_at = 0.0

    # ------------------------------------------------------------ 基础设施
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._subs.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self._subs:
            self._subs.remove(q)

    def _emit(self, event: dict) -> None:
        for q in list(self._subs):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass

    def log(self, level: str, msg: str, **extra) -> None:
        rec = {"ts": time.time(), "level": level, "msg": msg, **extra}
        self.logs.append(rec)
        getattr(logger, level if level in ("debug", "info", "warning", "error")
                else "info")(msg)
        self._emit({"type": "log", **rec})

    # ------------------------------------------------------------ 构建/重建
    def build(self) -> None:
        """按当前配置重建所有 provider（启动级改动走这里）。"""
        self.asr = build_asr(self.cfg)
        self.tts = build_tts_chain(self.cfg)
        self.mt = build_mt(self.cfg)
        self.tagger = build_tagger(self.cfg)
        self.asr_loaded = False
        self.tts_loaded.clear()
        self.rebuilt_at = time.time()
        self.log("info", f"管线已构建: ASR={self.asr.name} "
                         f"TTS主={self.tts.primary} 链={self.tts.provider_names()} "
                         f"MT={self.mt.name} tagger={self.tagger.name} "
                         f"vram_policy={self.cfg.get('vram_policy')}")

    async def shutdown(self) -> None:
        for p in (self.asr, self.mt):
            if p:
                try:
                    await p.aclose()
                except Exception:                 # noqa: BLE001
                    pass
        if self.tts:
            for name in self.tts.provider_names():
                try:
                    await self.tts.unload_provider(name)
                except Exception:                 # noqa: BLE001
                    pass
        self.asr_loaded = False
        self.tts_loaded.clear()
        self.playback.stop()
        self.status = "idle"
        self.log("info", "管线已停止，模型已卸载")

    async def rebuild_and_restart(self) -> dict:
        self.status = "stopping"
        await self.shutdown()
        self.build()
        self.status = "idle"
        return {"ok": True, "asr": self.asr.name, "tts": self.tts.primary,
                "rebuilt_at": self.rebuilt_at}

    # ------------------------------------------------------------ 显存驻留管理
    def resident_models(self) -> list[dict]:
        out = []
        if self.asr and self.asr_loaded:
            out.append({"name": self.asr.name, "kind": "asr",
                        "vram_gb": getattr(self.asr, "vram_gb", 0) or 2.85,
                        "state": "resident"})
        if self.tts:
            for name in self.tts.provider_names():
                p = self.tts.get(name)
                if p is None:
                    continue
                vram = float(getattr(p, "vram_gb", 0) or 0)
                started = getattr(getattr(p, "worker", None), "alive", False)
                if name in self.tts_loaded and started:
                    out.append({"name": name, "kind": "tts", "vram_gb": vram,
                                "state": "resident"})
                elif vram == 0:
                    out.append({"name": name, "kind": "tts", "vram_gb": 0,
                                "state": "zero-vram"})
        return out

    async def _unload_asr(self) -> None:
        if self.asr and self.asr_loaded:
            await self.asr.aclose()
            self.asr_loaded = False
            self.log("info", "已卸载 ASR（释放显存）")
            self._emit({"type": "models"})

    async def _unload_tts_gpu(self) -> None:
        if not self.tts:
            return
        for name in list(self.tts_loaded):
            p = self.tts.get(name)
            if p and float(getattr(p, "vram_gb", 0) or 0) > 0:
                await self.tts.unload_provider(name)
                self.tts_loaded.discard(name)
                self.log("info", f"已卸载 TTS {name}（释放显存）")
                self._emit({"type": "models"})

    async def _ensure_asr(self) -> None:
        policy = self.cfg.get("vram_policy", "serial")
        if policy == "serial":
            await self._unload_tts_gpu()
        if not self.asr_loaded:
            await self.asr.start()
            self.asr_loaded = True
            self.log("info", f"ASR 已加载: {self.asr.name}")
            self._emit({"type": "models"})

    async def _ensure_tts(self, keep_asr: bool = False, prefer: str = ""):
        """准备 TTS。返回实际用于合成的 provider 名。

        keep_asr=True 用于「同传播报」：ASR 必须常驻（采集还在跑），不能为了给
        TTS 腾显存把 ASR 卸掉。实测：serial 策略下原实现会先 `_unload_asr()`，
        导致带播报启动采集后 25 秒没有字幕、也没有播报 —— 用户看到的「TTS 不可用」。

        prefer：一键预设指定的 TTS 引擎名（audio8_tts/pyttsx3/llama_tts…）。
        指定后会**卸载其他已加载的显存 TTS**——8GB 卡上任何时刻只允许一个
        TTS 模型驻留（显存红线，见模块说明 §5）。

        若主 TTS 需要显存又必须保留 ASR：自动改用链里零显存的引擎（pyttsx3 / 云端）。
        """
        name = self.tts.primary
        if prefer and prefer != name and prefer in self.tts.provider_names():
            self.log("info", f"播报引擎按预设指定: {name} → {prefer}")
            name = prefer
        p = self.tts.get(name)
        if p is None:
            raise ProviderUnavailable(f"TTS provider 不存在: {name}")
        if prefer:
            for other in list(self.tts_loaded):
                if other == name:
                    continue
                q = self.tts.get(other)
                if q is not None and float(getattr(q, "vram_gb", 0) or 0) > 0:
                    try:
                        await self.tts.unload_provider(other)
                        self.tts_loaded.discard(other)
                        self.log("info",
                                 f"预设切换：已卸载 TTS「{other}」（显存单驻留）")
                        self._emit({"type": "models"})
                    except Exception as e:            # noqa: BLE001
                        self.log("warning", f"卸载 TTS「{other}」失败: {e}")
        need_gpu = float(getattr(p, "vram_gb", 0) or 0) > 0
        policy = self.cfg.get("vram_policy", "serial")
        if policy == "serial" and not keep_asr:
            await self._unload_asr()
        if keep_asr and need_gpu:
            # 显存预算制（原逻辑：只要占显存就无条件换零显存引擎）。
            # 已驻留的目标 TTS 不再重复申请显存：此时 free_mib 已经扣除了它自身的
            # 占用，再拿“完整 vram_gb + margin”去比较必然误判不足、静默降级到
            # pyttsx3（实测停止后立刻再开克隆同传，第二次被换成系统机械音）。
            if name in self.tts_loaded:
                self.log("info", f"同传共驻：TTS「{name}」已驻留，直接复用"
                                 f"（不重复申请显存）")
            else:
                margin = int(self.cfg.get("vram.coresident_margin_mib", 768) or 0)
                need_mib = int(float(getattr(p, "vram_gb", 0) or 0) * 1024) + margin
                free_mib = 0
                try:
                    from .monitor import gpu_snapshot
                    g = (gpu_snapshot().get("gpus") or [{}])[0]
                    free_mib = int(g.get("free_mib", 0) or 0)
                except Exception:                     # noqa: BLE001
                    free_mib = 0
                if free_mib >= need_mib:
                    self.log("info", f"同传共驻：空闲显存 {free_mib}MiB ≥ 需求 "
                                     f"{need_mib}MiB，保留 ASR 并使用「{name}」")
                else:
                    for cand in self.tts.provider_names():
                        q = self.tts.get(cand)
                        if q is not None and float(getattr(q, "vram_gb", 0) or 0) <= 0:
                            self.log("warning",
                                     f"同传播报需保留 ASR：空闲 {free_mib}MiB < 需求 "
                                     f"{need_mib}MiB，TTS「{name}」改用「{cand}」")
                            return cand
                    raise ProviderUnavailable("没有零显存 TTS 可用于同传播报（ASR 正在占用 GPU）")
        if need_gpu and name not in self.tts_loaded:
            await p.start()
            self.tts_loaded.add(name)
            self.log("info", f"TTS 已加载: {name}")
            self._emit({"type": "models"})
        return name

    # ------------------------------------------------------------ 降级 / 恢复
    async def degrade_to_edge(self) -> dict:
        """强制降级：切 Edge TTS 并卸掉本地大模型，立即生效不需重启。"""
        before = self.tts.primary
        # skip_gpu=True：降级后即使 Edge 失败，也不许回头加载本地大模型
        self.tts.set_primary("edge_tts", skip_gpu=True)
        await self._unload_tts_gpu()
        ev = {"ts": time.time(), "action": "degrade", "from": before, "to": "edge_tts",
              "reason": "用户点击「降级到 Edge TTS」"}
        self.degrade_events.append(ev)
        self.log("warning", f"已降级到 Edge TTS（原 {before}），本地 TTS 已卸载")
        snap = self.monitor.sample(self.resident_models())
        gpu = (snap.get("gpu", {}).get("gpus") or [{}])[0]
        self._emit({"type": "degrade", **ev})
        return {"ok": True, "tts": "edge_tts", "previous": before,
                "gpu_used_mib": gpu.get("used_mib"),
                "note": "Edge TTS 不支持声线克隆，且本机实测握手 403，"
                        "若失败会自动继续降级到 pyttsx3（离线、无克隆）"}

    async def restore_local_tts(self) -> dict:
        """恢复本地 TTS：重新加载（加载期间显存水位会上升，工作台可见）。"""
        target = self.cfg.get("tts.provider", "qwen3_tts")
        if target not in self.tts.provider_names():
            raise ProviderUnavailable(f"配置里的 tts.provider={target} 不在降级链中")
        self.tts.set_primary(target, skip_gpu=False)
        p = self.tts.get(target)
        await p.start()
        self.tts_loaded.add(target)
        ev = {"ts": time.time(), "action": "restore", "to": target}
        self.degrade_events.append(ev)
        self.log("info", f"已恢复本地 TTS: {target}")
        snap = self.monitor.sample(self.resident_models())
        gpu = (snap.get("gpu", {}).get("gpus") or [{}])[0]
        self._emit({"type": "restore", **ev})
        return {"ok": True, "tts": target, "gpu_used_mib": gpu.get("used_mib")}

    # ------------------------------------------------------------ 主流程
    def _output_root(self) -> Path:
        p = Path(self.cfg.get("app.output_dir", "output"))
        p.mkdir(parents=True, exist_ok=True)
        return p

    async def run_file(self, audio_path: str, name: str = "",
                       reference_audio: str = "") -> dict:
        """完整链路：音频文件 → 分段 → ASR → 翻译 → 语气标签 → TTS → 变速/字幕。"""
        async with self._busy:
            if self.status == "running":
                raise ProviderError("管线忙（单任务槽），请等待当前任务结束")
            self.status = "running"
            run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4]
            work = self._output_root() / f"{run_id}_{name or Path(audio_path).stem}"
            work.mkdir(parents=True, exist_ok=True)
            self.task = {"run_id": run_id, "name": name or Path(audio_path).name,
                         "started": time.time(), "stage": "decode",
                         "segments_done": 0, "segments_total": 0, "work_dir": str(work)}
            self._emit({"type": "task", "state": "running", **self.task})
            ref = reference_audio or self.cfg.get("tts.reference_audio", "")
            try:
                result = await self._run_pipeline(audio_path, work, ref)
                result["run_id"] = run_id
                result["work_dir"] = str(work)
                self.status = "idle"
                self.task["stage"] = "done"
                self._emit({"type": "task", "state": "done", **self.task})
                return result
            except Exception as e:                # noqa: BLE001
                self.status = "error"
                self.task["stage"] = "error"
                self.log("error", f"任务失败: {type(e).__name__}: {e}")
                self._emit({"type": "task", "state": "error", "error": str(e),
                            **self.task})
                raise

    async def _run_pipeline(self, audio_path: str, work: Path, ref: str) -> dict:
        cfg = self.cfg
        ffmpeg = find_ffmpeg(cfg.get("audio.ffmpeg", ""))
        wav = to_wav16k(audio_path, str(work / "src16k.wav"), ffmpeg)
        if not wav:
            raise ProviderError("音频解码失败（检查 ffmpeg 路径 / 文件格式）")

        stats = audio_stats(wav, float(cfg.get("audio.vad_threshold", 0.012)))
        segs = energy_vad(wav,
                          float(cfg.get("audio.vad_threshold", 0.012)),
                          float(cfg.get("audio.vad_min_silence", 0.35)),
                          # 严格按「分段长度」切：这个值同时决定首包延迟、
                          # 字幕粒度和单次 ASR 的显存峰值，不能偷偷放大。
                          # 离线配音想要更长上下文，就把 segment_seconds 调大。
                          max_segment=float(cfg.get("audio.segment_seconds", 8)))
        if not segs:
            segs = [Segment(0.0, stats.duration_sec)]
        self.task["segments_total"] = len(segs)
        self.log("info", f"解码完成 {stats.duration_sec:.1f}s，VAD 切出 {len(segs)} 段")

        # ---------------- 阶段 1：ASR（serial 策略下此阶段独占显存）
        self.task["stage"] = "asr"
        self._emit({"type": "stage", "stage": "asr"})
        await self._ensure_asr()
        asr_rows: list[dict] = []
        for i, seg in enumerate(segs):
            seg_wav = cut_segment(wav, seg, str(work / f"seg_{i:03d}.wav"))
            if not seg_wav:
                continue
            t0 = time.time()
            text, wts, asr_ms = "", [], 0
            try:
                async for r in self.asr.stream_transcribe(
                        seg_wav, cfg.get("asr.language", "auto")):
                    text = (text + r.text).strip()
                    wts.extend(r.word_timestamps)
                    asr_ms += r.elapsed_ms
            except Exception as e:                # noqa: BLE001
                self.log("error", f"第 {i} 段 ASR 失败: {e}")
            wpm = (estimate_wpm_from_timestamps(wts)
                   or estimate_wpm(text, seg.duration, cfg.get("asr.language", "zh")))
            row = {"index": i, "start": round(seg.start, 2), "end": round(seg.end, 2),
                   "duration": round(seg.duration, 2), "asr_text": text,
                   "word_ts": len(wts), "wpm": wpm, "asr_ms": asr_ms,
                   "seg_wav": seg_wav, "e2e_ms": int((time.time() - t0) * 1000)}
            asr_rows.append(row)
            self.task["segments_done"] = i + 1
            self._emit({"type": "asr", **row})
        if not any(r["asr_text"] for r in asr_rows):
            raise ProviderError("ASR 未识别出任何文本（检查参考音频/模型/语言设置）")

        # ---------------- 阶段 2：翻译 → 语气 → TTS
        self.task["stage"] = "tts"
        self._emit({"type": "stage", "stage": "translate+style+tts"})
        await self._ensure_tts()

        target_lang = cfg.get("translation.target_lang", "zh")
        src_lang = cfg.get("asr.language", "auto")
        cues: list[Cue] = []
        audio_paths: list[str] = []
        for row in asr_rows:
            if not row["asr_text"]:
                continue
            t_seg = time.time()

            # 翻译（源语言==目标语言时合法跳过，但必须留下 skipped 标记）
            mt_text, mt_provider, mt_skipped, mt_ms = row["asr_text"], "", True, 0
            if cfg.get("translation.enabled", True) and not (
                    src_lang.startswith(target_lang) or target_lang == "none"):
                try:
                    tr = await self.mt.translate(row["asr_text"], src_lang, target_lang)
                    mt_text, mt_provider = tr.text, tr.provider
                    mt_skipped, mt_ms = tr.skipped, tr.elapsed_ms
                except Exception as e:            # noqa: BLE001
                    self.log("warning", f"第 {row['index']} 段翻译失败，直出原文: {e}")
                    mt_provider = f"passthrough({type(e).__name__})"

            # 语气标签
            feats = AudioFeatures(duration_sec=row["duration"], rms=stats.rms,
                                  peak=stats.peak, pause_ratio=stats.pause_ratio,
                                  wpm=row["wpm"])
            tags, tag_ms, tag_provider = ["neutral"], 0, "disabled"
            if cfg.get("style_tagger.enabled", True):
                try:
                    tr_tag = await self.tagger.tag(mt_text, None, feats)
                    tags = tr_tag.tags or ["neutral"]
                    tag_ms, tag_provider = tr_tag.elapsed_ms, tr_tag.provider
                except Exception as e:            # noqa: BLE001
                    self.log("warning", f"语气标签失败，回落 neutral: {e}")

            # TTS
            prosody = {"out_dir": str(work)}
            chunk = None
            tts_ms, tts_provider = 0, ""
            try:
                async for c in self.tts.synthesize(mt_text or row["asr_text"], ref,
                                                   tags, prosody):
                    chunk = c
                    tts_provider = c.provider
                    tts_ms += c.elapsed_ms
            except Exception as e:                # noqa: BLE001
                self.log("error", f"第 {row['index']} 段 TTS 全链失败: {e}")
            if chunk is None:
                continue

            # 语速自适应：由 WPM 偏差算倍率，再交给播放层
            speed = 1.0
            if cfg.get("mpv.speed_control", True):
                speed = speed_for_wpm(row["wpm"], float(cfg.get("mpv.target_wpm", 165)))
            play = self.playback.play_file(chunk.path, speed)

            e2e = int((time.time() - t_seg) * 1000) + row["asr_ms"]
            rec = {
                "index": row["index"], "start": row["start"], "end": row["end"],
                "asr_text": row["asr_text"], "mt_text": mt_text,
                "mt_provider": mt_provider, "mt_skipped": mt_skipped,
                "tags": tags, "tag_provider": tag_provider,
                "tag_map": map_tags_to_params(tts_provider, tags),
                "tts_provider": tts_provider, "audio": play.get("path"),
                "speed": round(speed, 3), "wpm": row["wpm"],
                "asr_ms": row["asr_ms"], "mt_ms": mt_ms, "tag_ms": tag_ms,
                "tts_ms": tts_ms, "e2e_ms": e2e,
                "played": play.get("played"), "play_mode": play.get("mode"),
            }
            self.history.append(rec)
            cues.append(Cue(row["start"], row["start"] + row["duration"],
                            mt_text or row["asr_text"]))
            if play.get("path") and os.path.isfile(play["path"]):
                audio_paths.append(play["path"])
            self._emit({"type": "segment", **rec})

        srt = write_srt(cues, str(work / "captions.srt"))
        merged = await asyncio.to_thread(self._merge_audio, audio_paths,
                                         str(work / "dubbed.wav"), ffmpeg)
        summary = {
            "segments": len(asr_rows), "synthesized": len(cues),
            "srt": srt, "merged": merged,
            "median_e2e_ms": self._pct([r["e2e_ms"] for r in self.history], 50),
            "p95_e2e_ms": self._pct([r["e2e_ms"] for r in self.history], 95),
            "degrade_events": len(self.degrade_events),
            "tts_primary": self.tts.primary,
            "play_mode": self.playback.available,
        }
        self.log("info", f"任务完成: {summary['synthesized']}/{summary['segments']} 段，"
                         f"e2e 中位 {summary['median_e2e_ms']}ms")
        return summary

    def _merge_audio(self, paths: list[str], out: str, ffmpeg: str) -> str:
        if not paths:
            return ""
        if len(paths) == 1 and not ffmpeg:
            return paths[0]
        if not ffmpeg:
            return ""
        lst = out + ".txt"
        try:
            with open(lst, "w", encoding="utf-8") as f:
                for p in paths:
                    f.write("file '" + p.replace("\\", "/").replace("'", r"'\''") + "'\n")
            cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                   "-f", "concat", "-safe", "0", "-i", lst,
                   "-ar", "24000", "-ac", "1", out]
            import subprocess
            p = subprocess.run(cmd, capture_output=True, timeout=300)
            if p.returncode == 0 and os.path.isfile(out):
                return out
            self.log("warning", f"合并音频失败: {p.stderr.decode('utf-8','replace')[:200]}")
        except Exception as e:                    # noqa: BLE001
            self.log("warning", f"合并音频异常: {e}")
        finally:
            try:
                os.unlink(lst)
            except OSError:
                pass
        return ""

    async def speak(self, text: str, reference_audio: str = "") -> dict:
        """纯 TTS 通道（跳过 ASR/翻译），用于降级验证与音色试听。"""
        async with self._busy:
            await self._ensure_tts()
            work = self._output_root() / f"tts_{int(time.time())}"
            work.mkdir(parents=True, exist_ok=True)
            ref = reference_audio or self.cfg.get("tts.reference_audio", "")
            tags = ["neutral"]
            if self.cfg.get("style_tagger.enabled", True) and self.tagger:
                try:
                    tags = (await self.tagger.tag(text)).tags or ["neutral"]
                except Exception:                 # noqa: BLE001
                    pass
            t0 = time.time()
            chunk = None
            errs = []
            try:
                async for c in self.tts.synthesize(text, ref, tags,
                                                   {"out_dir": str(work)}):
                    chunk = c
            except Exception as e:                # noqa: BLE001
                errs.append(str(e))
            if chunk is None:
                raise ProviderError("TTS 全链失败: " + "; ".join(errs))
            return {"provider": chunk.provider, "path": chunk.path,
                    "bytes": os.path.getsize(chunk.path),
                    "mime": chunk.mime, "tags": tags,
                    "elapsed_ms": int((time.time() - t0) * 1000),
                    "tag_map": map_tags_to_params(chunk.provider, tags),
                    "degrade_events": list(self.degrade_events)[-5:]}

    # ------------------------------------------------------------ 统计
    @staticmethod
    def _pct(values: list[float], p: float) -> int:
        if not values:
            return 0
        s = sorted(values)
        k = max(0, min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1)))))
        return int(s[k])

    def metrics(self) -> dict:
        e2e = [r["e2e_ms"] for r in self.history if r.get("e2e_ms")]
        asr = [r["asr_ms"] for r in self.history if r.get("asr_ms")]
        tts = [r["tts_ms"] for r in self.history if r.get("tts_ms")]
        return {
            "count": len(self.history),
            "median_e2e_ms": self._pct(e2e, 50),
            "p95_e2e_ms": self._pct(e2e, 95),
            "median_asr_ms": self._pct(asr, 50),
            "median_tts_ms": self._pct(tts, 50),
            "last_tts_provider": self.history[-1]["tts_provider"] if self.history else "",
        }

    def snapshot(self) -> dict:
        """工作台一次拿全状态（不含 WebSocket 高频字段）。"""
        gpu_used = 0
        snap = self.monitor.last or self.monitor.sample(self.resident_models())
        gpus = snap.get("gpu", {}).get("gpus") or []
        if gpus:
            gpu_used = gpus[0]["used_mib"]
        return {
            "status": self.status,
            "task": self.task,
            "metrics": self.metrics(),
            "tts": {**self.tts.capabilities(),
                    "chain": self.tts.provider_names(),
                    "loaded": sorted(self.tts_loaded)} if self.tts else {},
            "asr": {"provider": self.asr.name if self.asr else "",
                    "loaded": self.asr_loaded},
            "mt": {"provider": self.mt.name if self.mt else ""},
            "tagger": {"provider": self.tagger.name if self.tagger else ""},
            "vram_policy": self.cfg.get("vram_policy"),
            "resident_models": self.resident_models(),
            "history": list(self.history)[-30:],
            "logs": list(self.logs)[-60:],
            "degrade_events": list(self.degrade_events)[-10:],
            "playback": {"mode": self.playback.available,
                         "speed": self.playback.current_speed},
            "rebuilt_at": self.rebuilt_at,
            "restart_required": self.cfg.restart_required,
        }
