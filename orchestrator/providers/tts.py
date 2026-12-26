# -*- coding: utf-8 -*-
"""TTS Provider 实现 + 降级链（TTSChain）。

本机可用性（实测/推断，见 inventory/资产盘点表.md）
---------------------------------------------------
  qwen3_tts     本地克隆，GPU 运行时，需要参考音频（Base 只支持克隆）  [需实测显存]
  edge_tts      零显存，但本机 edge-tts 7.2.8 握手 403 → 现状不可用   [实测失败]
  pyttsx3       零显存离线，SAPI5 中文 Huihui                          [已实测可用]
  cloud_tts     占位实现（验收范围外）

因此「一键降级到 Edge TTS」在本机必须能继续退到 pyttsx3 —— 否则按钮按下去
就是一段静音的失败。TTSChain 把这条链显式化，并在工作台显示实际生效的 provider。
"""
from __future__ import annotations

import logging
import os
import time
from typing import AsyncIterator, Optional

from .base import AudioChunk, ProviderError, ProviderUnavailable, TTSProvider
from .subproc import JsonlWorker
from .style_tagger import map_tags_to_params

logger = logging.getLogger(__name__)


class _SubprocTTS(TTSProvider):
    """所有基于子进程的 TTS 的公共部分。"""

    def __init__(self, python_exe: str, worker_script: str,
                 env: Optional[dict] = None, label: str = "tts",
                 startup_timeout: float = 240.0):
        self.worker = JsonlWorker(python_exe, worker_script, env=env or {},
                                  label=label, startup_timeout=startup_timeout)
        self._started = False

    async def start(self) -> None:
        await self.worker.start()
        self._started = True

    async def aclose(self) -> None:
        await self.worker.stop()
        self._started = False

    def build_args(self, text: str, out_path: str,
                   prosody: dict) -> dict:      # pragma: no cover - 子类覆写
        raise NotImplementedError

    def ext(self) -> str:
        return ".wav"

    def mime(self) -> str:
        return "audio/wav"

    # 单次合成的超时与最小合法体积。云端/联网 provider 必须设短超时：
    # 否则一个卡死的远端调用会把整条降级链堵住（本机实测过 edge 卡住的情形）。
    call_timeout: float = 600.0
    min_bytes: int = 2048

    async def synthesize(self, text: str, reference_audio: str = "",
                         style_tags: Optional[list[str]] = None,
                         prosody: Optional[dict] = None) -> AsyncIterator[AudioChunk]:
        if not text.strip():
            return
        prosody = prosody or {}
        os.makedirs(os.path.dirname(prosody.get("out_dir", "")) or ".", exist_ok=True)
        out_dir = prosody.get("out_dir") or os.getcwd()
        out = os.path.join(out_dir, f"tts_{int(time.time() * 1000)}{self.ext()}")
        args = self.build_args(text, out, prosody)
        t0 = time.time()
        try:
            res = await self.worker.call("synthesize", args, timeout=self.call_timeout)
        except ProviderError:
            raise
        except Exception as e:                    # noqa: BLE001
            raise ProviderError(f"{self.name} 合成失败: {e}") from e
        path = res.get("path") or out
        if not path or not os.path.isfile(path):
            raise ProviderError(f"{self.name} 未产出音频文件")
        # 只有 WAV 头（几十字节）说明引擎"成功"但没出声，必须当失败往上抛，
        # 绝不能把静音当成功交付（本机踩过：pyttsx3 返回 46 字节）
        size = os.path.getsize(path)
        if size < self.min_bytes:
            raise ProviderError(f"{self.name} 产出音频仅 {size} 字节，视为失败")
        yield AudioChunk(
            path=path,
            mime=res.get("mime", self.mime()),
            provider=self.name,
            sample_rate=int(res.get("sample_rate", 24000)),
            elapsed_ms=int(res.get("elapsed_ms") or (time.time() - t0) * 1000),
        )


class Qwen3TTSLocal(_SubprocTTS):
    """本地 Qwen3-TTS-12Hz-1.7B-Base 声音克隆（GPU 运行时）。

    实测关注点：1.7B + fp16 在 8GB 卡上的实际峰值（需实测，标称按 4-6GB 估）。
    不支持风格标签 → 标签只做映射记录，不参与合成（静默降级）。
    """

    name = "qwen3_tts"
    supports_clone = True
    supports_style = False
    vram_gb = 4.5          # 待实测校准

    def __init__(self, python_exe: str, worker_script: str,
                 asr_root: str = os.path.dirname(os.path.dirname(os.path.dirname(
                     os.path.abspath(__file__)))),
                 model_dir: str = "", device: str = "cuda",
                 startup_timeout: float = 300.0):
        env = {"ASR_LLM_TTS_ROOT": asr_root, "QWEN_TTS_DEVICE": device}
        if model_dir:
            env["QWEN_TTS_MODEL"] = model_dir
        super().__init__(python_exe, worker_script, env=env, label="tts_qwen",
                         startup_timeout=startup_timeout)

    def build_args(self, text: str, out_path: str, prosody: dict) -> dict:
        return {
            "text": text,
            "out": out_path,
            "ref_audio": prosody.get("reference_audio", ""),
            "ref_text": prosody.get("reference_text", ""),
            "temperature": prosody.get("temperature", 0.8),
            "top_p": prosody.get("top_p", 0.95),
        }


class EdgeTTSProvider(_SubprocTTS):
    """Edge TTS（零显存降级路径）。能消费 rate/volume/pitch，不吃 SSML style。"""

    name = "edge_tts"
    supports_clone = False
    supports_style = True
    vram_gb = 0.0
    # 联网调用必须短超时：403 实测 2.7s 返回，但没有上限时一次挂起就能
    # 把整条降级链堵住（本机踩过）。超时后立刻顺位到 pyttsx3。
    call_timeout = 30.0

    def __init__(self, python_exe: str, worker_script: str,
                 voice: str = "zh-CN-YunxiNeural",
                 startup_timeout: float = 60.0):
        super().__init__(python_exe, worker_script, env={}, label="tts_edge",
                         startup_timeout=startup_timeout)
        self.voice = voice

    def ext(self) -> str:
        return ".mp3"

    def mime(self) -> str:
        return "audio/mpeg"

    def build_args(self, text: str, out_path: str, prosody: dict) -> dict:
        return {
            "text": text,
            "out": out_path,
            "voice": prosody.get("voice") or self.voice,
            "rate": prosody.get("rate", "+0%"),
            "volume": prosody.get("volume", "+0%"),
            "pitch": prosody.get("pitch", "+0Hz"),
        }


class Pyttsx3TTS(TTSProvider):
    """Windows SAPI5 离线 TTS：零显存、零网络，最后兜底。不支持克隆。

    为什么**不用常驻子进程**（本机实测教训）
    ----------------------------------------
    pyttsx3 的 sapi5 驱动在长期驻留的进程里会进入异常状态：表现为
    「合成成功但只写出 46 字节 WAV 头」，之后同一进程的再次调用直接挂死。
    这个问题在全新进程里不会出现（多次实验确认），属于状态残留而非参数错误。

    它是降级链的最后一道，**可靠性优先于速度**，所以每次合成都起一个一次性
    短命进程（+0.6~1s），彻底消除状态残留这一类缺陷。
    """

    name = "pyttsx3"
    supports_clone = False
    supports_style = True       # 仅 rate/volume
    vram_gb = 0.0
    min_bytes = 4096            # 少于 4KB 视为没出声

    def __init__(self, python_exe: str, worker_script: str,
                 voice: str = "", base_rate: int = 170,
                 timeout: float = 120.0,
                 clause_max_len: int = 40, first_clause_max_len: int = 12):
        self.python_exe = python_exe
        self.worker_script = worker_script
        self.voice = voice
        self.base_rate = base_rate
        self.timeout = timeout
        self.clause_max_len = max(12, int(clause_max_len))
        # 0=关闭；>0 首子句压到该长度内（同传首包延迟 ≈ 首子句合成+短命进程开销）
        self.first_clause_max_len = max(0, int(first_clause_max_len))
        self.first_chunk_ms = None      # 最近一次合成的首子句耗时（遥测）

    async def start(self) -> None:
        for p in (self.python_exe, self.worker_script):
            if not os.path.isfile(p):
                raise ProviderUnavailable(f"pyttsx3 依赖缺失: {p}")

    async def aclose(self) -> None:
        return None

    def _run_once(self, text: str, out: str, rate: int, volume: float,
                  voice: str) -> dict:
        import subprocess
        cmd = [self.python_exe, "-X", "utf8", self.worker_script,
               "--oneshot", "--text", text, "--out", out,
               "--rate", str(rate), "--volume", f"{volume:.3f}",
               "--voice", voice or ""]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout,
                           errors="replace")
        if p.returncode != 0:
            raise ProviderError(
                f"pyttsx3 一次性合成失败(rc={p.returncode}): "
                f"{(p.stderr or p.stdout or '')[-300:]}")
        if not os.path.isfile(out):
            raise ProviderError("pyttsx3 未产出文件")
        return {"path": out, "bytes": os.path.getsize(out), "mime": "audio/wav"}

    async def synthesize(self, text: str, reference_audio: str = "",
                         style_tags: Optional[list[str]] = None,
                         prosody: Optional[dict] = None) -> AsyncIterator[AudioChunk]:
        import asyncio
        if not text.strip():
            return
        prosody = prosody or {}
        out_dir = prosody.get("out_dir") or os.getcwd()
        os.makedirs(out_dir, exist_ok=True)
        rate = int(self.base_rate * float(prosody.get("rate_mult", 1.0)))
        volume = max(0.05, min(1.0, float(prosody.get("volume_mult", 1.0))))
        voice = prosody.get("voice") or self.voice
        # 首子句快出 + 逐子句 yield：SAPI5 引擎必须收完整文本才出声（实测），
        # 切子句把「首包」从整句合成时间压到首子句；播放与后续子句合成流水并行。
        # 代价 = 每子句一个短命进程（+0.6~1s，不常驻的原因见类 docstring）。
        from .tts_audio8 import _clauses, _first_slice
        chunks = _clauses(text, self.clause_max_len) or [text.strip()]
        fcl = self.first_clause_max_len
        if fcl and chunks and len(chunks[0]) > fcl:
            head = _first_slice(chunks[0], fcl)
            rest = chunks[0][len(head):].strip()
            chunks = ([head] + (_clauses(rest, self.clause_max_len) if rest else [])
                      + chunks[1:])
        t_start = time.time()
        for i, clause in enumerate(chunks):
            out = os.path.join(out_dir,
                               f"tts_{int(time.time() * 1000)}_{i}.wav")
            t0 = time.time()
            res = await asyncio.to_thread(self._run_once, clause, out,
                                          rate, volume, voice)
            if res["bytes"] < self.min_bytes:
                raise ProviderError(f"pyttsx3 产出仅 {res['bytes']} 字节，视为失败")
            if i == 0:
                self.first_chunk_ms = int((time.time() - t_start) * 1000)
            yield AudioChunk(path=res["path"], mime="audio/wav",
                             provider=self.name, sample_rate=22050,
                             elapsed_ms=int((time.time() - t0) * 1000))


class CloudTTS( TTSProvider):
    """云端对话式 TTS 占位实现（验收范围外）。原生接受 style 字段。"""

    name = "cloud_tts"
    supports_clone = False
    supports_style = True
    vram_gb = 0.0

    def __init__(self, endpoint: str = "", api_key: str = "",
                 model: str = "", voice: str = "", timeout: float = 30.0):
        self.endpoint = endpoint
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self.timeout = timeout

    async def synthesize(self, text: str, reference_audio: str = "",
                         style_tags: Optional[list[str]] = None,
                         prosody: Optional[dict] = None) -> AsyncIterator[AudioChunk]:
        if not self.endpoint or not self.api_key:
            raise ProviderUnavailable("云端 TTS 未配置 endpoint / API Key")
        raise ProviderUnavailable(
            "云端对话式 TTS 为预留占位实现（本次验收只要求签名+配置项）。"
            "首包延迟目标 ≤300ms，需自行实测。")
        yield  # pragma: no cover


class TTSChain(TTSProvider):
    """带自动降级的 TTS 链。

    * set_primary()：运行级热切换（工作台的"降级/恢复"按钮走这里），不重启管线。
    * 每个 provider 失败 → 记一条降级事件 → 顺位尝试下一个。
    * 所有依赖显存的 provider 在降级时可以被 aclose()，从而真正释放显存。
    """

    kind = "tts"

    def __init__(self, providers: list[TTSProvider], name: str = "tts_chain"):
        self._providers: dict[str, TTSProvider] = {p.name: p for p in providers}
        self._order: list[str] = [p.name for p in providers]
        self._primary: str = self._order[0] if self._order else ""
        self.name = name
        self.events: list[dict] = []          # 降级事件（工作台展示）
        self.last_provider = ""
        # 降级后必须跳过所有占显存的 provider：否则 edge 失败时会回头把刚卸载的
        # 1.7B 本地模型重新加载，既违背降级意图，也可能在 8GB 卡上直接 OOM。
        self.skip_gpu = False

    # -------------------------------------------------- 控制
    @property
    def primary(self) -> str:
        return self._primary

    def provider_names(self) -> list[str]:
        return list(self._order)

    def get(self, name: str) -> Optional[TTSProvider]:
        return self._providers.get(name)

    def set_primary(self, name: str, skip_gpu: bool = False) -> None:
        if name not in self._providers:
            raise ProviderError(f"未知 TTS provider: {name}（可选 {self._order}）")
        self._primary = name
        self.skip_gpu = skip_gpu

    def _attempt_order(self) -> list[str]:
        order = [self._primary] + [n for n in self._order if n != self._primary]
        if self.skip_gpu:
            order = [n for n in order
                     if float(getattr(self._providers.get(n), "vram_gb", 0) or 0) <= 0]
        return order

    def capabilities(self) -> dict:
        p = self._providers.get(self._primary)
        return {
            "provider": self._primary,
            "supports_clone": bool(getattr(p, "supports_clone", False)),
            "supports_style": bool(getattr(p, "supports_style", False)),
            "vram_gb": float(getattr(p, "vram_gb", 0.0)),
        }

    async def unload_provider(self, name: str) -> bool:
        """卸载指定 provider（释放其显存）。用于降级到 Edge 时卸掉本地大模型。"""
        p = self._providers.get(name)
        if not p:
            return False
        try:
            await p.aclose()
            return True
        except Exception as e:                    # noqa: BLE001
            logger.warning("卸载 %s 失败: %s", name, e)
            return False

    # -------------------------------------------------- 合成
    async def synthesize(self, text: str, reference_audio: str = "",
                         style_tags: Optional[list[str]] = None,
                         prosody: Optional[dict] = None) -> AsyncIterator[AudioChunk]:
        prosody = dict(prosody or {})
        if reference_audio:
            prosody["reference_audio"] = reference_audio

        # 主 provider 优先，其后按声明顺序兜底（降级态下跳过占显存的）
        order = self._attempt_order()
        last_err: Optional[Exception] = None
        for name in order:
            p = self._providers[name]
            if p is None:
                continue
            mapped = map_tags_to_params(name, style_tags or [])
            attempt_prosody = dict(prosody)
            attempt_prosody.update({k: v for k, v in mapped.items()
                                    if k in ("rate", "volume", "pitch",
                                             "rate_mult", "volume_mult", "style")})
            try:
                got = False
                async for chunk in p.synthesize(text, reference_audio,
                                                style_tags, attempt_prosody):
                    got = True
                    chunk.provider = name
                    self.last_provider = name
                    yield chunk
                if not got:
                    raise ProviderError(f"{name} 未返回音频")
                return
            except Exception as e:                # noqa: BLE001
                last_err = e
                self.events.append({
                    "ts": time.time(), "from": name,
                    "reason": f"{type(e).__name__}: {e}"[:300],
                })
                logger.warning("TTS provider %s 失败，降级下一个: %s", name, e)
                continue
        raise ProviderError(f"所有 TTS provider 均失败: {last_err}")
