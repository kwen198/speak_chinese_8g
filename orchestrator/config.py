# -*- coding: utf-8 -*-
"""配置系统：YAML 为基线，运行级参数可在内存中热改（不重启）。

分层原则（继承 Tela Studio）
---------------------------
* **启动级**（asr.provider / tts.provider / vram_policy / 云端密钥）：
  改完必须「应用配置并重启管线」，因为要重新加载/卸载模型、重建子进程。
* **运行级**（style_tagger.enabled / tags / target_wpm / segment_seconds /
  降级按钮）：只改内存里的运行参数或热切换 TTS provider，正在跑的管线立刻生效。
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"

# 运行级字段白名单：只有这些允许热改（防止用户误以为改 provider 不用重启）
RUNTIME_KEYS = {
    "style_tagger.enabled", "style_tagger.tags", "style_tagger.compact",
    "style_tagger.provider", "style_tagger.max_tags",
    "mpv.target_wpm", "mpv.speed_control",
    "audio.segment_seconds", "audio.vad_threshold",
    "translation.enabled",
    "stream.chunk_sec", "stream.target_lang", "asr.language",
    # 播报门控在每次 /api/capture/start 时读取 → 可热改（下一次采集生效）
    "voice.dub_mode", "voice.gate_min_chars",
    "voice.gate_silence_sec", "voice.gate_max_wait_sec",
    # 一键预设与 llama_tts 语速同样是 capture start / 每次合成时读取
    "presets", "tts.llama_tts.speed", "tts.llama_tts.voice",
    "tts.audio8.first_clause_max_len",
    # 滞后治理两参数也在每次 capture start / 每次合成时读取
    "voice.dub_lag_max_sec", "voice.dub_lag_speedup",
    # 分频监听/原声压减（2026-12-21）：均在每次 capture start 时读取 → 下一次采集生效
    "voice.monitor_split", "voice.split_tts_channel", "voice.split_asr_channel",
    "voice.split_selfcheck", "voice.split_runtime_guard", "voice.split_leak_coef",
    "voice.duck_source", "voice.duck_level",
    "stream.scan_backlog_max_sec",
}

DEFAULTS: dict[str, Any] = {
    "app": {
        "output_dir": str(ROOT / "output"),
        "log_dir": str(ROOT / "logs"),
    },
    "runtimes": {
        # v1自包含运行时（runtime/python）；由 launcher/安装脚本保证存在
        "gpu_python": str(ROOT / "runtime" / "python" / "python.exe"),
        # 零显存路径（edge-tts / pyttsx3）；v1与 GPU 共用同一 runtime
        "cpu_python": str(ROOT / "runtime" / "python" / "python.exe"),
        "asr_root": str(ROOT),
    },
    "asr": {
        "provider": "local_qwen3_asr",        # local_qwen3_asr | local_existing | cloud
        # 本地 ASR 的默认语言。**视频字幕默认用 auto**，否则外语视频会被当中文强行解码。
        "language": "auto",
        "model_dir": str(ROOT / "models" / "Qwen3-ASR-0.6B"),
        "device": "cuda",
        # ── scan 模式专用（系统声音实时同传）──
        # 同一颗 Qwen3-ASR 的 GGUF 运行时：llama-server HTTP + input_audio(base64 wav)。
        # KV 前缀缓存命中后整窗重扫 250–500ms、与窗长无关（transformers 批式为
        # ~1.0s+0.39×时长，只能分块拼接）。/health 不可达时 workbench 按下面三个
        # 路径自动拉起 llama-server；再失败自动回退 concat（批式 worker）。
        "llama_url": "http://127.0.0.1:8082",
        "llama_exe": str(ROOT / "bin" / "llama-cuda" / "llama-server.exe"),
        # ★2026-12-21 修复：root dev 当前默认 Q6_K（进度文件 §4；旧 Q8 仍在
        # models/qwen3_asr_gguf/ 可回退）。必须写进 DEFAULTS 而不是只写 config.yaml：
        # `_portable_save_data` 在任何运行期配置保存（overlay/偏好等）时会把
        # asr.llama_model/llama_mmproj 从 config.yaml 剥掉（便携化设计），只写在
        # yaml 里的 Q6 覆盖会被静默抹掉 → 回落 Q8：ASR 变慢、首句克隆参考
        # 保存延后（连续讲话要等到窗口 ≤15s 才存）→ 用户体感「翻译慢 + 克隆没了」。
        "llama_model": str(ROOT / "models" / "qwen3_asr_q6" / "Qwen3-ASR-1.7B.Q6_K.gguf"),
        "llama_mmproj": str(ROOT / "models" / "qwen3_asr_q6" / "Qwen3-ASR-1.7B.mmproj-Q8_0.gguf"),
        "llama_ctx": 2048,
        "llama_timeout": 60,
        "llama_kv_q8": True,                    # P0：Q8 KV；构建不支持时改 False
        "existing": {"url": "http://127.0.0.1:8899/api/transcribe",
                     "field": "file", "text_path": "text"},
        # 千问云端 ASR（Token Plan 套餐网关）
        "cloud": {
            "base_url": "https://dashscope.aliyuncs.com",
            "api_key": "",
            "key_file": "",                   # 本机密钥文件路径（仅本机使用）
            "model": "qwen-audio-3.0-asr-flash",
            "language": "auto",
        },
    },
    "tts": {
        # 默认 audio8_tts：Audio8-TTS-Preview-0.1b 快路径（workers/fast_audio8.py，
        # CUDA graph + 子句级流式 + 零样本克隆），实测 RTF 0.458、常驻 ~1.1GB 显存。
        # 历史备注：Qwen3-TTS-1.7B 单句 17.3s（RTF≈3）超预算，已降为实验档。
        "provider": "audio8_tts",               # 主 provider
        # 降级顺序：实时克隆 → llama.cpp 快速档 → 零显存兜底 → 实验室档 → 云端
        "chain": ["audio8_tts", "llama_tts", "pyttsx3", "edge_tts",
                  "qwen3_tts", "zonos3_tts", "cloud_tts"],
        "reference_audio": str(ROOT / "assets" / "ref" / "default.wav"),
        "reference_text": "",
        "qwen": {"model_dir": str(ROOT / "models" / "Qwen3-TTS-12Hz-1.7B-Base"),
                 "device": "cuda"},
        "edge": {"voice": "zh-CN-YunxiNeural"},
        "pyttsx3": {"voice": "", "base_rate": 170,
                    "clause_max_len": 40, "first_clause_max_len": 12},
        # Audio8-TTS-Preview-0.1b（Edge0，hf-mirror 下载，项目内目录）
        # 实测目标：常驻 ~1.1GB 显存、子句级流式、零样本克隆、RTF < 1
        "audio8": {
            "model_dir": str(ROOT / "models" / "audio8_tts_0.1b"),
            "device": "auto",               # auto：空闲显存≥2.5GB 用 cuda 否则 cpu
            "temperature": 0.7, "top_p": 0.9, "top_k": 50,
            "max_new_tokens": 512,          # 单块上限（21.5 帧/秒 → 512≈24s）
            "clause_max_len": 40,           # 子句切分粒度（流式出块单位）
            # 首子句压到 ≤12 字（同传首包 ≈ 首子句合成时间，目标 <1s；0=关闭）
            "first_clause_max_len": 12,
            "call_timeout": 90, "startup_timeout": 300,
            # 克隆参考音对应文本（reference_audio 的转写；空则退 tts.reference_text）
            "ref_text": "",
        },
        # llama.cpp TTS 快速档（非克隆）：llama-server(:8083) + Kokoro-82M GGUF。
        # 选型记录（探测证据 output/_audio8_eval/kokoro_probe.json，2026-07-22）：
        #   VoxCPM-0.5B 社区 GGUF=死路（minicpm4 架构 b13171 与 master 均不支持）；
        #   VoxCPM2/ZONOS3/Qwen3-TTS 显存超红线；Chatterbox 多语版 server 不支持。
        # Kokoro 实测：显存增量 ~1.5GB（三常驻+本档峰值 6268MiB）；18 字句合成
        # 0.7–1.3s；原生 speed 语速参数生效；中文需 misaki 音素化（b13171 直喂
        # 音素验证可行，ASR 回环可懂度 1.0）。ASCII 字母会被剔除（词表外）。
        # 显存红线：与其他 GPU TTS 互斥单驻留（engine._ensure_tts(prefer) 保证）。
        "llama_tts": {
            "exe": str(ROOT / "bin" / "llama-cuda" / "llama-server.exe"),
            "url": "http://127.0.0.1:8083",
            "model": str(ROOT / "models" / "kokoro_82m_gguf" / "Kokoro-82M-F32.gguf"),
            "mmproj": str(ROOT / "models" / "kokoro_82m_gguf" / "mmproj-Kokoro-82M-F16.gguf"),
            "ctx": 2048, "ngl": 99,
            "voice": "zf_xiaobei",            # 中文女声；男声 zm_yunxi（探测均验证）
            "speed": 1.15,                    # 同传播报节奏；原生参数，实测生效
            "timeout": 60, "startup_timeout": 180,
            "clause_max_len": 40, "first_clause_max_len": 12,
            "phonemize_zh": True,             # cn2an 归一化 + misaki[zh] 音素化
        },
        # ZONOS3-Mini（ggml-org 官方 GGUF + 本机 llama-tts，免编译）
        # 实测：Q4_K_M 462MB，RTF 0.39，显存增量 ~4.2GB（含 F32 mmproj）
        "zonos": {
            "exe": str(ROOT / "bin" / "llama-cuda" / "llama-tts.exe"),
            "backbone": str(ROOT / "models" / "zonos3_ggmlorg" / "ZONOS3-Mini-Q4_K_M.gguf"),
            "mmproj": str(ROOT / "models" / "zonos3_ggmlorg" / "mmproj-ZONOS3-Mini-F32.gguf"),
            "voice": "Meilin_zh-energetic_F_1",
            "ngl": 99, "threads": 8, "timeout": 180,
        },
        # 千问云端 TTS（Token Plan：HTTP → 音频 URL → 下载）
        "cloud": {
            "base_url": "https://dashscope.aliyuncs.com",
            "ws_url": "",
            "api_key": "",
            "key_file": "",
            "model": "qwen-audio-3.0-tts-plus",
            "voice": "longanhuan_v3.6",
        },
    },
    "translation": {
        "provider": "local_llm",              # local_llm | cloud | passthrough
        "enabled": True,
        "target_lang": "zh",
        "source_lang": "auto",
        "local": {"base_url": "http://127.0.0.1:8080/v1", "model": "local",
                  "timeout": 45},
        "cloud": {"endpoint": "", "api_key": "", "model": ""},
    },
    # 流式字幕（增量 ASR → StreamRevise 修订翻译）。与上面的批量 translation 并行存在：
    # 批量走 TranslationProvider（整句一次翻完），流式走 StreamTranslator（带修订链）。
    "stream": {
        "enabled": True,
        "mt_url": "http://127.0.0.1:8081",     # Hy-MT2-StreamRevise v4 的 llama-server（-c 4096）
        "target_lang": "zh",
        "source_lang": "auto",
        "chunk_sec": 2.5,
        # 系统声音采集块（concat 回退路径用；scan 模式内部按 0.1s 块自调度）。
        # 3.0s 为第二轮返工实测最优：块再小则批式 ASR 固定开销占比过高。
        "capture_chunk_sec": 3.0,
        "capture_max_buffer_sec": 6.0,        # 采集积压上限：超过就丢最旧（实时优先，不追历史）
        "max_utterance_sec": 9,
        # 系统声音采集模式：
        #   scan   = tako 式增长窗整体重扫 + LaB-2 语义句界（默认；Qwen3-ASR GGUF
        #            on llama-server，扫描 250–500ms 与窗长无关，final=完整句）
        #   concat = 旧 3s 分块拼接（批式 worker；scan 的 llama-server 不可达且
        #            自动拉起失败时自动回退）
        # 注意：视频/文件字幕路径只认 concat|cumulative（server._video_mode 归一化）。
        "mode": "scan",
        "n_predict": 256,
        # 采集积压超过该秒数时跳过本句播报（保字幕实时性，shed load keep display live）
        "voice_backlog_skip_sec": 4.0,
        # ── scan 模式调度参数 ──
        # 完整默认表在 orchestrator/capture.py::DEFAULT_SCAN_CFG（对齐 tako 实测值：
        # min_window 1.0 / scan_interval 1.0 / confirm 0.35 / trigger_silence 0.3 /
        # end_silence 0.8 / max_speech 30 / trim_min 6.0 …）。此处只放想覆盖的项。
        # 连续朗读无停顿时的兜底扫描间隔：tako=4.0，收紧到 2.5 让字幕刷新更快。
        "scan_max_update_sec": 2.5,
        # scan 块队列上限（秒）：超过丢最旧（实时优先，不追历史）。原硬编码 60×0.1s；
        # 1h 长稳 dropped=1017（TTS/ASR GPU 竞争期消费变慢），配置化便于长测调参。
        "scan_backlog_max_sec": 6.0,
    },
    # 同传播报门控（dub_mode=sentence）：final 译文先进缓冲，
    # ①句末标点收尾且 ≥gate_min_chars → 立即播；②说话人停顿 ≥gate_silence_sec → 冲刷；
    # ③兜底 gate_max_wait_sec 必播。短碎片自动并入下一整句，杜绝「半截话播报」。
    "voice": {
        "dub_mode": "sentence",       # sentence=整句质量档（默认） | immediate=逐 final 低延迟档
        "gate_min_chars": 8,
        "gate_silence_sec": 1.2,
        "gate_max_wait_sec": 6.0,
        # ── 滞后治理（第四轮实测：连续密语时合成快于播放，三档播放滞后 p50
        # 8.8–13.3s，证据 bt_interp_<档>.json）。播放排队 > dub_lag_max_sec →
        # 跳过本句播报（字幕照常，像真人同传抓大意）；> 一半阈值 → 原生语速
        # 引擎（llama_tts）临时提速到 dub_lag_speedup 消化队列，尽量不跳句。
        # 0/≤1 分别关闭跳句/提速。
        "dub_lag_max_sec": 3.0,
        "dub_lag_speedup": 1.35,
        # ── 分频监听（★2026-12-21 长稳治理：同端点声道拆分，替代播报期丢块静音）──
        # 1h 长稳 muted≈48.8%（同端点播报期丢弃采集块防自激 → 原声一半没进字幕）。
        # 分频监听：TTS 硬平移到一个声道（默认右），采集只取另一声道（默认左）送 ASR，
        # 防自激由「时间域丢块」变「声道域隔离」，播报期字幕不断流。
        # 启动自检 + 运行时守卫（已知播放波形与捕获声道的归一化相关）判声道泄漏
        # （系统单声道音频/空间音效/蓝牙 HFP 下混），泄漏自动回退播报期静音。
        "monitor_split": True,          # 同端点默认分频监听；false=旧行为（播报期静音）
        "split_tts_channel": "right",   # 译音播放声道 left|right
        "split_asr_channel": "left",    # 采集送 ASR 的声道（须互补；不互补时 server 纠正并 log）
        "split_selfcheck": True,        # 启动自检（测试突发 + 相关判定）
        "split_runtime_guard": True,    # 播报期运行时泄漏守卫（连续 2 窗泄漏降级 mute）
        "split_leak_coef": 0.15,        # 泄漏判定相关系数阈值（自检 ASR 声道须低于它）
        # ── B1 页内视频原声压减（★2026-12-21，浏览器直采架构）──
        # 压减只作用于「可听支路」（WebAudio GainNode），ASR 走浏览器直采支路
        # （/ws/capture_in → feed_external），压减窗口内原声仍进字幕（用户硬性要求）。
        # 仅覆盖原声=工作台页内 <video> 的场景；外部应用压减=B2 未做（见方案文档 §3.3）。
        "duck_source": "off",           # off | on_play（播报期压减）| always（同传全程压减）
        "duck_level": 0.0,              # 可听支路压减目标 0–0.5（0=静音；不影响采集支路）
    },
    # ── 一键预设（前端「同传档位」三按钮）────────────────────────────────
    # capture/start 带 preset 名即整套生效；body 显式字段仍可精细覆盖。
    # gate_min_chars=2：scan 模式 final 已是语义完整句（LaB-2/停顿端点），
    # 无需再攒 8 字——句末标点一到就放行，短完整句不再等 1.2s 停顿冲刷。
    "presets": {
        "clone_interp": {
            "label": "克隆同传（质量档）",
            "voice": True, "tts_provider": "audio8_tts", "dub_mode": "sentence",
            "gate_min_chars": 2,
            "desc": "Audio8 零样本克隆音色 + 整句门控；一键自动配设备（原声=系统默认，译音=耳机优先）；显存峰值 ~6.7GB；目标句终→出声 p50≤2s",
        },
        "llama_interp": {
            "label": "llama 同传（快速档）",
            "voice": True, "tts_provider": "llama_tts", "dub_mode": "sentence",
            "gate_min_chars": 2,
            "desc": "Kokoro-82M 中文音色（llama.cpp :8083，misaki 音素化）；一键自动配设备；实测显存增量 ~1.5GB；原生语速可控",
        },
        "fast_interp": {
            "label": "系统声同传（兜底档）",
            "voice": True, "tts_provider": "pyttsx3", "dub_mode": "immediate",
            "desc": "SAPI5 零显存零网络；一键自动配设备；最低资源占用；音色机械、语速不可调（实测限制）",
        },
        "subtitle_only": {
            "label": "纯字幕（不播报）",
            "voice": False,
            "desc": "只出字幕不播报；一键采集系统默认输出，无需选设备；不占 TTS 资源",
        },
    },
    "style_tagger": {
        "enabled": True,
        "provider": "rule",                   # rule | llm
        "tags": ["neutral", "happy", "sad", "angry", "serious", "surprised",
                 "concerned", "laugh", "breath", "sigh",
                 "emphasis", "slow", "fast", "soft", "loud"],
        "compact": False,
        "baseline_wpm": 165,
        "max_tags": 3,
    },
    "vram_policy": "serial",                  # serial | co-resident
    # serial 下「同传播报保留 ASR + GPU TTS 共驻」的显存预算：
    # 空闲显存 ≥ TTS 需求 + margin 时允许共驻，否则按旧逻辑退零显存引擎
    "vram": {"coresident_margin_mib": 768},
    "mpv": {
        "enabled": True,
        "path": "",                           # 空=自动探测（本机当前缺失）
        "speed_control": True,
        "target_wpm": 165,
        "pitch_correction": True,
    },
    "audio": {
        "ffmpeg": "",                         # 空=自动探测
        "segment_seconds": 8,
        "vad_threshold": 0.012,
        "vad_min_silence": 0.35,
    },
    "workbench": {"host": "127.0.0.1", "port": 8770, "monitor_hz": 2},
    # 桌面浮层：位置/字号/透明度全部持久化，可拖动、滚轮调字号
    "overlay": {
        "font": 22, "opacity": 0.82,
        "x_ratio": 0.5, "y_ratio": 0.82,
        "show_source": True,
        "unlocked": False,               # False=鼠标穿透；True=可拖动/滚轮调字号
    },
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _get(d: dict, path: str, default: Any = None) -> Any:
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _set(d: dict, path: str, value: Any) -> None:
    parts = path.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


# 保存配置时剔除的“安装位置相关”键：下次启动由 ROOT 重新解析，避免把本机绝对路径写死。
_PORTABLE_SAVE_REMOVE = (
    "app.output_dir", "app.log_dir", "runtimes",
    "asr.model_dir", "asr.llama_exe", "asr.llama_model", "asr.llama_mmproj",
    "tts.qwen.model_dir", "tts.reference_audio", "tts.audio8.model_dir",
    "tts.llama_tts.exe", "tts.llama_tts.model", "tts.llama_tts.mmproj",
    "tts.zonos.exe", "tts.zonos.backbone", "tts.zonos.mmproj",
)


def _portable_save_data(data: dict) -> dict:
    """去掉安装位置相关键；保留运行期设置（overlay/voice/presets 等）。"""
    out = copy.deepcopy(data)
    for path in _PORTABLE_SAVE_REMOVE:
        parts = path.split(".")
        cur = out
        for p in parts[:-1]:
            if not isinstance(cur.get(p), dict):
                cur = None
                break
            cur = cur[p]
        if isinstance(cur, dict):
            cur.pop(parts[-1], None)
    return out


class AppConfig:
    """进程内配置。启动级改动必须重新 build pipeline 才生效。"""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else DEFAULT_CONFIG
        self.data: dict = copy.deepcopy(DEFAULTS)
        self.restart_required = False
        self.load()

    def load(self) -> None:
        if self.path.is_file():
            try:
                import yaml
                raw = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
                self.data = _deep_merge(DEFAULTS, raw)
            except Exception as e:                # noqa: BLE001
                raise RuntimeError(f"配置文件解析失败 {self.path}: {e}") from e

    def save(self) -> None:
        try:
            import yaml
            self.path.write_text(
                yaml.safe_dump(_portable_save_data(self.data),
                               allow_unicode=True, sort_keys=False),
                encoding="utf-8")
        except Exception:                         # noqa: BLE001
            pass

    def get(self, path: str, default: Any = None) -> Any:
        return _get(self.data, path, default)

    def set(self, path: str, value: Any) -> bool:
        """写入一个配置项。返回 True 表示需要重启管线才生效。
        RUNTIME_KEYS 支持前缀语义：登记 "presets" 则其全部子路径都算运行时键。"""
        _set(self.data, path, value)
        needs_restart = not any(path == k or path.startswith(k + ".")
                                for k in RUNTIME_KEYS)
        if needs_restart:
            self.restart_required = True
        return needs_restart

    def apply_patch(self, patch: dict) -> dict:
        """批量写入。patch 为 {dotted.path: value}。返回 {restart_required, applied}。"""
        restart = False
        applied = []
        for k, v in (patch or {}).items():
            if self.set(k, v):
                restart = True
            applied.append(k)
        self.save()
        if restart:
            self.restart_required = True
        return {"restart_required": restart, "applied": applied}

    # -------------------------------------------------- 视图
    def public_view(self) -> dict:
        """给前端的配置视图（云端密钥脱敏）。"""
        d = copy.deepcopy(self.data)
        for sect in ("asr", "tts", "translation"):
            cloud = d.get(sect, {}).get("cloud")
            if isinstance(cloud, dict) and cloud.get("api_key"):
                cloud["api_key"] = "***已保存***"
        return d
