# -*- coding: utf-8 -*-
"""音频解码 / 能量 VAD / WPM 估算（纯 CPU，不占显存）。

为什么都放 CPU 侧
-----------------
8GB 卡上每一个常驻 MB 都要算账。解码、分片、VAD、WPM 全用 numpy + ffmpeg
在 CPU 完成，GPU 只跑 ASR/TTS 模型本身。
"""
from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# ffmpeg 优先用配置项；否则用安装目录 bin/ 下的文件或 PATH（v1不强制视频功能）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFMPEG_CANDIDATES = [
    os.path.join(_ROOT, "bin", "ffmpeg.exe"),
    os.path.join(_ROOT, "bin", "ffmpeg", "ffmpeg.exe"),
]


_COM_DONE = set()


def ensure_com(force: bool = False) -> bool:
    """幂等地在当前线程初始化 COM（MTA），供 soundcard/WASAPI 设备枚举用。

    根因：soundcard 的 Windows 后端只在「第一次 import 它的那个线程」上调一次
    CoInitializeEx。服务器里设备枚举/录音往往发生在别的线程（asyncio 线程池、
    采集子线程、播报子线程），而 CoCreateInstance(IMMDeviceEnumerator) 要求
    「调用线程本身」已初始化 COM，否则返回 0x800401f0 CO_E_NOTINITIALIZED。
    蓝牙耳机热插拔重建设备图后，这条路径被频繁触发 → 长驻服务器突然枚举不到
    任何设备，同传打不开回环。这里给每个工作线程补一次 MTA 初始化。

    只增不减：绝不调 CoUninitialize（线程退出由 OS 回收），避免 soundcard
    自身 __del__ 里 CoUninitialize 乱序导致的计数被打穿。force=True 用于
    「已知失败后强制重刷」。非 Windows 返回 False（无操作）。
    """
    if os.name != "nt":
        return False
    tid = threading.get_ident()
    if tid in _COM_DONE and not force:
        return True
    try:
        import ctypes
        COINIT_MULTITHREADED = 0x0
        _ = ctypes.windll.ole32.CoInitializeEx(None, COINIT_MULTITHREADED) & 0xFFFFFFFF
        # S_OK=0（首次）、S_FALSE=1（已初始化）、RPC_E_CHANGED_MODE=0x80010106（本线程已 STA）
        # —— 三种都表示本线程 COM 可用
        _COM_DONE.add(tid)
        return True
    except Exception:                             # noqa: BLE001
        return False


def sc_call(fn, *args, **kw):
    """执行 soundcard 调用；遇 0x800401f0 强制重刷本线程 COM 并重试一次。

    仍失败 → 抛带自救指引的错误（多为蓝牙热插拔把进程内音频端点状态打坏，
    重启 workbench 即恢复），避免前端只看到一个空设备列表。
    """
    try:
        return fn(*args, **kw)
    except Exception as e:                        # noqa: BLE001
        if "0x800401f0" not in f"{e}":
            raise
        if not ensure_com(force=True):
            raise
        try:
            return fn(*args, **kw)
        except Exception as e2:                   # noqa: BLE001
            raise RuntimeError(
                f"{e2}（音频端点服务状态失效，常见诱因是蓝牙/USB 音频热插拔，"
                "重启 workbench 服务即可恢复）") from e2


def default_output_id() -> str:
    """当前系统默认输出设备 id（拿不到返回空串）。"""
    try:
        import soundcard as sc
        ensure_com()
        return str(sc_call(sc.default_speaker).id or "")
    except Exception:                             # noqa: BLE001
        return ""


def find_ffmpeg(configured: str = "") -> str:
    if configured:
        return configured if os.path.isfile(configured) else ""
    p = shutil.which("ffmpeg")
    if p:
        return p
    for c in FFMPEG_CANDIDATES:
        if os.path.isfile(c):
            return c
    return ""


def to_wav16k(src: str, dst: str, ffmpeg: str = "") -> Optional[str]:
    """任意音频 → 16kHz 单声道 wav。失败返回 None。"""
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    exe = find_ffmpeg(ffmpeg)
    if exe:
        cmd = [exe, "-y", "-hide_banner", "-loglevel", "error",
               "-i", src, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", dst]
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=180)
            if p.returncode == 0 and os.path.isfile(dst) and os.path.getsize(dst) > 0:
                return dst
            logger.warning("ffmpeg 转码失败: %s", p.stderr.decode("utf-8", "replace")[:300])
        except Exception as e:                    # noqa: BLE001
            logger.warning("ffmpeg 调用异常: %s", e)
    # 兜底：soundfile 直接读（wav/flac 可用，mp3 视 libsndfile 版本）
    try:
        import numpy as np
        import soundfile as sf
        data, sr = sf.read(src, always_2d=True)
        mono = data.mean(axis=1)
        if sr != 16000:
            n = int(len(mono) * 16000 / sr)
            mono = np.interp(np.linspace(0, 1, n, endpoint=False),
                             np.linspace(0, 1, len(mono), endpoint=False), mono)
        sf.write(dst, mono.astype("float32"), 16000, subtype="PCM_16")
        return dst
    except Exception as e:                        # noqa: BLE001
        logger.warning("soundfile 兜底也失败: %s", e)
        return None


# ---------------------------------------------------------------- VAD


@dataclass
class Segment:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def energy_vad(wav_path: str, threshold: float = 0.012,
               min_silence: float = 0.35, min_speech: float = 0.6,
               max_segment: float = 30.0, frame_ms: int = 20) -> list[Segment]:
    """基于短时能量的分段（无需 webrtcvad / torch）。

    目的不是学术级 VAD，而是把长音频切成「值得送 ASR 的块」，并给出停顿位置
    供 StyleTagger 判断停顿模式。8GB 卡上 ASR 单次输入越小峰值越低。
    """
    import numpy as np
    import soundfile as sf

    try:
        wav, sr = sf.read(wav_path, always_2d=True)
    except Exception as e:                        # noqa: BLE001
        logger.warning("VAD 读取失败 %s: %s", wav_path, e)
        return []
    mono = wav.mean(axis=1).astype(np.float32)
    if mono.size == 0:
        return []
    frame = max(1, int(sr * frame_ms / 1000))
    n = len(mono) // frame
    if n == 0:
        return [Segment(0.0, len(mono) / sr)]
    frames = mono[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)

    voiced = rms >= threshold
    segs: list[Segment] = []
    start_idx: Optional[int] = None
    silence_run = 0
    min_sil_frames = max(1, int(min_silence * 1000 / frame_ms))
    min_sp_frames = max(1, int(min_speech * 1000 / frame_ms))
    max_frames = max(1, int(max_segment * 1000 / frame_ms))

    for i, v in enumerate(voiced):
        if v:
            if start_idx is None:
                start_idx = i
            silence_run = 0
            if i - start_idx >= max_frames:
                segs.append(Segment(start_idx * frame / sr, i * frame / sr))
                start_idx = i
        else:
            if start_idx is not None:
                silence_run += 1
                if silence_run >= min_sil_frames:
                    if i - silence_run - start_idx >= min_sp_frames:
                        segs.append(Segment(start_idx * frame / sr,
                                            (i - silence_run) * frame / sr))
                    start_idx = None
                    silence_run = 0
    if start_idx is not None and n - start_idx >= min_sp_frames:
        segs.append(Segment(start_idx * frame / sr, n * frame / sr))
    return segs


@dataclass
class AudioStats:
    duration_sec: float = 0.0
    rms: float = 0.0
    peak: float = 0.0
    pause_ratio: float = 0.0


def audio_stats(wav_path: str, threshold: float = 0.012) -> AudioStats:
    import numpy as np
    import soundfile as sf

    try:
        wav, sr = sf.read(wav_path, always_2d=True)
    except Exception:                             # noqa: BLE001
        return AudioStats()
    mono = wav.mean(axis=1).astype(np.float32)
    if mono.size == 0:
        return AudioStats()
    rms = float(np.sqrt(np.mean(mono ** 2)))
    peak = float(np.max(np.abs(mono)))
    frame = max(1, int(sr * 0.02))
    n = max(1, len(mono) // frame)
    frames = mono[: n * frame].reshape(n, frame)
    frms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    pause_ratio = float(np.mean(frms < threshold))
    return AudioStats(duration_sec=len(mono) / sr, rms=rms, peak=peak,
                      pause_ratio=pause_ratio)


def cut_segment(src_wav: str, seg: Segment, dst_wav: str,
                pad: float = 0.15) -> Optional[str]:
    """从 16k wav 里切一段（带少量 padding），写成独立 wav 供 ASR 单条推理。"""
    import numpy as np
    import soundfile as sf

    try:
        wav, sr = sf.read(src_wav, always_2d=True)
    except Exception:                             # noqa: BLE001
        return None
    mono = wav.mean(axis=1).astype(np.float32)
    a = max(0, int((seg.start - pad) * sr))
    b = min(len(mono), int((seg.end + pad) * sr))
    if b - a < int(0.2 * sr):
        return None
    os.makedirs(os.path.dirname(dst_wav) or ".", exist_ok=True)
    sf.write(dst_wav, mono[a:b], sr, subtype="PCM_16")
    return dst_wav


# ---------------------------------------------------------------- WPM


# 中文一个"词"平均字数（用于把字符数折成 WPM）。这是估算常数，需实测校准。
ZH_CHARS_PER_WORD = 1.7


def estimate_wpm(text: str, duration_sec: float, lang: str = "zh") -> Optional[float]:
    """从「文本 + 该段音频时长」估算 WPM。

    为什么不用词级时间戳：本机 Qwen3-ASR 后端返回纯文本（asr_client 明确
    不返回 word timestamps，需 forced_aligner）。所以先用字符数/时长估算，
    该方法对中文可接受（误差主要在停顿是否计入时长），
    需实测校准：拿 30 条带人工词级时间戳的样本回归 ZH_CHARS_PER_WORD。
    """
    if duration_sec <= 0.2 or not text.strip():
        return None
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    latin_words = len([w for w in text.replace("，", " ").replace("。", " ").split()
                       if w and not ("\u4e00" <= w[0] <= "\u9fff")])
    if lang.startswith("zh") or cjk > 0:
        words = cjk / ZH_CHARS_PER_WORD + latin_words
    else:
        words = len(text.split())
    if words <= 0:
        return None
    return round(words / (duration_sec / 60.0), 1)


def estimate_wpm_from_timestamps(ts: list[tuple[str, float, float]]) -> Optional[float]:
    """有位词级时间戳时的精确算法（保留给后续接入 forced_aligner 用）。"""
    if not ts or len(ts) < 3:
        return None
    start = min(t[1] for t in ts)
    end = max(t[2] for t in ts)
    dur = end - start
    if dur <= 0.3:
        return None
    return round(len(ts) / (dur / 60.0), 1)


def speed_for_wpm(current_wpm: Optional[float], target_wpm: float = 165.0,
                  lo: float = 0.75, hi: float = 1.6) -> float:
    """由「当前 WPM / 目标 WPM」得播放速度倍率（带钳制，避免抽风式变速）。"""
    if not current_wpm or current_wpm <= 1 or target_wpm <= 1:
        return 1.0
    return max(lo, min(hi, target_wpm / current_wpm))
