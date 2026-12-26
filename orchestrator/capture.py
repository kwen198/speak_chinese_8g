# -*- coding: utf-8 -*-
"""系统声音采集（WASAPI loopback）——「看别的应用 / 开会」那条路。

为什么本地视频不需要它
--------------------
视频文件自带音轨，`video.py` 直接抽出来即可。**回环只在声音不在文件里时才需要**：
浏览器里的流媒体、会议软件、桌面播放器、游戏。这是本模块存在的唯一理由。

设计要点
--------
1. **采集在子线程，识别在主循环**：`soundcard` 的 `record()` 是阻塞调用，
   必须丢进线程，否则会卡死事件循环（本机实测：主线程直采会让 WS 心跳掉到 0）。
2. **有界队列 + 丢帧计数**：ASR 单块 0.4–0.7s，而采集每 2.5s 才交一块，
   正常情况下队列不会涨；一旦涨起来（ASR 卡住），宁可丢旧块并记数，也不能无限吃内存。
3. **切句靠能量**：块内 RMS 低于阈值且持续 min_silence，就收句 —— 与
   `streaming.ChunkedASRFeeder` 的 concat 模式一致，复用同一个 StreamTranslator。
4. **WASAPI 独占模式采不到**：这是已知限制，环境检查里会给提示。
"""
from __future__ import annotations

import asyncio
import collections
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import AsyncIterator, Optional

from .audio import ensure_com, sc_call
from .streaming import ASRUpdate

logger = logging.getLogger(__name__)

TARGET_SR = 16000

# tako(febilly/realtime-subtitle) 本地引擎的扫描调度默认值，逐项对应其 .env：
# LOCAL_INCREMENTAL_* / LOCAL_SEMANTIC_* / LOCAL_VAD_*（recognizer.py
# _maybe_emit_partial 的调度语义原样保留：armed 在有声块置位、停顿扫描后解除；
# 无候选句界时边界扫描间隔取 max(scan_interval, max_update)=4s，停顿触发是主驱动；
# 有候选句界时降到 confirm=0.35s 加密确认，给 LaB-2 凑第二次一致观察）
DEFAULT_SCAN_CFG = {
    "min_window_sec": 1.0,       # 窗口至少 1s 才开始扫描（tako: window < SAMPLE_RATE return）
    "scan_interval_sec": 1.0,    # 语义边界扫描基础间隔（有候选句界时生效）
    "scan_confirm_sec": 0.35,    # 出现候选句界后的确认扫描间隔
    "min_update_sec": 0.3,       # 停顿触发的最小扫描间隔
    "max_update_sec": 4.0,       # 连续说话（无停顿无句界）的兜底扫描间隔
    "trigger_silence_sec": 0.3,  # 多短的停顿触发一次快扫
    "end_silence_sec": 0.8,      # 句末静音（VAD 端点，tako silence_limit）
    "max_speech_sec": 30.0,      # 无句界硬兜底（tako VAD_MAX_SPEECH_DURATION）
    "preroll_sec": 0.5,          # 语音起点前的预卷音频
    "cut_min_audio_sec": 1.5,    # 语义提交所需最少窗口音频（TEXT_COMMIT_MIN_AUDIO_SECONDS）
    "trim_min_sec": 6.0,         # 已提交语音堆到 6s 触发窗口裁剪
    "trim_margin_sec": 2.0,      # 裁剪至少给最新已提交句留 2s
    "agreement": 2,              # LocalAgreement-2
    "min_right_ctx": 2,          # 句界右侧至少 2 个非空白字符才算候选
}


@dataclass
class CaptureDevice:
    id: str
    name: str
    is_loopback: bool
    is_headphones: bool = False

    def as_dict(self) -> dict:
        return {"id": self.id, "name": self.name,
                "is_loopback": self.is_loopback,
                "is_headphones": self.is_headphones}


_HEADPHONE_HINTS = ("headphone", "headset", "耳机", "耳麦", "airpod", "buds")


def _looks_like_headphones(name: str) -> bool:
    low = (name or "").lower()
    return any(h in low for h in _HEADPHONE_HINTS)


# 尝试顺序即优先级；用于「这个设备到底支持什么采样率/声道」的探测
CANDIDATE_FORMATS = ((48000, 2), (44100, 2), (48000, 1),
                     (44100, 1), (16000, 1), (16000, 2))


def probe_formats(device_id: str, seconds: float = 0.06) -> dict:
    """探测某个回环设备支持哪些「采样率/声道」组合。

    用户要求：把频段（采样率）与声道写进设备列表，方便识别与自行添加设备。
    蓝牙耳机常在 44.1k/单声道，硬编码 48k/2ch 会直接打不开。
    """
    import numpy as np
    try:
        import soundcard as sc
        ensure_com()          # 本线程可能不是 import soundcard 的线程（蓝牙热插拔后必现 0x800401f0）
    except ImportError as e:
        return {"ok": False, "formats": [], "error": f"soundcard 未安装: {e}"}
    try:
        did = device_id or sc_call(sc.default_speaker).id
        mic = sc_call(sc.get_microphone, id=did, include_loopback=True)
    except Exception as e:                        # noqa: BLE001
        return {"ok": False, "formats": [], "error": f"{type(e).__name__}: {e}"}
    formats, first = [], None
    for sr, ch in CANDIDATE_FORMATS:
        try:
            with mic.recorder(samplerate=sr, channels=ch) as rec:
                rec.record(numframes=max(64, int(sr * seconds)))
            formats.append({"sample_rate": sr, "channels": ch})
            if first is None:
                first = f"{sr}Hz/{ch}ch"
        except Exception:                         # noqa: BLE001
            continue
    return {"ok": bool(formats), "formats": formats, "preferred": first or "",
            "device": getattr(mic, "name", "")}


def list_devices(probe: bool = True) -> dict:
    """列出可采集的设备，并（默认）探测每个设备支持的采样率/声道。

    用户要求：
    * 不要把默认绑定到某个具体耳机 —— `default_speaker` 只作为「系统当前默认」的提示，
      前端第一项 =「自动：系统默认输出」（一键同传默认采它，不因开播报挪走）；
    * 把**采样率/声道**写进设备条目，便于用户识别与自行添加设备；
    * 蓝牙耳机常只支持 44.1k 或单声道，所以格式由 `probe_formats` 实测得出。
    """
    try:
        import soundcard as sc
        ensure_com()
    except ImportError:
        return {"ok": False, "error": "soundcard 未安装（pip install soundcard）",
                "loopback": [], "microphones": [], "speakers": []}
    loopback, mics, speakers = [], [], []
    enum_errors = []
    try:
        for spk in sc_call(sc.all_speakers):
            d = CaptureDevice(spk.id, spk.name, True,
                              _looks_like_headphones(spk.name)).as_dict()
            if probe:
                pf = probe_formats(spk.id)
                d["formats"] = pf.get("formats", [])
                d["preferred"] = pf.get("preferred", "")
            speakers.append(d)
            loopback.append(d)
    except Exception as e:                        # noqa: BLE001
        logger.warning("枚举扬声器失败: %s", e)
        enum_errors.append(f"扬声器: {e}")
    try:
        for m in sc_call(sc.all_microphones, include_loopback=False):
            mics.append(CaptureDevice(m.id, m.name, False,
                                      _looks_like_headphones(m.name)).as_dict())
    except Exception as e:                        # noqa: BLE001
        logger.warning("枚举麦克风失败: %s", e)
        enum_errors.append(f"麦克风: {e}")
    default, default_name = "", ""
    try:
        spk = sc_call(sc.default_speaker)
        default, default_name = spk.id, spk.name
    except Exception as e:                        # noqa: BLE001
        enum_errors.append(f"默认输出: {e}")
    ok = bool(loopback or mics)
    err = ""
    if not ok and enum_errors:
        err = "设备枚举失败：" + "；".join(enum_errors) + (
            "（若刚插拔蓝牙/USB 音频，多为系统音频服务状态失效，"
            "重启 workbench 服务即可恢复）")
    return {"ok": ok, "loopback": loopback,
            "microphones": mics, "speakers": speakers,
            "default_speaker": default, "default_speaker_name": default_name,
            "error": err,
            "note": "设备 id 可在页面「自定义设备」里粘贴保存；格式为实测可用采样率/声道"}


_VIRTUAL_HINTS = ("steam streaming", "virtual", "vb-audio", "cable", "voicemeeter", "虚拟")


def pick_alt_capture(exclude_ids) -> dict:
    """同传「译音替换原声」用：为用户耳端点之外的原声找一个可回环采集的端点。

    优先级：真实物理音箱/非默认输出（原声放得出来、又不在用户耳朵上）
    → 虚拟输出（Steam/VB 等，耳机者听不到，最干净的采集汇点）。
    返回 {"id","name","virtual"}；没有可用端点返回 {}。
    """
    excl = {str(x or "") for x in exclude_ids if x}
    try:
        import soundcard as sc
        ensure_com()
        spks = sc_call(sc.all_speakers)
    except Exception as e:                            # noqa: BLE001
        logger.warning("解析替代采集端点失败: %s", e)
        return {}
    phys, virt = [], []
    try:
        dft = sc_call(sc.default_speaker)
        dft_id = str(dft.id or "")
    except Exception:                                 # noqa: BLE001
        dft_id = ""
    for s in spks:
        sid = str(s.id or "")
        if not sid or sid in excl:
            continue
        low = (s.name or "").lower()
        item = {"id": sid, "name": s.name or sid,
                "virtual": any(h in low for h in _VIRTUAL_HINTS)}
        (virt if item["virtual"] else phys).append(item)
    # 物理设备里优先「非默认输出」（默认输出大概率就是用户戴着的那只）
    phys.sort(key=lambda d: d["id"] == dft_id)
    return (phys or virt or [{}])[0]


def device_name_of(device_id: str) -> str:
    """id → 设备名（给前端 setSinkId 按名字匹配浏览器输出、和回显用）。"""
    try:
        import soundcard as sc
        ensure_com()
        for s in sc_call(sc.all_speakers):
            if str(s.id or "") == str(device_id or ""):
                return s.name or ""
        if not device_id:
            return sc_call(sc.default_speaker).name or ""
    except Exception:                               # noqa: BLE001
        pass
    return ""


def _to_16k(arr, sr: int):
    """1D float32 → 16k 重采样（线性插值足够，ASR 前端不做音乐分析）。"""
    import numpy as np
    arr = np.asarray(arr, dtype=np.float32)
    if sr == TARGET_SR or arr.size == 0:
        return arr
    n = int(len(arr) * TARGET_SR / sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def _to_16k_mono(data, sr: int, channels: int, channel_select: int = None):
    """float32 [-1,1] 多声道 → 16k 单声道。

    channel_select（★2026-12-21 分频监听）：0=只取左声道、1=只取右声道；
    None=旧行为（各声道均值）。声道选择必须在混down之前——这是「译音播一个
    声道、ASR 只听另一个声道」结构性防自激的实现点。
    """
    import numpy as np
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        if channel_select is not None and arr.shape[1] > int(channel_select):
            arr = arr[:, int(channel_select)]
        else:
            arr = arr.mean(axis=1)
    return _to_16k(arr, sr)


def probe_leak(captured, ref, sr: int = TARGET_SR, max_lag_ms: int = 300):
    """已知播放波形与捕获声道的归一化互相关 → (coef, lag_ms)。纯函数，可单测。

    分频监听自检/运行时守卫用：数字下混泄漏时 captured ≈ k·ref(t−d)（线性衰减+
    固定小延迟），归一化相关对幅度不敏感；原声节目内容与 TTS 波形不相关，
    不会像「能量比较法」那样把播报期正常说话误判成泄漏。
    ref 取前 ≤1.0s 做模板；在捕获窗中心 ±max_lag_ms 粗搜 10ms、细搜 1ms。
    """
    import numpy as np
    cap = np.asarray(captured, dtype=np.float32).ravel()
    rf = np.asarray(ref, dtype=np.float32).ravel()[: int(1.0 * sr)]
    m = rf.size
    if cap.size < m or m < int(0.05 * sr):
        return 0.0, 0

    def _n(x):
        x = x - x.mean()
        s = float(np.sqrt(np.dot(x, x)))
        return x / s if s > 1e-9 else x

    rf_n = _n(rf)
    max_lag = int(sr * max_lag_ms / 1000)
    center = max(0, (cap.size - m) // 2)

    def _coef_at(off):
        off = max(0, min(int(off), cap.size - m))
        return abs(float(np.dot(_n(cap[off:off + m]), rf_n)))

    best, best_off = 0.0, center
    step_coarse = max(1, int(0.01 * sr))
    for off in range(center - max_lag, center + max_lag + 1, step_coarse):
        c = _coef_at(off)
        if c > best:
            best, best_off = c, off
    step_fine = max(1, int(0.001 * sr))
    for off in range(best_off - step_coarse, best_off + step_coarse + 1, step_fine):
        c = _coef_at(off)
        if c > best:
            best, best_off = c, off
    return round(best, 4), int(round((best_off - center) * 1000 / sr))


def probe_device(device_id: str = "", seconds: float = 0.8) -> dict:
    """打开一次回环设备读一小段，返回格式与电平——给前端的「测试设备」用。

    这是排查「蓝牙连着但没字幕」的关键工具：能把「设备打不开」和
    「设备打开了但没声音」区分开。
    """
    import numpy as np
    try:
        import soundcard as sc
        ensure_com()
    except ImportError as e:
        return {"ok": False, "error": f"soundcard 未安装: {e}"}

    try:
        did = device_id or sc_call(sc.default_speaker).id
        mic = sc_call(sc.get_microphone, id=did, include_loopback=True)
    except Exception as e:                        # noqa: BLE001
        return {"ok": False, "error": f"找不到回环设备: {type(e).__name__}: {e}"}

    errors = []
    for sr, ch in LoopbackCapture.CANDIDATE_FORMATS:
        try:
            with mic.recorder(samplerate=sr, channels=ch) as rec:
                frames = rec.record(numframes=int(sr * max(0.3, seconds)))
            arr = np.asarray(frames, dtype="float32")
            rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
            peak = float(np.max(np.abs(arr))) if arr.size else 0.0
            return {"ok": True, "device": getattr(mic, "name", ""),
                    "format": f"{sr}Hz/{ch}ch", "rms": round(rms, 5),
                    "peak": round(peak, 4),
                    "has_signal": rms > 0.002,
                    "hint": "" if rms > 0.002 else
                            "设备能打开但当前无声：确认声音正从「这个设备」播放；"
                            "蓝牙耳机请切到立体声(A2DP) 而不是免提(HFP)模式"}
        except Exception as e:                    # noqa: BLE001
            errors.append(f"{sr}Hz/{ch}ch: {type(e).__name__}")
    return {"ok": False, "device": getattr(mic, "name", ""),
            "error": "所有格式都打不开 —— " + "; ".join(errors[-3:])}


class LoopbackCapture:
    """把「系统正在播放的声音」变成一串增长式 ASR 假设。

    用法：
        cap = LoopbackCapture(asr, device_id=..., chunk_sec=2.5)
        async for upd in cap.stream_updates(): ...
        cap.stop()
    """

    def __init__(self, asr_provider, device_id: str = "", chunk_sec: float = 2.5,
                 max_utterance_sec: float = 12.0, min_silence: float = 0.45,
                 energy_threshold: float = 0.006, work_dir: str = "",
                 language: str = "zh", max_queue: int = 8,
                 mute_check=None, max_buffer_sec: float = 6.0,
                 ramp_windows: tuple = (0.8, 1.5), scan_cfg: dict = None,
                 channel_select: int = None, external_feed: bool = False,
                 scan_backlog_sec: float = 6.0):
        self.asr = asr_provider
        self.mute_check = mute_check             # 返回 True 时丢弃该块（同传防自激）
        self.device_id = device_id
        self.chunk_sec = max(1.0, float(chunk_sec))
        # ── ★2026-12-21 分频监听 / 浏览器直采 ──
        # channel_select：0=只取左声道送 ASR、1=右、None=旧行为（均值混down）。
        # 同端点 split 模式下译音只播另一声道 → 结构性防自激，播报期不再丢块。
        self.channel_select = channel_select
        self.split_available = False             # 采集设备按 ≥2ch 打开后置 True（自检前提）
        self._ch_ring: collections.deque = collections.deque(maxlen=120)  # (ts, L16k, R16k) ≈12s
        self._ch_lock = threading.Lock()
        # external_feed：不开回环设备，块由 feed_external() 注入（浏览器直采，
        # 页内视频压减场景——压减只动可听支路，采集支路全音量直送，字幕不断流）。
        self.external_feed = bool(external_feed)
        self.fed_blocks = 0
        self.tap_lost = False                    # 直采断流后已回退回环（watchdog/WS 断开）
        self._scan_backlog_max = max(20, int(float(scan_backlog_sec) / 0.1))
        # scan 模式（tako 式增长窗重扫）：scan_cfg 非空即启用，必须带 "asr"
        # （LLamaServerASR 实例）。此模式下 _record_loop 改为按 100ms 块推
        # _blocks 队列，stream 消费方用 scan_updates() 而不是 stream_updates()。
        self.scan_cfg = None
        if scan_cfg is not None:
            self.scan_cfg = {**DEFAULT_SCAN_CFG,
                             **{k: v for k, v in scan_cfg.items() if k != "asr"}}
            self.scan_cfg["asr"] = scan_cfg.get("asr") or asr_provider
        self._blocks: "queue.Queue" = queue.Queue()
        self.utterance_count = 0
        self._scan_backlog = 0.0
        self.scan_stats = {"scans": 0, "commits": 0, "trims": 0, "finals": 0}
        # 爬坡窗口：每句开头用小块尽快出第一版草稿（降低「首字延迟」），
        # 之后放大到 chunk_sec 摊薄 ASR 每次调用 ~1s 的固定开销保证实时。
        # 社区 whisper-live / streaming 的做法即「小块出 partial，大块稳吞吐」。
        self.ramp = tuple(float(x) for x in ramp_windows if 0.1 < float(x) < self.chunk_sec)
        self.max_utt = max(3.0, float(max_utterance_sec))
        self.min_silence = float(min_silence)
        self.energy = float(energy_threshold)
        self.work_dir = work_dir or os.path.join(os.getcwd(), "output", "_capture")
        self.language = language
        self.max_queue = max_queue
        self.muted_chunks = 0
        self.dropped = 0
        self._stop = threading.Event()
        # 用「有锁的累积缓冲」而不是 queue：ASR 单块要 0.4–1.2s，这期间采集线程
        # 仍在每 100ms 推数据；queue 一旦满就会丢音频（实测丢 9 帧，识别结果出现
        # "对讨论"这类断字）。改成缓冲后只在积压超过 60s 时才丢，且只丢最旧。
        self._acc = None                           # type: ignore[assignment]
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.started_at = 0.0
        self._max_buffer_sec = max(2.0, float(max_buffer_sec))  # 积压上限（秒）：实时优先，宁丢旧音频也不追历史
        # 实时电平（0~1），给前端做"这个设备有没有声音"的指示：
        # 选错设备（比如声音在耳机但采的是扬声器）时，用户能立刻看出来。
        self.level = 0.0
        self.device_name = ""
        self.record_format = ""
        self.last_error = ""

    # ------------------------------------------------------------ 采集线程
    def _open_recorder(self):
        import soundcard as sc
        if self.device_id:
            mic = sc.get_microphone(id=self.device_id, include_loopback=True)
        else:
            mic = sc.get_microphone(id=sc.default_speaker().id, include_loopback=True)
        return mic

    # 蓝牙耳机/免提设备常见的可用格式各不相同：写死 48k/2ch 会在打开录音时抛异常，
    # 而异常发生在采集线程里 → 主循环只是拿不到数据，表现为"没字幕、没声音"却无报错。
    # 所以按优先级逐个尝试，并把最终失败原因暴露到 status 里。
    CANDIDATE_FORMATS = ((48000, 2), (44100, 2), (48000, 1),
                         (44100, 1), (16000, 1), (16000, 2))

    def _record_loop(self) -> None:
        import numpy as np
        import soundcard as sc       # 先 import（首次会建 _com 并 CoInitialize 本线程）
        ensure_com()                 # 再补一次（本线程已初始化则为幂等 no-op）

        mic = None
        try:
            mic = sc_call(self._open_recorder)
            self.device_name = getattr(mic, "name", "")
        except Exception as e:                    # noqa: BLE001
            self.last_error = f"找不到回环设备: {type(e).__name__}: {e}"
            logger.error(self.last_error)
            self._stop.set()
            return

        last_err = None
        for sr, ch in self.CANDIDATE_FORMATS:
            if self._stop.is_set():
                return
            try:
                with mic.recorder(samplerate=sr, channels=ch) as rec:
                    self.record_format = f"{sr}Hz/{ch}ch"
                    self.split_available = ch >= 2   # 分频监听前提：设备按立体声打开
                    logger.info("采集已打开: %s [%s]", self.device_name,
                                self.record_format)
                    block = max(480, int(sr * 0.1))   # 100ms
                    cap_max = int(self._max_buffer_sec * TARGET_SR)
                    while not self._stop.is_set():
                        data = rec.record(numframes=block)
                        if self.channel_select is not None and ch >= 2:
                            # 分频监听：L/R 分别重采样——ASR 只吃选定声道，
                            # 双声道原始信号进环形缓冲供泄漏自检/守卫做相关。
                            arr2 = np.asarray(data, dtype=np.float32)
                            l16 = _to_16k(arr2[:, 0], sr)
                            r16 = _to_16k(arr2[:, 1], sr)
                            mono = l16 if int(self.channel_select) == 0 else r16
                            with self._ch_lock:
                                self._ch_ring.append((time.time(), l16, r16))
                        else:
                            mono = _to_16k_mono(data, sr, ch)
                        if mono.size == 0:
                            continue
                        rms = float(np.sqrt(np.mean(mono ** 2)))
                        self.level = 0.6 * self.level + 0.4 * min(1.0, rms * 8.0)
                        if self.scan_cfg is not None:
                            # scan 模式：按块推送（带 RMS），积压超上限丢最旧
                            # （上限 stream.scan_backlog_max_sec，原硬编码 60 块）
                            if self._blocks.qsize() > self._scan_backlog_max:
                                try:
                                    self._blocks.get_nowait()
                                    self.dropped += 1
                                except queue.Empty:
                                    pass
                            self._blocks.put({"data": mono, "rms": rms,
                                              "dur": mono.size / TARGET_SR})
                            continue
                        with self._lock:
                            if self._acc is None:
                                self._acc = mono
                            else:
                                self._acc = np.concatenate([self._acc, mono])
                                if self._acc.size > cap_max:
                                    over = self._acc.size - cap_max
                                    self._acc = self._acc[over:]
                                    self.dropped += 1
                return                                # 正常结束（被 stop）
            except Exception as e:                # noqa: BLE001
                last_err = e
                logger.warning("采集格式 %sHz/%sch 打不开: %s", sr, ch, e)
                continue
        self.last_error = (f"该设备所有采样格式都打不开（{self.device_name}）："
                           f"{type(last_err).__name__}: {last_err}")
        logger.error(self.last_error)
        self._stop.set()

    def start(self) -> None:
        self._stop.clear()
        self.started_at = time.time()
        if self.external_feed:
            # 浏览器直采：不开回环设备线程；块由 feed_external() 注入
            # （/ws/capture_in）。断流兜底见 start_device_fallback()。
            self.device_name = self.device_name or "页内视频（浏览器直采）"
            self.record_format = self.record_format or "browser-tap"
            return
        self._thread = threading.Thread(target=self._record_loop, daemon=True,
                                        name="capture-loop")
        self._thread.start()

    def start_device_fallback(self) -> None:
        """浏览器直采断流 → 现场拉起回环设备线程兜底（不停采集会话）。

        调用方（server 的 _tap_fallback）负责先设好 channel_select /
        mute_check 的防自激策略，再调本方法；重复调用幂等。
        """
        if self._stop.is_set() or not self.external_feed:
            return
        self.external_feed = False
        self.tap_lost = True
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._record_loop, daemon=True,
                                            name="capture-loop-fallback")
            self._thread.start()
        logger.warning("浏览器直采断流，已回退回环采集（%s）",
                       self.device_id or "系统默认输出")

    def feed_external(self, pcm, sr: int) -> int:
        """浏览器直采注入：Float32 单声道 PCM（任意采样率）→ 16k 块。

        与回环线程同一套队列/背压语义：scan → _blocks（超上限丢最旧）；
        concat → _acc（超上限截旧）。返回本次丢块数（dropped 同步累计）。
        """
        import numpy as np
        if self._stop.is_set():
            return 0
        arr = np.asarray(pcm, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        mono = _to_16k(arr, int(sr or TARGET_SR))
        if mono.size == 0:
            return 0
        rms = float(np.sqrt(np.mean(mono ** 2)))
        self.level = 0.6 * self.level + 0.4 * min(1.0, rms * 8.0)
        dropped_now = 0
        if self.scan_cfg is not None:
            while self._blocks.qsize() > self._scan_backlog_max:
                try:
                    self._blocks.get_nowait()
                    self.dropped += 1
                    dropped_now += 1
                except queue.Empty:
                    break
            self._blocks.put({"data": mono, "rms": rms,
                              "dur": mono.size / TARGET_SR})
        else:
            cap_max = int(self._max_buffer_sec * TARGET_SR)
            with self._lock:
                if self._acc is None:
                    self._acc = mono
                else:
                    self._acc = np.concatenate([self._acc, mono])
                    if self._acc.size > cap_max:
                        over = self._acc.size - cap_max
                        self._acc = self._acc[over:]
                        self.dropped += 1
                        dropped_now += 1
        self.fed_blocks += 1
        return dropped_now

    def channel_window(self, t_from: float, t_to: float):
        """时间窗内 (ASR 声道, 译音声道) 的 16k 拼接样本——分频自检/守卫用。

        环形缓冲只在 channel_select 模式填充；无数据返回两个空数组。
        块 ts 为入队（块结束）时刻，两侧各放宽 0.15s 容错。
        """
        import numpy as np
        sel = int(self.channel_select or 0)
        ls, rs = [], []
        with self._ch_lock:
            for ts, l16, r16 in self._ch_ring:
                if t_from - 0.15 <= ts <= t_to + 0.15:
                    ls.append(l16)
                    rs.append(r16)
        if not ls:
            empty = np.zeros(0, np.float32)
            return empty, empty
        L = np.concatenate(ls)
        R = np.concatenate(rs)
        return (L, R) if sel == 0 else (R, L)

    def stop(self) -> None:
        self._stop.set()

    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    @property
    def backlog_sec(self) -> float:
        """待识别音频的积压时长（秒）。实时字幕里它应稳定在 <1 个 chunk。

        scan 模式下 _acc 不使用，积压 = 未消费块队列时长（消费循环实时更新）。
        """
        if self.scan_cfg is not None:
            return round(self._scan_backlog, 2)
        try:
            with self._lock:
                n = self._acc.size if self._acc is not None else 0
            return round(float(n) / TARGET_SR, 2)
        except Exception:                         # noqa: BLE001
            return 0.0

    # ------------------------------------------------------------ 主循环
    async def stream_updates(self) -> AsyncIterator[ASRUpdate]:
        import numpy as np
        import soundfile as sf

        os.makedirs(self.work_dir, exist_ok=True)
        self.start()
        utt_id = 0
        utt_started = 0.0
        utt_text = ""
        silence_acc = 0.0
        idx = 0
        need = int(self.chunk_sec * TARGET_SR)
        win_i = 0                      # 当前句已消费的窗口数（爬坡用）

        def win_need() -> int:
            return int((self.ramp[win_i] if win_i < len(self.ramp)
                        else self.chunk_sec) * TARGET_SR)

        try:
            while not self._stop.is_set():
                # 从累积缓冲里取够一块就走，取不到就等 20ms（不阻塞事件循环）
                chunk = None
                need = win_need()
                with self._lock:
                    if self._acc is not None and self._acc.size >= need:
                        chunk = self._acc[:need]
                        self._acc = self._acc[need:]
                if chunk is None:
                    await asyncio.sleep(0.02)
                    continue

                idx += 1
                if utt_started <= 0:
                    utt_started = time.time()

                # 同传防自激：译音正在播报时，回环会把我们自己的译文采回来。
                # 这段音频必须丢弃——否则会形成「越播越长、越译越长」的反馈循环。
                try:
                    if self.mute_check and self.mute_check():
                        self.muted_chunks = getattr(self, "muted_chunks", 0) + 1
                        silence_acc = 0.0
                        continue
                except Exception:                 # noqa: BLE001
                    pass

                # 静音判断用「这一块」的 RMS，而不是每个 100ms 帧
                rms = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0.0
                if rms < self.energy:
                    # 纯静音块**不送 ASR**：Qwen3-ASR 对静音会幻觉出 "Um."/"嗯"
                    # 之类的词，实测会每 2.5s 吐一条假字幕并反复定稿（本项目踩过）。
                    silence_acc += chunk.size / TARGET_SR
                    if silence_acc >= self.min_silence and utt_text.strip():
                        # 静音已足够长 → 把当前这句收掉
                        yield ASRUpdate(source=utt_text.strip(), is_final=True,
                                        t_start=0.0, t_end=0.0, asr_ms=0,
                                        utterance_id=utt_id)
                        utt_id += 1
                        utt_text = ""
                        utt_started = time.time()
                        silence_acc = 0.0
                        win_i = 0                  # 新句重新爬坡（首字快）
                    continue
                silence_acc = 0.0
                win_i += 1

                wav_path = os.path.join(self.work_dir, f"cap_{int(time.time()*1000)}_{idx}.wav")
                sf.write(wav_path, chunk, TARGET_SR, subtype="PCM_16")
                t0 = time.time()
                text = ""
                try:
                    async for r in self.asr.stream_transcribe(wav_path, self.language):
                        text = (text + r.text).strip()
                except Exception as e:            # noqa: BLE001
                    logger.warning("采集块识别失败: %s", e)
                asr_ms = int((time.time() - t0) * 1000)

                if text:
                    utt_text = (utt_text + " " + text).strip() if utt_text else text
                utt_len = time.time() - utt_started
                ended = utt_len >= self.max_utt
                if utt_text.strip():
                    yield ASRUpdate(source=utt_text.strip(), is_final=bool(ended),
                                    t_start=0.0, t_end=0.0, asr_ms=asr_ms,
                                    utterance_id=utt_id)
                if ended:
                    utt_id += 1
                    utt_text = ""
                    utt_started = time.time()
                    silence_acc = 0.0
                    win_i = 0                      # 新句重新爬坡
                try:
                    os.unlink(wav_path)
                except OSError:
                    pass
        finally:
            self.stop()
            if self._thread:
                self._thread.join(timeout=2.0)
            logger.info("采集停止（丢帧 %d）", self.dropped)

    # ------------------------------------------------------------ scan 模式
    async def scan_updates(self) -> AsyncIterator[ASRUpdate]:
        """tako 式增长窗重扫 + LaB-2 语义边界提交。

        与 stream_updates()（拼接批式）的本质区别：
        * 每次扫描把整个话语窗口**整体重转写**（llama-server KV 前缀缓存命中，
          实测 250–400ms 与窗长无关）——无分块拼接 → 无跨块断词，假设整体自我修正；
        * partial = 每次扫描剥掉已提交前缀后的最新假设（修订闪烁是正常预期）；
        * final = 语义完整句：句末标点边界在连续 2 次扫描中词法一致
          （LocalAgreement-2），或说话人停顿 ≥end_silence_sec（VAD 端点）；
        * 已提交句的音频仍留在窗口里（后续假设重认出它再按词法剥离），
          堆积 ≥trim_min_sec 后经 probe 转写验证、在最安静点裁剪窗口。

        调度逐项对齐 tako recognizer._maybe_emit_partial：
        * 窗口 <1s 不扫；停顿(≥0.3s)触发快扫（间隔 ≥min_update 0.3s，armed 一次性）；
        * 连续说话兜底 max_update 4s；无候选句界时边界扫描间隔也是 4s 新音频；
        * 出现候选句界（假设里有带右上下文的句末标点）→ 每 0.35s 新音频确认扫描，
          为 LaB-2 凑第二次一致观察；
        * 端点：静音 ≥0.8s 收尾；窗口 ≥30s 硬切（force_flush 后立刻续开新窗）。
        """
        import numpy as np
        import soundfile as sf
        from .boundary import (LocalAgreementBoundaryDetector, _lexical,
                               split_text_at_sentence_boundaries,
                               strip_committed_prefix)

        if self.scan_cfg is None:
            raise RuntimeError("scan_updates() 需要 LoopbackCapture(scan_cfg=...)")
        asr = self.scan_cfg.get("asr")
        if asr is None or not hasattr(asr, "transcribe_pcm"):
            raise RuntimeError("scan_cfg['asr'] 必须是 LLamaServerASR（transcribe_pcm）")
        c = self.scan_cfg
        sr = TARGET_SR
        min_window = int(float(c["min_window_sec"]) * sr)
        cut_min = int(float(c["cut_min_audio_sec"]) * sr)
        end_silence = float(c["end_silence_sec"])
        max_speech = float(c["max_speech_sec"])
        trig_sil = float(c["trigger_silence_sec"])
        min_iv = float(c["min_update_sec"])
        max_iv = max(min_iv, float(c["max_update_sec"]))
        scan_iv = float(c["scan_interval_sec"])
        confirm_iv = float(c["scan_confirm_sec"])
        trim_min = float(c["trim_min_sec"])
        trim_margin = float(c["trim_margin_sec"])
        preroll_n = max(1, int(float(c["preroll_sec"]) / 0.1))

        detector = LocalAgreementBoundaryDetector(
            agreement_count=int(c["agreement"]),
            min_prefix_nonspace_chars=4,
            min_right_context_nonspace_chars=int(c["min_right_ctx"]),
            prefer_latest=True, lexical_agreement=True)

        stats = self.scan_stats
        q = self._blocks
        # 一键克隆：保存首句原声作为当前说话人参考（仅 scan 采集；由 server 打开）。
        save_ref = bool(c.get("save_ref", False))
        ref_min_sec = float(c.get("ref_min_sec", 2.0))
        ref_max_sec = float(c.get("ref_max_sec", 15.0))
        ref_min_chars = int(c.get("ref_min_chars", 8))
        ref_saved = False
        win = np.zeros(0, np.float32)
        preroll = collections.deque(maxlen=preroll_n)
        speaking = False
        utt_id = -1
        utt_started = time.time()
        silence_run = 0.0
        armed = True
        last_scan = time.monotonic()
        last_scan_samples = 0
        voiced_seq = 0
        last_partial_voiced_seq = -1
        last_display = ""
        last_emitted = ""
        committed = ""
        committed_secs = 0.0
        window_trimmed = False
        unaligned = 0
        scan_errors = 0
        scanned_yet = False          # 首扫加速标记（每句第一次扫描窗口满即触发）

        self.start()

        def strip_display(text):
            """tako _partial_text_after_commits：剥已提交前缀。

            失配（None）<3 次保持当前显示（下一次扫描通常重新对齐）；
            连续 3 次失配自愈：清空已提交状态、全量显示（宁重复不吞字）。
            """
            nonlocal committed, committed_secs, window_trimmed, unaligned
            if not committed:
                return text
            pieces = split_text_at_sentence_boundaries(committed)
            rem = strip_committed_prefix(
                committed, text,
                sentence_end_fallback=not window_trimmed or len(pieces) == 1)
            if rem is None:
                for si in range(1, len(pieces)):
                    rem = strip_committed_prefix("".join(pieces[si:]), text)
                    if rem is not None:
                        break
            if rem is not None:
                unaligned = 0
                return rem
            unaligned += 1
            if unaligned < 3:
                return None
            logger.warning("扫描假设持续无法对齐已提交文本，清空已提交状态改为全量显示")
            committed = ""
            committed_secs = 0.0
            window_trimmed = False
            unaligned = 0
            return text

        def strip_for_final(text):
            """tako _final_text_after_commits：剥离失败/为空 → 回退屏上文本。"""
            if not committed:
                return text
            rem = strip_display(text)
            if rem is None or not rem.strip():
                return last_display
            return rem

        def quietest_offset(start, end):
            """[start,end) 内 RMS 最小的 512 样本对齐偏移（tako vad.quietest_offset）。"""
            start = max(0, min(int(start), max(0, win.size - 1)))
            end = max(start + 512, min(int(end), win.size))
            best, off_best = None, start
            for off in range(start, end, 512):
                seg = win[off:off + 512]
                if seg.size == 0:
                    continue
                r = float(np.sqrt(np.mean(seg ** 2)))
                if best is None or r < best:
                    best, off_best = r, off
            return off_best

        async def do_scan(audio):
            nonlocal scan_errors
            try:
                text, meta = await asr.transcribe_pcm(audio, sr, "auto")
                scan_errors = 0
                stats["scans"] += 1
                return (text or "").strip(), meta
            except Exception as e:               # noqa: BLE001
                scan_errors += 1
                self.last_error = (f"扫描转写失败×{scan_errors}: "
                                   f"{type(e).__name__}: {e}")
                if scan_errors == 1 or scan_errors % 10 == 0:
                    logger.warning(self.last_error)
                return None, {"asr_ms": 0, "error": str(e)}

        def reset_utt_state():
            nonlocal last_display, last_emitted, committed, committed_secs
            nonlocal window_trimmed, unaligned, last_partial_voiced_seq
            nonlocal last_scan_samples, scanned_yet
            detector.reset()
            last_display = ""
            last_emitted = ""
            committed = ""
            committed_secs = 0.0
            window_trimmed = False
            unaligned = 0
            last_partial_voiced_seq = -1
            last_scan_samples = 0
            scanned_yet = False

        try:
            while not self._stop.is_set():
                try:
                    item = q.get_nowait()
                except queue.Empty:
                    item = None
                if item is None:
                    self._scan_backlog = 0.0
                    await asyncio.sleep(0.02)
                    continue
                self._scan_backlog = q.qsize() * 0.1
                data = item["data"]
                dur = float(item.get("dur") or data.size / sr)
                voiced = item["rms"] >= self.energy

                # 同传防自激：译音播报时丢弃回环采到的自己的声音
                try:
                    if self.mute_check and self.mute_check():
                        self.muted_chunks += 1
                        continue
                except Exception:                # noqa: BLE001
                    pass

                if not speaking:
                    if voiced:
                        speaking = True
                        self.utterance_count += 1
                        utt_id = self.utterance_count
                        utt_started = time.time()
                        pre = (np.concatenate(list(preroll)) if len(preroll)
                               else np.zeros(0, np.float32))
                        win = np.concatenate([pre, data]).astype(np.float32)
                        preroll.clear()
                        silence_run = 0.0
                        armed = True
                        voiced_seq = 1
                        reset_utt_state()
                        last_scan = time.monotonic()
                    else:
                        preroll.append(data)
                    continue

                win = np.concatenate([win, data])
                if voiced:
                    voiced_seq += 1
                    silence_run = 0.0
                    armed = True
                else:
                    silence_run += dur

                # ── 话语收尾：停顿端点 或 30s 硬上限 ─────────────────────
                if silence_run >= end_silence or win.size / sr >= max_speech:
                    forced = win.size / sr >= max_speech
                    scan_text = ""
                    if (voiced_seq == last_partial_voiced_seq
                            and last_display.strip()):
                        # tako _try_reuse_partial_as_final：无新有声块 → 免扫复用
                        final_text = last_display.strip()
                        meta = {"asr_ms": 0, "reused": True}
                    else:
                        text, meta = await do_scan(win)
                        scan_text = (text or "").strip()
                        final_text = strip_for_final(text) if text is not None else ""
                    final_text = (final_text or "").strip()
                    ref_audio, ref_text = "", ""
                    # 参考文本用整窗完整转写（与 win 音频严格对应），不用剥前缀后的 final_text
                    ref_candidate = scan_text
                    if save_ref and not ref_saved and ref_candidate:
                        _rd = win.size / float(sr)
                        if (len(ref_candidate) < ref_min_chars
                                or not (ref_min_sec <= _rd <= ref_max_sec)):
                            logger.info("参考候选跳过: %d字 %.2fs (需≥%d字, %.1f–%.1fs)",
                                        len(ref_candidate), _rd, ref_min_chars,
                                        ref_min_sec, ref_max_sec)
                        else:
                            try:
                                os.makedirs(self.work_dir, exist_ok=True)
                                ref_path = os.path.join(
                                    self.work_dir,
                                    f"ref_{int(time.time() * 1000)}_{utt_id}.wav")
                                sf.write(ref_path, win, sr, subtype="PCM_16")
                                ref_audio, ref_text = ref_path, ref_candidate
                                ref_saved = True
                                logger.info("首句原声参考已保存: %s (%.2fs, %d字)",
                                            ref_path, _rd, len(ref_candidate))
                            except Exception as e:      # noqa: BLE001
                                logger.warning("首句原声参考保存失败: %s", e)
                    if final_text:
                        stats["finals"] += 1
                        yield ASRUpdate(source=final_text, is_final=True,
                                        t_start=0.0,
                                        t_end=round(time.time() - utt_started, 2),
                                        asr_ms=int(meta.get("asr_ms", 0)),
                                        utterance_id=utt_id,
                                        final_reason="force" if forced else "endpoint",
                                        ref_audio=ref_audio, ref_text=ref_text)
                    reset_utt_state()
                    if forced and silence_run < end_silence:
                        # 硬上限但还在说：关旧窗立刻续开新窗（tako force_flush）
                        self.utterance_count += 1
                        utt_id = self.utterance_count
                        utt_started = time.time()
                        win = np.zeros(0, np.float32)
                        silence_run = 0.0
                        armed = True
                        voiced_seq = 0
                        last_scan = time.monotonic()
                    else:
                        speaking = False
                        win = np.zeros(0, np.float32)
                        silence_run = 0.0
                    continue

                if scan_errors >= 30:
                    logger.error("扫描转写连续失败 30 次，退出 scan 模式: %s",
                                 self.last_error)
                    break

                # ── 扫描调度（对齐 tako _maybe_emit_partial）──────────────
                now = time.monotonic()
                if silence_run <= 0:
                    armed = True
                if win.size < min_window:
                    continue
                elapsed = now - last_scan
                silence_hit = trig_sil > 0 and armed and silence_run >= trig_sil
                present = ((silence_hit and elapsed >= min_iv)
                           or ((not silence_hit) and elapsed >= max_iv))
                interval = (min(scan_iv, confirm_iv)
                            if detector.has_provisional_boundary
                            else max(scan_iv, max_iv))
                scan_due = ((win.size - last_scan_samples)
                            >= max(512, int(interval * sr)))
                # 首扫加速（对 tako 的保守改良）：每句第一次扫描窗口一满就触发，
                # 不等兜底间隔——首字延迟从 ~max_update 降到 min_window+ASR。
                first_scan = (not scanned_yet) and win.size >= min_window
                present = present or scan_due or first_scan
                if not present:
                    continue
                if silence_hit:
                    armed = False
                last_scan = now
                last_scan_samples = win.size
                scanned_yet = True
                snap = win
                vsnap = voiced_seq
                text, meta = await do_scan(snap)
                if text is None:
                    continue
                last_partial_voiced_seq = vsnap
                shown = strip_display(text)
                if shown is None:                # hold：保持当前显示
                    continue
                last_display = shown
                commit = None
                if shown and snap.size >= cut_min:
                    commit = detector.observe(shown)
                if shown and shown != last_emitted:
                    last_emitted = shown
                    # ★2026-12-21 首句克隆参考在「扫描窗」阶段即可保存：整窗音频 ↔ 整窗
                    # 转写 text 严格对应（不用等到 final）。旧逻辑只在 final 存、且窗口
                    # 必须 ≤15s → 连续讲话时首个 final 窗口常 >15s 被跳过，参考要等到
                    # 几分钟后某个短窗口才存到（用户实况：前 4 分钟一直用默认音色，
                    # 体感「克隆没了」）。现在首个 2–15s 的扫描窗 + ≥8 字文本就存。
                    ref_audio, ref_text = "", ""
                    if (save_ref and not ref_saved and text
                            and len(text.strip()) >= ref_min_chars):
                        _rd = snap.size / float(sr)
                        if ref_min_sec <= _rd <= ref_max_sec:
                            try:
                                os.makedirs(self.work_dir, exist_ok=True)
                                ref_path = os.path.join(
                                    self.work_dir,
                                    f"ref_{int(time.time() * 1000)}_{utt_id}.wav")
                                sf.write(ref_path, snap, sr, subtype="PCM_16")
                                ref_audio, ref_text = ref_path, text.strip()
                                ref_saved = True
                                logger.info("首句原声参考已保存(扫描窗): %s (%.2fs, %d字)",
                                            ref_path, _rd, len(ref_text))
                            except Exception as e:      # noqa: BLE001
                                logger.warning("首句原声参考保存失败: %s", e)
                    yield ASRUpdate(source=shown, is_final=False, t_start=0.0,
                                    t_end=round(time.time() - utt_started, 2),
                                    asr_ms=int(meta.get("asr_ms", 0)),
                                    utterance_id=utt_id,
                                    ref_audio=ref_audio, ref_text=ref_text)
                if commit is None:
                    continue

                # ── LaB-2 提交：语义完整句 → final（tako _commit_text_boundary）──
                stats["commits"] += 1
                detector.reset()
                prefix = commit.prefix.strip()
                total_lex = len(_lexical(text)) or 1
                committed = ((committed + " " + commit.prefix).strip()
                             if committed else commit.prefix)
                committed_secs = snap.size / sr * min(
                    1.0, len(_lexical(committed)) / total_lex)
                if prefix:
                    stats["finals"] += 1
                    ref_audio, ref_text = "", ""
                    ref_candidate = (text or prefix).strip()
                    if (save_ref and not ref_saved
                            and len(ref_candidate) >= ref_min_chars):
                        _rd = snap.size / float(sr)
                        if ref_min_sec <= _rd <= ref_max_sec:
                            try:
                                os.makedirs(self.work_dir, exist_ok=True)
                                ref_path = os.path.join(
                                    self.work_dir,
                                    f"ref_{int(time.time() * 1000)}_{utt_id}.wav")
                                sf.write(ref_path, snap, sr, subtype="PCM_16")
                                ref_audio, ref_text = ref_path, ref_candidate
                                ref_saved = True
                                logger.info("首句原声参考已保存: %s (%.2fs, %d字)",
                                            ref_path, _rd, len(ref_candidate))
                            except Exception as e:      # noqa: BLE001
                                logger.warning("首句原声参考保存失败: %s", e)
                    yield ASRUpdate(source=prefix, is_final=True, t_start=0.0,
                                    t_end=round(time.time() - utt_started, 2),
                                    asr_ms=int(meta.get("asr_ms", 0)),
                                    utterance_id=utt_id, final_reason="commit",
                                    ref_audio=ref_audio, ref_text=ref_text)
                    # suffix 成为新句的开头（新 utterance_id）
                    self.utterance_count += 1
                    utt_id = self.utterance_count
                    suffix = commit.suffix.strip()
                    last_display = suffix
                    last_emitted = suffix
                    if suffix:
                        yield ASRUpdate(source=suffix, is_final=False,
                                        t_start=0.0, t_end=0.0, asr_ms=0,
                                        utterance_id=utt_id)

                # ── 窗口裁剪（tako _maybe_trim_committed_audio，probe 验证）──
                # probe 转写切口前音频；把 probe 文本当"已提交前缀"从 committed
                # 剥掉，剩余（≈最新已提交句）须 ≥4 词干字符才准切——保证被删音频
                # 只含已提交语音、且最新句的音频仍留在窗口里供后续假设对齐。
                if committed_secs >= trim_min:
                    pieces = split_text_at_sentence_boundaries(committed)
                    newest = pieces[-1] if pieces else committed
                    total_lex = max(1, len(_lexical(committed)))
                    newest_start = committed_secs * (
                        1.0 - len(_lexical(newest)) / total_lex)
                    for attempt in range(2):
                        target = (min(newest_start - 0.5,
                                      committed_secs - trim_margin)
                                  - 1.5 * attempt)
                        if target < 2.0:
                            break
                        cut = quietest_offset(int((target - 0.4) * sr),
                                              int(target * sr))
                        if cut <= sr or cut >= win.size:
                            break
                        probe_text, _pm = await do_scan(win[:cut])
                        if probe_text is None:
                            break
                        rem = strip_committed_prefix(probe_text, committed)
                        if (not _lexical(probe_text) or rem is None
                                or len(_lexical(rem)) < 4):
                            continue             # probe 未通过 → 提前 1.5s 再试
                        win = win[cut:]
                        committed = rem or ""
                        committed_secs = max(0.0, committed_secs - cut / sr)
                        last_scan_samples = max(0, last_scan_samples - cut)
                        window_trimmed = True
                        stats["trims"] += 1
                        last_display = ""
                        last_emitted = ""
                        last_partial_voiced_seq = -1
                        logger.info("[scan] 窗口裁剪 %.2fs，剩余已提交 %r",
                                    cut / sr, committed[-40:])
                        break
        finally:
            self.stop()
            if self._thread:
                self._thread.join(timeout=2.0)
            logger.info("采集停止（scan: 扫描%d 提交%d 裁剪%d 定稿%d 丢帧%d）",
                        stats["scans"], stats["commits"], stats["trims"],
                        stats["finals"], self.dropped)
