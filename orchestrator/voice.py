# -*- coding: utf-8 -*-
"""译音播报：把 TTS 译文播到**指定的输出设备**（通常是耳机）。

为什么需要「指定设备」而不是让浏览器播
--------------------------------------
场景是「画面里说外语，耳朵里听中文」：
* 浏览器播 → 走系统默认输出，和视频原声混在一起，还得靠前端把视频静音；
* 指定设备播 → 可以做到「画面/原声留在扬声器，中文进耳机」，两个人看同一块屏也互不干扰。

播放机制（R4 重写：常驻播放子进程）
----------------------------------
旧实现**每个音频块 spawn 一个 python 子进程**，解释器启动 + import soundcard/soundfile
实测 1.5–3s。子句级流式 TTS 下每子句都吃这笔开销 → 同传「句终→出声」直接爆 2s 预算，
且子句之间出现秒级断裂。现在改为：
* **每会话一个常驻播放子进程**：冷加载只在 VoicePlayer.start() 时付一次（隐藏在
  采集启动/首句合成耗时之后）；此后每块只写一行 stdin JSON，播完回 ack；
* **ack 协议**：子进程 stdout 回报 ready/start/done/error，主进程据此维护
  spoken/playing/play_start_ts 并驱动 on_start/on_done 回调（server 端遥测用）；
* **看门狗保留**：虚拟设备（Steam Streaming 等）会让 play() 永远阻塞——按文件
  预算超时（dur*1.5+8s）杀进程重建，错误信息透出；
* **回退**：常驻子进程两次拉起失败 → 自动退回旧的每文件子进程模式（status.mode 可见）。

注意：如果输出设备 == 正在做回环采集的设备，会形成自激（自己听自己），
server 端用端点模型规避（耳端点只出译音；同端点才启用播报期静音）。
"""
from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# 常驻播放子进程：stdin 收 {"path":...}/{"cmd":"stop"}，stdout 回 ack。
# 设备在启动时打开一次；播放异常时尝试重开设备一次（蓝牙断连恢复场景）。
# ★2026-12-21 分频监听：argv[2]=pan（""|left|right）——把 TTS 硬平移到单声道，
# 另一声道置零。同端点场景采集只听对侧声道 → 结构性防自激（替代播报期丢块）。
# 立体声播放失败（个别蓝牙/独占设备）→ 单声道兜底重播，保「播得出去」优先。
_PLAYER_CODE = r"""
import sys, json
import soundcard as sc
import soundfile as sf

def out(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()

dev = sys.argv[1] if len(sys.argv) > 1 else ""
pan = sys.argv[2] if len(sys.argv) > 2 else ""

def to_out(m):
    if pan in ("left", "right"):
        import numpy as np
        o = np.zeros((m.shape[0], 2), "float32")
        o[:, 0 if pan == "left" else 1] = m
        return o
    return m

def open_spk():
    return sc.get_speaker(dev) if dev else sc.default_speaker()

try:
    spk = open_spk()
except Exception as e:
    out({"event": "fatal", "error": "%s: %s" % (type(e).__name__, e)})
    sys.exit(2)
out({"event": "ready"})

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
    except Exception:
        continue
    if req.get("cmd") == "stop":
        break
    path = req.get("path", "")
    try:
        d, sr = sf.read(path, always_2d=True)
        m = d.mean(axis=1).astype("float32")
        out({"event": "start", "path": path})
        try:
            spk.play(to_out(m), samplerate=int(sr))
        except Exception:
            try:
                spk = open_spk()      # 设备可能被重插/断连，重开一次再试
                spk.play(to_out(m), samplerate=int(sr))
            except Exception:
                spk.play(m, samplerate=int(sr))   # 立体声不行 → 单声道兜底
        out({"event": "done", "path": path})
    except Exception as e:
        out({"event": "error", "path": path,
             "error": "%s: %s" % (type(e).__name__, e)})
"""


class VoicePlayer:
    """按设备播报译音，串行队列（不打断当前句）。

    on_start/on_done 回调在播放子进程的读线程里触发，必须**快速返回且不抛异常**
    （server 用来打时间戳做「句终→出声」遥测）。
    """

    SPAWN_READY_TIMEOUT = 12.0     # 冷加载实测 1.5–3s，GPU/磁盘忙时放宽
    START_ACK_TIMEOUT = 8.0        # 写入 path → 收到 start ack

    def __init__(self, device_id: str = "", sample_rate: int = 24000,
                 on_start: Optional[Callable[[str], None]] = None,
                 on_done: Optional[Callable[[str], None]] = None,
                 pan_channel: str = ""):
        self.device_id = device_id
        self.sample_rate = sample_rate
        # ★分频监听：""=单声道（现状/异端点）；"left"/"right"=TTS 硬平移到该声道
        self.pan_channel = pan_channel if pan_channel in ("left", "right") else ""
        self._on_start = on_start
        self._on_done = on_done
        # 背压：最多排队 4 句，满了丢最旧的（保留最新内容），否则 TTS 慢于说话时
        # 队列越积越长 → 耳机动不动就晚十几秒才念上一句。
        # ★第四轮：队列元素 (path, dur)；_queued_dur/_cur_end_ts 合成 queued_sec
        # 播放滞后度量（连续密语时滞后藏在播放队列，采集 backlog 看不见），
        # server 端滞后治理（跳句/提速）据此决策。
        self._q: "queue.Queue[tuple]" = queue.Queue(maxsize=4)
        self._queued_dur = 0.0            # 队列内待播总时长（秒）
        self._cur_end_ts = 0.0            # 当前文件预计播完的墙钟（0=空闲）
        self.dropped = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.playing: Optional[str] = None
        self.spoken = 0
        self.last_error = ""
        # ── 常驻播放子进程 ──
        self._proc: Optional[subprocess.Popen] = None
        self._proc_lock = threading.Lock()
        self._pending: dict = {}          # path -> {start_ev, done_ev, error}
        self._pending_lock = threading.Lock()
        self._ready: Optional[threading.Event] = None
        self._fatal = ""
        self._spawn_fails = 0
        self._persistent_ok = True        # 两次失败后转旧模式
        self._stderr_tail = ""
        self.mode = "persistent"          # persistent | fallback-subprocess
        self.play_start_ts = 0.0          # 最近一次 start ack 的墙钟（遥测）
        self.spawn_ms: Optional[int] = None

    # ------------------------------------------------------------ 常驻子进程
    def _spawn_proc(self) -> bool:
        """拉起（或重建）常驻播放子进程并等待 ready。失败计次。"""
        t0 = time.time()
        try:
            proc = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-c", _PLAYER_CODE,
                 self.device_id or "", self.pan_channel or ""],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8",
                errors="replace", bufsize=1)
        except OSError as e:
            self._spawn_fails += 1
            self.last_error = f"播放子进程拉起失败: {e}"
            return False
        with self._proc_lock:
            self._proc = proc
            self._fatal = ""
            self._ready = threading.Event()
        threading.Thread(target=self._reader_loop, args=(proc,), daemon=True,
                         name="voice-ack-reader").start()
        threading.Thread(target=self._stderr_drain, args=(proc,), daemon=True,
                         name="voice-stderr").start()
        ready = self._ready
        if ready is None or not ready.wait(self.SPAWN_READY_TIMEOUT):
            self._kill_proc()
            self._spawn_fails += 1
            self.last_error = (self._fatal or
                               f"播放子进程 {self.SPAWN_READY_TIMEOUT:.0f}s 未就绪"
                               f"（设备 {self.device_id or '默认'} 打不开？）")
            return False
        self._spawn_fails = 0
        if self.spawn_ms is None:
            self.spawn_ms = int((time.time() - t0) * 1000)
        return True

    def _reader_loop(self, proc: subprocess.Popen) -> None:
        """读 ack 流并派发。进程退出（EOF）即结束。"""
        try:
            for line in proc.stdout:              # type: ignore[union-attr]
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:                 # noqa: BLE001
                    continue
                kind = ev.get("event")
                path = ev.get("path", "")
                if kind == "ready":
                    if self._ready:
                        self._ready.set()
                elif kind == "fatal":
                    self._fatal = ev.get("error", "")[:200]
                    if self._ready:
                        self._ready.set()
                elif kind in ("start", "done", "error"):
                    with self._pending_lock:
                        p = self._pending.get(path)
                    if kind == "start":
                        self.playing = path
                        self.play_start_ts = time.time()
                        if p:
                            p["start_ev"].set()
                        self._cb(self._on_start, path)
                    elif kind == "done":
                        if p:
                            p["done_ev"].set()
                        self._cb(self._on_done, path)
                    else:
                        if p:
                            p["error"] = ev.get("error", "")[:200]
                            p["start_ev"].set()
                            p["done_ev"].set()
        except Exception:                         # noqa: BLE001
            pass
        finally:
            # 子进程死亡：唤醒所有等待者，让上层走重建/报错路径
            with self._pending_lock:
                pendings = list(self._pending.values())
            for p in pendings:
                p["error"] = p["error"] or "播放子进程意外退出"
                p["start_ev"].set()
                p["done_ev"].set()

    @staticmethod
    def _cb(fn: Optional[Callable[[str], None]], path: str) -> None:
        if fn is None:
            return
        try:
            fn(path)
        except Exception as e:                    # noqa: BLE001
            logger.warning("播报回调异常: %s", e)

    def _stderr_drain(self, proc: subprocess.Popen) -> None:
        try:
            data = proc.stderr.read() or ""       # type: ignore[union-attr]
            if data:
                self._stderr_tail = data[-400:]
        except Exception:                         # noqa: BLE001
            pass

    def _kill_proc(self) -> None:
        with self._proc_lock:
            proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                proc.stdin.flush()
        except Exception:                         # noqa: BLE001
            pass
        try:
            proc.wait(timeout=0.25)               # 播放中读不到 stop 行 → 短暂等后强杀
        except Exception:                         # noqa: BLE001
            try:
                proc.kill()
            except Exception:                     # noqa: BLE001
                pass

    def _ensure_proc(self) -> None:
        """确保常驻子进程可用；不可用则重建；连续失败转旧模式。"""
        with self._proc_lock:
            alive = self._proc is not None and self._proc.poll() is None
        if alive:
            return
        if not self._persistent_ok:
            return
        if self._spawn_fails >= 2:
            self._persistent_ok = False
            self.mode = "fallback-subprocess"
            self.last_error = (f"常驻播放进程连续失败，退回每文件子进程模式: "
                               f"{self.last_error or self._stderr_tail}")
            logger.warning(self.last_error)
            return
        self._spawn_proc()

    def _send(self, obj: dict) -> None:
        with self._proc_lock:
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                raise RuntimeError("播放子进程不可用")
            try:
                proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError) as e:
                raise RuntimeError(f"播放子进程管道断开: {e}") from e

    def _play_persistent(self, path: str, dur: float) -> None:
        self._ensure_proc()
        with self._proc_lock:
            ok = (self._persistent_ok
                  and self._proc is not None and self._proc.poll() is None)
        if not ok:
            if not self._persistent_ok:
                self._play_one(path, dur)         # 旧模式兜底
                return
            raise RuntimeError(self.last_error or "播放子进程未就绪")
        ev = {"start_ev": threading.Event(), "done_ev": threading.Event(),
              "error": ""}
        with self._pending_lock:
            self._pending[path] = ev
        try:
            try:
                self._send({"path": path})
            except RuntimeError:
                # 进程刚好死掉：重建一次重试（新进程会从头播这个文件）
                self._kill_proc()
                self._ensure_proc()
                self._send({"path": path})
            budget = dur * 1.5 + 8.0
            if not ev["start_ev"].wait(min(self.START_ACK_TIMEOUT, budget)):
                self._kill_proc()
                raise RuntimeError(
                    f"播放无响应（设备 {self.device_id or '默认'} 未开始播放，"
                    "可能是虚拟设备/被独占）；请换一个真实输出设备")
            if not ev["done_ev"].wait(budget):
                self._kill_proc()
                raise RuntimeError(
                    f"播放超时（设备 {self.device_id or '默认'} 未响应，"
                    "可能是虚拟设备/被独占）；请换一个真实输出设备")
            if ev["error"]:
                raise RuntimeError(ev["error"])
        finally:
            with self._pending_lock:
                self._pending.pop(path, None)

    # ------------------------------------------------------------ 主循环
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                path, dur = self._q.get(timeout=0.3)
            except queue.Empty:
                continue
            if self._stop.is_set():
                break
            self._queued_dur = max(0.0, self._queued_dur - dur)
            self._cur_end_ts = time.time() + dur      # 滞后治理度量（近似）
            self.playing = path
            try:
                if self._persistent_ok:
                    self._play_persistent(path, dur)
                else:
                    self._cb(self._on_start, path)
                    self._play_one(path, dur)     # 旧模式（含超时子进程）
                    self._cb(self._on_done, path)
                self.spoken += 1
            except Exception as e:                # noqa: BLE001
                if not self._stop.is_set():       # 主动 stop 杀子进程不算播报错误
                    self.last_error = f"{type(e).__name__}: {e}"
                    logger.warning("译音播报失败: %s", self.last_error)
            finally:
                self.playing = None
                self._cur_end_ts = 0.0

    @staticmethod
    def _duration(path: str) -> float:
        try:
            import soundfile as sf
            info = sf.info(path)
            return float(info.frames) / max(1, info.samplerate)
        except Exception:                         # noqa: BLE001
            return 10.0

    def _play_one(self, path: str, dur: float) -> None:
        """旧模式：每文件一个带超时的子进程（常驻模式失败时的兜底，语义与 R3 一致）。"""
        code = (
            "import sys, soundcard as sc, soundfile as sf\n"
            "d, sr = sf.read(sys.argv[1], always_2d=True)\n"
            "m = d.mean(axis=1).astype('float32')\n"
            "pan = sys.argv[3] if len(sys.argv) > 3 else ''\n"
            "o = m\n"
            "if pan in ('left', 'right'):\n"
            "    import numpy as np\n"
            "    o = np.zeros((m.shape[0], 2), 'float32')\n"
            "    o[:, 0 if pan == 'left' else 1] = m\n"
            "spk = sc.get_speaker(sys.argv[2]) if sys.argv[2] else sc.default_speaker()\n"
            "try:\n"
            "    spk.play(o, samplerate=int(sr))\n"
            "except Exception:\n"
            "    spk.play(m, samplerate=int(sr))\n"
        )
        p = subprocess.Popen([sys.executable, "-X", "utf8", "-c", code,
                              path, self.device_id or "", self.pan_channel or ""],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE)
        try:
            # 预算 = 播放时长 + 子进程固定成本（解释器启动+import soundcard/soundfile
            # 实测 1.5–3s，GPU/磁盘忙时更高）。旧值 dur+4 在实况下会误杀正在播的
            # 短句 → 用户端表现就是「开了译音却只有静音」。
            _out, err = p.communicate(timeout=dur * 1.5 + 8.0)
        except subprocess.TimeoutExpired:
            p.kill()
            raise RuntimeError(
                f"播放超时（设备 {self.device_id or '默认'} 未响应，"
                "可能是虚拟设备/被独占）；请换一个真实输出设备")
        if p.returncode != 0:
            raise RuntimeError((err or b"").decode("utf-8", "replace")[-200:])

    # ------------------------------------------------------------ 对外接口
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="voice-play")
        self._thread.start()
        # 预热常驻播放进程：把 1.5–3s 冷加载藏进采集启动/首句合成耗时里
        if self._persistent_ok:
            threading.Thread(target=self._ensure_proc, daemon=True,
                             name="voice-prewarm").start()

    def enqueue(self, path: str) -> bool:
        if not os.path.isfile(path):
            return False
        self.start()
        dur = self._duration(path)      # sf.info ~ms 级，入队时算好供滞后度量
        try:
            self._q.put_nowait((path, dur))
            self._queued_dur += dur
            return True
        except queue.Full:
            # 丢最旧的，给最新译文腾位置（背压）
            try:
                _old_path, old_dur = self._q.get_nowait()
                self._queued_dur = max(0.0, self._queued_dur - old_dur)
                self.dropped += 1
            except (queue.Empty, ValueError):
                pass
            try:
                self._q.put_nowait((path, dur))
                self._queued_dur += dur
                logger.warning("译音队列已满，丢弃旧句 (%d)", self.dropped)
                return True
            except queue.Full:
                return False

    @property
    def queued_sec(self) -> float:
        """播放滞后（秒）= 队列内待播总时长 + 当前文件剩余时长（近似）。
        连续密语时合成快于播放，滞后藏在这里而不是采集 backlog——
        server 的滞后治理（dub_lag_max_sec 跳句 / dub_lag_speedup 提速）靠它。"""
        remain = max(0.0, self._cur_end_ts - time.time()) if self._cur_end_ts else 0.0
        return round(self._queued_dur + remain, 2)

    def stop(self) -> None:
        self._stop.set()
        # ★2026-12-21 先杀播放子进程再 join：播放线程正阻塞在 done_ev.wait(budget)
        # 时，只有子进程退出才能立即唤醒它——否则 stop() 要等线程超时（实测关闭
        # 译音播报延迟 1.7s+）。杀进程 → reader 线程唤醒 pending → 线程退出。
        self._kill_proc()
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._kill_proc()

    def status(self) -> dict:
        with self._proc_lock:
            proc_alive = self._proc is not None and self._proc.poll() is None
        return {"running": bool(self._thread and self._thread.is_alive()),
                "playing": self.playing, "spoken": self.spoken,
                "queued": self._q.qsize(), "queued_sec": self.queued_sec,
                "dropped": self.dropped,
                "device_id": self.device_id,
                "pan_channel": self.pan_channel,
                "mode": self.mode, "player_alive": proc_alive,
                "spawn_ms": self.spawn_ms,
                "last_error": self.last_error}


_VIRTUAL_HINTS = ("steam streaming", "virtual", "vb-audio", "cable input",
                  "voicemeeter", "虚拟", "null")


def list_outputs() -> list[dict]:
    """可播报的输出设备。虚拟设备会被标记（它们可能永远阻塞 play()）。"""
    try:
        import soundcard as sc
        from .audio import ensure_com, sc_call
        ensure_com()          # 同 capture：调用线程必须自持 COM，见 audio.ensure_com 注释
    except ImportError:
        return []
    out = []
    try:
        for spk in sc_call(sc.all_speakers):
            low = (spk.name or "").lower()
            out.append({"id": spk.id, "name": spk.name,
                        "is_headphones": any(h in low for h in
                                             ("headphone", "headset", "耳机",
                                              "耳麦", "airpod", "buds")),
                        "is_virtual": any(h in low for h in _VIRTUAL_HINTS)})
    except Exception as e:                        # noqa: BLE001
        logger.warning("枚举输出设备失败: %s", e)
    return out


def pick_auto_voice(capture_id: str = "", default_id: str = "") -> dict:
    """一键同传：在「采集端点已定」的前提下自动选译音输出端点。

    设计目标（日常使用，不让用户反复选设备）：
    * 原声采集固定跟随系统默认输出（或用户显式选的端点），不因开播报而挪走；
    * 若默认输出本身就是耳机 → 译音回同一耳机（同端点；2026-12-21 起同端点默认
      分频监听隔离防自激，split 不可用/自检失败时 server 自动回退播报期静音）；
    * 若默认是外放、另有独立耳机 → 中文自动进耳机（画面外放、中文进耳）；
    * 无独立耳机 → 译音回默认输出/采集端点（同端点，同上）；
    * 采集端点是虚拟设备时，优先把译音送到系统默认/物理输出，避免播放阻塞。

    返回 {"id","name","mode"(same|separate),"reason","is_virtual"}；无设备返回 {}。
    只做选择、不改变采集端点；显式 voice_device 由调用方优先处理。
    """
    outs = list_outputs()
    by_id = {str(d.get("id") or ""): d for d in outs}
    cap = by_id.get(str(capture_id or ""))
    dft = by_id.get(str(default_id or ""))

    def _pick(d: dict, mode: str, reason: str) -> dict:
        return {"id": str(d.get("id") or ""), "name": d.get("name") or str(d.get("id") or ""),
                "mode": mode, "reason": reason,
                "is_virtual": bool(d.get("is_virtual"))}

    # 1) 正在采的本身就是耳机：用户已经戴着它，译音回同一只耳机（同端点防自激）
    if cap and cap.get("is_headphones") and not cap.get("is_virtual"):
        return _pick(cap, "same", "采集端点本身是耳机")

    # 2) 系统默认输出是另一只耳机：最符合“耳朵听中文”的日常预期
    if (dft and str(dft.get("id") or "") != str(capture_id or "")
            and dft.get("is_headphones") and not dft.get("is_virtual")):
        return _pick(dft, "separate", "系统默认输出是耳机")

    # 3) 任意一个独立耳机
    hps = [d for d in outs
           if d.get("is_headphones") and not d.get("is_virtual")
           and str(d.get("id") or "") != str(capture_id or "")]
    if hps:
        return _pick(hps[0], "separate", "发现独立耳机")

    # 4) 系统默认输出（非虚拟）且与采集不同：原声在外放、中文回默认输出
    if (dft and str(dft.get("id") or "") != str(capture_id or "")
            and not dft.get("is_virtual")):
        return _pick(dft, "separate", "系统默认输出")

    # 5) 采集端点本身是物理输出：同端点同传（2026-12-21 起默认分频监听隔离；
    #    split 不可用/自检失败时 server 自动回退播报期静音）
    if cap and not cap.get("is_virtual"):
        return _pick(cap, "same", "无独立耳机，同端点同传（默认分频监听防自激）")

    # 6) 采集端点是虚拟/未识别：把译音送到第一个物理输出
    phys = [d for d in outs
            if not d.get("is_virtual") and str(d.get("id") or "") != str(capture_id or "")]
    if phys:
        return _pick(phys[0], "separate", "采集端点是虚拟设备，选物理输出")

    # 7) 只有虚拟端点/兜底
    if cap:
        return _pick(cap, "same", "仅虚拟端点")
    if dft:
        return _pick(dft, "same", "回退系统默认输出")
    return {}


# ---------------------------------------------------------------- 分频监听（★2026-12-21）
def resolve_monitor_mode(*, want_voice: bool, same_endpoint: bool,
                         explicit: str = "", split_enabled: bool = True,
                         browser_tap: bool = False) -> str:
    """同传监听方式决议（策略层纯函数；`tests/oneclick_config_test.py` 覆盖）。

    返回值：
    * `browser_tap` — 页内视频浏览器直采（压减只动可听支路，字幕不断流）；
    * `separate`    — 译音在异端点（独立耳机等），无自激问题，单声道播放；
    * `split`       — 同端点分频监听：TTS 单声道播放 + 采集只取对侧声道；
    * `mute`        — 同端点旧行为：播报期丢采集块（split 不可用/自检失败/显式选择）；
    * `off`         — 纯字幕（无播报）。

    优先级：browser_tap > explicit(split|mute) > 自动（split_enabled 决定同端点默认）。
    能力判定（设备 2ch、自检泄漏）在 server 端做，可把 split 再降级为 mute；
    本函数不碰设备，保持可离线测试。
    """
    if browser_tap:
        return "browser_tap"
    if not want_voice:
        return "off"
    e = str(explicit or "").strip().lower()
    if e in ("split", "mute"):
        return e if same_endpoint else "separate"
    if not same_endpoint:
        return "separate"
    return "split" if split_enabled else "mute"


def build_panned(mono, pan: str):
    """mono float32 (n,) → pan 声道立体声 (n,2)；pan 非 left/right 原样返回。

    与播放子进程 `to_out` 同语义（这里是纯函数版本，供单测与自检脚本用）。
    """
    if pan not in ("left", "right"):
        return mono
    import numpy as np
    m = np.asarray(mono, dtype="float32")
    out = np.zeros((m.shape[0], 2), dtype="float32")
    out[:, 0 if pan == "left" else 1] = m
    return out


def make_check_burst(path: str, dur: float = 0.35, sr: int = 48000,
                     level: float = 0.22) -> str:
    """分频自检突发音：1kHz 基频 + 0.3×二次谐波、Hann 窗、单声道 WAV。

    写单声道即可——平移由 VoicePlayer(pan_channel) 的播放路径完成，
    顺带把「pan 链路」也一起验证了。文件由调用方检完即删。
    """
    import numpy as np
    import soundfile as sf
    n = int(sr * max(0.1, float(dur)))
    t = np.arange(n, dtype="float64") / sr
    sig = (np.sin(2 * np.pi * 1000.0 * t)
           + 0.3 * np.sin(2 * np.pi * 2000.0 * t)) / 1.3
    sig = (sig * np.hanning(n) * float(level)).astype("float32")
    sf.write(path, sig, sr, subtype="PCM_16")
    return path
