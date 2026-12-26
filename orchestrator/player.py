# -*- coding: utf-8 -*-
"""播放与变速：mpv IPC（首选） / ffmpeg atempo（无 mpv 时的落地实现） + 字幕。

本机事实
--------
mpv **未安装**（PATH 与已知目录都没有 mpv.exe）。所以这里：
* 有 mpv → 走 mpv IPC `set speed`，pitch correction 默认开启（scaletempo），
  变速不断音、不升调；
* 无 mpv → 用 ffmpeg 的 atempo 滤镜把音频**离线**变速（同样保音高），
  产出可直接播放/交付的文件，并写编排器自己的 SRT 字幕。

两者共同的工程约束：**变速模式只用编排器生成的字幕**。绝不给 mpv 传视频或
外挂字幕，否则时间轴必然漂移（mpv 全局变速会拉伸视频时间轴，而外挂字幕不跟）。
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Optional

from .audio import find_ffmpeg

logger = logging.getLogger(__name__)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MPV_CANDIDATES = [
    os.path.join(_ROOT, "bin", "mpv.exe"),
    os.path.join(_ROOT, "bin", "mpv", "mpv.exe"),
]


def find_mpv(configured: str = "") -> str:
    if configured:
        return configured if os.path.isfile(configured) else ""
    p = shutil.which("mpv")
    if p:
        return p
    for c in MPV_CANDIDATES:
        if os.path.isfile(c):
            return c
    return ""


@dataclass
class Cue:
    start: float
    end: float
    text: str


def write_srt(cues: list[Cue], path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines = []
    for i, c in enumerate(cues, 1):
        def fmt(t: float) -> str:
            t = max(0.0, t)
            h, r = divmod(int(t), 3600)
            m, s = divmod(r, 60)
            ms = int(round((t - int(t)) * 1000))
            return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
        lines.append(f"{i}\n{fmt(c.start)} --> {fmt(c.end)}\n{c.text}\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def atempo_chain(speed: float) -> str:
    """atempo 单级只吃 0.5–2.0，超出范围要串联。"""
    speed = max(0.25, min(4.0, float(speed)))
    parts, remaining = [], speed
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining /= 0.5
    parts.append(f"atempo={remaining:.4f}")
    return ",".join(parts)


def apply_speed(src: str, dst: str, speed: float, ffmpeg: str = "") -> Optional[str]:
    """离线变速（保音高）。ffmpeg 缺失时返回 None，调用方按原速处理。"""
    if abs(speed - 1.0) < 0.01:
        return src
    exe = find_ffmpeg(ffmpeg)
    if not exe:
        logger.warning("ffmpeg 缺失，无法变速（保持原速）")
        return None
    af = atempo_chain(speed)
    cmd = [exe, "-y", "-hide_banner", "-loglevel", "error",
           "-i", src, "-filter:a", af, dst]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=300)
        if p.returncode == 0 and os.path.isfile(dst):
            return dst
        logger.warning("变速失败: %s", p.stderr.decode("utf-8", "replace")[:300])
    except Exception as e:                        # noqa: BLE001
        logger.warning("变速异常: %s", e)
    return None


class MpvIpc:
    """极简 mpv JSON-IPC 客户端（Windows 命名管道）。"""

    def __init__(self, mpv_exe: str, pipe_name: str = "asrtts_mpv"):
        self.mpv_exe = mpv_exe
        self.pipe = rf"\\.\pipe\{pipe_name}"
        self._proc: Optional[subprocess.Popen] = None
        self._seq = 0

    def ensure(self) -> bool:
        if self._proc and self._proc.poll() is None:
            return True
        try:
            self._proc = subprocess.Popen(
                [self.mpv_exe, "--idle=yes", "--no-video",
                 "--audio-pitch-correction=yes",
                 f"--input-ipc-server={self.pipe}"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(50):
                if os.path.exists(self.pipe):
                    return True
                time.sleep(0.1)
        except Exception as e:                    # noqa: BLE001
            logger.warning("mpv 启动失败: %s", e)
        return False

    def command(self, args: list) -> bool:
        if not self.ensure():
            return False
        self._seq += 1
        payload = (b'{"command": ' + str(args).replace("'", '"').encode()
                   + b', "request_id": ' + str(self._seq).encode() + b'}\n')
        try:
            with open(self.pipe, "wb", buffering=0) as f:
                f.write(payload)
            return True
        except Exception as e:                    # noqa: BLE001
            logger.warning("mpv IPC 写入失败: %s", e)
            return False

    def play(self, path: str) -> bool:
        return self.command(["loadfile", path, "replace"])

    def set_speed(self, speed: float) -> bool:
        return self.command(["set", "speed", round(float(speed), 3)])

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:                     # noqa: BLE001
                pass
            self._proc = None


class PlaybackController:
    """统一播放出口：mpv 可用就流式变速播放，否则产出一份变速后的文件。"""

    def __init__(self, mpv_path: str = "", ffmpeg: str = "",
                 pitch_correction: bool = True):
        self.mpv_path = find_mpv(mpv_path)
        self.ffmpeg = ffmpeg
        self.pitch_correction = pitch_correction
        self._mpv: Optional[MpvIpc] = None
        self.mode = "mpv" if self.mpv_path else "file"
        self.current_speed = 1.0

    @property
    def available(self) -> str:
        return self.mode

    def set_speed(self, speed: float) -> bool:
        """运行级即时生效：有 mpv 走 IPC；否则记录倍率供离线处理。"""
        self.current_speed = max(0.25, min(4.0, float(speed)))
        if self.mode == "mpv":
            if self._mpv is None:
                self._mpv = MpvIpc(self.mpv_path)
            return self._mpv.set_speed(self.current_speed)
        return True

    def play_file(self, path: str, speed: float = 1.0) -> dict:
        """播放/交付一段音频。返回 {played, path, speed, mode}。"""
        speed = max(0.25, min(4.0, float(speed)))
        if self.mode == "mpv":
            if self._mpv is None:
                self._mpv = MpvIpc(self.mpv_path)
            ok = self._mpv.play(path)
            if ok:
                self._mpv.set_speed(speed)
                return {"played": True, "path": path, "speed": speed, "mode": "mpv"}
            logger.warning("mpv 播放失败，回退文件模式")
            self.mode = "file"
        if abs(speed - 1.0) < 0.01:
            return {"played": False, "path": path, "speed": speed, "mode": "file"}
        dst = os.path.splitext(path)[0] + f"_x{speed:.2f}" + os.path.splitext(path)[1]
        out = apply_speed(path, dst, speed, self.ffmpeg)
        if out:
            return {"played": False, "path": out, "speed": speed,
                    "mode": "file-atempo"}
        return {"played": False, "path": path, "speed": speed, "mode": "file-raw"}

    def stop(self) -> None:
        if self._mpv:
            self._mpv.stop()
            self._mpv = None
