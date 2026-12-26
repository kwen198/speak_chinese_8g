# -*- coding: utf-8 -*-
"""视频入库：探测 / 转成浏览器可播 / 抽 16k 音轨。

为什么需要这一层
----------------
前端要「打开视频就在页面上放，并把字幕叠在画面上」，就必须满足两件事：

1. **浏览器能播**：`<video>` 只认有限编码（h264 + aac 最稳）。用户给的文件可能是
   mkv/avi/hevc，甚至没有音轨 —— 这些必须在这里被识别并处理掉，而不是丢给前端。
2. **能拿到音轨**：ASR 只吃 16k 单声道 wav。视频文件自带音轨（**不需要系统回环**），
   直接抽出来即可 —— 这是「本地视频字幕」和「看别的应用」两条路径的分界线。

本机没有 ffprobe，只有剪映自带的 ffmpeg，所以时长/流信息从 `ffmpeg -i` 的 stderr 里解析。
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from .audio import find_ffmpeg

logger = logging.getLogger(__name__)

_DUR_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_SIZE_RE = re.compile(r"Stream #\d+:\d+.*?: Video: (\w+).*?(\d{2,5})x(\d{2,5})")
_ACODEC_RE = re.compile(r"Stream #\d+:\d+.*?: Audio: (\w+)")
# 浏览器能直接播的组合（保守判断）
_BROWSER_SAFE_V = {"h264"}
_BROWSER_SAFE_A = {"aac", "mp3"}


@dataclass
class VideoInfo:
    path: str
    duration: float = 0.0
    has_audio: bool = False
    has_video: bool = False
    vcodec: str = ""
    acodec: str = ""
    width: int = 0
    height: int = 0
    raw: str = ""
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "path": self.path, "duration": round(self.duration, 2),
            "has_audio": self.has_audio, "has_video": self.has_video,
            "vcodec": self.vcodec, "acodec": self.acodec,
            "width": self.width, "height": self.height,
            "warnings": self.warnings,
        }


def _run(cmd: list[str], timeout: float = 60.0) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           errors="replace")
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except FileNotFoundError:
        return 127, "ffmpeg not found"
    except subprocess.TimeoutExpired:
        return 124, f"timeout>{timeout}s"
    except Exception as e:                        # noqa: BLE001
        return 1, f"{type(e).__name__}: {e}"


def probe_video(path: str, ffmpeg: str = "") -> VideoInfo:
    """解析 ffmpeg -i 的 stderr 得到时长与流信息（本机无 ffprobe）。"""
    info = VideoInfo(path=str(path))
    exe = find_ffmpeg(ffmpeg)
    if not exe:
        info.warnings.append("ffmpeg 不可用，无法探测视频")
        return info
    if not os.path.isfile(str(path)):
        info.warnings.append(f"文件不存在: {path}")
        return info

    rc, out = _run([exe, "-hide_banner", "-i", str(path)], timeout=40)
    info.raw = out
    m = _DUR_RE.search(out)
    if m:
        h, mi, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
        info.duration = h * 3600 + mi * 60 + s
    mv = _SIZE_RE.search(out)
    if mv:
        info.has_video = True
        info.vcodec = mv.group(1).lower()
        info.width, info.height = int(mv.group(2)), int(mv.group(3))
    ma = _ACODEC_RE.search(out)
    if ma:
        info.has_audio = True
        info.acodec = ma.group(1).lower()
    if not info.has_audio:
        info.warnings.append("该文件没有音轨：无法生成字幕（可换带声音的文件，"
                            "或改用「系统声音」入口）")
    if info.duration <= 0:
        info.warnings.append("未能解析出时长")
    return info


def is_browser_safe(info: VideoInfo) -> bool:
    return (info.has_video and info.vcodec in _BROWSER_SAFE_V
            and (not info.has_audio or info.acodec in _BROWSER_SAFE_A))


def _run_ffmpeg_progress(cmd: list[str], total_sec: float,
                         on_progress=None, timeout: float = 1800.0,
                         phase: str = "transcode") -> tuple[int, str]:
    """跑 ffmpeg 并从 `-progress pipe:1` 解析百分比。

    大文件转码是分钟级的，前端必须有进度条，否则用户以为卡死。
    ffmpeg 的 progress 输出是 key=value 行，`out_time_ms` 是**微秒**。
    """
    cmd = list(cmd) + ["-progress", "pipe:1", "-nostats"]
    err_tail = ""
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, errors="replace", bufsize=1)
    except Exception as e:                        # noqa: BLE001
        return 1, f"{type(e).__name__}: {e}"

    t0 = time.time()
    try:
        assert p.stdout is not None
        for line in p.stdout:
            line = line.strip()
            if line.startswith("out_time_ms="):
                try:
                    us = int(line.split("=", 1)[1])
                except ValueError:
                    continue
                if total_sec > 0 and on_progress:
                    pct = min(99, int(us / 1_000_000 / total_sec * 100))
                    on_progress(pct, phase)
            elif line.startswith("progress=end") and on_progress:
                on_progress(100, phase)
            if time.time() - t0 > timeout:
                p.kill()
                return 124, f"timeout>{timeout}s"
        rc = p.wait(timeout=30)
        if p.stderr is not None:
            err_tail = p.stderr.read()[-1500:]
        return rc, err_tail
    finally:
        try:
            if p.poll() is None:
                p.kill()
        except Exception:                         # noqa: BLE001
            pass


def ensure_playable(src: str, out_dir: str, ffmpeg: str = "",
                    timeout: float = 1800.0, on_progress=None) -> dict:
    """产出一个浏览器可直接播的 mp4。

    优先零损耗 remux（-c copy，秒级）；失败才转码（带进度回调）。
    返回 {ok, play_path, duration, mode(copy|copy_fallback|transcode|direct), warning}
    """
    os.makedirs(out_dir, exist_ok=True)
    exe = find_ffmpeg(ffmpeg)
    info = probe_video(src, ffmpeg)
    play_path = os.path.join(out_dir, "play.mp4")

    if not info.has_video:
        # 纯音频也能在 <video> 之外单独处理，但这里明确失败，避免前端拿到黑屏
        return {"ok": False, "error": "文件里没有视频流", "info": info.as_dict()}

    if on_progress:
        on_progress(2, "probe")

    # 1) 本来就安全：直接复制，避免任何重编码
    if is_browser_safe(info) and str(src).lower().endswith(".mp4"):
        shutil.copy2(src, play_path)
        if on_progress:
            on_progress(100, "direct")
        return {"ok": True, "play_path": play_path, "duration": info.duration,
                "mode": "direct", "info": info.as_dict()}

    # 2) remux（只换容器，不动编码）
    rc, out = _run([exe, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
                    "-c", "copy", "-movflags", "+faststart", play_path],
                   timeout=min(timeout, 300))
    if rc == 0 and os.path.isfile(play_path) and os.path.getsize(play_path) > 1024:
        if on_progress:
            on_progress(100, "remux")
        return {"ok": True, "play_path": play_path, "duration": info.duration,
                "mode": "copy_fallback", "info": info.as_dict()}

    # 3) 转码（最慢，但一定能播）—— 带进度
    logger.info("remux 失败，转码: %s", src)
    rc, out = _run_ffmpeg_progress(
        [exe, "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "128k", "-ac", "2",
         "-movflags", "+faststart", play_path],
        total_sec=info.duration, on_progress=on_progress,
        timeout=timeout, phase="transcode")
    if rc == 0 and os.path.isfile(play_path):
        return {"ok": True, "play_path": play_path, "duration": info.duration,
                "mode": "transcode", "info": info.as_dict()}
    return {"ok": False, "error": f"转码失败: {out[-400:]}", "info": info.as_dict()}


def extract_wav16k(src: str, dst: str, ffmpeg: str = "") -> Optional[str]:
    """抽音轨 → 16k 单声道 wav（ASR 输入）。无音轨返回 None。"""
    exe = find_ffmpeg(ffmpeg)
    if not exe:
        return None
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    rc, out = _run([exe, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", dst], timeout=600)
    if rc == 0 and os.path.isfile(dst) and os.path.getsize(dst) > 1024:
        return dst
    logger.warning("抽音轨失败: %s", out[-300:])
    return None


def prepare(src: str, root_dir: str, ffmpeg: str = "",
            video_id: str = "", on_progress=None) -> dict:
    """一步到位：入库 → 探测 → 可播 mp4 + 16k wav。

    on_progress(percent:int, phase:str) 会被转码阶段频繁回调（大文件需要进度条）。
    返回 {ok, video_id, dir, play_url_path, duration, has_audio, info, error}
    """
    vid = video_id or (os.path.splitext(os.path.basename(str(src)))[0][:24].strip()
                       + "_" + uuid.uuid4().hex[:6])
    vdir = os.path.join(root_dir, vid)
    os.makedirs(vdir, exist_ok=True)

    info = probe_video(src, ffmpeg)
    if not info.has_video:
        return {"ok": False, "video_id": vid, "dir": vdir,
                "error": "文件里没有视频流", "info": info.as_dict()}

    res = ensure_playable(src, vdir, ffmpeg, on_progress=on_progress)
    if not res.get("ok"):
        return {"ok": False, "video_id": vid, "dir": vdir,
                "error": res.get("error", "转码失败"), "info": info.as_dict()}

    wav = None
    if info.has_audio:
        if on_progress:
            on_progress(96, "audio")
        wav = extract_wav16k(str(src), os.path.join(vdir, "audio16k.wav"), ffmpeg)
    if on_progress:
        on_progress(100, "done")

    return {
        "ok": True, "video_id": vid, "dir": vdir,
        "play_path": res["play_path"],
        "duration": info.duration,
        "has_audio": bool(wav),
        "wav": wav,
        "mode": res.get("mode"),
        "info": info.as_dict(),
        "warnings": info.warnings,
    }
