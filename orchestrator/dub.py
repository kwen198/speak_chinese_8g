# -*- coding: utf-8 -*-
"""视频配音成品：把译文用 TTS 合成出来，按字幕时间轴铺回视频，导出新 mp4。

为什么不是「直接把整段译文念一遍」
-------------------------------
配音要跟画面对齐，所以必须按 cue 逐句合成，再按 `t_start` 放到时间轴上。
本机 TTS（pyttsx3）不能控速，所以这里**不强行拉伸时长**：若某句译音比原句长，
把下一句的起点顺延，宁可整体略微后移，也不做变调拉伸（那会明显失真）。
变调变速留到有云端流式 TTS 时再做（P2）。
"""
from __future__ import annotations

import logging
import os
import subprocess
from typing import Optional

logger = logging.getLogger(__name__)

OUT_SR = 24000


def _read_mono(path: str):
    """读音频为 24k 单声道。云端 TTS 返回 mp3，libsndfile 不一定支持，
    所以 soundfile 失败时用 ffmpeg 转一遍再读（本机 ffmpeg 可用）。"""
    import numpy as np
    import soundfile as sf

    try:
        data, sr = sf.read(path, always_2d=True)
    except Exception:                             # noqa: BLE001
        from .video import find_ffmpeg
        exe = find_ffmpeg("")
        if not exe:
            raise
        tmp = path + ".conv.wav"
        import subprocess
        p = subprocess.run([exe, "-y", "-hide_banner", "-loglevel", "error",
                            "-i", path, "-ac", "1", "-ar", "24000",
                            "-c:a", "pcm_s16le", tmp],
                           capture_output=True, timeout=120)
        if p.returncode != 0:
            raise RuntimeError(f"音频解码失败: {(p.stderr or b'')[-200:]}")
        data, sr = sf.read(tmp, always_2d=True)
        try:
            os.unlink(tmp)
        except OSError:
            pass
    mono = data.mean(axis=1).astype("float32")
    if sr != OUT_SR and mono.size:
        n = int(len(mono) * OUT_SR / sr)
        mono = np.interp(
            np.linspace(0, 1, n, endpoint=False),
            np.linspace(0, 1, len(mono), endpoint=False), mono).astype("float32")
    return mono


async def dub_video(tts, video_path: str, cues: list[dict], out_dir: str,
                    duration: float = 0.0, ffmpeg: str = "",
                    reference_audio: str = "", on_progress=None,
                    max_cues: int = 400, mux: bool = True) -> dict:
    """cues: [{t_start, t_end, translation}]。

    mux=True  → 产出配好音的 mp4（配音成品）
    mux=False → 只产出对齐时间轴的 dub.wav（供「耳机听中文」在浏览器/设备端同步播放）
    返回 {ok, path, wav, placed, error}
    """
    import numpy as np
    import soundfile as sf

    os.makedirs(out_dir, exist_ok=True)
    usable = [c for c in cues if (c.get("translation") or "").strip()][:max_cues]
    if not usable:
        return {"ok": False, "error": "没有可配音的字幕（译文为空）"}
    usable.sort(key=lambda c: float(c.get("t_start") or 0))

    total = max(float(duration or 0),
                max(float(c.get("t_start") or 0) + 3.0 for c in usable))
    track = np.zeros(int(total * OUT_SR) + OUT_SR, dtype="float32")

    placed = 0
    tts_dir = os.path.join(out_dir, "tts")
    os.makedirs(tts_dir, exist_ok=True)
    overflow = 0

    for i, c in enumerate(usable):
        text = (c.get("translation") or "").strip()
        # 按原时间点落轨，**允许与上一句重叠**。
        # 早期实现是"上一句没念完就顺延"，实测在 pyttsx3 这种偏慢的 TTS 上会
        # 越推越远（第一句 12.5s 起、念 5.8s，后面每句都被推迟），最后超出音轨
        # 长度直接崩。配音的正确取舍是保住时间点，宁可两句轻微叠音。
        start = max(0.0, float(c.get("t_start") or 0))
        chunk = None
        try:
            async for ch in tts.synthesize(text, reference_audio, ["neutral"],
                                           {"out_dir": tts_dir,
                                            "temperature": 0.8, "top_p": 0.95}):
                chunk = ch
        except Exception as e:                     # noqa: BLE001
            logger.warning("配音第 %d 句失败: %s", i, e)
            continue
        if chunk is None or not os.path.isfile(chunk.path):
            continue
        audio = _read_mono(chunk.path)
        if audio.size == 0:
            continue
        off = int(start * OUT_SR)
        need = off + audio.size
        if need > track.size:                      # 超出就补静音，绝不越界写
            grow = need - track.size + OUT_SR
            track = np.concatenate([track, np.zeros(grow, dtype="float32")])
        track[off:need] += audio
        # 记录"念不完溢出原句时长"的比例，作为配音质量的诊断信号
        cue_len = max(0.1, float(c.get("t_end") or 0) - start)
        if audio.size / OUT_SR > cue_len * 1.2:
            overflow += 1
        placed += 1
        if on_progress:
            on_progress(int((i + 1) / len(usable) * 80), "tts")

    if placed == 0:
        return {"ok": False, "error": "所有字幕配音都失败"}

    # 归一化，避免叠加削顶
    peak = float(np.max(np.abs(track))) or 1.0
    if peak > 0.98:
        track = track * (0.98 / peak)
    dub_wav = os.path.join(out_dir, "dub.wav")
    sf.write(dub_wav, track, OUT_SR, subtype="PCM_16")
    actual_dur = round(track.size / OUT_SR, 2)

    # 只听不合成视频：给「耳机听中文」用，前端把 wav 与 video 同步播放
    if not mux:
        if on_progress:
            on_progress(100, "track")
        return {"ok": True, "wav": dub_wav, "placed": placed,
                "total_cues": len(usable), "duration": actual_dur,
                "overflow": overflow,
                "sample_rate": OUT_SR, "muxed": False}

    if on_progress:
        on_progress(86, "mux")

    out_mp4 = os.path.join(out_dir, "dubbed.mp4")
    from .video import find_ffmpeg
    exe = find_ffmpeg(ffmpeg)
    if not exe:
        return {"ok": False, "error": "ffmpeg 不可用，无法合成 mp4",
                "wav": dub_wav, "placed": placed}
    cmd = [exe, "-y", "-hide_banner", "-loglevel", "error",
           "-i", video_path, "-i", dub_wav,
           "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
           "-shortest", "-movflags", "+faststart", out_mp4]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=900,
                           errors="replace")
    except Exception as e:                         # noqa: BLE001
        return {"ok": False, "error": f"封装失败: {e}", "wav": dub_wav,
                "placed": placed}
    if p.returncode != 0 or not os.path.isfile(out_mp4):
        return {"ok": False, "error": f"封装失败: {(p.stderr or '')[-400:]}",
                "wav": dub_wav, "placed": placed}
    if on_progress:
        on_progress(100, "done")
    return {"ok": True, "path": out_mp4, "wav": dub_wav, "placed": placed,
            "total_cues": len(usable), "duration": actual_dur,
            "overflow": overflow, "muxed": True}
