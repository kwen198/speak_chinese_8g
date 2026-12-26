# -*- coding: utf-8 -*-
"""命令行入口：不启工作台也能跑完整链路。

用法
----
    python -m orchestrator.cli <音频> [--tts pyttsx3] [--asr local_qwen3_asr]
                                      [--policy serial] [--no-translate]
                                      [--target-wpm 165] [--no-style]
    python -m orchestrator.cli --text "直接合成这句话"   # 只测 TTS

为什么不复用 workbench：工作台是给人点的，CLI 是给脚本/批处理用的。
两者共享同一个 Engine，逻辑只有一份。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from .config import AppConfig
from .engine import Engine


def _apply_overrides(cfg: AppConfig, a: argparse.Namespace) -> None:
    if a.asr:
        cfg.data["asr"]["provider"] = a.asr
    if a.tts:
        cfg.data["tts"]["provider"] = a.tts
    if a.policy:
        cfg.data["vram_policy"] = a.policy
    if a.no_translate:
        cfg.data["translation"]["enabled"] = False
    if a.target_lang:
        cfg.data["translation"]["target_lang"] = a.target_lang
    if a.target_wpm:
        cfg.data["mpv"]["target_wpm"] = a.target_wpm
    if a.no_style:
        cfg.data["style_tagger"]["enabled"] = False
    if a.segment:
        cfg.data["audio"]["segment_seconds"] = a.segment


async def _run(a: argparse.Namespace) -> int:
    cfg = AppConfig()
    _apply_overrides(cfg, a)
    engine = Engine(cfg)
    engine.build()
    # 把日志同时打到 stderr，方便脚本观察进度
    engine._emit = lambda ev: None  # CLI 不需要广播

    try:
        if a.text:
            res = await engine.speak(a.text)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        res = await engine.run_file(a.audio, name=a.name or "")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        print(f"\n字幕: {res.get('srt')}\n合并音频: {res.get('merged')}")
        return 0
    finally:
        await engine.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser(description="ASR→翻译→语气标签→TTS 编排器 CLI")
    ap.add_argument("audio", nargs="?", help="输入音频（wav/mp3/flac/m4a...）")
    ap.add_argument("--text", help="只跑 TTS：直接给一段文本")
    ap.add_argument("--name", default="", help="任务名（用于输出目录）")
    ap.add_argument("--asr", choices=["local_qwen3_asr", "local_existing", "cloud"])
    ap.add_argument("--tts", choices=["qwen3_tts", "edge_tts", "pyttsx3", "cloud_tts"])
    ap.add_argument("--policy", choices=["serial", "co-resident"])
    ap.add_argument("--target-lang", default="")
    ap.add_argument("--target-wpm", type=float, default=0)
    ap.add_argument("--segment", type=float, default=0)
    ap.add_argument("--no-translate", action="store_true")
    ap.add_argument("--no-style", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if a.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if not a.audio and not a.text:
        ap.error("需要给音频路径，或 --text 走纯 TTS")
    return asyncio.run(_run(a))


if __name__ == "__main__":
    sys.exit(main())
