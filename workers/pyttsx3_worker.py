# -*- coding: utf-8 -*-
"""pyttsx3 (Windows SAPI5) 离线 TTS worker —— 真正的零显存最后兜底。

本机已实测可用：语音枚举到
    TTS_MS_ZH-CN_HUIHUI_11.0  （中文，默认用它）
    TTS_MS_EN-US_ZIRA_11.0
合成 156KB wav 成功，完全不联网、不占显存。

它不支持声线克隆、不支持语气标签（只有 rate/volume），因此编排器只把
韵律类标签映射成 rate/volume 增量，其余标签静默丢弃。
"""
from __future__ import annotations

import json
import os
import sys


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _pick_voice(engine, want: str) -> str:
    try:
        voices = engine.getProperty("voices")
    except Exception:                             # noqa: BLE001
        return ""
    if not voices:
        return ""
    if want:
        for v in voices:
            if want.lower() in (v.id or "").lower():
                return v.id
    for v in voices:                              # 优先中文语音
        if "zh-cn" in (v.id or "").lower() or "chinese" in (v.name or "").lower():
            return v.id
    return voices[0].id or ""


def _synth(args: dict) -> dict:
    import pyttsx3

    text = (args.get("text") or "").strip()
    if not text:
        raise ValueError("text 为空")
    out = os.path.abspath(args["out"])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if os.path.exists(out):
        try:
            os.unlink(out)
        except OSError:
            pass

    engine = pyttsx3.init()
    vid = _pick_voice(engine, args.get("voice", ""))
    if vid:
        engine.setProperty("voice", vid)
    engine.setProperty("rate", int(args.get("rate", 170)))
    engine.setProperty("volume", float(args.get("volume", 1.0)))
    engine.save_to_file(text, out)
    engine.runAndWait()
    try:
        engine.stop()
    except Exception:                             # noqa: BLE001
        pass

    if not os.path.exists(out) or os.path.getsize(out) == 0:
        raise RuntimeError("pyttsx3 未产出音频（SAPI5 语音不可用？）")
    return {"path": out, "bytes": os.path.getsize(out), "voice": vid,
            "mime": "audio/wav"}


def main() -> None:
    info: dict = {}
    try:
        import pyttsx3
        e = pyttsx3.init()
        try:
            info["voices"] = [v.id for v in (e.getProperty("voices") or [])][:8]
        finally:
            try:
                e.stop()
            except Exception:                     # noqa: BLE001
                pass
    except Exception as e:                        # noqa: BLE001
        info["import_error"] = f"{type(e).__name__}: {e}"
    _emit({"ready": True, "info": info})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid, op = req.get("id"), req.get("op")
        if op == "shutdown":
            break
        try:
            if op == "synthesize":
                _emit({"id": rid, "ok": True, "result": _synth(req.get("args") or {})})
            else:
                _emit({"id": rid, "ok": False, "error": f"unknown op {op}"})
        except Exception as e:                    # noqa: BLE001
            _emit({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    # 一次性模式：每次合成起一个短命进程，规避 sapi5 驱动在常驻进程里的
    # 状态残留（实测会只写 46 字节 WAV 头、随后挂死）。
    if "--oneshot" in sys.argv:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--oneshot", action="store_true")
        ap.add_argument("--text", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--rate", type=int, default=170)
        ap.add_argument("--volume", type=float, default=1.0)
        ap.add_argument("--voice", default="")
        a = ap.parse_args()
        try:
            res = _synth({"text": a.text, "out": a.out, "rate": a.rate,
                          "volume": a.volume, "voice": a.voice})
            _emit({"id": 0, "ok": True, "result": res})
        except Exception as e:                    # noqa: BLE001
            _emit({"id": 0, "ok": False, "error": f"{type(e).__name__}: {e}"})
            sys.exit(2)
        sys.exit(0)
    main()
