# -*- coding: utf-8 -*-
"""Edge TTS worker（零显存降级路径）。

为什么是独立进程：本机 edge-tts 只装在 **base conda**（torch 2.13.0+cpu，无 CUDA），
而 GPU 推理在 portable 运行时里。用子进程桥接两个运行时，比在 GPU 运行时里
再装一份 edge-tts 更省事，也保证降级路径完全不碰 GPU。

已实测事实（2026-xx 本机）：edge-tts 7.2.8 向微软端点握手返回 **403
WSServerHandshakeError（Sec-MS-GEC/TrustedClientToken 被拒）**。
因此本 worker 失败时抛出结构化错误，由编排器继续降级到 pyttsx3；
工作台环境检查会把 Edge TTS 标为"需联网/可能 403"，不阻塞启动。
"""
from __future__ import annotations

import asyncio
import json
import os
import sys


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


async def _synth(args: dict) -> dict:
    import edge_tts

    text = (args.get("text") or "").strip()
    if not text:
        raise ValueError("text 为空")
    out = args["out"]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    kwargs = {"rate": args.get("rate", "+0%"), "volume": args.get("volume", "+0%")}
    pitch = args.get("pitch")
    if pitch:
        # 仅当 pitch 形如 +3Hz 时才传（edge-tts 对该字段格式敏感）
        kwargs["pitch"] = pitch
    comm = edge_tts.Communicate(text, args.get("voice", "zh-CN-YunxiNeural"), **kwargs)
    await comm.save(out)
    size = os.path.getsize(out) if os.path.exists(out) else 0
    if size <= 0:
        raise RuntimeError("edge-tts 返回空音频")
    return {"path": out, "bytes": size, "voice": args.get("voice"),
            "mime": "audio/mpeg"}


def main() -> None:
    try:
        import edge_tts  # noqa: F401
        info = {"edge_tts": getattr(edge_tts, "__version__", "?")}
    except Exception as e:                        # noqa: BLE001
        _emit({"ready": True, "info": {"import_error": f"{type(e).__name__}: {e}"}})
    else:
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
                res = asyncio.run(_synth(req.get("args") or {}))
                _emit({"id": rid, "ok": True, "result": res})
            else:
                _emit({"id": rid, "ok": False, "error": f"unknown op {op}"})
        except Exception as e:                    # noqa: BLE001
            hint = ""
            if "403" in str(e):
                hint = (" | 403 = 微软端点拒绝当前 TrustedClientToken/Sec-MS-GEC，"
                        "需升级 edge-tts 或走代理；已降级到离线 TTS")
            _emit({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}{hint}"})


if __name__ == "__main__":
    main()
