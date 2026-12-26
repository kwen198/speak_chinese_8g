# -*- coding: utf-8 -*-
"""Qwen3-ASR 常驻推理 worker（GPU 运行时专用）。

复用方式：**直接 import 本机既有模块**
    参考实现：asr_client.py::qwen_asr_transcribe（早期实验沉淀，接口一致）
不复制任何推理逻辑 —— 模型加载、PyAV 容错解码、30s 能量谷分片、OOM 自动降级
cpu 重试等策略全部沿用既有实现。

必须用 portable 运行时启动（torch 2.11.0+cu128 + qwen_asr + av）：
    <GPU 侧 Python 运行时>/python.exe
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

ASR_ROOT = os.getenv(
    "ASR_LLM_TTS_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ASR_ROOT)


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    # 模型路径固定到本机权重目录，避免联网下载
    os.environ.setdefault(
        "QWEN_ASR_MODEL",
        os.path.join(ASR_ROOT, "models", "Qwen3-ASR-0.6B"))

    import torch
    from sovits_ai.asr_client import qwen_asr_transcribe, _get_model

    # 预热：先把模型装上，父进程的 ready 才代表"可服务"
    t0 = time.time()
    _get_model()
    load_s = round(time.time() - t0, 2)
    info = {"load_s": load_s, "device": "cuda" if torch.cuda.is_available() else "cpu"}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        info["vram_used_gb"] = round((total - free) / 2 ** 30, 2)
    _emit({"ready": True, "info": info})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = req.get("id")
        op = req.get("op")
        if op == "shutdown":
            break
        args = req.get("args") or {}
        try:
            if op == "transcribe":
                t = time.time()
                text = qwen_asr_transcribe(
                    args["audio"],
                    language=args.get("language", "auto"),
                    context=args.get("context", ""),
                    # 既有实现返回纯文本；词级时间戳需 forced_aligner，
                    # 未配置时为空（此时 WPM 走字符数估算，见 orchestrator/wpm.py）
                    return_time_stamps=False,
                )
                _emit({"id": rid, "ok": True, "result": {
                    "text": text,
                    "elapsed_ms": int((time.time() - t) * 1000),
                    "word_timestamps": [],   # 既有后端不提供 → 明确置空，不伪造
                }})
            elif op == "vram":
                free, total = torch.cuda.mem_get_info()
                _emit({"id": rid, "ok": True,
                       "result": {"used_gb": round((total - free) / 2 ** 30, 2)}})
            else:
                _emit({"id": rid, "ok": False, "error": f"unknown op {op}"})
        except Exception as e:                    # noqa: BLE001
            _emit({"id": rid, "ok": False,
                   "error": f"{type(e).__name__}: {e}",
                   "traceback": traceback.format_exc()[-1500:]})


if __name__ == "__main__":
    main()
