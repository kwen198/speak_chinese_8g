# -*- coding: utf-8 -*-
"""Qwen3-TTS 常驻推理 worker（GPU 运行时专用）。

复用方式：复用既有 tts_client.py 的**加载配方与调用约定**（而非 import 整个
56KB 的 tts_client —— 它顶层依赖 config/dotenv/crypto 与多个可选 SDK，
在干净运行时里会连带失败）：

    - AutoConfig/AutoModel/AutoFeatureExtractor 注册 qwen3_tts
    - dtype=fp16(cuda) / fp32(cpu)，device_map=device，attn_implementation=sdpa
    - Qwen3TTSModel.generate_voice_clone(ref_audio=(np24k, 24000), ref_text=...,
        x_vector_only_mode=..., text=..., max_new_tokens=len*2.2+240,
        do_sample=True, temperature=0.8, top_p=0.95)

注意（已实测事实）：Qwen3-TTS **Base 模型只支持声音克隆**，没有参考音频时
generate() 不可用 —— 因此本 worker 在缺 ref_audio 时直接报错，由编排器降级到
Edge/离线 TTS，而不是静默出错。

启动解释器：<GPU 侧 Python 运行时>/python.exe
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
DEFAULT_MODEL = os.getenv(
    "QWEN_TTS_MODEL", os.path.join(ASR_ROOT, "models", "Qwen3-TTS-12Hz-1.7B-Base"))

_model = None
_tok = None
_device = "cpu"


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _pick_device(need_gb: float = 4.0) -> str:
    want = os.getenv("QWEN_TTS_DEVICE", "").strip().lower()
    if want in ("cuda", "cpu"):
        return want
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    free, _ = torch.cuda.mem_get_info()
    return "cuda" if free >= int(need_gb * 1024 ** 3) else "cpu"


def _load():
    global _model, _tok, _device
    if _model is not None:
        return _model, _tok, _device

    import torch
    from transformers import AutoConfig, AutoFeatureExtractor, AutoModel
    from transformers.models.encodec.feature_extraction_encodec import EncodecFeatureExtractor
    from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer
    from qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSForConditionalGeneration

    for fn, args in ((AutoConfig.register, ("qwen3_tts", Qwen3TTSConfig)),
                     (AutoModel.register, (Qwen3TTSConfig, Qwen3TTSForConditionalGeneration))):
        try:
            fn(*args)
        except ValueError:
            pass
    try:
        AutoFeatureExtractor.register(Qwen3TTSConfig, EncodecFeatureExtractor, exist_ok=True)
    except ValueError:
        pass

    _device = _pick_device()
    attn = os.getenv("QWEN_ATTN_IMPL", "sdpa")
    dtype = torch.float16 if _device == "cuda" else torch.float32
    _model = Qwen3TTSModel.from_pretrained(
        DEFAULT_MODEL, dtype=dtype, device_map=_device, attn_implementation=attn)
    _tok = Qwen3TTSTokenizer.from_pretrained(DEFAULT_MODEL, attn_implementation=attn)
    return _model, _tok, _device


def _resample_to_24k(data, sr):
    """参考音频重采样到 24kHz 单声道。优先 scipy，缺失时用 numpy 线性插值。"""
    import numpy as np
    if isinstance(data, np.ndarray) and data.ndim > 1:
        data = data.mean(axis=1)
    data = np.asarray(data, dtype=np.float32)
    if sr == 24000:
        return data
    n = int(len(data) * 24000 / sr)
    try:
        from scipy import signal
        return signal.resample(data, n).astype(np.float32)
    except ImportError:
        x_old = np.linspace(0.0, 1.0, len(data), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n, endpoint=False)
        return np.interp(x_new, x_old, data).astype(np.float32)


def _max_new_tokens(text: str) -> int:
    env = os.getenv("QWEN_MAX_NEW_TOKENS", "")
    if env.isdigit():
        return max(256, int(env))
    return max(512, min(int(len(text) * 2.2) + 240, 4096))


def _synth(args: dict) -> dict:
    import numpy as np
    import soundfile as sf

    text = (args.get("text") or "").strip()
    if not text:
        raise ValueError("text 为空")
    ref_audio = args.get("ref_audio") or ""
    ref_text = args.get("ref_text") or ""
    out = args["out"]

    model, _tokenizer, device = _load()
    if not hasattr(model, "generate_voice_clone"):
        raise RuntimeError("当前 Qwen3-TTS 模型不支持声音克隆（需 Base 模型）")
    if not ref_audio or not os.path.isfile(ref_audio):
        raise RuntimeError("Qwen3-TTS Base 仅支持克隆：缺少参考音频 ref_audio")

    data, sr = sf.read(ref_audio)
    ref = _resample_to_24k(data, sr)

    # 无参考文本 → 只能走 x-vector（仅说话人嵌入）模式
    x_vector_only = not bool(ref_text.strip())
    wavs, out_sr = model.generate_voice_clone(
        ref_audio=(ref, 24000),
        ref_text=ref_text or None,
        x_vector_only_mode=x_vector_only,
        text=text,
        max_new_tokens=_max_new_tokens(text),
        do_sample=True,
        temperature=float(args.get("temperature", 0.8)),
        top_p=float(args.get("top_p", 0.95)),
    )
    wave = np.asarray(wavs[0]).flatten()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    sf.write(out, wave, int(out_sr), subtype="PCM_16")
    return {"path": out, "sample_rate": int(out_sr),
            "device": device, "x_vector_only": x_vector_only,
            "duration_sec": round(len(wave) / float(out_sr), 3)}


def _unload() -> dict:
    global _model, _tok
    import gc
    _model = None
    _tok = None
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            return {"released": True, "free_gb": round(free / 2 ** 30, 2)}
    except Exception:                             # noqa: BLE001
        pass
    return {"released": True}


def main() -> None:
    # 预加载（父进程 ready 即代表模型已就位，首包延迟不含加载时间）
    t0 = time.time()
    info: dict = {"model": DEFAULT_MODEL}
    try:
        _load()
        info["load_s"] = round(time.time() - t0, 2)
        info["device"] = _device
        try:
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                info["vram_used_gb"] = round((total - free) / 2 ** 30, 2)
        except Exception:                         # noqa: BLE001
            pass
    except Exception as e:                        # noqa: BLE001
        # 加载失败也要 ready（否则父进程只能超时），把错误交给首次调用暴露
        info["load_error"] = f"{type(e).__name__}: {e}"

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
        args = req.get("args") or {}
        try:
            if op == "synthesize":
                t = time.time()
                res = _synth(args)
                res["elapsed_ms"] = int((time.time() - t) * 1000)
                _emit({"id": rid, "ok": True, "result": res})
            elif op == "unload":
                _emit({"id": rid, "ok": True, "result": _unload()})
            else:
                _emit({"id": rid, "ok": False, "error": f"unknown op {op}"})
        except Exception as e:                    # noqa: BLE001
            _emit({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}",
                   "traceback": traceback.format_exc()[-1500:]})


if __name__ == "__main__":
    main()
