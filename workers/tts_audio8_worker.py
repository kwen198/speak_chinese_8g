# -*- coding: utf-8 -*-
"""Audio8-TTS-Preview-0.1b 常驻推理 worker（GPU 运行时专用）。

模型：Edge0/Audio8-TTS-Preview-0.1b（hf-mirror 下载，见 backups 说明）
  - DualAR（Falcon-H1 slow + 4 层 fast），~170M 参数，bf16 权重 340MB
  - 零样本克隆：reference_audio + reference_text → codec codes 前缀
  - codec 44.1kHz，2048 样本/帧（~21.5 帧/秒），解码器 ~120M（codec.pth）

与 tts_qwen_worker 同协议（JsonlWorker）：
    父 → 子:  {"id": n, "op": "synthesize"|"register_ref"|"unload", "args": {...}}
    子 → 父:  {"id": n, "ok": true, "result": {...}}

实时性设计（对应「延迟累积」优化要求）：
  * 常驻进程：模型/codec/tokenizer 只加载一次（社区案例 vibevoice 的
    "no per-call model load" 反模式修复，对照 ZONOS 每句 +3s 子进程）。
  * **voice preset 缓存**：ref 音频的 codec 编码结果按 (path, ref_text) 缓存，
    每句只付 slow/fast AR + decode 的代价（encode 一次 ~秒级，此后 0）。
  * 分句交给上层 provider（子句级流式出块），worker 单句单调用，
    max_new_tokens 有上限 → 单次调用时延有界，不会形成 worker 内排队积压。

环境变量：
  AUDIO8_MODEL_DIR  模型目录（默认 <项目根>/models/audio8_tts_0.1b，相对本文件解析）
  AUDIO8_DEVICE     cuda | cpu | auto（auto: 空闲显存 ≥2.5GB 用 cuda，否则 cpu）
"""
from __future__ import annotations

import collections
import json
import os
import sys
import time
import traceback
from pathlib import Path

_PROJ = str(Path(__file__).resolve().parents[1])
DEFAULT_MODEL_DIR = os.path.join(_PROJ, "models", "audio8_tts_0.1b")
MODEL_DIR = os.getenv("AUDIO8_MODEL_DIR", DEFAULT_MODEL_DIR)

# 零污染：trust_remote_code 会把模型 py 缓存到模块目录，重定向到项目内，
# 不写 ~/.cache/huggingface（用户要求不污染整体环境）。
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # 模型已在本地，禁联网回退
os.environ.setdefault("HF_MODULES_CACHE", os.path.join(_PROJ, "models", "_hf_modules_cache"))
os.environ.setdefault("HF_HOME", os.path.join(_PROJ, "models", "_hf_cache"))

_model = None
_processor = None
_device = "cpu"
_sr = 44100
# (ref_path, ref_text) -> {"codes": cpu tensor [10,T], "frames": int}
# 磁盘寿命优先：只驻内存、不落盘；LRU 上限 8 个参考（每套仅 ~几十 KB）。
_ref_cache: "collections.OrderedDict[tuple[str, str], dict]" = collections.OrderedDict()
_REF_CACHE_MAX = max(1, int(os.getenv("AUDIO8_REF_CACHE_MAX", "8")))
# CUDA graph 快路径（移植自 scrappylabsai/audio8-tts-fastpath，hybrid 改写）
_fast = None
_fast_params: tuple = ()
_fast_enabled = os.getenv("AUDIO8_FAST", "1").strip() != "0"


def _get_fast(temperature: float, top_p: float, top_k: int):
    """快路径采样参数在构图时固定；调用方参数变了才重建（正常链路上恒定，几乎不发生）。"""
    global _fast, _fast_params
    if _fast is not None and _fast_params == (temperature, top_p, top_k):
        return _fast
    from fast_audio8 import FastArkttsH1
    # P1 峰值压缩：默认 MN=256/S=1024（subagent 估算峰值 2.2–2.5GB）；可用 env 回退
    _max_frames = max(64, int(os.getenv("AUDIO8_FAST_MAX_FRAMES", "256")))
    _max_seq = max(512, int(os.getenv("AUDIO8_FAST_MAX_SEQ", "1024")))
    _fast = FastArkttsH1(_model, max_frames=_max_frames, max_seq_len=_max_seq,
                         temperature=temperature, top_p=top_p, top_k=top_k)
    _fast_params = (temperature, top_p, top_k)
    if not _fast.capture_once():
        _fast = None
    return _fast


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _pick_device(need_gb: float = 2.5) -> str:
    want = os.getenv("AUDIO8_DEVICE", "auto").strip().lower()
    if want in ("cuda", "cpu"):
        return want
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    free, _ = torch.cuda.mem_get_info()
    return "cuda" if free >= int(need_gb * 1024 ** 3) else "cpu"


def _encoder_device(dev: str) -> None:
    """只移动 codec.encoder（约 77M）；quantizer/decoder 保持 GPU 供 decode。"""
    try:
        codec = _model.__dict__.get("_arktts_codec") if _model is not None else None
        enc = getattr(codec, "encoder", None) if codec is not None else None
        if enc is not None:
            enc.to(dev)
    except Exception:                           # noqa: BLE001
        pass


def _load():
    global _model, _processor, _device, _sr
    if _model is not None:
        return
    import torch
    from transformers import AutoModel, AutoProcessor

    _device = _pick_device()
    dtype = torch.bfloat16 if _device == "cuda" else torch.float32
    attn = os.getenv("AUDIO8_ATTN", "sdpa").strip() or None
    _processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    _model = AutoModel.from_pretrained(
        MODEL_DIR, trust_remote_code=True, dtype=dtype,
        attn_implementation=attn)
    _model = _model.eval().to(_device)
    _sr = int(getattr(_model.config, "codec_sample_rate", 44100))
    # codec（解码+编码）提前常驻：否则第一句要额外付加载/上卡时间
    _model.load_codec(device=_device, dtype=dtype)
    # P1 显存复用：encoder 仅注册参考时用；默认放 CPU，等 register_ref 时临时上卡。
    # quantizer/decoder 仍常驻 GPU（decode 需要 quantizer 的 codebook）。
    _encoder_device("cpu")
    # P1 首句 TTS 冷启动：在 worker ready 前预捕获 CUDA Graph（不写 WAV），
    # 避免第一句定稿时再付 1–8s 的图捕获开销（实测首句 TTS 可提前数秒）。
    if _device == "cuda" and _fast_enabled:
        try:
            _get_fast(0.7, 0.9, 50)
        except Exception:                       # noqa: BLE001
            pass


def _load_ref_audio(path: str, target_sr: int):
    """读参考音频 → mono float32 → 重采样到 target_sr。纯 numpy，不依赖 torchaudio。"""
    import numpy as np
    import soundfile as sf
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr == target_sr or mono.size == 0:
        return mono
    n = int(len(mono) * target_sr / sr)
    x_old = np.linspace(0.0, 1.0, len(mono), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.interp(x_new, x_old, mono).astype("float32")


def _register_ref(args: dict) -> dict:
    """把参考音频编成 codec codes 并缓存。返回耗时与帧数。"""
    import torch

    ref_audio = args.get("ref_audio") or ""
    ref_text = (args.get("ref_text") or "").strip()
    if not ref_audio or not os.path.isfile(ref_audio):
        raise ValueError(f"参考音频不存在: {ref_audio}")
    if not ref_text:
        raise ValueError("Audio8 克隆模式必须有 ref_text（与参考音频一致的转写）")
    key = (os.path.abspath(ref_audio), ref_text)
    if key in _ref_cache:
        _ref_cache.move_to_end(key)
        return {"cached": True, "frames": _ref_cache[key]["frames"],
                "encoder_offloaded": _device != "cpu"}

    t0 = time.time()
    mono = _load_ref_audio(ref_audio, _sr)
    wav = torch.from_numpy(mono)[None, None, :].to(_device)   # [1,1,S]
    lengths = torch.tensor([mono.size], dtype=torch.long, device=_device)
    _encoder_device(_device)                    # encoder 临时上卡（仅注册时）
    try:
        with torch.inference_mode():
            codes, lengths = _model.encode_audio(wav, lengths)
    finally:
        _encoder_device("cpu")                  # 注册完即卸载，保 GPU 给 ASR/MT/TTS decode
    n = int(lengths[0])
    _ref_cache[key] = {"codes": codes[0, :, :n].detach().to("cpu"),
                       "frames": n}
    _ref_cache.move_to_end(key)
    while len(_ref_cache) > _REF_CACHE_MAX:
        _ref_cache.popitem(last=False)
    return {"cached": False, "frames": n, "encode_ms": int((time.time() - t0) * 1000),
            "encoder_offloaded": _device != "cpu"}


def _synthesize(args: dict) -> dict:
    import torch
    import soundfile as sf

    text = (args.get("text") or "").strip()
    if not text:
        raise ValueError("text 为空")
    out = args["out"]
    ref_audio = args.get("ref_audio") or ""
    ref_text = (args.get("ref_text") or "").strip()

    kwargs: dict = {}
    key = (os.path.abspath(ref_audio), ref_text) if ref_audio else None
    if key is not None:
        if key not in _ref_cache:
            _register_ref({"ref_audio": ref_audio, "ref_text": ref_text})
        else:
            _ref_cache.move_to_end(key)
        cached = _ref_cache[key]
        kwargs = {
            "reference_codes": [cached["codes"]],
            "reference_text": [ref_text],
        }

    t0 = time.time()
    inputs = _processor(text=[text], return_tensors="pt", **kwargs)
    inputs = {k: (v.to(_device) if hasattr(v, "to") else v)
              for k, v in inputs.items()}
    gen_max = int(args.get("max_new_tokens", 512))
    path_used = "stock"
    with torch.inference_mode():
        t1 = time.time()
        codes = None
        if _fast_enabled and _device == "cuda":
            try:
                fast = _get_fast(float(args.get("temperature", 0.7)),
                                 float(args.get("top_p", 0.9)),
                                 int(args.get("top_k", 50)))
                if fast is not None:
                    prompt, pmask = _model._prepare_prompt(**inputs)
                    codes = fast.generate(prompt, pmask, max_new=gen_max)
                    path_used = "fast-cudagraph"
            except Exception as e:                # noqa: BLE001
                sys.stderr.write(f"[audio8] fast path 失败，回退 stock: {e}\n")
                codes = None
        if codes is None:
            output = _model.generate(
                **inputs,
                max_new_tokens=gen_max,
                temperature=float(args.get("temperature", 0.7)),
                top_p=float(args.get("top_p", 0.9)),
                top_k=int(args.get("top_k", 50)),
                do_sample=True,
                return_dict_in_generate=True,
            )
            codes = output.codes
            path_used = "stock"
        t2 = time.time()
        waveforms, waveform_lengths = _model.decode_audio(codes)
    t3 = time.time()

    wave = waveforms[0, : int(waveform_lengths[0])].float().cpu().numpy()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    sf.write(out, wave, _sr, subtype="PCM_16")
    dur = len(wave) / float(_sr)
    gen_ms = int((t2 - t1) * 1000)
    dec_ms = int((t3 - t2) * 1000)
    rtf = round((gen_ms + dec_ms) / 1000.0 / max(dur, 0.01), 3)
    peak_alloc = peak_reserved = 0
    if _device == "cuda":
        try:
            peak_alloc = int(torch.cuda.max_memory_allocated() / 2 ** 20)
            peak_reserved = int(torch.cuda.max_memory_reserved() / 2 ** 20)
        except Exception:                       # noqa: BLE001
            pass
    return {"path": out, "sample_rate": _sr,
            "device": _device, "frames": int(codes.shape[-1]),
            "engine": path_used,
            "duration_sec": round(dur, 3),
            "gen_ms": gen_ms, "dec_ms": dec_ms,
            "total_ms": int((t3 - t0) * 1000), "rtf": rtf,
            "peak_alloc_mib": peak_alloc, "peak_reserved_mib": peak_reserved}


def _bench(args: dict) -> dict:
    """分解计时：prefill / 单帧 slow_step / 单帧 fast codebook（找 RTF 瓶颈）。"""
    import torch
    from transformers.generation import LogitsProcessorList
    empty_procs = LogitsProcessorList()

    text = args.get("text") or "这是一段基准测试文本，用来分解计时。"
    n = int(args.get("steps", 40))
    inputs = _processor(text=[text], return_tensors="pt")
    inputs = {k: v.to(_device) for k, v in inputs.items() if hasattr(v, "to")}
    prompt, prompt_mask = _model._prepare_prompt(**inputs)
    b, _, pw = prompt.shape
    dtype = next(_model.parameters()).dtype
    _model._setup_generation_caches(b, pw + n + 1, dtype)
    dev = _model.device

    def _s() -> float:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return time.time()

    with torch.inference_mode():
        cp = torch.arange(pw, device=dev)
        pos = prompt_mask.cumsum(-1).sub(1).clamp_min(0)
        t0 = _s()
        logits, hidden = _model._slow_step(prompt, cp, pos, prompt_mask)
        t1 = _s()

        semantic_full = torch.full((b, 1, 1), int(_model.config.eos_token_id),
                                   dtype=torch.long, device=dev)
        col = torch.cat((semantic_full,
                         torch.zeros((b, _model.config.num_codebooks, 1),
                                     dtype=torch.long, device=dev)), dim=1)
        prompt_lengths = prompt_mask.sum(-1)
        semantic = torch.zeros(b, dtype=torch.long, device=dev)

        slow_ms = []
        m = prompt_mask
        for i in range(n):
            m = torch.cat((m, torch.ones((b, 1), dtype=torch.long, device=dev)),
                          dim=1)
            phys = torch.tensor([pw + i], device=dev)
            tpos = (prompt_lengths + i)[:, None]
            t0b = _s()
            _model._slow_step(col, phys, tpos, m)
            slow_ms.append((_s() - t0b) * 1000)

        fast_ms = []
        for _ in range(n):
            t0b = _s()
            _model._generate_codebooks(hidden, semantic, empty_procs, 50, 0.9, 0.7, True)
            fast_ms.append((_s() - t0b) * 1000)

        # 完整 generate 对照（同文本 40 token）
        t0g = _s()
        _model.generate(**inputs, max_new_tokens=n, return_dict_in_generate=True)
        t1g = _s()

    return {"prefill_ms": round((t1 - t0) * 1000, 1),
            "prompt_width": int(pw),
            "slow_step_ms_avg": round(sum(slow_ms) / n, 2),
            "slow_step_ms_p95": round(sorted(slow_ms)[int(n * 0.95) - 1], 2),
            "fast_frame_ms_avg": round(sum(fast_ms) / n, 2),
            "full_gen_40tok_ms": round((t1g - t0g) * 1000, 1),
            "device": _device}


def _unload() -> dict:
    global _model
    import gc
    _model = None
    _ref_cache.clear()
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
    t0 = time.time()
    info: dict = {"model": MODEL_DIR}
    try:
        if not os.path.isdir(MODEL_DIR):
            raise FileNotFoundError(f"模型目录不存在: {MODEL_DIR}")
        _load()
        info["load_s"] = round(time.time() - t0, 2)
        info["device"] = _device
        info["codec_sr"] = _sr
        try:
            import torch
            if torch.cuda.is_available() and _device == "cuda":
                free, total = torch.cuda.mem_get_info()
                info["vram_used_gb"] = round((total - free) / 2 ** 30, 2)
                info["vram_free_gb"] = round(free / 2 ** 30, 2)
        except Exception:                         # noqa: BLE001
            pass
    except Exception as e:                        # noqa: BLE001
        # 加载失败也要 ready（否则父进程只能等超时），错误由首次调用暴露
        info["load_error"] = f"{type(e).__name__}: {e}"
        info["traceback"] = traceback.format_exc()[-800:]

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
            if op == "register_ref":
                _emit({"id": rid, "ok": True, "result": _register_ref(args)})
            elif op == "bench":
                _emit({"id": rid, "ok": True, "result": _bench(args)})
            elif op == "synthesize":
                _emit({"id": rid, "ok": True, "result": _synthesize(args)})
            elif op == "unload":
                _emit({"id": rid, "ok": True, "result": _unload()})
            else:
                _emit({"id": rid, "ok": False, "error": f"unknown op {op}"})
        except Exception as e:                    # noqa: BLE001
            _emit({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}",
                   "traceback": traceback.format_exc()[-1500:]})


if __name__ == "__main__":
    main()
