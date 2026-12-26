# -*- coding: utf-8 -*-
"""环境检查：启动前把「能不能跑」问清楚，不通过就拦住启动按钮。

检查项刻意分成三档：
  pass  通过
  warn  可以跑，但功能受限（例如 mpv 缺失 → 只能产出文件；Edge TTS 403 → 降级链自动退到 SAPI5）
  fail  硬性阻断（GPU 解释器缺失 / 模型权重不存在 / 参考音缺失导致本地克隆不可用）

fail 只在「当前选定的 provider 真的需要它」时才判 fail —— 选了 cloud ASR 就
不该因为本地 ASR 权重缺失而拦人。
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _run(cmd: list[str], timeout: float = 25.0) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           errors="replace")
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except FileNotFoundError:
        return 127, "", "not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout>{timeout}s"
    except Exception as e:                        # noqa: BLE001
        return 1, "", f"{type(e).__name__}: {e}"


def _item(cid: str, label: str, level: str, detail: str = "",
          fix: str = "", **extra) -> dict:
    return {"id": cid, "label": label, "level": level, "detail": detail,
            "fix": fix, **extra}


def _probe_python(py: str, code: str, timeout: float = 40.0) -> tuple[bool, str]:
    if not Path(py).is_file():
        return False, f"解释器不存在: {py}"
    rc, out, err = _run([py, "-c", code], timeout)
    return rc == 0, (out or err)[-400:]


async def run_checks(cfg) -> dict:
    """返回 {items, blocking, ok, ts, elapsed_ms}。"""
    t0 = time.time()
    items: list[dict] = []
    gpu_py = cfg.get("runtimes.gpu_python", "")
    cpu_py = cfg.get("runtimes.cpu_python", "")
    asr_provider = cfg.get("asr.provider", "local_qwen3_asr")
    tts_primary = cfg.get("tts.provider", "qwen3_tts")
    chain = list(cfg.get("tts.chain", []))

    # ---------------- 1. GPU
    rc, out, err = await asyncio.to_thread(
        _run, ["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
               "--format=csv,noheader,nounits"], 10.0)
    if rc == 0 and out:
        parts = [x.strip() for x in out.splitlines()[0].split(",")]
        items.append(_item("gpu", "GPU 可用性", "pass",
                           f"{parts[0]}，总显存 {parts[1]} MiB，已用 {parts[2]} MiB"))
    else:
        items.append(_item("gpu", "GPU 可用性", "warn",
                           "未检测到 nvidia-smi",
                           "纯 CPU 也能跑（pyttsx3 + 云端 ASR），但本地 ASR/TTS 不可用"))

    # ---------------- 2. GPU 解释器 + torch CUDA
    need_gpu_rt = (asr_provider == "local_qwen3_asr"
                   or any(n in chain for n in ("qwen3_tts",)))
    ok, detail = await asyncio.to_thread(
        _probe_python, gpu_py,
        "import torch;print(torch.__version__, torch.cuda.is_available(), "
        "(torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''))", 60.0)
    level = "pass" if ok and "True" in detail else ("fail" if need_gpu_rt else "warn")
    items.append(_item(
        "gpu_runtime", "GPU 运行时（torch+CUDA）", level, detail,
        "确认 runtimes.gpu_python 指向带 cu128 的解释器"
        r"（v1为安装目录下 runtime\python\python.exe）"))

    # ---------------- 3. 本地 ASR 权重
    asr_model = cfg.get("asr.model_dir", "")
    has_asr_model = Path(asr_model).is_dir() and any(
        Path(asr_model).glob("*.safetensors"))
    level = "pass" if has_asr_model else (
        "fail" if asr_provider == "local_qwen3_asr" else "warn")
    items.append(_item("asr_model", "Qwen3-ASR 权重", level,
                       asr_model if has_asr_model else f"未找到模型文件: {asr_model}",
                       "设置 asr.model_dir 或改用 cloud / local_existing"))

    # ---------------- 4. 本地 TTS 权重 + 参考音（克隆必需）
    qwen_model = cfg.get("tts.qwen.model_dir", "")
    has_tts_model = Path(qwen_model).is_dir()
    need_local_tts = tts_primary == "qwen3_tts"
    items.append(_item(
        "tts_model", "Qwen3-TTS 权重", "pass" if has_tts_model else (
            "fail" if need_local_tts else "warn"),
        qwen_model if has_tts_model else f"未找到: {qwen_model}",
        "设置 tts.qwen.model_dir，或把 tts.provider 改为 edge_tts / pyttsx3"))

    ref = cfg.get("tts.reference_audio", "")
    has_ref = bool(ref) and Path(ref).is_file()
    items.append(_item(
        "ref_audio", "克隆参考音（5–10s）", "pass" if has_ref else (
            "fail" if need_local_tts else "warn"),
        ref if has_ref else f"未找到参考音: {ref}",
        "Qwen3-TTS Base 只支持克隆；放一段 5–10s 单人干净语音到 assets/ref/default.wav"))

    # ---------------- 5. 零显存路径：edge-tts / pyttsx3
    ok_edge, detail_edge = await asyncio.to_thread(
        _probe_python, cpu_py, "import edge_tts;print(edge_tts.__version__)", 30.0)
    items.append(_item(
        "edge_tts", "Edge TTS 可导入", "pass" if ok_edge else "warn", detail_edge,
        "pip install edge-tts（本机为 7.2.8）；注意实测握手 403，需联网且可能需升级/代理"))

    ok_sapi, detail_sapi = await asyncio.to_thread(
        _probe_python, cpu_py,
        "import pyttsx3;e=pyttsx3.init();v=e.getProperty('voices');"
        "print(len(v), (v[0].id if v else ''))", 40.0)
    items.append(_item(
        "pyttsx3", "离线 SAPI5 TTS（零显存兜底）", "pass" if ok_sapi else (
            "fail" if not ok_edge else "warn"), detail_sapi,
        "Windows 自带 SAPI5；若不可用，降级链将无兜底"))

    # ---------------- 6. 外部工具
    from .audio import find_ffmpeg
    ff = find_ffmpeg(cfg.get("audio.ffmpeg", ""))
    items.append(_item("ffmpeg", "ffmpeg 可调用", "pass" if ff else "fail",
                       ff or "PATH 与已知目录均未找到 ffmpeg",
                       "在 audio.ffmpeg 填写绝对路径（本机可用剪映自带的 ffmpeg）"))

    from .player import find_mpv
    mpv = find_mpv(cfg.get("mpv.path", ""))
    items.append(_item("mpv", "mpv 可调用（变速播放）",
                       "pass" if mpv else "warn",
                       mpv or "未找到 mpv",
                       "缺少 mpv 时无法实时变速播放，改为 ffmpeg 离线变速 + 产出文件；"
                       "字幕始终由编排器生成"))

    # ---------------- 7. 翻译后端（可选）
    mt_provider = cfg.get("translation.provider", "local_llm")
    if cfg.get("translation.enabled", True) and mt_provider == "local_llm":
        base = cfg.get("translation.local.base_url", "http://127.0.0.1:8080/v1")
        host_port = base.split("//")[-1].split("/")[0]
        host, _, port_s = host_port.partition(":")
        reachable = False

        def _tcp_probe() -> bool:
            try:
                import socket
                with socket.create_connection((host, int(port_s or 8080)),
                                              timeout=2.0):
                    return True
            except Exception:                     # noqa: BLE001
                return False

        reachable = await asyncio.to_thread(_tcp_probe)
        items.append(_item(
            "mt_backend", "翻译后端（llama-server）", "pass" if reachable else "warn",
            f"{base} {'可达' if reachable else '不可达'}",
            f"启动: bin\\llama-cuda\\llama-server.exe -m <v4.gguf> -c 4096 --port "
            f"{host_port.split(':')[-1] if ':' in host_port else 8080}；"
            "不可达时翻译环节会记为 passthrough 并告警（不阻断）"))

    # ---------------- 8. 工作区可写
    out_dir = cfg.get("app.output_dir", str(ROOT / "output"))
    try:
        os.makedirs(out_dir, exist_ok=True)
        probe = os.path.join(out_dir, ".write_probe")
        Path(probe).write_text("ok", encoding="utf-8")
        os.unlink(probe)
        items.append(_item("workspace", "输出目录可写", "pass", out_dir))
    except Exception as e:                        # noqa: BLE001
        items.append(_item("workspace", "输出目录可写", "fail",
                           f"{out_dir}: {e}", "检查目录权限"))

    blocking = [i for i in items if i["level"] == "fail"]
    return {
        "items": items,
        "blocking": blocking,
        "ok": not blocking,
        "ts": time.time(),
        "elapsed_ms": int((time.time() - t0) * 1000),
    }
