# -*- coding: utf-8 -*-
"""ASR Provider 实现：本地 Qwen3-ASR（复用既有后端）+ 既有 HTTP 服务 + 云端占位。"""
from __future__ import annotations

import logging
import os
import time
from typing import AsyncIterator, Optional

from .base import ASRProvider, ASRSegment, ProviderError, ProviderUnavailable
from .subproc import JsonlWorker

logger = logging.getLogger(__name__)


class Qwen3ASRLocal(ASRProvider):
    """本地 Qwen3-ASR-0.6B（复用早期实验的 asr_client 调用方式与 worker）。

    已验证（本机实测）：cuda fp16，常驻约 2.85GB 显存，
    7 秒中文音频识别正确，含模型加载 16.7s、纯推理约 1-3s。

    之所以用常驻子进程而不是每句 spawn：模型加载 ~10s，逐句重载会毁掉延迟；
    子进程还顺带解决了"编排器跑在 CPU 运行时、推理必须在 GPU 运行时"的错配。
    """

    name = "local_qwen3_asr"
    kind = "asr"

    def __init__(self, python_exe: str, worker_script: str,
                 asr_root: str = os.path.dirname(os.path.dirname(os.path.dirname(
                     os.path.abspath(__file__)))),
                 model_dir: str = "", device: str = "cuda",
                 startup_timeout: float = 240.0):
        env = {"ASR_LLM_TTS_ROOT": asr_root, "QWEN_ASR_DEVICE": device}
        if model_dir:
            env["QWEN_ASR_MODEL"] = model_dir
        self.worker = JsonlWorker(python_exe, worker_script, env=env,
                                  label="asr", startup_timeout=startup_timeout)
        self.vram_gb = 2.85

    async def start(self) -> None:
        await self.worker.start()

    async def stream_transcribe(self, audio: str,
                                language: str = "auto") -> AsyncIterator[ASRSegment]:
        t0 = time.time()
        try:
            res = await self.worker.call("transcribe",
                                         {"audio": audio, "language": language},
                                         timeout=300.0)
        except ProviderError:
            raise
        except Exception as e:                    # noqa: BLE001
            raise ProviderError(f"Qwen3-ASR 调用失败: {e}") from e

        text = (res.get("text") or "").strip()
        yield ASRSegment(
            text=text, language=language,
            word_timestamps=[tuple(x) for x in res.get("word_timestamps") or []],
            provider=self.name,
            elapsed_ms=int(res.get("elapsed_ms") or (time.time() - t0) * 1000),
        )

    async def aclose(self) -> None:
        await self.worker.stop()


class ExistingHTTPASR(ASRProvider):
    """把「本机已有的 ASR HTTP 服务」包成 Provider（local_existing 选项）。

    约定：POST multipart 字段 file=<音频>，响应 JSON 取 text 字段（可配）。
    适用于已被别的封装脚本暴露成 HTTP 的既有后端，避免重写推理。
    """

    name = "local_existing_http"
    kind = "asr"

    def __init__(self, url: str, field: str = "file", text_path: str = "text",
                 timeout: float = 120.0):
        self.url = url
        self.field = field
        self.text_path = text_path
        self.timeout = timeout

    async def stream_transcribe(self, audio: str,
                                language: str = "auto") -> AsyncIterator[ASRSegment]:
        import httpx
        t0 = time.time()
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as c:
                with open(audio, "rb") as f:
                    r = await c.post(self.url, files={self.field: f},
                                     data={"language": language})
            if r.status_code >= 400:
                raise ProviderError(f"既有 ASR 服务 HTTP {r.status_code}: {r.text[:200]}")
            data = r.json()
        except ProviderError:
            raise
        except Exception as e:                    # noqa: BLE001
            raise ProviderUnavailable(f"既有 ASR 服务不可达: {e}") from e

        # 支持 "text" 或 "result.text" 形式的取值路径
        cur = data
        for part in self.text_path.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
            if cur is None:
                break
        yield ASRSegment(text=str(cur or "").strip(), provider=self.name,
                         elapsed_ms=int((time.time() - t0) * 1000))


class CloudASR(ASRProvider):
    """云端流式 ASR 占位实现（验收范围外，只保证签名与配置项齐备）。

    真实接入时需要做的事已写在 docstring 里，避免下次重新摸索：
      1. 建立 WebSocket/HTTP2 流式连接，采样率通常 16k/8k 单声道 PCM16；
      2. 首字延迟必须自行实测（厂商标称值不等于你的链路上限）；
      3. 断流重连策略：云端中断 → 编排器自动切本地 ASR（见 engine 的 asr 降级链）。
    """

    name = "cloud"
    kind = "asr"

    def __init__(self, endpoint: str = "", api_key: str = "",
                 model: str = "", language: str = "zh-CN", timeout: float = 30.0):
        self.endpoint = endpoint
        self.api_key = api_key
        self.model = model
        self.language = language
        self.timeout = timeout

    async def stream_transcribe(self, audio: str,
                                language: str = "auto") -> AsyncIterator[ASRSegment]:
        if not self.endpoint:
            raise ProviderUnavailable("云端 ASR 未配置 endpoint（启动级配置里填写）")
        raise ProviderUnavailable(
            "云端流式 ASR 为预留占位实现（本次验收只要求签名+配置项）。"
            "请用 local_qwen3_asr，或按 docstring 的三步接入真实厂商。")
        yield  # pragma: no cover  (保持 async generator 签名)
