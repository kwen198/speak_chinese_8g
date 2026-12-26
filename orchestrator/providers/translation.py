# -*- coding: utf-8 -*-
"""翻译 Provider：本地 llama-server（OpenAI 兼容） + 云端占位 + 直通。

本机既有资产：llama.cpp CUDA 构建
    llama-server.exe（本包位于 bin/llama-cuda/）
以 OpenAI 兼容方式暴露 /v1/chat/completions（默认端口 8080）。本 Provider
只发 HTTP，不加载任何模型 —— 模型与显存由 llama-server 进程自己管理，
这样翻译环节可以和 GPU 上的 ASR/TTS 分开计账。
"""
from __future__ import annotations

import logging
import time

from .base import ProviderError, ProviderUnavailable, TranslationProvider, TranslationResult

logger = logging.getLogger(__name__)

MT_SYS_PROMPT = (
    "你是字幕翻译器。把用户给出的文本翻译成{target}。"
    "保留原意、口语节奏与专有名词，不要解释、不要加注、不要输出原文。"
    "只输出译文本身。"
)


class LocalLLMTranslation(TranslationProvider):
    """复用本机 llama-server 的 OpenAI 兼容接口做翻译。"""

    name = "local_llm"

    def __init__(self, base_url: str = "http://127.0.0.1:8080/v1",
                 model: str = "local", timeout: float = 45.0,
                 temperature: float = 0.2):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.temperature = temperature

    async def _chat(self, system: str, user: str) -> str:
        import httpx
        async with httpx.AsyncClient(timeout=self.timeout) as c:
            r = await c.post(f"{self.base_url}/chat/completions", json={
                "model": self.model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "temperature": self.temperature,
                "max_tokens": 512,
            })
            if r.status_code >= 400:
                raise ProviderError(f"llama-server HTTP {r.status_code}: {r.text[:200]}")
            data = r.json()
            return (data["choices"][0]["message"]["content"] or "").strip()

    async def translate(self, text: str, source_lang: str = "auto",
                        target_lang: str = "zh") -> TranslationResult:
        t0 = time.time()
        if not text.strip():
            return TranslationResult(text="", source_lang=source_lang,
                                     target_lang=target_lang, provider=self.name,
                                     skipped=True)
        lang_name = {"zh": "中文", "en": "英文", "ja": "日文", "ko": "韩文"}.get(
            target_lang, target_lang)
        try:
            out = await self._chat(MT_SYS_PROMPT.format(target=lang_name), text)
        except Exception as e:                    # noqa: BLE001
            raise ProviderUnavailable(f"本地翻译不可用（llama-server 未启动？）: {e}") from e
        if not out:
            raise ProviderError("本地翻译返回空文本")
        return TranslationResult(text=out, source_lang=source_lang,
                                 target_lang=target_lang, provider=self.name,
                                 elapsed_ms=int((time.time() - t0) * 1000))


class CloudTranslation(TranslationProvider):
    """云端翻译占位实现：只读配置、只实现签名。"""

    name = "cloud"

    def __init__(self, endpoint: str = "", api_key: str = "",
                 model: str = "", timeout: float = 30.0):
        self.endpoint = endpoint
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    async def translate(self, text: str, source_lang: str = "auto",
                        target_lang: str = "zh") -> TranslationResult:
        if not self.endpoint or not self.api_key:
            raise ProviderUnavailable(
                "云端翻译未配置：请在启动级配置填写 endpoint / API Key（本次验收不接通）")
        raise ProviderUnavailable(
            "云端翻译为预留占位实现（验收范围外）。请改用本地 llama-server。")


class PassthroughTranslation(TranslationProvider):
    """直通：仅当源语言==目标语言，或明确接受不翻译时使用。"""

    name = "passthrough"

    def __init__(self, reason: str = ""):
        self.reason = reason

    async def translate(self, text: str, source_lang: str = "auto",
                        target_lang: str = "zh") -> TranslationResult:
        return TranslationResult(text=text, source_lang=source_lang,
                                 target_lang=target_lang, provider=self.name,
                                 skipped=True)
