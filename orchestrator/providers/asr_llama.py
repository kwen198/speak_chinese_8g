# -*- coding: utf-8 -*-
"""Qwen3-ASR on llama.cpp（llama-server HTTP）——同传扫描的低延迟 ASR 后端。

为什么换运行时（对齐 febilly/realtime-subtitle 的本地引擎，AGPL-3.0 参考实现）
--------------------------------------------------------------------------
同一颗 Qwen3-ASR，transformers 批式 worker 每次调用有 ~1.0s 固定开销
（实测 1.0s + 0.39×时长），只能撑 3s 分块；llama.cpp GGUF 走
`/v1/chat/completions` + `input_audio`，**前缀 KV 缓存全命中时整窗重扫
恒定 250–400ms**（本机 1.7B-Q8_0 实测：0.8s窗340ms / 6s窗318ms / 10s窗293ms）。
于是「增长窗整体重扫」成为可能：无分块拼接断词、扫描节拍 0.3–1.0s、
字幕延迟进入 500ms 档。

协议要点（实测于 llama.cpp build 13171）：
* 音频放 chat 消息 `input_audio`，data 为 `data:audio/wav;base64,...`；
* temperature=0（贪心，防字幕闪烁）；
* 同一 utterance 的连续扫描共享音频前缀 → `cache_prompt` 语义自动生效，
  prompt_n 掉到个位数；
* auto 语种时模型可能输出 `language X\\n<asr_text>` 头，按 tako 的
  parse_qwen_asr_output 剥掉（本机模板实测直接出纯文本，防御性保留）。
"""
from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import re
import subprocess
import time
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_ASR_URL = "http://127.0.0.1:8082"

_LANG_MAP = {
    "zh": "Chinese", "en": "English", "ja": "Japanese", "ko": "Korean",
    "yue": "Cantonese", "ar": "Arabic", "de": "German", "fr": "French",
    "es": "Spanish", "pt": "Portuguese", "id": "Indonesian", "it": "Italian",
    "ru": "Russian", "th": "Thai", "vi": "Vietnamese", "tr": "Turkish",
    "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish",
    "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "fa": "Persian", "el": "Greek", "ro": "Romanian",
    "hu": "Hungarian", "mk": "Macedonian",
}
_LANG_CODE_BY_NAME = {name.lower(): code for code, name in _LANG_MAP.items()}
_LANGUAGE_HEADER = re.compile(r"^\s*language\s+([^\r\n]+)", re.IGNORECASE | re.MULTILINE)


def parse_qwen_asr_output(raw: str, language: Optional[str] = None) -> Tuple[str, str, str]:
    """(ISO码, 英文语种名, 转写文本)。移植自 tako asr_qwen3.parse_qwen_asr_output。"""
    text = (raw or "").strip()
    if language:
        return language, _LANG_MAP.get(language, language), text
    if "<asr_text>" not in text:
        if re.match(r"^language(?:\s|$)", text, re.IGNORECASE):
            return "", "", ""          # 被截断的头是元数据，不是字幕
        return "", "", text
    metadata, text = text.split("<asr_text>", 1)
    header = _LANGUAGE_HEADER.search(metadata)
    code = _LANG_CODE_BY_NAME.get(header.group(1).strip().lower(), "") if header else ""
    return code, _LANG_MAP.get(code, ""), text.strip()


class LLamaServerASR:
    """llama-server 上的 Qwen3-ASR GGUF：整窗重扫转写客户端。"""

    name = "llama_cpp_qwen3_asr"

    def __init__(self, base_url: str = DEFAULT_ASR_URL, timeout: float = 60.0,
                 context: str = "", max_tokens: int = 256):
        self.base = (base_url or DEFAULT_ASR_URL).rstrip("/")
        self.timeout = timeout
        self.context = context or ""
        self.max_tokens = int(max_tokens)
        self.calls = 0
        self.total_ms = 0.0
        self.last_ms = 0.0

    # -------------------------------------------------- 健康与拉起
    async def health(self) -> bool:
        import httpx
        try:
            async with httpx.AsyncClient(timeout=3.0) as c:
                r = await c.get(f"{self.base}/health")
            return r.status_code == 200
        except Exception:                                   # noqa: BLE001
            return False

    @staticmethod
    async def ensure_running(exe: str, model: str, mmproj: str,
                             base_url: str = DEFAULT_ASR_URL,
                             ctx: int = 2048, ngl: int = 99,
                             log_path: str = "", ready_timeout: float = 180.0,
                             extra_args: Optional[list] = None,
                             kv_q8: bool = True) -> bool:
        """端口无响应则拉起 llama-server 并等待就绪（幂等）。"""
        client = LLamaServerASR(base_url)
        if await client.health():
            return True
        if not (exe and os.path.isfile(exe) and model and os.path.isfile(model)
                and mmproj and os.path.isfile(mmproj)):
            logger.warning("llama ASR 无法拉起：exe/model/mmproj 路径不完整")
            return False
        port = base_url.rsplit(":", 1)[-1].split("/")[0] or "8082"
        args = [exe, "-m", model, "--mmproj", mmproj, "-c", str(ctx),
                "--port", port, "-ngl", str(ngl), "--no-webui", "--host", "127.0.0.1"]
        if kv_q8:
            # P0：Q8 KV（上游默认）；显存/带宽更省；若构建不支持可由 config 关闭
            args += ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
        if extra_args:
            args += [str(a) for a in extra_args]
        log_path = log_path or os.path.join("logs", f"llama_asr_{port}.log")
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        lf = open(log_path, "ab")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT,
                         creationflags=flags, close_fds=True)
        deadline = time.time() + ready_timeout
        while time.time() < deadline:
            await asyncio.sleep(2.0)
            if await client.health():
                logger.info("llama ASR 就绪: %s", base_url)
                return True
        logger.warning("llama ASR 拉起超时: %s", base_url)
        return False

    # -------------------------------------------------- 转写
    async def transcribe_pcm(self, samples, sr: int = 16000,
                             language: str = "auto",
                             context: str = "") -> Tuple[str, dict]:
        """整窗 PCM(float32 16k mono) → (文本, meta)。meta 含 asr_ms/prompt_n 等。"""
        import httpx
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        content = [{"type": "input_audio",
                    "input_audio": {"data": f"data:audio/wav;base64,{b64}",
                                    "format": "wav"}}]
        messages = []
        ctx = (context or self.context or "").strip()
        if ctx:
            messages.append({"role": "system", "content": ctx})
        messages.append({"role": "user", "content": content})
        payload = {"messages": messages, "temperature": 0,
                   "max_tokens": self.max_tokens}
        t0 = time.time()
        async with httpx.AsyncClient(timeout=self.timeout) as c:
            r = await c.post(f"{self.base}/v1/chat/completions", json=payload)
        elapsed_ms = int((time.time() - t0) * 1000)
        if r.status_code >= 400:
            raise RuntimeError(f"llama ASR HTTP {r.status_code}: {r.text[:200]}")
        j = r.json()
        raw = j["choices"][0]["message"]["content"]
        lang = None if (language or "auto") in ("", "auto") else str(language)
        _code, _name, text = parse_qwen_asr_output(raw, lang)
        timings = j.get("timings") or {}
        self.calls += 1
        self.total_ms += elapsed_ms
        self.last_ms = elapsed_ms
        meta = {"asr_ms": elapsed_ms, "prompt_n": timings.get("prompt_n"),
                "predicted_n": timings.get("predicted_n"),
                "window_sec": round(len(samples) / float(sr), 2)}
        return text, meta

    async def transcribe_file(self, path: str, language: str = "auto",
                              context: str = "") -> Tuple[str, dict]:
        import soundfile as sf
        d, sr = await asyncio.to_thread(sf.read, path, dtype="float32")
        if d.ndim > 1:
            d = d.mean(axis=1)
        return await self.transcribe_pcm(d, sr, language, context)

    @property
    def avg_ms(self) -> float:
        return round(self.total_ms / self.calls, 1) if self.calls else 0.0
