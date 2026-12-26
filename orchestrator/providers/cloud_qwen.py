# -*- coding: utf-8 -*-
"""可选云端 ASR / TTS Provider（兼容 DashScope 形态 API 的网关）。

云端为降级链末端可选项：本地 GPU 不可用、或用户自备 API key 时才启用。
默认网关为阿里云官方 dashscope；如你有自建/私有网关，在工作台「设置」里
改 base_url 即可（须兼容下述请求形态）：

* ASR：`POST {base}/api/v1/services/aigc/multimodal-generation/generation`
  音频以 base64 data URI 放在 `input.messages[].content[].input_audio.data`，
  响应取 `output.text`。这是 Qwen-Audio-ASR HTTP API 的标准形态。
* TTS：DashScope SDK 的 `tts_v2.SpeechSynthesizer`，把
  `dashscope.base_websocket_api_url` 指到
  `wss://<你的网关>/api-ws/v1/inference`，
  `call(text)` 直接返回音频字节（mp3）。

密钥来源（二选一，永不出现在日志里）：
* `api_key`：前端设置页输入；
* `key_file`：本机一个只含密钥的文件路径（用户要求密钥仅本机使用）。

失败一律抛 `ProviderUnavailable`/`ProviderError`，由上层降级链处理，
绝不静默返回空音频。
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
from typing import AsyncIterator, Optional

from .base import AudioChunk, ASRProvider, ASRSegment, ProviderError, ProviderUnavailable, TTSProvider

logger = logging.getLogger(__name__)

# 发布默认用阿里云官方 dashscope 网关；如需私有 Token Plan 网关请在配置里自填
DEFAULT_BASE = "https://dashscope.aliyuncs.com"
# Token Plan 的 TTS 是 HTTP 接口（返回音频 URL），不是 WebSocket；
# 之前按 dashscope SDK 的 ws 地址实现是错的，已被 401/超时否决。
DEFAULT_WS = ""            # 兼容旧配置字段，Token Plan 不再使用
ASR_PATH = "/api/v1/services/aigc/multimodal-generation/generation"
TTS_PATH = "/api/v1/services/audio/tts/SpeechSynthesizer"

_LANG_HINTS = {"zh": "zh", "cn": "zh", "en": "en", "ja": "ja", "jp": "ja",
               "ko": "ko", "auto": ""}


def resolve_api_key(api_key: str = "", key_file: str = "") -> str:
    """按「设置里的 key > 本机密钥文件 > 环境变量」取密钥。"""
    if api_key and api_key.strip():
        return api_key.strip()
    if key_file:
        try:
            if os.path.isfile(key_file):
                with open(key_file, encoding="utf-8", errors="replace") as f:
                    v = f.read().strip()
                if v:
                    return v
        except Exception as e:                    # noqa: BLE001
            logger.warning("读取密钥文件失败: %s", e)
    for env in ("QWEN_API_KEY", "DASHSCOPE_API_KEY"):
        v = os.getenv(env, "").strip()
        if v:
            return v
    return ""


def mask_key(k: str) -> str:
    if not k:
        return ""
    return k[:6] + "…" + k[-4:] if len(k) > 12 else "已保存"


class QwenCloudASR(ASRProvider):
    """千问云端 ASR（qwen-audio-3.0-asr-flash 等）。"""

    name = "cloud_qwen_asr"
    kind = "asr"

    def __init__(self, base_url: str = DEFAULT_BASE, api_key: str = "",
                 key_file: str = "", model: str = "qwen-audio-3.0-asr-flash",
                 timeout: float = 120.0, language_hint: str = "auto"):
        self.base = (base_url or DEFAULT_BASE).rstrip("/")
        self.api_key = resolve_api_key(api_key, key_file)
        self.key_file = key_file
        self.model = model or "qwen-audio-3.0-asr-flash"
        self.timeout = timeout
        self.language_hint = language_hint

    def _key(self) -> str:
        k = self.api_key or resolve_api_key("", self.key_file)
        if not k:
            raise ProviderUnavailable(
                "云端 ASR 缺少 API Key：请在设置页填写，或指定本机密钥文件")
        return k

    async def stream_transcribe(self, audio: str,
                                language: str = "auto") -> AsyncIterator[ASRSegment]:
        import httpx

        t0 = time.time()
        if not os.path.isfile(audio):
            raise ProviderError(f"音频不存在: {audio}")
        data = open(audio, "rb").read()
        if len(data) < 512:
            raise ProviderError("音频过小")
        b64 = base64.b64encode(data).decode("ascii")
        mime = "audio/wav" if audio.lower().endswith(".wav") else "audio/mpeg"

        hint = _LANG_HINTS.get(str(language or self.language_hint).lower(), "")
        params = {"format": "wav" if mime == "audio/wav" else "mp3",
                  "sample_rate": "16000"}
        if hint:
            params["language_hints"] = [hint]

        body = {
            "model": self.model,
            "input": {"messages": [{"role": "user", "content": [
                {"type": "input_audio",
                 "input_audio": {"data": f"data:{mime};base64,{b64}"}}]}]},
            "parameters": params,
        }
        headers = {"Authorization": f"Bearer {self._key()}",
                   "Content-Type": "application/json",
                   "X-DashScope-SSE": "disable"}
        url = self.base + ASR_PATH
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as c:
                r = await c.post(url, headers=headers, json=body)
            if r.status_code >= 400:
                raise ProviderUnavailable(
                    f"云端 ASR HTTP {r.status_code}: {r.text[:300]}")
            j = r.json()
        except ProviderUnavailable:
            raise
        except Exception as e:                    # noqa: BLE001
            raise ProviderUnavailable(f"云端 ASR 请求失败: {e}") from e

        out = j.get("output") or {}
        text = (out.get("text") or "").strip()
        words = []
        sent = out.get("sentence") or {}
        for w in sent.get("words") or []:
            try:
                words.append((w.get("text", ""), w.get("begin_time", 0) / 1000.0,
                              w.get("end_time", 0) / 1000.0))
            except Exception:                     # noqa: BLE001
                continue
        yield ASRSegment(text=text, language=hint or "auto",
                         word_timestamps=words, provider=self.name,
                         elapsed_ms=int((time.time() - t0) * 1000))


class QwenCloudTTS(TTSProvider):
    """千问云端 TTS（qwen-audio-3.1-tts-flash / -tts-plus），走 DashScope SDK。"""

    name = "cloud_qwen_tts"
    supports_clone = False
    supports_style = True          # 云端支持 instruct/风格参数（按需扩展）
    vram_gb = 0.0
    min_bytes = 2048

    def __init__(self, ws_url: str = "", api_key: str = "", key_file: str = "",
                 model: str = "qwen-audio-3.0-tts-plus",
                 voice: str = "longanhuan_v3.6", timeout: float = 120.0,
                 base_url: str = DEFAULT_BASE):
        # ws_url 保留仅为兼容旧配置；Token Plan 的 TTS 走 HTTP，不建 WebSocket
        self.ws_url = ws_url or ""
        self.base = (base_url or DEFAULT_BASE).rstrip("/")
        self.api_key = resolve_api_key(api_key, key_file)
        self.key_file = key_file
        self.model = model or "qwen-audio-3.0-tts-plus"
        self.voice = voice or "longanhuan_v3.6"
        self.timeout = timeout

    def _key(self) -> str:
        k = self.api_key or resolve_api_key("", self.key_file)
        if not k:
            raise ProviderUnavailable(
                "云端 TTS 缺少 API Key：请在设置页填写，或指定本机密钥文件")
        return k

    async def _synth_http(self, text: str, out_path: str) -> dict:
        """按 Token Plan 文档：POST SpeechSynthesizer → 拿 output.audio.url → 下载。"""
        import httpx

        payload = {"model": self.model,
                   "input": {"text": text, "voice": self.voice,
                             "format": "mp3", "sample_rate": 22050}}
        headers = {"Authorization": f"Bearer {self._key()}",
                   "Content-Type": "application/json"}
        url = self.base + TTS_PATH
        async with httpx.AsyncClient(timeout=self.timeout) as c:
            r = await c.post(url, headers=headers, json=payload)
            if r.status_code >= 400:
                raise ProviderUnavailable(
                    f"云端 TTS HTTP {r.status_code}: {r.text[:300]}")
            j = r.json()
            ad = (j.get("output") or {}).get("audio") or {}
            audio_url = ad.get("url") or ""
            if not audio_url:
                raise ProviderError(f"云端 TTS 未返回音频 URL: {str(j)[:200]}")
            # 文档明确：URL 有时效，必须立刻下载
            a = await c.get(audio_url, timeout=self.timeout)
            if a.status_code >= 400 or not a.content:
                raise ProviderError(f"下载云端音频失败 HTTP {a.status_code}")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(a.content)
        return {"path": out_path, "bytes": len(a.content), "mime": "audio/mpeg",
                "expires_at": ad.get("expires_at", ""),
                "characters": (j.get("usage") or {}).get("characters")}

    async def synthesize(self, text: str, reference_audio: str = "",
                         style_tags: Optional[list[str]] = None,
                         prosody: Optional[dict] = None) -> AsyncIterator[AudioChunk]:
        if not text.strip():
            return
        prosody = prosody or {}
        out_dir = prosody.get("out_dir") or os.getcwd()
        out = os.path.join(out_dir, f"tts_qwen_{int(time.time()*1000)}.mp3")
        t0 = time.time()
        res = await self._synth_http(text, out)
        if res["bytes"] < self.min_bytes:
            raise ProviderError(f"云端 TTS 音频过小（{res['bytes']}B），视为失败")
        yield AudioChunk(path=res["path"], mime="audio/mpeg",
                         provider=self.name, sample_rate=24000,
                         elapsed_ms=int((time.time() - t0) * 1000))


async def probe_asr(cfg, audio_path: str) -> dict:
    """设置页「测试 ASR」用：跑一条真实识别，返回文本与耗时。"""
    c = cfg.get("asr.cloud", {}) or {}
    p = QwenCloudASR(c.get("base_url", DEFAULT_BASE), c.get("api_key", ""),
                     c.get("key_file", ""), c.get("model", ""))
    t0 = time.time()
    text = ""
    async for seg in p.stream_transcribe(audio_path, c.get("language", "auto")):
        text = seg.text
    return {"ok": bool(text), "text": text, "model": p.model,
            "base": p.base, "key": mask_key(resolve_api_key(c.get("api_key", ""),
                                                           c.get("key_file", ""))),
            "elapsed_ms": int((time.time() - t0) * 1000)}


async def probe_tts(cfg, text: str = "云端语音合成联通性测试。") -> dict:
    """设置页「测试 TTS」用：合成一句并落盘，返回 URL 与体积。"""
    c = cfg.get("tts.cloud", {}) or {}
    p = QwenCloudTTS(c.get("ws_url", ""), c.get("api_key", ""),
                     c.get("key_file", ""), c.get("model", ""),
                     c.get("voice", ""), base_url=c.get("base_url", DEFAULT_BASE))
    out_dir = os.path.join(cfg.get("app.output_dir", "output"), "_cloudtest")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    chunk = None
    async for ch in p.synthesize(text, "", ["neutral"], {"out_dir": out_dir}):
        chunk = ch
    if chunk is None:
        raise ProviderError("云端 TTS 未产出音频")
    return {"ok": True, "path": chunk.path, "bytes": os.path.getsize(chunk.path),
            "model": p.model, "voice": p.voice, "mime": chunk.mime,
            "key": mask_key(resolve_api_key(c.get("api_key", ""),
                                           c.get("key_file", ""))),
            "elapsed_ms": int((time.time() - t0) * 1000)}
