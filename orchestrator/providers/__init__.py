# -*- coding: utf-8 -*-
"""Provider 工厂：配置 → 实例。切换只改配置，主流程零改动。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parents[2]

from .asr import CloudASR, ExistingHTTPASR, Qwen3ASRLocal
from .base import (ASRProvider, AudioChunk, AudioFeatures, ProviderError,
                   ProviderUnavailable, StyleTagger, TTSProvider,
                   TranslationProvider)
from .cloud_qwen import (DEFAULT_BASE, DEFAULT_WS, QwenCloudASR, QwenCloudTTS,
                         mask_key, probe_asr, probe_tts, resolve_api_key)
from .style_tagger import (ALL_TAGS, BASIC_STYLES, COMPACT_TAGS, PARALINGUISTIC,
                           PROSODY, LLMStyleTagger, RuleStyleTagger,
                           map_tags_to_params)
from .translation import (CloudTranslation, LocalLLMTranslation,
                          PassthroughTranslation)
from .tts import (CloudTTS, EdgeTTSProvider, Pyttsx3TTS, Qwen3TTSLocal, TTSChain)
from .tts_audio8 import Audio8TTS, assert_runtime as audio8_assert_runtime
from .tts_llama import LLamaServerTTS
from .tts_zonos import VOICES as ZONOS_VOICES, Zonos3TTS, DEFAULT_VOICE as ZONOS_DEFAULT_VOICE

__all__ = [
    "ASRProvider", "TTSProvider", "TranslationProvider", "StyleTagger",
    "AudioChunk", "AudioFeatures", "ProviderError", "ProviderUnavailable",
    "Qwen3ASRLocal", "ExistingHTTPASR", "CloudASR",
    "QwenCloudASR", "QwenCloudTTS", "probe_asr", "probe_tts",
    "mask_key", "resolve_api_key", "DEFAULT_BASE", "DEFAULT_WS",
    "Qwen3TTSLocal", "EdgeTTSProvider", "Pyttsx3TTS", "CloudTTS", "TTSChain",
    "Audio8TTS", "LLamaServerTTS",
    "RuleStyleTagger", "LLMStyleTagger", "map_tags_to_params",
    "LocalLLMTranslation", "CloudTranslation", "PassthroughTranslation",
    "ALL_TAGS", "BASIC_STYLES", "COMPACT_TAGS", "PARALINGUISTIC", "PROSODY",
    "build_asr", "build_tts_chain", "build_mt", "build_tagger",
]

WORKERS = Path(__file__).resolve().parent.parent.parent / "workers"


def build_asr(cfg) -> ASRProvider:
    provider = cfg.get("asr.provider", "local_qwen3_asr")
    if provider == "local_qwen3_asr":
        return Qwen3ASRLocal(
            python_exe=cfg.get("runtimes.gpu_python"),
            worker_script=str(WORKERS / "asr_worker.py"),
            asr_root=cfg.get("runtimes.asr_root"),
            model_dir=cfg.get("asr.model_dir", ""),
            device=cfg.get("asr.device", "cuda"),
        )
    if provider == "local_existing":
        ex = cfg.get("asr.existing", {}) or {}
        return ExistingHTTPASR(ex.get("url", ""), ex.get("field", "file"),
                               ex.get("text_path", "text"))
    if provider == "cloud":
        c = cfg.get("asr.cloud", {}) or {}
        return QwenCloudASR(
            base_url=c.get("base_url", DEFAULT_BASE),
            api_key=c.get("api_key", ""), key_file=c.get("key_file", ""),
            model=c.get("model", "qwen-audio-3.0-asr-flash"),
            language_hint=c.get("language", "auto"))
    raise ProviderUnavailable(f"未知 asr.provider: {provider}")


def _build_one_tts(name: str, cfg) -> Optional[TTSProvider]:
    gpu_py = cfg.get("runtimes.gpu_python")
    cpu_py = cfg.get("runtimes.cpu_python")
    if name == "qwen3_tts":
        return Qwen3TTSLocal(gpu_py, str(WORKERS / "tts_qwen_worker.py"),
                             asr_root=cfg.get("runtimes.asr_root"),
                             model_dir=cfg.get("tts.qwen.model_dir", ""),
                             device=cfg.get("tts.qwen.device", "cuda"))
    if name == "edge_tts":
        return EdgeTTSProvider(cpu_py, str(WORKERS / "edge_worker.py"),
                               voice=cfg.get("tts.edge.voice", "zh-CN-YunxiNeural"))
    if name == "pyttsx3":
        return Pyttsx3TTS(cpu_py, str(WORKERS / "pyttsx3_worker.py"),
                          voice=cfg.get("tts.pyttsx3.voice", ""),
                          base_rate=int(cfg.get("tts.pyttsx3.base_rate", 170)),
                          clause_max_len=int(cfg.get("tts.pyttsx3.clause_max_len", 40)),
                          first_clause_max_len=int(
                              cfg.get("tts.pyttsx3.first_clause_max_len", 12)))
    if name == "audio8_tts":
        a = cfg.get("tts.audio8", {}) or {}
        model_dir = a.get("model_dir", "") or str(_ROOT / "models" / "audio8_tts_0.1b")
        audio8_assert_runtime(gpu_py, str(WORKERS / "tts_audio8_worker.py"),
                              model_dir)
        return Audio8TTS(
            gpu_py, str(WORKERS / "tts_audio8_worker.py"),
            model_dir=model_dir,
            device=a.get("device", "auto"),
            # 克隆文本单一事实源：全局 tts.reference_text，未填则回退 audio8 专属键
            # （曾因两处 key 不一致导致「每句都在静默退化不克隆」）
            ref_text=cfg.get("tts.reference_text", "") or a.get("ref_text", ""),
            temperature=float(a.get("temperature", 0.7)),
            top_p=float(a.get("top_p", 0.9)),
            top_k=int(a.get("top_k", 50)),
            max_new_tokens=int(a.get("max_new_tokens", 512)),
            clause_max_len=int(a.get("clause_max_len", 40)),
            first_clause_max_len=int(a.get("first_clause_max_len", 12)),
            call_timeout=float(a.get("call_timeout", 90)),
            startup_timeout=float(a.get("startup_timeout", 300)))
    if name == "llama_tts":
        l = cfg.get("tts.llama_tts", {}) or {}
        return LLamaServerTTS(
            exe=l.get("exe", "") or str(_ROOT / "bin" / "llama-cuda" / "llama-server.exe"),
            model=l.get("model", "") or
            str(_ROOT / "models" / "kokoro_82m_gguf" / "Kokoro-82M-F32.gguf"),
            mmproj=l.get("mmproj", "") or
            str(_ROOT / "models" / "kokoro_82m_gguf" / "mmproj-Kokoro-82M-F16.gguf"),
            base_url=l.get("url", "http://127.0.0.1:8083"),
            ctx=int(l.get("ctx", 2048)), ngl=int(l.get("ngl", 99)),
            voice=l.get("voice", "zf_xiaobei"),
            speed=float(l.get("speed", 1.0)),
            timeout=float(l.get("timeout", 60)),
            startup_timeout=float(l.get("startup_timeout", 180)),
            clause_max_len=int(l.get("clause_max_len", 40)),
            first_clause_max_len=int(l.get("first_clause_max_len", 12)),
            phonemize_zh=bool(l.get("phonemize_zh", True)))
    if name == "zonos3_tts":
        z = cfg.get("tts.zonos", {}) or {}
        return Zonos3TTS(
            exe=z.get("exe", str(_ROOT / "bin" / "llama-cuda" / "llama-tts.exe")),
            backbone=z.get("backbone", ""), mmproj=z.get("mmproj", ""),
            voice=z.get("voice", ZONOS_DEFAULT_VOICE),
            ngl=int(z.get("ngl", 99)),
            threads=int(z.get("threads", 8)),
            timeout=float(z.get("timeout", 180)))
    if name == "cloud_tts":
        c = cfg.get("tts.cloud", {}) or {}
        return QwenCloudTTS(
            ws_url=c.get("ws_url", ""),
            api_key=c.get("api_key", ""), key_file=c.get("key_file", ""),
            model=c.get("model", "qwen-audio-3.0-tts-plus"),
            voice=c.get("voice", "longanhuan_v3.6"),
            base_url=c.get("base_url", DEFAULT_BASE))
    return None


def build_tts_chain(cfg) -> TTSChain:
    order = list(cfg.get("tts.chain", ["qwen3_tts", "edge_tts", "pyttsx3"]))
    primary = cfg.get("tts.provider", "qwen3_tts")
    if primary and primary not in order:
        order.insert(0, primary)
    providers, seen = [], set()
    for name in order:
        if name in seen:
            continue
        seen.add(name)
        p = _build_one_tts(name, cfg)
        if p is not None:
            providers.append(p)
    if not providers:
        raise ProviderUnavailable("没有可用的 TTS provider（检查 tts.chain）")
    chain = TTSChain(providers)
    if primary in chain.provider_names():
        chain.set_primary(primary)
    return chain


def build_mt(cfg) -> TranslationProvider:
    provider = cfg.get("translation.provider", "local_llm")
    if not cfg.get("translation.enabled", True):
        return PassthroughTranslation(reason="translation.enabled=false")
    if provider == "local_llm":
        loc = cfg.get("translation.local", {}) or {}
        return LocalLLMTranslation(loc.get("base_url", "http://127.0.0.1:8080/v1"),
                                   loc.get("model", "local"),
                                   float(loc.get("timeout", 45)))
    if provider == "cloud":
        c = cfg.get("translation.cloud", {}) or {}
        return CloudTranslation(c.get("endpoint", ""), c.get("api_key", ""),
                                c.get("model", ""))
    if provider == "passthrough":
        return PassthroughTranslation(reason="配置为直通")
    raise ProviderUnavailable(f"未知 translation.provider: {provider}")


def build_tagger(cfg) -> StyleTagger:
    enabled = cfg.get("style_tagger.enabled", True)
    tags = list(cfg.get("style_tagger.tags") or ALL_TAGS)
    if cfg.get("style_tagger.compact", False):
        tags = [t for t in tags if t in COMPACT_TAGS]
    if not enabled:
        tags = []
    baseline = float(cfg.get("style_tagger.baseline_wpm", 165))
    max_tags = int(cfg.get("style_tagger.max_tags", 3))
    if cfg.get("style_tagger.provider", "rule") == "llm":
        loc = cfg.get("translation.local", {}) or {}
        base = loc.get("base_url", "http://127.0.0.1:8080/v1")
        return LLMStyleTagger(base.rstrip("/"), loc.get("model", "local"),
                              tags, baseline)
    return RuleStyleTagger(tags, baseline, max_tags)
