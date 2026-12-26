# -*- coding: utf-8 -*-
"""Provider 抽象基类。

四个基类对应四条可替换的链路环节，切换只改配置、不改主流程：

    ASRProvider.stream_transcribe(audio)        -> AsyncIterator[ASRSegment]
    TranslationProvider.translate(text)          -> TranslationResult
    StyleTagger.tag(text, word_timestamps, audio_features) -> TagResult
    TTSProvider.synthesize(text, reference_audio, style_tags) -> AsyncIterator[AudioChunk]

每个基类都有「本地实现」与「云端实现」两个子类（云端只预留接口与配置项）。
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional

# ---------------------------------------------------------------- 数据结构


@dataclass
class ASRSegment:
    """一段识别结果。word_timestamps 可能为空（取决于后端是否支持）。"""
    text: str
    start: float = 0.0
    end: float = 0.0
    language: str = ""
    # [(word, start_sec, end_sec), ...]；空表示该后端不提供词级时间戳
    word_timestamps: list[tuple[str, float, float]] = field(default_factory=list)
    provider: str = ""
    elapsed_ms: int = 0


@dataclass
class TranslationResult:
    text: str
    source_lang: str = ""
    target_lang: str = ""
    provider: str = ""
    skipped: bool = False          # True = 源语言==目标语言，未实际翻译
    elapsed_ms: int = 0


@dataclass
class TagResult:
    """封闭标签集的语气标签。不允许开放式自由文本。"""
    tags: list[str] = field(default_factory=list)
    # 供 TTS 消费的韵律参数（provider 映射后的结果）
    prosody: dict = field(default_factory=dict)
    provider: str = ""
    elapsed_ms: int = 0


@dataclass
class AudioChunk:
    """一段合成音频。data 为本地文件路径或原始字节二选一。"""
    data: bytes = b""
    path: str = ""
    mime: str = "audio/wav"
    provider: str = ""
    sample_rate: int = 24000
    elapsed_ms: int = 0


@dataclass
class AudioFeatures:
    """从音频/时间戳抽取的轻量特征，供 StyleTagger 使用。"""
    duration_sec: float = 0.0
    rms: float = 0.0
    peak: float = 0.0
    pause_ratio: float = 0.0
    wpm: Optional[float] = None


# ---------------------------------------------------------------- 异常


class ProviderError(RuntimeError):
    """Provider 层面的可恢复失败（触发降级链，而不是崩溃）。"""


class ProviderUnavailable(ProviderError):
    """硬性不可用：缺依赖/缺权重/缺 API Key。环境检查阶段就该拦住。"""


# ---------------------------------------------------------------- 基类


class ASRProvider(abc.ABC):
    name: str = "asr_base"
    kind: str = "asr"

    @abc.abstractmethod
    async def stream_transcribe(self, audio: str,
                                language: str = "auto") -> AsyncIterator[ASRSegment]:
        """audio 为音频文件路径。实现应逐段 yield，便于下游流水线并行。"""
        raise NotImplementedError

    async def start(self) -> None:
        """准备资源（本地模型需要加载；云端无需）。默认空实现。

        基类必须给默认实现：编排器统一调 `await asr.start()`，
        云端 Provider 没有这个方法时会在运行时抛 AttributeError（实测踩过）。
        """
        return None

    async def aclose(self) -> None:
        """释放显存/子进程。默认无操作。"""
        return None


class TTSProvider(abc.ABC):
    name: str = "tts_base"
    kind: str = "tts"
    supports_clone: bool = False       # 是否支持声线克隆
    supports_style: bool = False       # 是否原生消费语气标签
    vram_gb: float = 0.0               # 标称常驻显存，用于显存账本与降级判断

    @abc.abstractmethod
    async def synthesize(self, text: str,
                         reference_audio: str = "",
                         style_tags: Optional[list[str]] = None,
                         prosody: Optional[dict] = None) -> AsyncIterator[AudioChunk]:
        raise NotImplementedError

    async def start(self) -> None:
        """准备资源（本地模型加载；云端/零显存无需）。默认空实现。"""
        return None

    async def aclose(self) -> None:
        return None


class TranslationProvider(abc.ABC):
    name: str = "mt_base"
    kind: str = "mt"

    @abc.abstractmethod
    async def translate(self, text: str, source_lang: str = "auto",
                        target_lang: str = "zh") -> TranslationResult:
        raise NotImplementedError

    async def aclose(self) -> None:
        return None


class StyleTagger(abc.ABC):
    name: str = "tagger_base"
    kind: str = "tagger"

    @abc.abstractmethod
    async def tag(self, text: str,
                  word_timestamps: Optional[list[tuple[str, float, float]]] = None,
                  audio_features: Optional[AudioFeatures] = None) -> TagResult:
        raise NotImplementedError
