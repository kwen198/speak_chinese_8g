# -*- coding: utf-8 -*-
"""流式字幕管线：增量 ASR 假设 → StreamRevise 翻译 → 可上屏的字幕事件。

关键设计选择
------------
**本机 ASR 是非流式的**（`qwen_asr_transcribe` 一次吃一段、返回整段文本，
不提供 partial）。所以"实时字幕"必须由编排器把非流式 ASR 变成**增长式假设**：

  mode="concat"      每 T 秒切一个 chunk 单独识别，把 chunk 文本首尾相接作为
                     "当前这句已听到的内容"。1 次调用/chunk，O(n)。
  mode="cumulative"  每 T 秒对 [句首, t] 的**累积音频**重新识别，文本更连贯，
                     但 1 次调用/chunk 且每次都在重算前缀，O(n²)，只在小片段用。

两者都不是"真流式 ASR"，但正是社区实时字幕工具的通行做法：**用非流式 ASR +
增长式假设 + 可修订翻译**换来可用的实时体验。真流式（partial hypothesis）需要
换 ASR 后端，属于另一件事。

句子边界：检测到 ≥ min_silence 静音，或当前句超过 max_utterance_sec，就收句
（发 final，交给 StreamTranslator 复位修订链）。
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import AsyncIterator, Optional

from .audio import Segment, cut_segment, energy_vad

logger = logging.getLogger(__name__)


@dataclass
class ASRUpdate:
    """一次"ASR 假设更新"。"""
    source: str
    is_final: bool
    t_start: float          # 该句在音频中的起点
    t_end: float            # 当前假设覆盖到的时间点
    asr_ms: int
    utterance_id: int
    # final 的来源（scan 模式遥测用，播报延迟按来源归因）：
    #   commit   = LaB-2 语义句界提交（说话人可能还在说，有效延迟可为负）
    #   endpoint = 停顿端点定稿（说话人停了 → 延迟从语句结束算起）
    #   force    = 30s 硬上限强制冲刷
    #   空串     = 视频/concat 路径（未标注）
    final_reason: str = ""
    # 一键克隆：首句原声参考（仅系统声音采集 scan 模式按需保存；其它路径为空）
    ref_audio: str = ""
    ref_text: str = ""


class ChunkedASRFeeder:
    """把一段音频 + 非流式 ASR 变成一串增长式假设。"""

    def __init__(self, asr_provider, wav16k: str, chunk_sec: float = 1.5,
                 max_utterance_sec: float = 12.0, min_silence: float = 0.35,
                 mode: str = "concat", work_dir: str = "",
                 language: str = "zh"):
        self.asr = asr_provider
        self.wav = wav16k
        self.chunk_sec = max(0.5, float(chunk_sec))
        self.max_utt = max(2.0, float(max_utterance_sec))
        self.min_silence = float(min_silence)
        self.mode = mode if mode in ("concat", "cumulative") else "concat"
        self.work_dir = work_dir
        self.language = language

    async def _transcribe(self, seg: Segment, name: str) -> tuple[str, int]:
        path = cut_segment(self.wav, seg, f"{self.work_dir}/{name}.wav")
        if not path:
            return "", 0
        t0 = time.time()
        text = ""
        try:
            async for r in self.asr.stream_transcribe(path, self.language):
                text = (text + r.text).strip()
        except Exception as e:                    # noqa: BLE001
            logger.warning("流式 ASR 分块失败: %s", e)
        return text, int((time.time() - t0) * 1000)

    async def updates(self) -> AsyncIterator[ASRUpdate]:
        import soundfile as sf
        try:
            wav, sr = sf.read(self.wav, always_2d=True)
        except Exception as e:                    # noqa: BLE001
            logger.error("读取音频失败: %s", e)
            return
        mono = wav.mean(axis=1)
        total = len(mono) / float(sr)

        # 先用能量 VAD 找停顿，作为收句候选点
        pauses = energy_vad(self.wav, threshold=0.012,
                            min_silence=self.min_silence,
                            max_segment=1e9, min_speech=0.2)
        pause_ends = [p.end for p in pauses]

        utt_start = 0.0
        utt_text = ""
        utt_id = 0
        idx = 0
        t = self.chunk_sec
        while utt_start < total - 0.2:
            t = min(t, total)
            seg = Segment(utt_start, t)
            if self.mode == "cumulative":
                piece, asr_ms = await self._transcribe(seg, f"u{utt_id}_{idx}")
                utt_text = piece
            else:
                piece, asr_ms = await self._transcribe(
                    Segment(max(utt_start, t - self.chunk_sec), t),
                    f"u{utt_id}_{idx}")
                utt_text = (utt_text + " " + piece).strip() if utt_text else piece

            # 该窗口结束后是否已经跨过一段静音？或句子过长？
            ended = any(utt_start + 0.5 < pe <= t + 0.05 for pe in pause_ends)
            too_long = (t - utt_start) >= self.max_utt
            is_final = bool(ended or too_long) and bool(utt_text.strip())

            if utt_text.strip():
                yield ASRUpdate(source=utt_text.strip(), is_final=is_final,
                                t_start=utt_start, t_end=t,
                                asr_ms=asr_ms, utterance_id=utt_id)

            if is_final:
                utt_start = t
                utt_text = ""
                utt_id += 1
            if t >= total:
                break
            t = min(t + self.chunk_sec, total)
            idx += 1


class StreamingSubtitles:
    """ASR 增长 → 可修订字幕。输出事件直接给 UI/WS 用。"""

    def __init__(self, asr_provider, translator, wav16k: str,
                 chunk_sec: float = 1.5, max_utterance_sec: float = 12.0,
                 mode: str = "concat", work_dir: str = "",
                 language: str = "zh", source_lang: Optional[str] = None):
        self.feeder = ChunkedASRFeeder(asr_provider, wav16k,
                                       chunk_sec=chunk_sec,
                                       max_utterance_sec=max_utterance_sec,
                                       mode=mode, work_dir=work_dir,
                                       language=language)
        self.mt = translator
        self.stats = {"updates": 0, "finals": 0, "asr_ms": 0, "mt_ms": 0,
                      "erased": 0, "first_subtitle_ms": None,
                      "started": 0.0}

    async def events(self) -> AsyncIterator[dict]:
        """ASR 生产者 + 译文消费者，二者解耦；译文只消费「最新」草稿。

        为什么必须解耦：ASR 每块 0.5–2s，翻译每块 0.5–1.5s；串行 await 时
        单块耗时 = ASR + MT，超过 chunk_sec 就会积压，长视频越跑越滞后
        （实测 220s 视频 lag 从 40s 涨到 143s）。解耦后单块耗时 ≈ max(ASR, MT)，
        且被更新假设覆盖的草稿直接丢弃（不合并不翻译），翻译调用量降一个量级。
        """
        import asyncio
        import collections

        self.stats["started"] = time.time()
        utt_first: dict[int, float] = {}
        pending: "collections.deque[ASRUpdate]" = collections.deque()
        # R2 止血：MT 卡顿时待处理更新封顶，超出丢最旧并计数（宁丢历史不无限积压）
        pending_cap = int(self.feeder.cfg.get("stream.pending_max", 8)
                          if getattr(self.feeder, "cfg", None) else 8)
        cond = asyncio.Condition()
        finished = False

        async def _produce() -> None:
            nonlocal finished
            try:
                async for u in self.feeder.updates():
                    self.stats["updates"] += 1
                    self.stats["asr_ms"] += u.asr_ms
                    async with cond:
                        # 合并且只保留同一句的最新草稿；final 一定保留（按序）
                        while (pending and not pending[-1].is_final
                               and pending[-1].utterance_id == u.utterance_id):
                            pending.pop()
                            self.stats["coalesced"] = self.stats.get("coalesced", 0) + 1
                        pending.append(u)
                        while len(pending) > pending_cap:
                            pending.popleft()
                            self.stats["dropped"] = self.stats.get("dropped", 0) + 1
                        cond.notify()
            finally:
                async with cond:
                    finished = True
                    cond.notify_all()

        task = asyncio.create_task(_produce())
        try:
            while True:
                async with cond:
                    while not pending and not finished:
                        await cond.wait()
                    if not pending and finished:
                        break
                    u = pending.popleft()
                res = await self.mt.update(u.source, final=u.is_final)
                self.stats["mt_ms"] += res.latency_ms
                self.stats["erased"] += res.erased_chars
                if u.is_final:
                    self.stats["finals"] += 1
                    utt_first.pop(u.utterance_id, None)
                elif u.utterance_id not in utt_first:
                    utt_first[u.utterance_id] = res.latency_ms + u.asr_ms
                    if self.stats["first_subtitle_ms"] is None:
                        self.stats["first_subtitle_ms"] = res.latency_ms + u.asr_ms

                # 稳态滞后：墙钟已过时间 − 当前假设覆盖到的媒体时间
                lag_ms = int(max(0.0, (time.time() - self.stats["started"])
                                 - float(u.t_end)) * 1000)
                self.stats["lag_ms_max"] = max(self.stats.get("lag_ms_max", 0), lag_ms)
                self.stats["lag_ms_sum"] = self.stats.get("lag_ms_sum", 0) + lag_ms
                yield {
                    "type": "subtitle",
                    "utterance_id": u.utterance_id,
                    "t_start": round(u.t_start, 2),
                    "t_end": round(u.t_end, 2),
                    "source": res.source,
                    "translation": res.translation,
                    "is_final": res.is_final,
                    # 修订信息：UI 据此判断是"续写"还是"回改"，避免整行闪烁
                    "revised": res.revised,
                    "erased_chars": res.erased_chars,
                    "appended_chars": res.appended_chars,
                    "asr_ms": u.asr_ms,
                    "mt_ms": res.latency_ms,
                    "lag_ms": lag_ms,
                    "error": res.error,
                }
        finally:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: B014
                pass

    def summary(self) -> dict:
        n = max(1, self.stats["updates"])
        lag_sum = self.stats.get("lag_ms_sum", 0)
        return {
            **self.stats,
            "avg_asr_ms": round(self.stats["asr_ms"] / n, 1),
            "avg_mt_ms": round(self.stats["mt_ms"] / n, 1),
            "avg_erased_per_update": round(self.stats["erased"] / n, 2),
            "avg_lag_ms": int(lag_sum / n),
            "lag_ms_max": int(self.stats.get("lag_ms_max", 0)),
            "churn": self.mt.churn() if hasattr(self.mt, "churn") else {},
        }
