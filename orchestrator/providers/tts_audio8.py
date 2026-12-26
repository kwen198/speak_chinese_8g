# -*- coding: utf-8 -*-
"""Audio8-TTS-Preview-0.1b Provider（零样本克隆 + 常驻 GPU worker）。

设计对照优化要求：
  * **常驻**（对照 ZONOS 每句子进程 ~3s：vibevoice OPTIMIZATIONS 反模式）；
  * **子句级流式出块**：`synthesize` 是 AsyncIterator，按标点把整句切成 ≤
    clause_max_len 字的子句，逐子句合成、逐子句 yield —— VoicePlayer 拿到
    第一块就能开播，首包延迟 ≈ 首个子句的合成时间（不是整段）；
  * **voice preset 缓存**在 worker 侧（ref 音频的 codec 编码只做一次）；
  * 失败抛 ProviderError → TTSChain 顺位降级（不吞错）。

配置：`tts.audio8.{model_dir, device, temperature, top_p, top_k,
max_new_tokens, clause_max_len, call_timeout, startup_timeout}`；
参考文本用全局 `tts.reference_text`（克隆模式必需，缺了自动退化为无克隆音色）。
"""
from __future__ import annotations

import logging
import os
import re
import time
from typing import AsyncIterator, Optional

from .base import AudioChunk, ProviderError, ProviderUnavailable, TTSProvider
from .subproc import JsonlWorker

logger = logging.getLogger(__name__)

_SPLIT = re.compile(r"([，。！？；、,.!?;:\n]+)")
_PUNCT = "，。！？；、,.!?;:"


def _clauses(text: str, max_len: int) -> list[str]:
    """按标点切子句并合并到 ≤max_len；超长无标点段硬切。保序、不丢标点。"""
    parts = [p for p in _SPLIT.split(text.strip()) if p and p.strip()]
    out: list[str] = []
    cur = ""
    for p in parts:
        if _SPLIT.fullmatch(p):                     # 标点跟在当前块尾部
            cur += p
            if len(cur) >= max_len:
                out.append(cur.strip())
                cur = ""
            continue
        while len(p) > max_len:                     # 无标点的长段硬切
            if cur:
                out.append(cur.strip())
                cur = ""
            out.append(p[:max_len])
            p = p[max_len:]
        cur += p
        if len(cur) >= max_len:
            out.append(cur.strip())
            cur = ""
    if cur.strip():
        out.append(cur.strip())
    return [c for c in out if c.strip("，。！？；、,.!?;: ")]


def _first_slice(text: str, n: int) -> str:
    """首子句快出：取 ≤n 字的开头段，优先在标点处断（≥6 字才算有效断点，
    避免「因此，」这类 2-3 字碎片单独成块），无标点则硬切 n 字。
    目的：同传首包延迟 ≈ 首子句合成时间——40 字子句 ~2s，12 字 ~1s 内。"""
    if len(text) <= n:
        return text
    head = text[:n]
    for i, ch in enumerate(head):
        if ch in _PUNCT and i + 1 >= 6:
            return text[:i + 1]
    return head


class Audio8TTS(TTSProvider):
    """Audio8-TTS 0.1B：实时 + 子句流式 + 零样本克隆，~1.1GB 显存。"""

    name = "audio8_tts"
    kind = "tts"
    supports_clone = True
    supports_style = False
    vram_gb = 1.1
    min_bytes = 2048                # 少于 2KB 视为没出声（历史 46 字节坑）

    def __init__(self, python_exe: str, worker_script: str,
                 model_dir: str = "", device: str = "auto",
                 ref_text: str = "", temperature: float = 0.7,
                 top_p: float = 0.9, top_k: int = 50,
                 max_new_tokens: int = 512, clause_max_len: int = 40,
                 first_clause_max_len: int = 12,
                 call_timeout: float = 90.0, startup_timeout: float = 300.0):
        env: dict[str, str] = {}
        if model_dir:
            env["AUDIO8_MODEL_DIR"] = model_dir
        if device:
            env["AUDIO8_DEVICE"] = device
        self.worker = JsonlWorker(python_exe, worker_script, env=env,
                                  label="audio8-tts",
                                  startup_timeout=startup_timeout)
        self.ref_text = (ref_text or "").strip()
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        self.clause_max_len = max(12, int(clause_max_len))
        # 0=关闭；>0 时首个子句压到该长度内，牺牲一点韵律换同传首包延迟
        # （同传预算：句终→出声 ≤2s，首子句合成必须 <1s，见验收报告）
        self.first_clause_max_len = max(0, int(first_clause_max_len))
        self.call_timeout = call_timeout
        # 观测账（进 /api/state 或日志用）
        self.stats = {"calls": 0, "chunks": 0, "gen_ms": 0, "dec_ms": 0,
                      "audio_ms": 0, "first_chunk_ms": None}

    async def start(self) -> None:
        await self.worker.start()

    async def aclose(self) -> None:
        await self.worker.stop()

    async def synthesize(self, text: str, reference_audio: str = "",
                         style_tags: Optional[list[str]] = None,
                         prosody: Optional[dict] = None
                         ) -> AsyncIterator[AudioChunk]:
        if not text.strip():
            return
        prosody = prosody or {}
        out_dir = prosody.get("out_dir") or os.getcwd()
        os.makedirs(out_dir, exist_ok=True)
        ref = (reference_audio or "").strip()
        rt = (prosody.get("ref_text") or self.ref_text or "").strip()
        use_ref = bool(ref and rt and os.path.isfile(ref))
        if ref and not rt:
            logger.info("audio8_tts: 有参考音频但缺 tts.reference_text，本次不克隆")

        chunks = _clauses(text, self.clause_max_len) or [text.strip()]
        # 首子句快出：第一块压短（同传首包延迟 ≈ 首子句合成时间），
        # 剩余部分按正常 clause_max_len 切（合成效率优先）
        fcl = self.first_clause_max_len
        if fcl and chunks and len(chunks[0]) > fcl:
            head = _first_slice(chunks[0], fcl)
            rest = chunks[0][len(head):].strip()
            chunks = ([head] + (_clauses(rest, self.clause_max_len) if rest else [])
                      + chunks[1:])
        t_start = time.time()
        for i, clause in enumerate(chunks):
            out = os.path.join(out_dir, f"audio8_{int(time.time() * 1000)}_{i}.wav")
            # 输出上限按子句长度收紧：中文约 4.5 字/秒、codec 21.5 帧/秒
            cap = max(64, min(self.max_new_tokens, int(len(clause) * 6.0) + 48))
            args = {"text": clause, "out": out, "max_new_tokens": cap,
                    "temperature": self.temperature, "top_p": self.top_p,
                    "top_k": self.top_k}
            if use_ref:
                args["ref_audio"] = ref
                args["ref_text"] = rt
            t0 = time.time()
            res = await self.worker.call("synthesize", args,
                                         timeout=self.call_timeout)
            path = res.get("path") or out
            size = os.path.getsize(path) if os.path.isfile(path) else 0
            if size < self.min_bytes:
                raise ProviderError(f"audio8_tts 产出仅 {size} 字节，视为失败")
            self.stats["calls"] += 1
            self.stats["chunks"] += 1
            self.stats["gen_ms"] += int(res.get("gen_ms", 0))
            self.stats["dec_ms"] += int(res.get("dec_ms", 0))
            self.stats["audio_ms"] += int(float(res.get("duration_sec", 0)) * 1000)
            if self.stats["first_chunk_ms"] is None:
                self.stats["first_chunk_ms"] = int((time.time() - t_start) * 1000)
            yield AudioChunk(path=path, mime="audio/wav", provider=self.name,
                             sample_rate=int(res.get("sample_rate", 44100)),
                             elapsed_ms=int(res.get("total_ms",
                                                    (time.time() - t0) * 1000)))

    def status(self) -> dict:
        n = max(1, self.stats["chunks"])
        return {**self.stats,
                "worker_alive": self.worker.alive,
                "avg_gen_ms": round(self.stats["gen_ms"] / n, 1),
                "avg_dec_ms": round(self.stats["dec_ms"] / n, 1),
                "rtf": round((self.stats["gen_ms"] + self.stats["dec_ms"])
                             / max(1, self.stats["audio_ms"]), 3)}


def assert_runtime(python_exe: str, worker_script: str,
                   model_dir: str) -> None:
    """预检（工厂里调用，让缺依赖在构建期就抛 ProviderUnavailable）。"""
    for p, what in ((python_exe, "GPU python"), (worker_script, "worker 脚本"),
                    (os.path.join(model_dir, "config.json"), "模型 config")):
        if not p or not os.path.isfile(p):
            raise ProviderUnavailable(f"audio8_tts 依赖缺失: {what} -> {p}")
