# -*- coding: utf-8 -*-
"""StreamRevise 流式翻译适配层（Hy-MT2-1.8B-StreamRevise）。

为什么是「适配层」而不是「集成一个翻译系统」
--------------------------------------------
该模型把「流式字幕」最难的那件事做成了模型能力：**给定自己上一版译文，决定保留前缀续写
还是改写**。它没有状态、没有会话对象、没有 UI —— 就是一个 llama.cpp 能跑的 GGUF，
协议完全由调用方持有。所以这里只写三样东西：

  1. `render_prompt()`  按官方 renderer 精确复刻两种 prompt（首块 / 每次更新）
  2. `StreamTranslator` 持有修订链（history / prev_source / prev_translation），
                        并计算「擦除了多少字符」这一抖动指标
  3. `latency` 用 llama-server 返回的 timings 记账，不靠估算

协议要点（照抄官方，别自创）
--------------------------
* 端点用 `/completion` 而不是 `/chat/completions`，prompt 必须是
  `<｜hy_begin▁of▁sentence｜><｜hy_User｜>{PROMPT}<｜hy_Assistant｜>`（无结尾换行）
* `temperature=0`：贪心。采样会让「源文没变」也输出变，直接表现为字幕闪烁
* `cache_prompt=true`：同一句的连续更新共享长前缀，KV 复用是低延迟的关键
* `n_predict=256`，停止符 120020
* 目标语言写全称英文名（Chinese / Japanese / Traditional Chinese），不是 zh/ja
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# 语言代码 → 模型要求的全称英文名（写代码会掉质量）
LANGUAGE_NAMES = {
    "zh": "Chinese", "cn": "Chinese", "zh-cn": "Chinese",
    "zh-tw": "Traditional Chinese", "yue": "Cantonese",
    "en": "English", "ja": "Japanese", "jp": "Japanese",
    "ko": "Korean", "fr": "French", "de": "German",
    "es": "Spanish", "ru": "Russian", "it": "Italian",
    "pt": "Portuguese", "ar": "Arabic", "th": "Thai", "vi": "Vietnamese",
}

# 官方 v4 训练模板里历史最多 5 对「源→译」；超过就是模型没见过的分布
TRAINED_HISTORY_PAIRS = 5

# 官方 renderer 里的稳定化指令，逐字照抄
STABILITY_RULE = (
    "When the source meaning has not changed, preserve the still-correct prefix "
    "of the previous translation whenever possible. When content is added or "
    "corrected, accuracy and completeness take priority."
)

# Hy-MT2 的句子边界标记（raw completion 模式）
BOS = "<｜hy_begin▁of▁sentence｜>"
USER_T = "<｜hy_User｜>"
ASSISTANT_T = "<｜hy_Assistant｜>"


def source_was_cut(previous_source: str, current_source: str) -> bool:
    """当前句比上一版明显变短（换行/切句）→ 旧上下文属于「下一句」，要丢弃。

    官方实现里 ASR 会把长句切成两行，旧版原文装着下一行的内容；继续当
    「previous」喂给模型会把下一行的译文留在这一行。短到旧版 80% 以下即判新句。
    """
    prev = (previous_source or "").strip()
    cur = (current_source or "").strip()
    if not prev:
        return False
    return len(cur) < 0.8 * len(prev)


def clean_output(raw: str) -> str:
    """去掉模型带出的特殊标记与「Translation:」前缀（官方 clean_output）。"""
    import re
    clean = re.split(r"<｜.*?｜>", raw or "")[0].strip()
    for prefix in ("Translation:", "翻译：", "译文："):
        if clean.startswith(prefix):
            clean = clean[len(prefix):].strip()
    return clean


def render_prompt(*, target_language: str, current_source: str,
                  history: tuple | list = (),
                  previous_source: str = "", previous_translation: str = "",
                  source_language: Optional[str] = None,
                  stability_rule: bool = True) -> str:
    """按官方 v4 `render_trained_prompt` 复刻。off-format prompt 会显著掉质量与稳定性。

    history 是 (源, 译) 句对；只喂最近 5 对——多的部分模型没见过，还会把
    prompt 拖长导致每次更新都要重算前缀（长上下文下表现为几十秒延迟）。
    """
    target = LANGUAGE_NAMES.get(str(target_language).lower(), target_language)
    source = LANGUAGE_NAMES.get(str(source_language).lower(), source_language) \
        if source_language else None
    direction = f"from {source} into {target}" if source else f"into {target}"

    pairs = [(str(s).strip(), str(t).strip()) for s, t in (history or [])
             if str(s or "").strip() and str(t or "").strip()]
    pairs = pairs[-TRAINED_HISTORY_PAIRS:]

    # 冷启动：一句的开头，没有可修订的东西
    if not pairs and not previous_source and not previous_translation:
        return (f"Translate the following text {direction}. Note that you should "
                f"only output the translated result without any additional "
                f"explanation:\n\n{current_source}")

    blocks = []
    if pairs:
        blocks.append("Recent utterances and their translations:\n"
                      + "\n".join(f"{s} → {t}" for s, t in pairs))
    if previous_source:
        blocks.append("Previous version of the current source:\n" + previous_source)
    if previous_translation:
        blocks.append("Previous translation of the current source:\n"
                      + previous_translation)
    if stability_rule:
        blocks.append(STABILITY_RULE)

    return ("[Background Information]\n" + "\n\n".join(blocks)
            + f"\n\nPlease translate the following text {direction}, taking the "
              "provided background information into consideration.\n\n"
              "[Source Text]\n" + current_source)


def wrap_chat(prompt: str) -> str:
    """套上单轮 chat 模板（raw completion 端点用的确切字符串）。"""
    return f"{BOS}{USER_T}{prompt}{ASSISTANT_T}"


def _common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@dataclass
class StreamState:
    """一条句子的修订链。调用方持有，模型侧无状态。"""
    source: str = ""
    translation: str = ""
    # (源, 译) 句对：官方训练数据要求历史带译文，且最多 5 对
    history: list[tuple[str, str]] = field(default_factory=list)
    updates: int = 0


@dataclass
class StreamUpdate:
    """一次 ASR 更新对应的字幕结果。"""
    source: str
    translation: str
    is_final: bool
    revised: bool                 # 是否改写（而不是纯追加）
    erased_chars: int             # 从上一版末尾擦掉多少字（抖动指标）
    appended_chars: int
    latency_ms: int
    update_index: int
    error: str = ""

    def as_dict(self) -> dict:
        return {
            "source": self.source, "translation": self.translation,
            "is_final": self.is_final, "revised": self.revised,
            "erased_chars": self.erased_chars,
            "appended_chars": self.appended_chars,
            "latency_ms": self.latency_ms,
            "update_index": self.update_index,
            "error": self.error,
        }


class LLamaCompletionClient:
    """直接打 llama.cpp `/completion`（StreamRevise 需要 raw prompt，不走 chat 端点）。"""

    def __init__(self, base_url: str = "http://127.0.0.1:8081",
                 n_predict: int = 256, timeout: float = 30.0,
                 cache_prompt: bool = True):
        # 接受 http://host:port 或 http://host:port/v1，两种都归一化成根地址
        base = base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        self.base = base
        self.n_predict = n_predict
        self.timeout = timeout
        self.cache_prompt = cache_prompt
        self._last_tps: float = 0.0

    async def complete(self, prompt: str, n_predict: Optional[int] = None) -> str:
        import httpx
        # 自适应输出上限：译文长度和原文大致成正比。写死 256 会让短句也可能
        # 被拖到 2-3 秒；按原文估算能把每次更新压到几十个 token。
        src = prompt.rsplit("[Source Text]", 1)[-1].strip()
        src_len = max(8, len(src))
        pred = int(n_predict or max(32, min(256, int(src_len * 2.2) + 24)))
        payload = {
            "prompt": wrap_chat(prompt),
            "n_predict": pred,
            # 贪心：官方明确要求，采样会造成与源文变化无关的字幕抖动
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            # 同一句连续更新共享长前缀，KV 复用让重复背景几乎免费
            "cache_prompt": self.cache_prompt,
            "stop": ["<｜hy_place▁holder▁no▁2｜>", "</s>"],
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as c:
            r = await c.post(f"{self.base}/completion", json=payload)
            if r.status_code >= 400:
                raise RuntimeError(f"llama-server HTTP {r.status_code}: {r.text[:300]}")
            data = r.json()
        timings = data.get("timings") or {}
        self._last_tps = float(timings.get("predicted_per_second") or 0.0)
        text = (data.get("content") or "").strip()
        # 个别构建会把 EOS 前后的占位符带出来，清掉
        for tag in ("<｜hy_place▁holder▁no▁2｜>", "<｜hy_place▁holder▁no▁8｜>"):
            text = text.replace(tag, "")
        return clean_output(text) or text.strip()

    @property
    def last_tokens_per_sec(self) -> float:
        return self._last_tps

    async def health(self) -> dict:
        import httpx
        try:
            async with httpx.AsyncClient(timeout=4.0) as c:
                r = await c.get(f"{self.base}/health")
            return {"ok": r.status_code == 200, "status": r.status_code,
                    "body": r.text[:120]}
        except Exception as e:                    # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}


class StreamTranslator:
    """增长式字幕翻译器：喂「越来越长的 ASR 假设」，吐「越来越完整的译文」。

    与批量 TranslationProvider 的区别：它**必须**看见自己的上一版译文，
    否则每次更新都会整行重译 —— 那就是字幕闪烁的来源。
    """

    def __init__(self, client: Optional[LLamaCompletionClient] = None,
                 target_lang: str = "zh", source_lang: Optional[str] = None,
                 max_history: int = 10, base_url: str = "http://127.0.0.1:8081"):
        self.client = client or LLamaCompletionClient(base_url)
        self.target_lang = target_lang
        self.source_lang = None if source_lang in (None, "", "auto") else source_lang
        self.max_history = max_history
        self.state = StreamState()
        self.total_erased = 0
        self.updates = 0

    # -------------------------------------------------- 句子边界
    @staticmethod
    def _norm(lang: str) -> str:
        """语言代码归一（zh-CN/zh-tw/cn → zh；en-US → en），用于判断是否同语。"""
        l = str(lang or "").lower().replace("_", "-")
        table = {"cn": "zh", "zh-cn": "zh", "zh-tw": "zh", "zh-hk": "zh",
                 "jp": "ja", "kr": "ko", "en-us": "en", "en-gb": "en"}
        return table.get(l, l.split("-")[0] or l)

    def finish_utterance(self) -> None:
        """一句结束：把 (源, 译) 句对进历史（只留最近 5 对），修订链复位。"""
        if self.state.source.strip() and self.state.translation.strip():
            self.state.history.append((self.state.source, self.state.translation))
            self.state.history = self.state.history[-TRAINED_HISTORY_PAIRS:]
        self.state.source = ""
        self.state.translation = ""

    def reset(self) -> None:
        self.state = StreamState()
        self.total_erased = 0
        self.updates = 0

    # -------------------------------------------------- 单次更新
    async def update(self, current_source: str, final: bool = False) -> StreamUpdate:
        cur = (current_source or "").strip()
        idx = self.updates

        if not cur:
            return StreamUpdate("", self.state.translation, final, False, 0, 0,
                                0, idx, error="empty_source")

        # 源语言==目标语言：不翻。硬翻会让「英文视频→英文目标」变成同义改写，
        # 字幕语义漂移且白白多花一次推理。这是方向切换时必须的分支。
        if self.source_lang and self._norm(self.source_lang) == self._norm(self.target_lang):
            self.state.source = cur
            self.state.translation = cur
            self.updates += 1
            res = StreamUpdate(cur, cur, final, False, 0, len(cur), 0, idx,
                               error="same_language")
            if final:
                self.finish_utterance()
            return res

        if cur == self.state.source and self.state.translation:
            # 源文没变 → 不必打扰模型（省一次请求，也不产生任何抖动）
            return StreamUpdate(cur, self.state.translation, final, False, 0, 0,
                                0, idx)

        # 源文被切短 → 旧上下文属于下一句，不能当 previous 喂（官方 source_was_cut）
        prev_source = self.state.source
        prev_translation = self.state.translation
        if source_was_cut(prev_source, cur):
            prev_source, prev_translation = "", ""

        prompt = render_prompt(
            target_language=self.target_lang,
            current_source=cur,
            history=tuple(self.state.history),
            previous_source=prev_source,
            previous_translation=prev_translation,
            source_language=self.source_lang,
        )

        t0 = time.time()
        err = ""
        try:
            out = await self.client.complete(prompt)
        except Exception as e:                    # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            logger.warning("StreamRevise 调用失败: %s", err)
            out = ""
        latency_ms = int((time.time() - t0) * 1000)

        prev = self.state.translation
        if out:
            kept = _common_prefix_len(prev, out)
            erased = max(0, len(prev) - kept)
            appended = max(0, len(out) - kept)
            revised = erased > 0
            self.state.source = cur
            self.state.translation = out
            self.total_erased += erased
        else:
            # 失败时保留上一版，绝不把空串推上屏
            kept, erased, appended, revised = len(prev), 0, 0, False
            out = prev

        self.updates += 1
        self.state.updates = self.updates
        res = StreamUpdate(cur, out, final, revised, erased, appended,
                           latency_ms, idx, err)
        if final:
            self.finish_utterance()
        return res

    # -------------------------------------------------- 指标
    def churn(self) -> dict:
        """抖动指标：平均每次更新擦掉多少字（官方约 2.5 字/更新算稳）。"""
        return {
            "updates": self.updates,
            "total_erased": self.total_erased,
            "avg_erased_per_update": round(self.total_erased / self.updates, 2)
            if self.updates else 0.0,
            "tokens_per_sec": round(self.client.last_tokens_per_sec, 1),
        }
