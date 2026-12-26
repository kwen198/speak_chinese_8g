# -*- coding: utf-8 -*-
"""语义句界检测（LocalAgreement-2）——移植自 febilly/realtime-subtitle。

来源与许可
----------
逐字移植自 https://github.com/febilly/realtime-subtitle （AGPL-3.0）：
  * realtime_subtitle/text/sentence_segmentation.py   （句界标点规则）
  * realtime_subtitle/local_inference/semantic_boundary.py （LaB-2 检测器 +
    strip_committed_prefix 词法对齐）
按 AGPL-3.0 要求保留出处声明；本文件不做功能改动，只做合并与中文注释。

为什么需要它（对应本项目验收问题）
----------------------------------
批式分块拼接的 ASR 会在窗口边界把词切断（"anato my"），且定稿靠静音/max_utt
硬切，句子经常在半路被砍——播报出来就是碎句。tako 的解法是：
  1. 增长窗**整体重扫**（不拼接，无断词）；
  2. 每次扫描假设交给 `LocalAgreementBoundaryDetector`：某个句末标点边界在
     连续 2 次假设中**词法一致**（忽略标点/大小写修订）→ 该前缀是语义完整的
     句子，提交为 final。这就是「信息基本表述完整时才定稿/播报」的信号源；
  3. 提交后窗口里已定稿的音频仍会被重扫出来，用 `strip_committed_prefix`
     做词法对齐剥掉，只显示/播报新增部分。
"""
from __future__ import annotations

import re
import unicodedata
from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher

# ─────────────────────────── 句界标点规则（sentence_segmentation.py） ───────────────────────────

# "…" 留在集合里让标点串扫描把它当标点（"。…" 是一个拖尾串而不是边界），
# 但 is_sentence_ender_at 永远不让它单独结句。
SENTENCE_END_CHARS = {"。", "！", "？", ".", "!", "?", "︒", "︕", "︖", "…"}
CLOSING_QUOTE_CHARS = "\"'”’»›」』》"
# 无歧义的成对引号/括号：未闭合对内部的句末标点不结句（引文是一个整体）。
QUOTE_PAIRS = {"「": "」", "『": "』", "“": "”", "（": "）", "【": "】", "《": "》"}
SENTENCE_END_ABBREVIATION_EXCEPTIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.",
    "a.m.", "p.m.", "e.g.", "i.e.", "u.s.", "u.k.",
}
SENTENCE_END_ABBREVIATION_PREFIXES = {
    abbreviation[: index + 1]
    for abbreviation in SENTENCE_END_ABBREVIATION_EXCEPTIONS
    for index, ch in enumerate(abbreviation[:-1])
    if ch == "."
}
_DOTTED_INITIALISM = re.compile(r"(?<![A-Za-z0-9_.])(?:[A-Za-z]\.){2,}$")
_INITIALISM_PREFIX = re.compile(r"(?<![A-Za-z0-9_.])[A-Za-z]\.$")
_INITIALISM_CONTINUATION = re.compile(r"^[A-Za-z](?:\.|$)")


def text_ends_with_numeric_period(text: str) -> bool:
    value = str(text or "").rstrip()
    return len(value) >= 2 and value.endswith(".") and value[-2].isdigit()


def is_sentence_ender_at(value: str, index: int) -> bool:
    ch = value[index]
    if ch == "…":                      # 省略号=说话人拖尾，不是句末
        return False
    if ch == ".":
        prev_ch = value[index - 1] if index > 0 else ""
        next_index = index + 1
        while next_index < len(value) and value[next_index].isspace():
            next_index += 1
        next_ch = value[next_index] if next_index < len(value) else ""
        if prev_ch == "." or next_ch == ".":
            return False               # ASCII 省略号 ".." / "..."
        if text_ends_with_numeric_period(value[: index + 1]) and next_ch.isdigit():
            return False               # 小数点
        prefix = value[: index + 1]
        if _DOTTED_INITIALISM.search(prefix):
            return False               # S.N.S. 式缩写
        if _INITIALISM_PREFIX.search(prefix) and _INITIALISM_CONTINUATION.match(value[index + 1:]):
            return False               # "a." + "m." 分批到达
    return ch in SENTENCE_END_CHARS


def text_ends_with_ellipsis(text: str) -> bool:
    value = str(text or "").rstrip()
    while value and value[-1] in CLOSING_QUOTE_CHARS:
        value = value[:-1].rstrip()
    return value.endswith("…") or value.endswith("..")


def text_has_unclosed_quote(text: str) -> bool:
    value = str(text or "")
    for opener, closer in QUOTE_PAIRS.items():
        if value.count(opener) > value.count(closer):
            return True
    return False


def text_ends_with_abbreviation_segment(text: str, segment: str) -> bool:
    value = str(text or "").rstrip().casefold()
    if not value.endswith(segment):
        return False
    start = len(value) - len(segment)
    return start == 0 or not value[start - 1].isalpha()


def text_ends_with_abbreviation_exception(text: str) -> bool:
    return bool(_DOTTED_INITIALISM.search(str(text or "").rstrip())) or any(
        text_ends_with_abbreviation_segment(text, abbreviation)
        for abbreviation in SENTENCE_END_ABBREVIATION_EXCEPTIONS
    )


def text_ends_with_abbreviation_prefix(text: str) -> bool:
    return bool(_INITIALISM_PREFIX.search(str(text or "").rstrip())) or any(
        text_ends_with_abbreviation_segment(text, prefix)
        for prefix in SENTENCE_END_ABBREVIATION_PREFIXES
    )


def text_continues_abbreviation(previous_context: str, next_text: str) -> bool:
    if (
        _INITIALISM_PREFIX.search(str(previous_context or ""))
        or _DOTTED_INITIALISM.search(str(previous_context or ""))
    ) and _INITIALISM_CONTINUATION.match(str(next_text or "")):
        return True
    combined = f"{previous_context or ''}{next_text or ''}"
    return (
        text_ends_with_abbreviation_exception(combined)
        or text_ends_with_abbreviation_prefix(combined)
    )


def has_sentence_ending_punctuation(text: str) -> bool:
    value = (text or "").strip()
    if not value:
        return False
    while value and value[-1] in CLOSING_QUOTE_CHARS:
        value = value[:-1].rstrip()
    if not value:
        return False
    for index in range(len(value) - 1, -1, -1):
        if value[index] in SENTENCE_END_CHARS:
            return is_sentence_ender_at(value, index)
        if not value[index].isspace():
            return False
    return False


def is_sentence_ending_punctuation(text: str) -> bool:
    """整句是否以句末标点收尾（缩写例外会检查；流式碎片勿用，用上面那个）。"""
    value = (text or "").strip()
    while value and value[-1] in CLOSING_QUOTE_CHARS:
        value = value[:-1].rstrip()
    if not value:
        return False
    if text_ends_with_abbreviation_exception(value) or text_ends_with_abbreviation_prefix(value):
        return False
    return has_sentence_ending_punctuation(value)


def split_text_at_sentence_boundaries(text: str) -> list:
    """按句界切分且逐字保留：pieces 原样拼回 == 原文。未闭合引号内不切。"""
    value = text or ""
    if not value:
        return []
    segments: list = []
    quote_depth = {opener: 0 for opener in QUOTE_PAIRS}
    closer_to_opener = {closer: opener for opener, closer in QUOTE_PAIRS.items()}
    start = 0
    length = len(value)
    i = 0
    while i < length:
        ch = value[i]
        if ch in quote_depth:
            quote_depth[ch] += 1
            i += 1
            continue
        if ch in closer_to_opener:
            opener = closer_to_opener[ch]
            quote_depth[opener] = max(0, quote_depth[opener] - 1)
            # fall through: 闭引号可能正好跟在句末标点后
        if ch not in SENTENCE_END_CHARS or not is_sentence_ender_at(value, i):
            i += 1
            continue
        if any(quote_depth.values()):
            i += 1
            continue
        if i + 1 < length and value[i + 1] in SENTENCE_END_CHARS:
            i += 1
            continue
        end = i + 1
        while end < length and value[end] in CLOSING_QUOTE_CHARS:
            end += 1
        segment = value[start:end]
        if text_ends_with_abbreviation_exception(segment) or (
            text_ends_with_abbreviation_prefix(segment)
            and (
                not _INITIALISM_PREFIX.search(segment)
                or end == length
                or text_continues_abbreviation(segment, value[end:])
            )
        ):
            i += 1
            continue
        segments.append(segment)
        start = end
        i = end
    if start < length:
        segments.append(value[start:])
    return segments


def split_into_sentence_lines(text: str) -> list:
    return [seg for seg in (p.strip() for p in split_text_at_sentence_boundaries(text)) if seg]


# ─────────────────────────── LaB-2 边界检测（semantic_boundary.py） ───────────────────────────

@dataclass(frozen=True)
class BoundaryCommit:
    prefix: str
    suffix: str
    boundary_index: int
    agreement_count: int


def _nonspace_length(text: str) -> int:
    return sum(1 for char in text if not char.isspace())


def _lexical(text: str) -> str:
    """只留词干字符：NFKC、casefold、去掉空白与标点。"""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        char for char in normalized
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def _sentence_boundary_indices(text: str) -> tuple:
    """返回**非结尾**的安全句界索引（结尾处没有右上下文，故意不算）。"""
    pieces = split_text_at_sentence_boundaries(text)
    if len(pieces) < 2:
        return ()
    indices: list = []
    offset = 0
    for piece in pieces[:-1]:
        offset += len(piece)
        indices.append(offset)
    return tuple(indices)


class LocalAgreementBoundaryDetector:
    """连续假设间稳定句前缀检测（默认 agreement_count=2 即 LocalAgreement-2）。

    提交后闩锁（latched），必须 reset() 才继续——防止同一前缀被重复提交。
    prefer_latest=True 取最远的稳定边界（一次裁掉多个完成句）。
    lexical_agreement=True 用词干比较前缀：句内逗号/句号修订不再打断一致性，
    但边界本身在每次假设里都必须是句末，提交文本永远取最新假设的精确前缀。
    """

    def __init__(self, *, agreement_count: int = 2,
                 min_prefix_nonspace_chars: int = 1,
                 min_right_context_nonspace_chars: int = 1,
                 require_safe_replay_evidence: bool = False,
                 prefer_latest: bool = False,
                 lexical_agreement: bool = False) -> None:
        if agreement_count < 2:
            raise ValueError("agreement_count must be at least 2")
        self.agreement_count = int(agreement_count)
        self.min_prefix_nonspace_chars = int(min_prefix_nonspace_chars)
        self.min_right_context_nonspace_chars = int(min_right_context_nonspace_chars)
        self.require_safe_replay_evidence = bool(require_safe_replay_evidence)
        self.prefer_latest = bool(prefer_latest)
        self.lexical_agreement = bool(lexical_agreement)
        self._hypotheses: deque = deque(maxlen=self.agreement_count)
        self._latched = False
        self._has_provisional_boundary = False

    @property
    def latched(self) -> bool:
        return self._latched

    @property
    def has_provisional_boundary(self) -> bool:
        """最新假设里是否已有可用句界（调度器据此加密确认扫描）。"""
        return self._has_provisional_boundary

    def reset(self) -> None:
        self._hypotheses.clear()
        self._latched = False
        self._has_provisional_boundary = False

    def observe(self, hypothesis) -> BoundaryCommit | None:
        if self._latched:
            return None
        text = str(hypothesis or "")
        self._hypotheses.append(text)
        newest_boundaries = _sentence_boundary_indices(text)
        self._has_provisional_boundary = any(
            _nonspace_length(text[:index]) >= self.min_prefix_nonspace_chars
            and (
                not self.require_safe_replay_evidence
                or has_safe_replay_evidence(text[:index])
            )
            and _nonspace_length(text[index:]) >= self.min_right_context_nonspace_chars
            for index in newest_boundaries
        )
        if len(self._hypotheses) < self.agreement_count:
            return None

        hypotheses = tuple(self._hypotheses)
        newest = hypotheses[-1]
        boundaries_by_hypothesis = {
            value: frozenset(_sentence_boundary_indices(value)) for value in hypotheses
        }
        lexical_boundaries = (
            {
                value: {_lexical(value[:index]): index
                        for index in boundaries_by_hypothesis[value]}
                for value in hypotheses
            }
            if self.lexical_agreement else {}
        )

        candidates = _sentence_boundary_indices(newest)
        if self.prefer_latest:
            candidates = tuple(reversed(candidates))
        for boundary_index in candidates:
            prefix = newest[:boundary_index]
            if _nonspace_length(prefix) < self.min_prefix_nonspace_chars:
                continue
            if (self.require_safe_replay_evidence
                    and not has_safe_replay_evidence(prefix)):
                continue
            stable = True
            lexical_prefix = _lexical(prefix) if self.lexical_agreement else ""
            for value in hypotheses:
                if self.lexical_agreement:
                    index = lexical_boundaries[value].get(lexical_prefix)
                    if index is None:
                        stable = False
                        break
                else:
                    index = boundary_index
                    if index not in boundaries_by_hypothesis[value]:
                        stable = False
                        break
                    if value[:index] != prefix:
                        stable = False
                        break
                if _nonspace_length(value[index:]) < self.min_right_context_nonspace_chars:
                    stable = False
                    break
            if not stable:
                continue
            self._latched = True
            self._has_provisional_boundary = False
            return BoundaryCommit(prefix=prefix, suffix=newest[boundary_index:],
                                  boundary_index=boundary_index,
                                  agreement_count=self.agreement_count)
        return None


# ─────────────────────────── 已提交前缀剥离（词法对齐） ───────────────────────────

def _is_cjk_like(char: str) -> bool:
    cp = ord(char)
    return (0x3400 <= cp <= 0x4DBF or 0x4E00 <= cp <= 0x9FFF
            or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x2FA1F
            or 0x3040 <= cp <= 0x30FF or 0x1100 <= cp <= 0x11FF
            or 0x3130 <= cp <= 0x318F or 0xA960 <= cp <= 0xA97F
            or 0xAC00 <= cp <= 0xD7AF or 0xD7B0 <= cp <= 0xD7FF)


def _is_spaced_word_core(char: str) -> bool:
    return bool(char) and (char.isalnum() or char == "_") and not _is_cjk_like(char)


def _is_combining_mark(char: str) -> bool:
    return bool(char) and unicodedata.category(char).startswith("M")


def _is_spaced_word_char(char: str) -> bool:
    return _is_spaced_word_core(char) or _is_combining_mark(char) or char in "'\u2019"


def _word_token_count(value: str) -> int:
    count = 0
    in_word = False
    for index, char in enumerate(value):
        if _is_spaced_word_core(char):
            if not in_word:
                count += 1
            in_word = True
            continue
        if _is_combining_mark(char) and in_word:
            continue
        if (char in "'\u2019" and in_word and index + 1 < len(value)
                and _is_spaced_word_core(value[index + 1])):
            continue
        in_word = False
    return count


def _overlap_has_enough_evidence(overlap: str, *, min_overlap_chars: int,
                                 min_cjk_chars: int, min_word_tokens: int) -> bool:
    visible = "".join(char for char in overlap if not char.isspace())
    if len(visible) < min_overlap_chars:
        return False
    if not any(char.isalnum() for char in visible):
        return False
    if sum(1 for char in overlap if _is_cjk_like(char)) >= min_cjk_chars:
        return True
    return _word_token_count(overlap) >= min_word_tokens


def has_safe_replay_evidence(text, *, min_overlap_chars: int = 4,
                             min_cjk_chars: int = 4, min_word_tokens: int = 2) -> bool:
    return _overlap_has_enough_evidence(str(text or ""),
                                        min_overlap_chars=min_overlap_chars,
                                        min_cjk_chars=min_cjk_chars,
                                        min_word_tokens=min_word_tokens)


def _lexical_with_offsets(value: str):
    """词干字符 + 每个词干字符在原文中的结束偏移（exclusive）。"""
    lexical: list = []
    offsets: list = []
    for index, original in enumerate(value):
        normalized = unicodedata.normalize("NFKC", original).casefold()
        for char in normalized:
            if char.isspace() or unicodedata.category(char).startswith("P"):
                continue
            lexical.append(char)
            offsets.append(index + 1)
    return "".join(lexical), offsets


def strip_committed_prefix(committed_text, hypothesis, *, min_match_ratio: float = 0.6,
                           min_block_chars: int = 3, sentence_end_fallback: bool = False):
    """返回 hypothesis 中「已提交前缀之后」的剩余文本。

    文本级提交后音频仍在窗口里，后续假设会先重认出已提交部分（可能带修订，
    裁剪后还可能丢掉被切口碾过的头几个词）。匹配是词法级的：只有 ≥min_block_chars
    的连续块算数、且只在假设开头附近找，长新句里零散的相同字母不会冒充已提交文本。

    必须找到已提交文本的**结尾**（最后一个实体块要够到它附近）；开头缺失或被
    改写可以容忍，只要一半以上、且从第一个块起 min_match_ratio 比例被匹配。
    切口落在西文单词内部时移到词尾，切口后的分隔符丢弃。

    返回 None = 假设里找不到已提交结尾（不可信）；"" = 还没有新增内容。
    """
    committed = str(committed_text or "")
    text = str(hypothesis or "")
    left, _left_offsets = _lexical_with_offsets(committed)
    if not left:
        return text
    right, right_offsets = _lexical_with_offsets(text)
    if not right:
        return ""

    if right.startswith(left):
        end = len(left)
    elif left.startswith(right):
        return ""
    else:
        region = right[: len(left) + max(12, len(left) // 2)]
        minimum = min(min_block_chars, len(left))
        blocks = [b for b in SequenceMatcher(None, left, region,
                                             autojunk=False).get_matching_blocks()
                  if b.size >= minimum]
        end = _aligned_committed_end(left, region, right, blocks, min_match_ratio)
        if end is not None and blocks:
            end = _revised_tail_end(text, right_offsets, blocks[-1].b + blocks[-1].size, end)
        if end is None and sentence_end_fallback:
            end = _matching_sentence_end(text, right_offsets, len(left))
        if end is None:
            return None

    if end >= len(right):
        return ""
    cut = right_offsets[end - 1]
    while (cut < len(text) and _is_spaced_word_char(text[cut - 1])
           and _is_spaced_word_char(text[cut])):
        cut += 1
    while cut < len(text) and (text[cut].isspace()
                               or unicodedata.category(text[cut]).startswith("P")):
        cut += 1
    return text[cut:]


def _revised_tail_end(text: str, offsets: list, matched_end: int, end: int) -> int:
    for index in range(min(end, len(offsets)), matched_end - 1, -1):
        if index <= 0:
            break
        cut = offsets[index - 1]
        if cut < len(text) and (text[cut].isspace()
                                or unicodedata.category(text[cut]).startswith("P")):
            return index
    return end


def _aligned_committed_end(left, region, right, blocks, min_match_ratio):
    if not blocks:
        return None
    last = blocks[-1]
    tail_gap = len(left) - (last.a + last.size)
    if last.b + last.size >= len(right) and tail_gap > 0:
        return len(right)              # 假设停在已提交文本内部：还没有新内容
    anchor = 3 if any(_is_cjk_like(c) for c in left[last.a:last.a + last.size]) else 5
    if tail_gap > max(3, len(left) // 5) or last.size < min(anchor, len(left)):
        return None
    covered = len(left) - blocks[0].a
    matched = sum(block.size for block in blocks)
    if matched < max(min(len(left), 6), 0.5 * len(left), min_match_ratio * covered):
        return None
    return min(len(right), last.b + last.size + tail_gap)


def _matching_sentence_end(text: str, offsets: list, length: int):
    tolerance = max(2, round(length * 0.3))
    best = None
    position = 0
    for piece in split_text_at_sentence_boundaries(text)[:-1]:
        position += len(piece)
        index = sum(1 for offset in offsets if offset <= position)
        distance = abs(index - length)
        if 0 < index and distance <= tolerance and (best is None or distance < best[0]):
            best = (distance, index)
    return None if best is None else best[1]


__all__ = [
    "BoundaryCommit", "LocalAgreementBoundaryDetector",
    "split_text_at_sentence_boundaries", "split_into_sentence_lines",
    "is_sentence_ending_punctuation", "has_sentence_ending_punctuation",
    "strip_committed_prefix", "has_safe_replay_evidence",
]
