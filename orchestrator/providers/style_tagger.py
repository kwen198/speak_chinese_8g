# -*- coding: utf-8 -*-
"""语气标签（StyleTagger）：封闭标签集 + 规则层，可选小模型层。

设计约束（来自验收要求）
------------------------
* 标签必须是**封闭集合**，不允许自由文本 —— 否则 TTS 无法映射、无法静默降级。
* 无法映射的标签必须**静默降级为 neutral 或丢弃**，绝不阻断合成。
* 不需要大模型：先用规则吃满（标点/语速/停顿/能量/关键词），
  小模型层（本机 llama-server 上的 0.6B 级模型）只是可选增强。

本机事实：Qwen3-ASR 后端**不返回词级时间戳**（asr_client 返回纯文本），
因此 tag() 收到的 word_timestamps 常为空；此时语速用字符数 WPM 估算，
见 orchestrator/wpm.py（该估算已标注"需实测校准"，不当精确值用）。
"""
from __future__ import annotations

import re
from typing import Optional

from .base import AudioFeatures, StyleTagger, TagResult

# ---------------------------------------------------------------- 封闭标签集
BASIC_STYLES = ["neutral", "happy", "sad", "angry", "serious", "surprised", "concerned"]
PARALINGUISTIC = ["laugh", "breath", "sigh"]
PROSODY = ["emphasis", "slow", "fast", "soft", "loud"]

ALL_TAGS = BASIC_STYLES + PARALINGUISTIC + PROSODY
# 精简集（直播场景每 30–60s 重锚定用）
COMPACT_TAGS = ["neutral", "happy", "serious", "concerned",
                "emphasis", "slow", "fast", "loud", "soft"]

# 关键词 → 标签（顺序即优先级，命中即累加）
KEYWORD_RULES: list[tuple[str, list[str]]] = [
    (r"哈哈|嘿嘿|笑死|233|😂", ["laugh", "happy"]),
    (r"唉|哎…|算了|没办法|可惜", ["sigh", "sad"]),
    (r"抱歉|遗憾|不幸|坏了|糟糕", ["sad"]),
    (r"恭喜|太好了|真棒|谢谢|感谢|欢迎", ["happy"]),
    (r"居然|竟然|过分|离谱|凭什么|气死", ["angry"]),
    (r"必须|务必|严禁|注意|警告|切记|不得", ["serious", "emphasis"]),
    (r"风险|担心|建议|可能有问题|隐患", ["concerned"]),
    (r"突然|没想到|居然会|天哪|真的假的", ["surprised"]),
    (r"关键|重点|务必注意|一定要|千万", ["emphasis"]),
    (r"嗯|那个|这个嘛|呃", ["breath"]),
]

# 各 TTS Provider 的标签消费能力与映射表
#   rate/volume/pitch 为相对增量；None 表示该 provider 不支持该维度
PROVIDER_STYLE_MAP: dict[str, dict] = {
    # 本地克隆：Base 模型不吃风格标签 → 仅保留速度/音量后处理，标签静默忽略
    "qwen3_tts": {
        "style_capable": False,
        "tags": {t: {} for t in ALL_TAGS},
    },
    # Edge TTS：能消费 rate/volume/pitch；不支持 SSML style（edge-tts 7.x 只收纯文本）
    "edge_tts": {
        "style_capable": True,
        "tags": {
            "happy":     {"rate": "+6%",  "pitch": "+18Hz", "volume": "+0%"},
            "sad":       {"rate": "-8%",  "pitch": "-12Hz", "volume": "-8%"},
            "angry":     {"rate": "+10%", "pitch": "+6Hz",  "volume": "+10%"},
            "serious":   {"rate": "-4%",  "pitch": "-4Hz",  "volume": "+0%"},
            "surprised": {"rate": "+12%", "pitch": "+24Hz", "volume": "+6%"},
            "concerned": {"rate": "-6%",  "pitch": "-2Hz",  "volume": "-4%"},
            "emphasis":  {"volume": "+8%"},
            "slow":      {"rate": "-12%"},
            "fast":      {"rate": "+12%"},
            "soft":      {"volume": "-14%"},
            "loud":      {"volume": "+16%"},
            "laugh":     {"rate": "+4%"},
            "sigh":      {"rate": "-6%",  "volume": "-10%"},
        },
    },
    # pyttsx3：只有 rate/volume，pitch 不可用
    "pyttsx3": {
        "style_capable": True,
        "tags": {
            "happy":     {"rate_mult": 1.06, "volume_mult": 1.0},
            "sad":       {"rate_mult": 0.90, "volume_mult": 0.85},
            "angry":     {"rate_mult": 1.10, "volume_mult": 1.15},
            "serious":   {"rate_mult": 0.96, "volume_mult": 1.0},
            "surprised": {"rate_mult": 1.12, "volume_mult": 1.05},
            "concerned": {"rate_mult": 0.94, "volume_mult": 0.9},
            "emphasis":  {"volume_mult": 1.12},
            "slow":      {"rate_mult": 0.88},
            "fast":      {"rate_mult": 1.12},
            "soft":      {"volume_mult": 0.8},
            "loud":      {"volume_mult": 1.2},
            "sigh":      {"rate_mult": 0.94, "volume_mult": 0.85},
        },
    },
    # 云端对话式 TTS：原生 style 字段，直接透传标签（不做本地映射）
    "cloud_tts": {
        "style_capable": True,
        "tags": {t: {"style": t} for t in ALL_TAGS},
    },
}


def map_tags_to_params(provider: str, tags: list[str],
                       base_rate_percent: float = 0.0) -> dict:
    """把标签映射成该 provider 的具体参数。未知标签/不支持维度 → 静默跳过。"""
    spec = PROVIDER_STYLE_MAP.get(provider, PROVIDER_STYLE_MAP["cloud_tts"])
    table = spec["tags"]

    edge_rate = base_rate_percent
    edge_volume = 0.0
    edge_pitch = 0.0
    rate_mult = 1.0
    volume_mult = 1.0
    cloud_styles: list[str] = []
    applied: list[str] = []

    for t in tags:
        if t not in table or not table[t]:
            continue
        m = table[t]
        applied.append(t)
        if "rate" in m:
            edge_rate += float(str(m["rate"]).rstrip("%"))
        if "volume" in m:
            edge_volume += float(str(m["volume"]).rstrip("%"))
        if "pitch" in m:
            edge_pitch += float(str(m["pitch"]).rstrip("Hz"))
        if "rate_mult" in m:
            rate_mult *= float(m["rate_mult"])
        if "volume_mult" in m:
            volume_mult *= float(m["volume_mult"])
        if "style" in m:
            cloud_styles.append(str(m["style"]))

    out = {
        "applied_tags": applied,
        "ignored_tags": [t for t in tags if t not in applied],
        "style_capable": bool(spec["style_capable"]),
        "rate_mult": round(rate_mult, 3),
        "volume_mult": round(volume_mult, 3),
    }
    if provider == "edge_tts":
        out["rate"] = f"{edge_rate:+.0f}%"
        out["volume"] = f"{edge_volume:+.0f}%"
        out["pitch"] = f"{edge_pitch:+.0f}Hz"
    if cloud_styles:
        out["style"] = ",".join(cloud_styles)
    return out


# ---------------------------------------------------------------- 规则层


class RuleStyleTagger(StyleTagger):
    """规则 + 统计特征，无模型依赖，单句 <1ms。"""

    name = "rule"

    def __init__(self, enabled_tags: Optional[list[str]] = None,
                 baseline_wpm: float = 165.0, max_tags: int = 3):
        # 注意：不能写成 `enabled_tags or ALL_TAGS` —— 空列表是"明确关闭全部标签"
        # 的合法输入，用 or 会把它误当成"未提供"而回退到全集（冒烟测试抓到过）。
        allowed = ALL_TAGS if enabled_tags is None else enabled_tags
        self.enabled = [t for t in allowed if t in ALL_TAGS]
        self.baseline_wpm = float(baseline_wpm)
        self.max_tags = int(max_tags)

    async def tag(self, text: str,
                  word_timestamps: Optional[list] = None,
                  audio_features: Optional[AudioFeatures] = None) -> TagResult:
        import time
        t0 = time.time()
        tags: list[str] = []
        feats = audio_features or AudioFeatures()

        def add(*items: str) -> None:
            for it in items:
                if it in self.enabled and it not in tags:
                    tags.append(it)

        # 1) 标点与句式
        if re.search(r"[！!]", text):
            add("emphasis")
        if re.search(r"[？?]", text):
            # 短问句偏惊讶，长问句偏关切
            add("surprised" if len(text) <= 12 else "concerned")
        if text.count("。") >= 3:
            add("serious")

        # 2) 关键词
        for pat, items in KEYWORD_RULES:
            if re.search(pat, text):
                add(*items)

        # 3) 语速（局部 WPM 相对基线）
        wpm = feats.wpm
        if wpm and self.baseline_wpm > 0:
            ratio = wpm / self.baseline_wpm
            if ratio >= 1.25:
                add("fast")
            elif ratio <= 0.80:
                add("slow")

        # 4) 停顿与能量
        if feats.pause_ratio >= 0.35:
            add("slow", "serious")
        if feats.rms:
            if feats.rms < 0.02:
                add("soft")
            elif feats.rms > 0.20:
                add("loud")

        # 5) 基础风格兜底
        if not any(t in BASIC_STYLES for t in tags):
            tags.insert(0, "neutral")

        # 基础风格最多 1 个，整体截断
        final: list[str] = []
        style_taken = False
        for t in tags:
            if t in BASIC_STYLES:
                if style_taken:
                    continue
                style_taken = True
            final.append(t)
        final = [t for t in final if t in self.enabled][: self.max_tags]

        return TagResult(tags=final or ["neutral"], provider=self.name,
                         elapsed_ms=int((time.time() - t0) * 1000))


class LLMStyleTagger(StyleTagger):
    """可选小模型层：复用本机 llama-server 的 OpenAI 兼容接口做封闭集分类。

    只允许从封闭集合里选，输出非法 → 视为 neutral（静默降级）。
    """

    name = "llm"

    def __init__(self, base_url: str, model: str = "local",
                 enabled_tags: Optional[list[str]] = None,
                 baseline_wpm: float = 165.0, timeout: float = 20.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.enabled = [t for t in (enabled_tags or ALL_TAGS) if t in ALL_TAGS]
        self.baseline_wpm = baseline_wpm
        self.timeout = timeout
        self._fallback = RuleStyleTagger(enabled_tags, baseline_wpm)

    async def tag(self, text: str, word_timestamps=None,
                  audio_features=None) -> TagResult:
        import time
        t0 = time.time()
        try:
            import httpx
            sys_prompt = (
                "你是韵律标注器。从下列封闭标签集中挑选 1-3 个最贴切的标签，"
                "用英文逗号分隔，不要输出任何其它文字。\n可用标签："
                + ", ".join(self.enabled))
            async with httpx.AsyncClient(timeout=self.timeout) as c:
                r = await c.post(f"{self.base_url}/chat/completions", json={
                    "model": self.model,
                    "messages": [{"role": "system", "content": sys_prompt},
                                 {"role": "user", "content": text[:400]}],
                    "temperature": 0.1, "max_tokens": 32,
                })
                r.raise_for_status()
                raw = r.json()["choices"][0]["message"]["content"]
            picked = [t.strip() for t in re.split(r"[,，\s]+", raw) if t.strip()]
            valid = [t for t in picked if t in self.enabled][:3]
            if not valid:
                raise ValueError(f"模型输出无合法标签: {raw[:80]}")
            return TagResult(tags=valid, provider=f"{self.name}:{self.model}",
                             elapsed_ms=int((time.time() - t0) * 1000))
        except Exception:
            # 任何失败 → 规则层兜底（绝不阻断合成）
            res = await self._fallback.tag(text, word_timestamps, audio_features)
            res.provider = f"{self.name}:fallback_rule"
            return res
