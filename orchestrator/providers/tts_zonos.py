# -*- coding: utf-8 -*-
"""ZONOS3-Mini 本地 TTS Provider —— 走本机已编译的 llama.cpp `llama-tts.exe`。

为什么这条路能「不编译」
------------------------
AtomicChat/ZONOS3-Mini-GGUF 是给 llama.cpp 的 GGUF（backbone + mmproj），
官方 README 要求自己 build PR #32020。但**随包 bin/llama-cuda 里已经有
支持 `--mmproj / --tts-voice` 的 llama-tts.exe**（1.1.1-dev build 13171），
所以只要权重是「llama.cpp 格式」（AtomicChat 这版，不是 Zyphra 自家 ggml 的 gguf），
可以直接跑，不需要 Rust / CMake。

依赖：
    models/zonos3/ZONOS3-Mini-AD-Q4_K_M.gguf     backbone  0.51GB
    models/zonos3/mmproj-ZONOS3-Mini-F16.gguf    mmproj    0.62GB
    （共约 1.13GB；Q4_K_M 是官方推荐档，中文 CER 1.10%）

限制（来自官方 README）：
* 只支持内置音色（27 个、10 语种），PR 尚未支持 `--tts-speaker-file` 克隆；
* 语言由文本语言决定，无 language 参数；
* 采样率 44.1kHz。
"""
from __future__ import annotations

import logging
import os
import re
import time
from typing import AsyncIterator, Optional

from .base import AudioChunk, ProviderError, ProviderUnavailable, TTSProvider

logger = logging.getLogger(__name__)

# 常用内置音色（zh/en），其余可从 `llama-tts --tts-voice` 的模型列表里扩展
VOICES = {
    "zh": ["Meilin_zh-energetic_F_1", "Haoran_zh-energetic_M_1"],
    "en": ["Savannah_en-American_F_1", "Wyatt_en-American_M_1",
           "Imogen_en-British_F_1", "Rupert_en-British_M_1"],
    "ja": [], "ko": ["Seoyeon_ko_F_1", "Minjun_ko_M_1"],
    "de": ["Liesel_de_F_1", "Wolfgang_de_M_1"],
}
DEFAULT_VOICE = "Meilin_zh-energetic_F_1"


class Zonos3TTS(TTSProvider):
    """通过 llama-tts 子进程合成；VAD/流式由上层负责，这里只出整段音频。"""

    name = "zonos3_tts"
    supports_clone = False          # 当前 PR 不支持 speaker-file 克隆
    supports_style = True           # 模型有 free-style 指令能力（llama-tts 是否透传未验证）
    vram_gb = 2.0                   # 待实测校准

    def __init__(self, exe: str, backbone: str, mmproj: str,
                 voice: str = DEFAULT_VOICE, ngl: int = 99,
                 timeout: float = 180.0, threads: int = 8,
                 extra_args: Optional[list[str]] = None):
        self.exe = exe
        self.backbone = backbone
        self.mmproj = mmproj
        self.voice = voice or DEFAULT_VOICE
        self.ngl = int(ngl)
        self.timeout = float(timeout)
        self.threads = int(threads)
        self.extra_args = extra_args or []
        self._ready = False

    # -------------------------------------------------- 可用性
    def check(self) -> tuple[bool, str]:
        for label, p in (("llama-tts", self.exe), ("backbone", self.backbone),
                         ("mmproj", self.mmproj)):
            if not p or not os.path.isfile(p):
                return False, f"{label} 不存在: {p}"
        return True, "ok"

    async def start(self) -> None:
        ok, msg = self.check()
        if not ok:
            raise ProviderUnavailable(msg)
        self._ready = True

    async def aclose(self) -> None:
        return None

    # -------------------------------------------------- 合成
    def _run_blocking(self, text: str, out_path: str) -> dict:
        import subprocess
        ok, msg = self.check()
        if not ok:
            raise ProviderError(msg)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        if os.path.exists(out_path):
            try:
                os.unlink(out_path)
            except OSError:
                pass
        # 文本规范化：模型按字面读，数字/日期建议先转写（上层可做）；
        # 这里只做最基础的空白压缩，避免 CLI 参数过长/换行问题
        payload = re.sub(r"\s+", " ", text).strip()
        cmd = [self.exe, "-m", self.backbone, "-mm", self.mmproj,
               "-p", payload, "-o", out_path,
               "--tts-voice", self.voice, "-ngl", str(self.ngl),
               "-t", str(self.threads)]
        cmd += [a for a in self.extra_args if a]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=self.timeout, errors="replace")
        except subprocess.TimeoutExpired as e:
            raise ProviderError(f"llama-tts 超时 {self.timeout}s") from e
        except Exception as e:                    # noqa: BLE001
            raise ProviderError(f"llama-tts 调用失败: {e}") from e
        if p.returncode != 0 or not os.path.isfile(out_path):
            tail = (p.stderr or p.stdout or "")[-600:]
            raise ProviderError(f"llama-tts 失败(rc={p.returncode}): {tail}")
        size = os.path.getsize(out_path)
        if size < 2048:
            raise ProviderError(f"llama-tts 产出过小（{size}B）")
        return {"path": out_path, "bytes": size,
                "elapsed_ms": int((time.time() - t0) * 1000)}

    async def synthesize(self, text: str, reference_audio: str = "",
                         style_tags: Optional[list[str]] = None,
                         prosody: Optional[dict] = None) -> AsyncIterator[AudioChunk]:
        import asyncio
        if not text.strip():
            return
        prosody = prosody or {}
        out_dir = prosody.get("out_dir") or os.getcwd()
        out = os.path.join(out_dir, f"zonos_{int(time.time() * 1000)}.wav")
        res = await asyncio.to_thread(self._run_blocking, text, out)
        yield AudioChunk(path=res["path"], mime="audio/wav",
                         provider=self.name, sample_rate=44100,
                         elapsed_ms=res["elapsed_ms"])
