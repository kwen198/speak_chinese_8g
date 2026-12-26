# -*- coding: utf-8 -*-
"""llama.cpp TTS Provider（快速同传档，非克隆）：Kokoro-82M on llama-server。

选型记录（2026-07-22，客观探测证据 output\\_audio8_eval\\kokoro_probe.json）
--------------------------------------------------------------------------
* VoxCPM-0.5B 社区 GGUF = 死路：LM 架构 minicpm4 在 b13171 与 llama.cpp master
  均不支持；官方 VoxCPM2（2B）需 ~4.5GB 显存，与 ASR+MT 三常驻叠加超 8GB 红线。
* ZONOS3-Mini：中文好但显存增量 ~4.2GB，红线禁止共驻。
* Chatterbox 多语版：llama-server 不支持其 CFG 双序列。
* **Kokoro-82M（选定）**：b13171 llama.dll 原生支持；62MB+208MB 模型，
  实测显存增量 ~1.5GB（三常驻+本档峰值 6268MiB < 7200 红线）；
  自带中文音色（zf_xiaobei/zm_yunxi…）；llama-server 原生 speed 语速参数
  （实测 1.3x → 时长比 1.24x，无需 ffmpeg atempo）；18 字句合成 0.7–1.3s。

中文音素化（b13171 无 raw_prompt 开关也验证可行）
------------------------------------------------
kokoro 的输入是音素而非汉字；本机 b13171 直接喂音素串**不会被英文 G2P 模板
破坏**（实测 ASR 回环可懂度 1.0）。音素化流水线：
    cn2an 数字归一化（2026→二零二六，50%→百分之五十）
  → misaki[zh] ZHG2P（汉字→kokoro 音素符号，带声调，保留标点做停顿）
首次调用有 ~0.7s jieba 词典加载，start() 里预热掉。
限制：ASCII 字母（GPT、1.7B 的 B）会被剔除——kokoro 中文词表外；MT 输出
以中文为主，影响可忽略（证据 kokoro_probe.json::phonemes_num_case）。

纯英文文本（无 CJK）不音素化，直接走 server 的英文 G2P 模板（en_raw_af 实测正常）。

显存红线：vram_gb=1.6（实测 1.5 上浮），与其他 GPU TTS 互斥单驻留
（engine._ensure_tts(prefer=…) 保证）。失败语义：server 拉不起来 →
ProviderUnavailable；单句 HTTP 失败 → ProviderError（TTSChain 顺位降级）。

配置 `tts.llama_tts.{exe,url,model,mmproj,ctx,ngl,voice,speed,timeout,
startup_timeout,clause_max_len,first_clause_max_len,phonemize_zh}`。
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import subprocess
import time
import wave
from typing import AsyncIterator, Optional

from .base import AudioChunk, ProviderError, ProviderUnavailable, TTSProvider
from .tts_audio8 import _clauses, _first_slice

logger = logging.getLogger(__name__)

DEFAULT_TTS_URL = "http://127.0.0.1:8083"
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


# ---------------------------------------------------------- 中文归一化 + 音素化
def zh_normalize(text: str) -> str:
    """数字→中文读法（cn2an）；剔除 kokoro 中文词表外的 ASCII 字母/符号。"""
    import cn2an
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%",
               lambda m: "百分之" + cn2an.an2cn(m.group(1), "low"), text)
    t = cn2an.transform(t, "an2cn")
    t = re.sub(r"[^\u4e00-\u9fff，。！？；、：…,.!?;: ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


class LLamaServerTTS(TTSProvider):
    """llama-server /v1/audio/speech：常驻 GGUF TTS（Kokoro-82M 中文快速档）。"""

    name = "llama_tts"
    kind = "tts"
    supports_clone = False
    supports_style = False
    vram_gb = 1.6                 # 实测 +1.5GB（62MB 模型+208MB mmproj+KV/缓冲）
    min_bytes = 4096

    def __init__(self, exe: str = "", model: str = "", mmproj: str = "",
                 base_url: str = DEFAULT_TTS_URL, ctx: int = 2048,
                 ngl: int = 99, voice: str = "zf_xiaobei", speed: float = 1.0,
                 timeout: float = 60.0, startup_timeout: float = 180.0,
                 clause_max_len: int = 40, first_clause_max_len: int = 12,
                 phonemize_zh: bool = True, log_path: str = ""):
        self.exe = exe
        self.model = model
        self.mmproj = mmproj
        self.base = (base_url or DEFAULT_TTS_URL).rstrip("/")
        self.ctx = int(ctx)
        self.ngl = int(ngl)
        self.voice = (voice or "zf_xiaobei").strip()
        self.speed = float(speed or 1.0)
        self.timeout = float(timeout)
        self.startup_timeout = float(startup_timeout)
        self.clause_max_len = max(12, int(clause_max_len))
        self.first_clause_max_len = max(0, int(first_clause_max_len))
        self.phonemize_zh = bool(phonemize_zh)
        self.log_path = log_path
        self._proc: Optional[subprocess.Popen] = None   # 本实例拉起的 server
        self._g2p = None                                # misaki ZHG2P（惰性单例）
        self.stats = {"calls": 0, "chunks": 0, "http_ms": 0, "g2p_ms": 0,
                      "first_chunk_ms": None}

    # -------------------------------------------------- 音素化
    def _phonemize_sync(self, text: str) -> str:
        if self._g2p is None:
            from misaki import zh
            self._g2p = zh.ZHG2P()
        return self._g2p(zh_normalize(text))

    async def phonemize(self, text: str) -> str:
        """含 CJK 且开启 phonemize_zh → misaki 音素；否则原样（英文走 server G2P）。"""
        if not (self.phonemize_zh and _CJK_RE.search(text)):
            return text
        t0 = time.time()
        out = await asyncio.to_thread(self._phonemize_sync, text)
        self.stats["g2p_ms"] += int((time.time() - t0) * 1000)
        return out

    # -------------------------------------------------- 健康与拉起
    async def health(self) -> bool:
        import httpx
        try:
            async with httpx.AsyncClient(timeout=3.0) as c:
                r = await c.get(f"{self.base}/health")
            return r.status_code == 200
        except Exception:                                   # noqa: BLE001
            return False

    async def start(self) -> None:
        if not await self.health():
            if not (self.exe and os.path.isfile(self.exe)
                    and self.model and os.path.isfile(self.model)):
                raise ProviderUnavailable(
                    f"llama_tts 依赖缺失: exe={self.exe} model={self.model}")
            port = self.base.rsplit(":", 1)[-1].split("/")[0] or "8083"
            args = [self.exe, "-m", self.model, "-c", str(self.ctx),
                    "--port", port, "-ngl", str(self.ngl),
                    "--no-webui", "--host", "127.0.0.1"]
            if self.mmproj and os.path.isfile(self.mmproj):
                args += ["--mmproj", self.mmproj]
            log_path = self.log_path or os.path.join("logs", f"llama_tts_{port}.log")
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
            lf = open(log_path, "ab")
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            self._proc = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT,
                                          creationflags=flags, close_fds=True)
            deadline = time.time() + self.startup_timeout
            ok = False
            while time.time() < deadline:
                await asyncio.sleep(1.5)
                if await self.health():
                    ok = True
                    break
            if not ok:
                raise ProviderUnavailable(
                    f"llama TTS 拉起超时（{self.startup_timeout:.0f}s）: {self.base}，"
                    f"详见 {log_path}")
            logger.info("llama TTS 就绪: %s", self.base)
        # 预热音素化（首次 ~0.7s jieba 词典加载，不能落在首句上）
        if self.phonemize_zh:
            try:
                await self.phonemize("预热。")
            except Exception as e:                          # noqa: BLE001
                logger.warning("llama_tts 音素化预热失败（misaki 未装?）: %s", e)

    async def aclose(self) -> None:
        """卸载 = 终止本实例拉起的 server（释放 ~1.5GB 显存，预设切换用）。
        手动起的 server 不归本进程管，只提示。"""
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5.0)
            except Exception:                               # noqa: BLE001
                try:
                    self._proc.kill()
                except Exception:                           # noqa: BLE001
                    pass
            self._proc = None
            logger.info("llama TTS server 已终止（显存已释放）")
        elif await self.health():
            logger.warning("llama TTS server 是外部启动的，未自动终止；"
                           "如需释放显存请手动关闭端口 %s 进程", self.base)

    # -------------------------------------------------- 合成
    async def synthesize(self, text: str, reference_audio: str = "",
                         style_tags: Optional[list[str]] = None,
                         prosody: Optional[dict] = None
                         ) -> AsyncIterator[AudioChunk]:
        if not text.strip():
            return
        prosody = prosody or {}
        out_dir = prosody.get("out_dir") or os.getcwd()
        os.makedirs(out_dir, exist_ok=True)
        chunks = _clauses(text, self.clause_max_len) or [text.strip()]
        fcl = self.first_clause_max_len
        if fcl and chunks and len(chunks[0]) > fcl:
            head = _first_slice(chunks[0], fcl)
            rest = chunks[0][len(head):].strip()
            chunks = ([head] + (_clauses(rest, self.clause_max_len) if rest else [])
                      + chunks[1:])
        t_start = time.time()
        import httpx
        for i, clause in enumerate(chunks):
            spoken = await self.phonemize(clause)
            payload: dict = {"model": "tts", "input": spoken,
                             "voice": self.voice, "response_format": "wav"}
            if abs(self.speed - 1.0) >= 0.05:
                payload["speed"] = self.speed   # kokoro 原生语速（探测实测生效）
            t0 = time.time()
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as c:
                    r = await c.post(f"{self.base}/v1/audio/speech", json=payload)
            except Exception as e:                          # noqa: BLE001
                raise ProviderError(f"llama_tts 请求失败: {type(e).__name__}: {e}")
            if r.status_code != 200:
                raise ProviderError(
                    f"llama_tts HTTP {r.status_code}: {r.text[-200:]}")
            data = r.content
            if len(data) < self.min_bytes:
                raise ProviderError(f"llama_tts 产出仅 {len(data)} 字节，视为失败")
            path = os.path.join(out_dir,
                                f"llama_tts_{int(time.time() * 1000)}_{i}.wav")
            with open(path, "wb") as f:
                f.write(data)
            try:
                with wave.open(path, "rb") as w:
                    sr = int(w.getframerate())
            except Exception:                               # noqa: BLE001
                sr = 24000
            self.stats["calls"] += 1
            self.stats["chunks"] += 1
            self.stats["http_ms"] += int((time.time() - t0) * 1000)
            if self.stats["first_chunk_ms"] is None:
                self.stats["first_chunk_ms"] = int((time.time() - t_start) * 1000)
            yield AudioChunk(path=path, mime="audio/wav", provider=self.name,
                             sample_rate=sr,
                             elapsed_ms=int((time.time() - t0) * 1000))

    def status(self) -> dict:
        n = max(1, self.stats["chunks"])
        return {**self.stats, "url": self.base, "voice": self.voice,
                "avg_http_ms": round(self.stats["http_ms"] / n, 1),
                "speed": self.speed}
