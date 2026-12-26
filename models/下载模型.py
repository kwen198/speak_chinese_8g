# -*- coding: utf-8 -*-
"""模型自动下载（懒人一键）：检查 models/ 缺什么就下载什么，可断点续传。

用法（双击「下载模型.bat」即等价于不带参数运行）：
    python 下载模型.py              下载缺失的必需模型（Hy-MT2 / Qwen3-ASR Q6_K / Audio8）
    python 下载模型.py --check      只检查不下载，列出缺失项
    python 下载模型.py --all        连 Kokoro 快速档一起下（v1 非必需，体积另计）

镜像策略：默认 hf-mirror.com（国内可达），单文件失败自动换 huggingface.co 重试；
每个大文件下载后按 SHA-256 / 字节数核对，不符自动重下一次。
模型清单与《模型下载说明.md》一致；若脚本两个源都下不动，再按说明手动下载放置。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent          # <安装目录>/models
ROOT = HERE.parent
ENDPOINTS = ["https://hf-mirror.com", "https://huggingface.co"]

# (本地相对路径, hf仓库, 仓库内路径, 期望字节数, sha256前16位或空)
FILES = [
    # ── 1) 翻译模型 Hy-MT2（必需，~1.07GB）──
    ("hy-mt2/Hy-MT2-1.8B-StreamRevise-v4-Q4_K_M.gguf",
     "febilly/Hy-MT2-1.8B-StreamRevise-v4-GGUF",
     "Hy-MT2-1.8B-StreamRevise-v4-Q4_K_M.gguf",
     1069288640, "3bc3d83a15e97703"),
    # ── 2) ASR 模型 Qwen3-ASR-1.7B Q6_K（必需，~2.0GB）──
    ("qwen3_asr_q6/Qwen3-ASR-1.7B.Q6_K.gguf",
     "mradermacher/Qwen3-ASR-1.7B-GGUF",
     "Qwen3-ASR-1.7B.Q6_K.gguf",
     1673003488, "534b653ee0074264"),
    ("qwen3_asr_q6/Qwen3-ASR-1.7B.mmproj-Q8_0.gguf",
     "mradermacher/Qwen3-ASR-1.7B-GGUF",
     "Qwen3-ASR-1.7B.mmproj-Q8_0.gguf",
     355709472, "780b5b48dfbc23c2"),
]

# ── 3) Audio8 克隆 TTS（必需，整仓小文件+两个大文件）──
AUDIO8_REPO = "Edge0/Audio8-TTS-Preview-0.1b"
AUDIO8_FILES = [
    ("model.safetensors", 339605208, ""),
    ("codec.pth", 1349857559, ""),
    ("config.json", 2651, ""),
    ("tokenizer.json", 5852397, ""),
    ("tokenizer_config.json", 848277, ""),
    ("special_tokens_map.json", 7458, ""),
    ("processing_arktts.py", 11713, ""),
    ("modeling_arktts.py", 41961, ""),
    ("modeling_arktts_codec.py", 20120, ""),
    ("configuration_arktts.py", 7966, ""),
    ("chat_template.jinja", 1727, ""),
    ("generation_config.json", 167, ""),
    ("preprocessor_config.json", 253, ""),
    ("processor_config.json", 206, ""),
    ("LICENSE", 6973, ""),                 # 许可必须随模型保留（合规要求）
]

# ── 4) Kokoro 快速档：v1 未启用（界面对应按钮已置灰），随 v1.1 提供下载地址。
#     --all 仅提示，不下载。
KOKORO = []


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()[:n]


def verify(path: Path, size: int, sha: str) -> bool:
    if not path.is_file():
        return False
    if size and path.stat().st_size != size:
        print(f"    大小不符（{path.stat().st_size} != {size}）", flush=True)
        return False
    if sha:
        got = sha256_prefix(path)
        if got != sha.lower():
            print(f"    SHA-256 不符（{got}… != {sha}…）", flush=True)
            return False
    return True


def need(rel: str) -> bool:
    """已存在且体积合理 → 跳过（配合断点续传/旧下载）。"""
    p = HERE / rel.replace("/", os.sep)
    return not p.is_file() or p.stat().st_size == 0


def download_one(hf, repo: str, fname: str, dest: Path) -> bool:
    """local_dir 语义=仓库内相对路径原样落盘，所以目标目录要传 dest.parent。"""
    last = None
    for ep in ENDPOINTS:
        try:
            got = hf.hf_hub_download(repo_id=repo, filename=fname,
                                     local_dir=str(dest.parent), endpoint=ep)
            if dest.is_file():
                return True
            # 兜底：个别版本会把文件放到 local_dir 根（扁平仓库名=文件名时路径同）
            src = Path(got) if got else None
            if src is not None and src.is_file() and src != dest:
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dest)
                return True
            return False
        except Exception as e:                      # noqa: BLE001
            last = e
            print(f"    {ep} 失败：{type(e).__name__}: {e}", flush=True)
    print(f"    [x] 两个源都失败：{last}", flush=True)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只检查缺哪些")
    ap.add_argument("--all", action="store_true",
                    help="保留参数；v1 必需模型即全集，无额外档可加")
    args = ap.parse_args()

    plan: list[tuple[str, str, str, int, str]] = []
    for rel, repo, fn, size, sha in FILES:
        plan.append((rel, repo, fn, size, sha))
    for fn, size, sha in AUDIO8_FILES:
        plan.append((f"audio8_tts_0.1b/{fn}", AUDIO8_REPO, fn, size, sha))
    if args.all:
        plan.extend(KOKORO)

    missing = [x for x in plan if need(x[0])]
    print("模型目录：" + str(HERE))
    if not missing:
        print("必需模型已齐全，无需下载。")
        return 0
    total_gb = sum(x[3] for x in missing) / 1e9
    print(f"缺 {len(missing)} 个文件（约 {total_gb:.1f}GB）：")
    for x in missing:
        print("  - " + x[0])
    if args.check:
        return 1

    try:
        import huggingface_hub as hf
    except ImportError:
        print("[x] 缺少 huggingface_hub（pip install huggingface_hub），"
              "或改用完整包自带 runtime 运行本脚本。")
        return 2

    t0 = time.time()
    done = 0
    for rel, repo, fn, size, sha in missing:
        dest = HERE / rel.replace("/", os.sep)
        print(f"[{done + 1}/{len(missing)}] {repo} → {rel} "
              f"（{size / 1e6:.0f}MB）", flush=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not download_one(hf, repo, fn, dest):
            print("    跳过后续：先到《模型下载说明.md》看手动下载。", flush=True)
            return 3
        if size or sha:
            if not verify(dest, size, sha):
                print("    校验失败，重试一次…", flush=True)
                try:
                    dest.unlink(missing_ok=True)
                except OSError:
                    pass
                if not download_one(hf, repo, fn, dest) or \
                        not verify(dest, size, sha):
                    print(f"    [x] {rel} 反复校验不过，请手动下载核对 SHA。",
                          flush=True)
                    return 4
        done += 1
        print(f"    OK（累计 {(time.time() - t0) / 60:.1f} 分钟）", flush=True)

    print(f"\n全部就绪：{done} 个文件，用时 {(time.time() - t0) / 60:.1f} 分钟。")
    print("现在可以运行「检查环境.bat」确认，然后双击「启动_实时翻译.bat」。")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
