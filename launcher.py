# -*- coding: utf-8 -*-
"""实时翻译 · 懒人v1启动器。

全部路径相对本文件所在目录（安装目录），不依赖任何固定盘符：
  runtime/            自包含 Python 运行环境
  bin/llama-cuda/     llama-server（MT/ASR/TTS 共用）
  models/             模型目录（安装包不带模型，按 models/模型下载说明.md 下载）
  assets/ref/         默认参考音
用法：
  python launcher.py --check        检查环境/模型
  python launcher.py --install      创建桌面快捷方式
  python launcher.py                启动 MT + 工作台并打开浏览器（阻塞，关闭即停）
  python launcher.py --stop         停止本目录启动的服务
  python launcher.py --open-models  打开模型下载说明
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / "runtime" / "python" / "python.exe"
LLAMA = ROOT / "bin" / "llama-cuda" / "llama-server.exe"
MT_MODEL = ROOT / "models" / "hy-mt2" / "Hy-MT2-1.8B-StreamRevise-v4-Q4_K_M.gguf"
# ★2026-12-21 起默认 Q6_K（与 orchestrator/config.py DEFAULTS 一致；旧 Q8 仅作 root 回退，
# v1 用户按 models/模型下载说明.md 下载 Q6 两个文件即可）。
ASR_DIR = ROOT / "models" / "qwen3_asr_q6"
ASR_MODEL = ASR_DIR / "Qwen3-ASR-1.7B.Q6_K.gguf"
ASR_MMPROJ = ASR_DIR / "Qwen3-ASR-1.7B.mmproj-Q8_0.gguf"
AUDIO8_DIR = ROOT / "models" / "audio8_tts_0.1b"
REF_WAV = ROOT / "assets" / "ref" / "default.wav"
MODELS_README = ROOT / "models" / "模型下载说明.md"
MODEL_SCRIPT = ROOT / "models" / "下载模型.py"
MANUAL = ROOT / "使用手册_v1.md"
LOGS = ROOT / "logs"
OUTPUT = ROOT / "output"
BROWSER = "http://127.0.0.1:8770"


def _say(msg: str) -> None:
    print(msg, flush=True)


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _http_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 500
    except Exception:
        return False


def _wait_http(url: str, timeout: float, label: str) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if _http_ok(url):
            return True
        time.sleep(1.0)
    return False


def _missing() -> list[str]:
    miss: list[str] = []

    def need_file(name: str, path: Path) -> None:
        if not path.is_file():
            miss.append(f"{name}: {path.relative_to(ROOT)}")

    need_file("Python 运行时", PY)
    need_file("llama-server", LLAMA)
    need_file("默认参考音", REF_WAV)
    need_file("翻译模型 Hy-MT2", MT_MODEL)
    need_file("ASR 模型 Qwen3-ASR", ASR_MODEL)
    need_file("ASR mmproj", ASR_MMPROJ)
    need_file("Audio8 模型权重", AUDIO8_DIR / "model.safetensors")
    need_file("Audio8 codec", AUDIO8_DIR / "codec.pth")
    need_file("Audio8 config", AUDIO8_DIR / "config.json")
    need_file("Audio8 tokenizer", AUDIO8_DIR / "tokenizer.json")
    need_file("Audio8 处理器", AUDIO8_DIR / "processing_arktts.py")
    need_file("Audio8 模型代码", AUDIO8_DIR / "modeling_arktts.py")
    return miss


def _print_missing(miss: list[str]) -> None:
    _say("")
    _say("=" * 64)
    _say("模型文件不完整，暂时不能启动。请先按《模型下载说明》放入 models/：")
    for m in miss:
        _say("  - " + m)
    _say("")
    _say(f"说明文件：{MODELS_README}")
    _say("下载后重新双击「启动_实时翻译.bat」即可。")
    _say("=" * 64)
    try:
        if MODELS_README.is_file() and not os.environ.get("TRIAL_NO_OPEN"):
            os.startfile(str(MODELS_README))  # noqa: S606
    except Exception:
        pass


def _offer_download(miss: list[str]) -> bool:
    """缺模型时询问是否直接自动下载（回车=下载，n=跳过）。返回是否成功补齐。"""
    if not MODEL_SCRIPT.is_file():
        return False
    try:
        ans = input("是否现在自动下载缺失模型？约 4.8GB，直接回车=下载，n=稍后手动：")
    except (EOFError, KeyboardInterrupt):
        return False
    if ans.strip().lower() in ("n", "no"):
        return False
    r = subprocess.run([sys.executable, "-X", "utf8", str(MODEL_SCRIPT)])
    return r.returncode == 0 and not _missing()


def check() -> int:
    miss = _missing()
    _say("实时翻译 · 懒人v1环境检查")
    _say("-" * 64)
    _say(f"安装目录：{ROOT}")
    _say(f"Python   ：{'OK' if PY.is_file() else '缺失'}")
    _say(f"llama    ：{'OK' if LLAMA.is_file() else '缺失'}")
    _say(f"GPU      ：", )
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=6).stdout.strip()
        _say("  " + (out or "nvidia-smi 无输出"))
    except Exception as e:  # noqa: BLE001
        _say(f"  无法查询（{e}）；需要 NVIDIA 显卡 + 驱动")
    _say("端口     ：" + ", ".join(
        f"{p}={'占用' if _port_open(p) else '空闲'}" for p in (8081, 8082, 8770)))
    if miss:
        _say("模型     ：缺失")
        for m in miss:
            _say("  - " + m)
        _say("")
        _say("最快方式：双击「下载模型.bat」自动补齐（约 4.8GB，可断点续传）。")
        _say(f"手动方式：{MODELS_README}")
        return 1
    _say("模型     ：OK（Audio8 + Hy-MT2 + Qwen3-ASR）")
    _say("检查通过。可双击「启动_实时翻译.bat」。")
    return 0


def install_shortcut() -> int:
    target = ROOT / "启动_实时翻译.bat"
    if not target.is_file():
        _say(f"找不到启动脚本：{target}")
        return 1
    desktop = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"
    shortcut = desktop / "实时翻译_v1.lnk"
    try:
        import win32com.client  # type: ignore

        shell = win32com.client.Dispatch("WScript.Shell")
        sc = shell.CreateShortcut(str(shortcut))
        sc.TargetPath = str(target)
        sc.WorkingDirectory = str(ROOT)
        sc.Description = "实时翻译 · 懒人v1"
        sc.IconLocation = str(ROOT / "runtime" / "python" / "python.exe") + ",0"
        sc.Save()
        _say(f"已创建桌面快捷方式：{shortcut}")
        _say("以后双击桌面「实时翻译_v1」即可启动。")
        return 0
    except Exception as e:  # noqa: BLE001
        _say(f"创建快捷方式失败：{type(e).__name__}: {e}")
        _say(f"可手动双击：{target}")
        return 1


def _tail(path: Path, n: int = 12) -> None:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-n:]:
            _say("  " + line)
    except Exception:
        pass


def start(no_browser: bool = False) -> int:
    miss = _missing()
    if miss:
        _print_missing(miss)
        # ★懒人一键：缺模型不再只是报错——可直接在这里下载，完成后继续启动
        if _offer_download(miss):
            _say("模型已补齐，继续启动…")
            LOGS.mkdir(parents=True, exist_ok=True)
        else:
            return 2
    LOGS.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    if _port_open(8770):
        _say(f"工作台已在运行：{BROWSER}")
        if not no_browser:
            webbrowser.open(BROWSER)
        return 0

    asr_was_up = _port_open(8082)
    mt_proc = None
    wb_proc = None
    mt_log = LOGS / "trial_mt.log"
    wb_log = LOGS / "trial_workbench.log"
    try:
        if not _port_open(8081):
            _say("正在启动翻译服务 :8081（首次约 5–15 秒）…")
            mt_log.parent.mkdir(parents=True, exist_ok=True)
            lf = open(mt_log, "w", encoding="utf-8")
            mt_proc = subprocess.Popen(
                [str(LLAMA), "-m", str(MT_MODEL), "-c", "4096", "--port", "8081",
                 "-ngl", "99", "--no-webui", "--host", "127.0.0.1"],
                cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=lf,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if not _wait_http("http://127.0.0.1:8081/health", 90, "MT"):
                _say("翻译服务启动失败。日志：")
                _tail(mt_log)
                return 3
            _say("翻译服务已就绪。")
        else:
            _say("翻译服务 :8081 已在运行，复用。")

        _say("正在启动工作台 :8770（首次加载 ASR 约 10–30 秒）…")
        lf2 = open(wb_log, "w", encoding="utf-8")
        wb_proc = subprocess.Popen(
            [str(PY), "-X", "utf8", "-m", "workbench.server"],
            cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=lf2,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if not _wait_http("http://127.0.0.1:8770/api/state", 120, "workbench"):
            _say("工作台启动失败。日志：")
            _tail(wb_log)
            return 4
        _say("")
        _say("=" * 64)
        _say("实时翻译已启动。浏览器应自动打开；如果没有，请手动访问：")
        _say(f"  {BROWSER}")
        _say("")
        _say("使用步骤（中文单语）：")
        _say("  1. 左侧「实时字幕」→ 右上角「系统声音」")
        _say("  2. 点「克隆同传」档（或「纯字幕」）。设备不用选，保持“自动”")
        _say("  3. 点「开始实时字幕」，把要翻译的声音从系统默认输出播放")
        _say("")
        _say("本窗口不要关；关闭窗口 = 停止工作台。也可运行「停止_实时翻译.bat」。")
        _say("使用手册：使用手册_v1.md")
        _say("=" * 64)
        if not no_browser:
            try:
                webbrowser.open(BROWSER)
            except Exception:
                pass
        wb_proc.wait()
        return 0
    except KeyboardInterrupt:
        _say("\n收到退出，正在停止服务…")
        return 0
    finally:
        for p in (wb_proc, mt_proc):
            if p is not None and p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass
        # 本目录启动的 ASR（8082）与子 worker 一并清理；用户原有的 8082 不杀
        if not asr_was_up:
            _kill_port(8082)
        _kill_own_workers()


def _psutil():
    try:
        import psutil
        return psutil
    except Exception:
        return None


def _kill_port(port: int) -> None:
    ps = _psutil()
    if ps is None:
        return
    for c in ps.net_connections(kind="tcp"):
        addr = getattr(c, "laddr", None)
        lport = getattr(addr, "port", None)
        if lport is None and isinstance(addr, (tuple, list)):
            lport = addr[1]
        if c.status == ps.CONN_LISTEN and lport == port and c.pid:
            try:
                ps.Process(c.pid).terminate()
            except Exception:
                pass


def _kill_own_workers() -> None:
    """只清理本目录的服务/worker；不要按目录字符串误杀 cmd/powershell 等父进程。"""
    ps = _psutil()
    if ps is None:
        return
    root_s = str(ROOT).lower()
    markers = (
        "workbench.server", "tts_audio8_worker", "asr_worker", "tts_qwen_worker",
        "tts_llama", "edge_worker", "pyttsx3_worker", "overlay.py",
        "llama-server", "llama-tts",
    )
    for p in ps.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(p.info.get("cmdline") or []).lower()
            if not cmd or root_s not in cmd:
                continue
            if "launcher.py" in cmd:
                continue
            if any(m in cmd for m in markers):
                p.terminate()
        except Exception:
            pass


def stop() -> int:
    for port in (8770, 8083, 8082, 8081):
        _kill_port(port)
    _kill_own_workers()
    _say("已停止本目录启动的服务（8770/8081/8082/8083）。")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--open-models", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    if args.check:
        return check()
    if args.install:
        return install_shortcut()
    if args.stop:
        return stop()
    if args.open_models:
        if MODELS_README.is_file() and not os.environ.get("TRIAL_NO_OPEN"):
            os.startfile(str(MODELS_README))  # noqa: S606
        return 0
    return start(no_browser=args.no_browser)


if __name__ == "__main__":
    sys.exit(main())
