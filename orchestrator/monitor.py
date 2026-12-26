# -*- coding: utf-8 -*-
"""资源监测：GPU 显存 / 系统内存 / CPU / 编排器 RSS + 当前驻留模型。

不引入 pynvml（本机两个运行时都没装），直接用 nvidia-smi 的 CSV 输出 ——
它是驱动自带的，最稳；psutil 只做内存/CPU。
"""
from __future__ import annotations

import os
import subprocess
import time
from typing import Optional

try:
    import psutil
except ImportError:                               # pragma: no cover
    psutil = None                                 # type: ignore

_NVML_MISSING = False
_apps_cache: list[dict] = []
_apps_ts: float = 0.0


def _run(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           errors="replace")
        return p.stdout if p.returncode == 0 else ""
    except Exception:                             # noqa: BLE001
        return ""


def _num(value: str, default: float = 0.0) -> float:
    """nvidia-smi 的容错数字解析。

    Windows/WDDM 驱动下，`--query-compute-apps ... used_memory` 对普通进程
    经常返回 `[N/A]`（显存归属由驱动统一管理）。直接 float() 会抛异常，
    进而让整个 /api/state 500 —— 实测踩过一次，必须容错。
    """
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def gpu_snapshot() -> dict:
    out = _run(["nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,"
                "utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 7:
            gpus.append({
                "index": int(_num(parts[0])),
                "name": parts[1],
                "total_mib": int(_num(parts[2])),
                "used_mib": int(_num(parts[3])),
                "free_mib": int(_num(parts[4])),
                "util_percent": int(_num(parts[5])),
                "temp_c": int(_num(parts[6])),
            })
    # 进程列表比显存水位变得更慢，且每次都要再 spawn 一次 nvidia-smi。
    # 缓存 2.5s：两次子进程调用是采样端最大的开销，实测会把推送压到 1.3Hz；
    # 只查主查询后可以稳定在 2Hz（要求是 ≥1Hz）。
    global _apps_cache, _apps_ts
    now = time.time()
    if now - _apps_ts > 2.5 or not _apps_cache:
        apps = []
        out2 = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                     "--format=csv,noheader,nounits"])
        for line in out2.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3:
                apps.append({"pid": parts[0], "name": os.path.basename(parts[1]),
                             # 可能是 "[N/A]"：保留进程条目，显存记 0
                             "used_mib": int(_num(parts[2])),
                             "memory_known": str(parts[2]).strip() != "[N/A]"})
        _apps_cache, _apps_ts = apps, now
    return {"gpus": gpus, "processes": _apps_cache, "ok": bool(gpus)}


def system_snapshot() -> dict:
    if psutil is None:
        return {"available": False}
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    try:
        per_core = psutil.cpu_percent(interval=None, percpu=True)
    except Exception:                             # noqa: BLE001
        per_core = []
    rss = 0
    try:
        rss = proc.memory_info().rss
    except Exception:                             # noqa: BLE001
        pass
    return {
        "available": True,
        "mem_total_gb": round(vm.total / 2 ** 30, 2),
        "mem_used_gb": round((vm.total - vm.available) / 2 ** 30, 2),
        "mem_percent": vm.percent,
        "cpu_percent": psutil.cpu_percent(interval=None),
        "cpu_per_core": per_core,
        "cpu_count": psutil.cpu_count(logical=True),
        "proc_rss_mb": round(rss / 2 ** 20, 1),
        "ts": time.time(),
    }


class ResourceMonitor:
    """维护一个采样快照；由 WebSocket 定时推送（默认 2Hz）。"""

    def __init__(self):
        self.peak_gpu_mib = 0
        self.peak_ts = 0.0
        self._last: dict = {}

    def sample(self, resident_models: Optional[list[dict]] = None,
               extra: Optional[dict] = None) -> dict:
        gpu = gpu_snapshot()
        sysinfo = system_snapshot()
        if gpu["gpus"]:
            used = gpu["gpus"][0]["used_mib"]
            if used > self.peak_gpu_mib:
                self.peak_gpu_mib = used
                self.peak_ts = time.time()
        snap = {
            "ts": time.time(),
            "gpu": gpu,
            "sys": sysinfo,
            "peak_gpu_mib": self.peak_gpu_mib,
            "resident_models": resident_models or [],
        }
        if extra:
            snap.update(extra)
        self._last = snap
        return snap

    @property
    def last(self) -> dict:
        return self._last
