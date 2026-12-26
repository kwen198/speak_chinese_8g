# -*- coding: utf-8 -*-
"""JSONL 子进程桥（复用本机既有脚本的统一入口）。

为什么需要它
------------
本机是「双运行时」：GPU 推理只在
    <GPU 侧 Python 运行时>/python.exe   (torch 2.11.0+cu128)
里可行；而 edge-tts 只装在
    <装有 edge-tts 的 Python 环境>/python.exe                                  (torch 2.13.0+cpu)
里（且它不需要 GPU）。

因此编排器不把推理代码抄进来，而是用一个常驻子进程把「别的解释器里的既有脚本」
包成服务：模型只加载一次，之后靠 stdin/stdout 的 JSON 行往返。

协议（每行一个 JSON）
---------------------
    父 → 子:  {"id": 1, "op": "transcribe", "args": {...}}
    子 → 父:  {"id": 1, "ok": true,  "result": {...}}
              {"id": 1, "ok": false, "error": "...", "traceback": "..."}
    父 → 子:  {"id": 2, "op": "shutdown"}   → 子进程退出（释放显存）

设计要点
--------
* 单写者单读者 + 每请求一个 future，天然串行化 GPU 访问（8GB 卡不允许并发推理）。
* 子进程意外死亡 → 所有等待中的 future 立刻以 ProviderError 失败，由降级链接管。
* Windows 下必须显式 UTF-8 + -u（无缓冲），否则中文与死锁都会踩坑。
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional

from .base import ProviderError

logger = logging.getLogger(__name__)


class JsonlWorker:
    """一个常驻的 Python 子进程，按 JSONL 协议请求-应答。"""

    def __init__(self, python_exe: str, worker_script: str,
                 env: Optional[dict] = None, label: str = "",
                 startup_timeout: float = 180.0):
        self.python_exe = python_exe
        self.worker_script = str(worker_script)
        self.extra_env = env or {}
        self.label = label or Path(worker_script).stem
        self.startup_timeout = startup_timeout
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._pending: dict[int, asyncio.Future] = {}
        self._seq = 0
        self._reader_task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        self.ready = False
        self.last_error = ""

    # ------------------------------------------------------------ 生命周期
    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def start(self) -> None:
        if self.alive:
            return
        if not Path(self.python_exe).is_file():
            raise ProviderError(f"解释器不存在: {self.python_exe}")
        if not Path(self.worker_script).is_file():
            raise ProviderError(f"worker 脚本不存在: {self.worker_script}")

        env = os.environ.copy()
        env.update(self.extra_env)
        env.setdefault("PYTHONIOENCODING", "utf-8")
        # 8GB 卡降低显存碎片峰值（与既有 voice_assistant/server.py 同一策略）
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        logger.info("[worker:%s] 启动 %s %s", self.label, self.python_exe, self.worker_script)
        self._proc = await asyncio.create_subprocess_exec(
            self.python_exe, "-X", "utf8", "-u", self.worker_script,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        self._reader_task = asyncio.create_task(self._read_loop())
        asyncio.create_task(self._drain_stderr())

        # 等子进程自报 ready（模型可能在此阶段加载）
        try:
            await asyncio.wait_for(self._wait_ready(), timeout=self.startup_timeout)
        except asyncio.TimeoutError as e:
            await self.stop()
            raise ProviderError(f"[{self.label}] 启动超时 {self.startup_timeout}s") from e

    async def _wait_ready(self) -> None:
        # worker 的第一行是 {"ready": true, ...}
        while not self.ready:
            if not self.alive:
                raise ProviderError(f"[{self.label}] 子进程退出: {self.last_error[-500:]}")
            await asyncio.sleep(0.05)

    async def _drain_stderr(self) -> None:
        assert self._proc and self._proc.stderr
        async for raw in self._proc.stderr:
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self.last_error = line
                logger.debug("[worker:%s:err] %s", self.label, line)

    async def _read_loop(self) -> None:
        assert self._proc and self._proc.stdout
        try:
            async for raw in self._proc.stdout:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("[worker:%s] 非 JSON 输出: %s", self.label, line[:200])
                    continue
                if msg.get("ready"):
                    self.ready = True
                    logger.info("[worker:%s] ready: %s", self.label,
                                json.dumps(msg.get("info", {}), ensure_ascii=False)[:300])
                    continue
                rid = msg.get("id")
                fut = self._pending.pop(rid, None)
                if fut and not fut.done():
                    if msg.get("ok"):
                        fut.set_result(msg.get("result"))
                    else:
                        fut.set_exception(ProviderError(
                            f"[{self.label}] {msg.get('error', 'unknown')}"))
        finally:
            err = f"子进程结束(code={getattr(self._proc, 'returncode', '?')}) {self.last_error[-300:]}"
            self.ready = False
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(ProviderError(f"[{self.label}] {err}"))
            self._pending.clear()

    # ------------------------------------------------------------ 调用
    async def call(self, op: str, args: Optional[dict] = None,
                   timeout: float = 300.0) -> Any:
        async with self._lock:
            if not self.alive:
                await self.start()
            assert self._proc and self._proc.stdin
            self._seq += 1
            rid = self._seq
            fut: asyncio.Future = asyncio.get_running_loop().create_future()
            self._pending[rid] = fut
            payload = json.dumps({"id": rid, "op": op, "args": args or {}},
                                 ensure_ascii=False) + "\n"
            self._proc.stdin.write(payload.encode("utf-8"))
            await self._proc.stdin.drain()
            try:
                return await asyncio.wait_for(fut, timeout=timeout)
            except asyncio.TimeoutError as e:
                raise ProviderError(f"[{self.label}] {op} 超时 {timeout}s") from e
            finally:
                self._pending.pop(rid, None)

    async def stop(self) -> None:
        """关闭子进程 → 释放其占用的显存。"""
        proc, self._proc = self._proc, None
        if self._reader_task:
            self._reader_task.cancel()
            self._reader_task = None
        self.ready = False
        if proc and proc.returncode is None:
            try:
                if proc.stdin:
                    proc.stdin.write(b'{"id":0,"op":"shutdown"}\n')
                    await proc.stdin.drain()
            except Exception:                     # noqa: BLE001
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=8.0)
            except asyncio.TimeoutError:
                logger.warning("[worker:%s] 未响应 shutdown，强制 kill", self.label)
                proc.kill()
                await proc.wait()
        logger.info("[worker:%s] 已停止（显存归还）", self.label)
