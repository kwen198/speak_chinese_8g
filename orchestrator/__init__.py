# -*- coding: utf-8 -*-
"""轻量 asyncio 编排器 + Provider 抽象层。

对外只暴露三样东西：配置、引擎、Provider 工厂。
工作台（workbench/）通过 HTTP/WebSocket 与引擎通信，两者不共享进程内状态
以外的耦合 —— 引擎可以直接被 CLI 复用。
"""
from .config import AppConfig
from .engine import Engine

__all__ = ["AppConfig", "Engine"]
__version__ = "0.1.0"
