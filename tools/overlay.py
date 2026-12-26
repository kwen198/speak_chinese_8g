# -*- coding: utf-8 -*-
"""桌面置顶字幕浮层（Windows）：盖在别的应用上，支持拖动/缩放/穿透切换。

交互
----
* 默认：鼠标穿透（不挡下层应用点击）。
* 解锁后（工作台「解锁拖动」/ `overlay_cfg.unlocked=true`）：
  - 左键按住拖动 → 移动窗口，位置按屏幕比例存回配置（跨重启保留）；
  - 鼠标滚轮 → 字号 ±2（12–64），高度自动适配文字；
  - 高度随字幕内容自适应，不再固定 150px。
* 字号/透明度/位置/是否显示原文仍可由工作台滑杆即时调整。

穿透实现：`WS_EX_LAYERED | WS_EX_TRANSPARENT`，只对 Windows 有效。
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import queue
import sys
import threading
import tkinter as tk
from tkinter import font as tkfont

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_APPWINDOW = 0x00040000


def set_click_through(hwnd: int, on: bool = True) -> bool:
    """给窗口加/去掉 LAYERED|TRANSPARENT：on=穿透，off=可接收鼠标（可拖动）。"""
    try:
        import ctypes.wintypes as wt
        user32 = ctypes.windll.user32
        user32.GetWindowLongW.argtypes = [wt.HWND, ctypes.c_int]
        user32.GetWindowLongW.restype = ctypes.c_long
        user32.SetWindowLongW.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_long]
        user32.SetWindowLongW.restype = ctypes.c_long
        h = wt.HWND(hwnd)
        style = user32.GetWindowLongW(h, GWL_EXSTYLE)
        if on:
            new = style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW
        else:
            new = (style & ~WS_EX_TRANSPARENT) | WS_EX_LAYERED | WS_EX_TOOLWINDOW
        user32.SetWindowLongW(h, GWL_EXSTYLE, new)
        return True
    except Exception as e:                        # noqa: BLE001
        print(f"[overlay] 设置穿透失败: {e}", flush=True)
        return False


class Overlay:
    WIDTH_RATIO = 0.74

    def __init__(self, url: str, font_size: int = 22, opacity: float = 0.82,
                 x_ratio: float = 0.5, y_ratio: float = 0.82,
                 show_source: bool = True, unlocked: bool = False,
                 api_base: str = "http://127.0.0.1:8770"):
        self.url = url
        self.api_base = api_base.rstrip("/")
        self.opacity = opacity
        self.x_ratio = x_ratio
        self.y_ratio = y_ratio
        self.show_source = show_source
        self.unlocked = bool(unlocked)
        self.q: "queue.Queue[dict]" = queue.Queue(maxsize=200)
        self.cfg_q: "queue.Queue[dict]" = queue.Queue(maxsize=50)
        self._last_key = None
        self._stop = threading.Event()
        self.font_size = font_size
        self._drag_off = None
        self._hwnd = 0
        self._save_job = None

        self.root = tk.Tk()
        self.root.title("字幕浮层")
        self.root.overrideredirect(True)          # 无边框
        self.root.attributes("-topmost", True)    # 置顶
        try:
            self.root.attributes("-alpha", opacity)
        except Exception:                         # noqa: BLE001
            pass
        self.root.configure(bg="#000000")

        self.sw = self.root.winfo_screenwidth()
        self.sh = self.root.winfo_screenheight()
        self.w = int(self.sw * self.WIDTH_RATIO)
        self.h = 150
        self.x = int(self.sw * self.x_ratio) - self.w // 2
        self.y = int(self.sh * self.y_ratio) - self.h // 2

        self.f_main = tkfont.Font(family="Microsoft YaHei", size=font_size,
                                  weight="bold")
        self.f_sub = tkfont.Font(family="Microsoft YaHei",
                                 size=max(11, font_size - 6))

        self.wrap = tk.Frame(self.root, bg="#000000")
        self.wrap.pack(fill="both", expand=True, padx=10, pady=6)
        self.lbl_main = tk.Label(self.wrap, text="", font=self.f_main,
                                 fg="#ffffff", bg="#000000",
                                 wraplength=self.w - 40, justify="center")
        self.lbl_main.pack(fill="x")
        self.lbl_sub = tk.Label(self.wrap, text="", font=self.f_sub,
                                fg="#b9c0cc", bg="#000000",
                                wraplength=self.w - 40, justify="center")
        self.lbl_sub.pack(fill="x")
        self.lbl_tip = tk.Label(self.wrap, text="", font=("Microsoft YaHei", 9),
                                fg="#7f8a99", bg="#000000")
        self.lbl_tip.pack(fill="x")

        # 鼠标事件绑到所有部件（解锁后才响应）
        for w in (self.root, self.wrap, self.lbl_main, self.lbl_sub,
                  self.lbl_tip):
            w.bind("<Button-1>", self._on_down)
            w.bind("<B1-Motion>", self._on_drag)
            w.bind("<ButtonRelease-1>", self._on_up)
            w.bind("<MouseWheel>", self._on_wheel)

        self.root.update_idletasks()
        self._hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) \
            or self.root.winfo_id()
        self._apply_unlock(self.unlocked, announce=True)
        if not self.show_source:
            self.lbl_sub.pack_forget()
        self._layout()

        self.root.after(80, self._drain)
        threading.Thread(target=self._ws_thread, daemon=True).start()

    # ------------------------------------------------------------ 布局
    def _layout(self) -> None:
        """按当前 x/y 比例与自适应高度摆窗口；高度由文字实际需求决定。"""
        try:
            self.root.update_idletasks()
            need = self.lbl_main.winfo_reqheight()
            if self.show_source:
                need += self.lbl_sub.winfo_reqheight()
            need += 28                       # 边距
            h = max(72, min(int(self.sh * 0.6), need))
            self.h = h
            self.x = max(0, min(self.sw - self.w, int(self.sw * self.x_ratio)
                                - self.w // 2))
            self.y = max(0, min(self.sh - h, int(self.sh * self.y_ratio)
                                - h // 2))
            self.root.geometry(f"{self.w}x{h}+{self.x}+{self.y}")
            self.lbl_main.configure(wraplength=self.w - 40)
            self.lbl_sub.configure(wraplength=self.w - 40)
            self.root.attributes("-topmost", True)
        except Exception as e:                    # noqa: BLE001
            print(f"[overlay] 布局失败: {e}", flush=True)

    def _apply_unlock(self, unlocked: bool, announce: bool = False) -> None:
        changed = bool(unlocked) != self.unlocked
        self.unlocked = bool(unlocked)
        ok = set_click_through(self._hwnd, on=not self.unlocked)
        if self.unlocked:
            self.lbl_tip.config(text="✎ 可拖动 · 滚轮调字号 · 点「锁定穿透」恢复")
            self.lbl_tip.pack(fill="x")
            self.root.configure(bg="#101820")
        else:
            self.lbl_tip.pack_forget()
            self.root.configure(bg="#000000")
        if announce or changed:
            print(f"[overlay] 鼠标穿透={'关（可拖动，左键拖/滚轮缩放）' if self.unlocked else '开'} "
                  f"ok={ok}", flush=True)

    # ------------------------------------------------------------ 鼠标
    def _on_down(self, ev) -> None:
        if not self.unlocked:
            return
        self._drag_off = (ev.x_root - self.root.winfo_x(),
                          ev.y_root - self.root.winfo_y())

    def _on_drag(self, ev) -> None:
        if not self.unlocked or not self._drag_off:
            return
        x = max(0, min(self.sw - self.w, ev.x_root - self._drag_off[0]))
        y = max(0, min(self.sh - self.h, ev.y_root - self._drag_off[1]))
        self.x, self.y = x, y
        self.root.geometry(f"{self.w}x{self.h}+{x}+{y}")

    def _on_up(self, _ev) -> None:
        if not self.unlocked:
            return
        self._drag_off = None
        # 拖动结束 → 换算成屏幕比例存回服务端（跨重启保留）
        self.x_ratio = round((self.x + self.w / 2) / self.sw, 3)
        self.y_ratio = round((self.y + self.h / 2) / self.sh, 3)
        self._layout()
        self._schedule_save()

    def _on_wheel(self, ev) -> None:
        if not self.unlocked:
            return
        step = 2 if ev.delta > 0 else -2
        self._set_font(self.font_size + step)
        self._layout()
        self._schedule_save()

    def _set_font(self, fs: int) -> None:
        fs = max(12, min(64, int(fs)))
        self.font_size = fs
        self.f_main.configure(size=fs)
        self.f_sub.configure(size=max(11, fs - 6))

    def _schedule_save(self) -> None:
        """防抖 400ms 后把当前状态写回服务端（顺便让工作台滑杆同步）。"""
        try:
            if self._save_job:
                self.root.after_cancel(self._save_job)
        except Exception:                         # noqa: BLE001
            pass
        self._save_job = self.root.after(400, self._save_now)

    def _save_now(self) -> None:
        self._save_job = None
        payload = {"font": self.font_size, "opacity": round(self.opacity, 2),
                   "x_ratio": self.x_ratio, "y_ratio": self.y_ratio,
                   "show_source": self.show_source,
                   "unlocked": self.unlocked}
        threading.Thread(target=self._post_cfg, args=(payload,),
                         daemon=True).start()

    def _post_cfg(self, payload: dict) -> None:
        try:
            import urllib.request
            req = urllib.request.Request(
                f"{self.api_base}/api/overlay/config",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=4) as r:
                r.read()
        except Exception as e:                    # noqa: BLE001
            print(f"[overlay] 回写配置失败: {e}", flush=True)

    # ------------------------------------------------------------ WS 接收
    def _ws_thread(self) -> None:
        try:
            asyncio.run(self._ws_loop())
        except Exception as e:                    # noqa: BLE001
            print(f"[overlay] WS 结束: {e}", flush=True)

    async def _ws_loop(self) -> None:
        import websockets
        while not self._stop.is_set():
            try:
                async with websockets.connect(self.url, open_timeout=6) as ws:
                    print("[overlay] 已连接工作台", flush=True)
                    async for raw in ws:
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        ev = msg if msg.get("type") not in ("monitor", "event") \
                            else (msg.get("event") or msg)
                        if ev.get("type") == "cue":
                            try:
                                self.q.put_nowait(ev)
                            except queue.Full:
                                pass
                        elif ev.get("type") == "overlay_cfg":
                            try:
                                self.cfg_q.put_nowait(ev)
                            except queue.Full:
                                pass
            except Exception:                     # noqa: BLE001
                await asyncio.sleep(2.0)          # 工作台没起来就重连

    # ------------------------------------------------------------ UI 刷新
    def _apply_cfg(self, cfg: dict) -> None:
        """运行中改字号/透明度/位置/是否显示原文/是否解锁——即时生效。"""
        try:
            if "unlocked" in cfg:
                self._apply_unlock(bool(cfg["unlocked"]))
            if "font" in cfg:
                self._set_font(int(cfg["font"]))
            if "opacity" in cfg:
                op = max(0.2, min(1.0, float(cfg["opacity"])))
                self.opacity = op
                self.root.attributes("-alpha", op)
            if "show_source" in cfg:
                self.show_source = bool(cfg["show_source"])
                if self.show_source:
                    self.lbl_sub.pack(fill="x")
                else:
                    self.lbl_sub.pack_forget()
            if "x_ratio" in cfg:
                self.x_ratio = max(0.0, min(1.0, float(cfg["x_ratio"])))
            if "y_ratio" in cfg:
                self.y_ratio = max(0.05, min(0.95, float(cfg["y_ratio"])))
            self._layout()
        except Exception as e:                    # noqa: BLE001
            print(f"[overlay] 应用配置失败: {e}", flush=True)

    def _drain(self) -> None:
        try:
            # 先应用配置（可能有多条，只取最新）
            latest = None
            while True:
                try:
                    latest = self.cfg_q.get_nowait()
                except queue.Empty:
                    break
            if latest:
                self._apply_cfg(latest)
            changed = False
            for _ in range(20):
                try:
                    ev = self.q.get_nowait()
                except queue.Empty:
                    break
                key = (ev.get("utterance_id"), ev.get("translation"))
                if key == self._last_key:
                    continue
                self._last_key = key
                self.lbl_main.config(text=ev.get("translation") or "")
                if self.show_source:
                    self.lbl_sub.config(text=ev.get("source") or "")
                changed = True
            if changed:
                self._layout()             # 文字变多/变少 → 高度跟着文字走
            self.root.attributes("-topmost", True)
        finally:
            if not self._stop.is_set():
                self.root.after(80, self._drain)

    def run(self) -> None:
        try:
            self.root.mainloop()
        finally:
            self._stop.set()


def main() -> int:
    ap = argparse.ArgumentParser(description="桌面置顶穿透字幕浮层")
    ap.add_argument("--url", default="ws://127.0.0.1:8770/ws")
    ap.add_argument("--font", type=int, default=22)
    ap.add_argument("--opacity", type=float, default=0.82)
    ap.add_argument("--x-ratio", type=float, default=0.5, help="横向位置 0~1")
    ap.add_argument("--y-ratio", type=float, default=0.82, help="纵向位置 0~1")
    ap.add_argument("--no-source", action="store_true")
    ap.add_argument("--unlocked", action="store_true",
                    help="启动即解锁拖动（默认鼠标穿透）")
    a = ap.parse_args()
    if sys.platform != "win32":
        print("仅支持 Windows")
        return 2
    Overlay(a.url, a.font, a.opacity, a.x_ratio, a.y_ratio,
            not a.no_source, a.unlocked).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
