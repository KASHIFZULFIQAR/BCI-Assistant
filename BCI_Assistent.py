#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bci_agent.py  --  MindShuttle BCI Assistant.

面向用户的脑机接口智能体 -- the entry point. Run this file; everything else is a
module it imports.

    python bci_agent.py

Requires BHB-EEG Station running separately on 127.0.0.1:8001.

WHAT THIS FILE CONTAINS
-----------------------
    0  screen layout                  -- the agent is docked, everything else
                                         opens in the region beside it
    1  configuration and .env loading
    2  AG-UI style event model        -- live status and user interrupt
    3  A2A agent cards + task states  -- 已提交 处理中 需输入 完成 失败
    4  paradigm registry              -- extensible by REGISTRATION, not by edit
    5  BHB client for the few routes device.py does not wrap
    6  backend
    7  tools exposed to the language model
    8  intent router                  -- chat / tool / workflow / knowledge
    9  the agent loop
   10  voice
   11  CustomTkinter GUI
   12  entry point

THE THREE PROTOCOLS
-------------------
MCP   the device layer is an MCP tool server (device.py). The claim to make is
      统一设备接入层基于 MCP 开放标准，不是私有协议 -- tool discovery, schemas and
      hot-plugging come from an open standard rather than a private one.

A2A   four agent cards (orchestrator, device, paradigm, analysis) and the five
      task states from the lecture. This is a SUBSET of A2A: cards and states,
      not the full transport. Described that way, never as "A2A compliant".

AG-UI the event names and the streaming-status idea are borrowed so the user
      sees "正在扫描设备…" instead of a spinning emoji, and can interrupt a
      running task. AG-UI targets web frontends and this GUI is CustomTkinter,
      so this is 参考 AG-UI 事件模型, NOT AG-UI compliance. Overstating it would
      be the kind of claim that collapses under one question at the defense.

FOUR HONEST OUTCOMES
--------------------
Every request ends in exactly one of:
    full support        -- the device can do it
    partial support     -- it can, with a stated limitation
    alternative offered -- it cannot, but here is what can
    honest refusal      -- it cannot, and here is why
"I can't do that, here is why, here is what I can do instead" is a correct
answer, not a failure.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from dataclasses import dataclass, field, asdict
import tkinter.colorchooser as colorchooser
from tkinter import filedialog
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------
# .env -- the API key lives in a file that is never committed.
# ---------------------------------------------------------------------
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    print("[agent] python-dotenv is not installed; reading the environment "
          "directly. Install it with: pip install python-dotenv")

import httpx
import customtkinter as ctk

from voice import Voice                      # bilingual speech output
from lang import detect_intent, detect_language, is_stop
from pamla import PamlaLoop
from safety import (SCOPE_RULES, check_safety_gate, log_gate, screen_input)
from a2a import A2AClient, A2AError


def _a2a_tool(skill: str, direct: Optional[Callable[..., Any]] = None) -> Callable[..., Any]:
    """
    Make a tool call go to the Device Agent over A2A, so the safety gate sits between the
    language model and the headset. `direct` is only a fallback for harmless read-only tools:
    run_ssvep has none, so if the Device Agent is down it refuses instead of skipping the gate.
    """
    def call(**kwargs: Any) -> Dict[str, Any]:
        client = A2AClient(os.getenv("A2A_URL", "http://127.0.0.1:9001"))
        try:
            r = client.send(skill=skill, args=kwargs)
        except A2AError as exc:
            if direct is not None:
                return direct(**kwargs)
            return {"status": "error", "message": f"The Device Agent is not reachable ({exc}). "
                    f"Nothing was started."}
        return {**r["data"], "a2a_state": r["state"], "message": r["text"]}
    return call


sr = None                                     # speech_recognition, loaded on first use


def _load_sr():
    global sr
    if sr is None:
        try:
            import speech_recognition as _sr
            sr = _sr
        except ImportError:  # pragma: no cover
            print("[agent] SpeechRecognition is not installed; voice input is disabled")
    return sr


def OpenAI(*a, **k):
    """openai is imported on first use; it is the slowest import at startup."""
    from openai import OpenAI as _OpenAI
    return _OpenAI(*a, **k)

# ---- project modules -------------------------------------------------
import device as device_mod
import memory as memory_mod
import workflow as workflow_mod

# ======================================================================
# SECTION 0 -- SCREEN LAYOUT
# ======================================================================

#: Which edge the agent sits on: "right" (as in the screenshot) or "left".
DOCK_SIDE = "right"

#: The agent window, in REAL SCREEN PIXELS. The size is applied with a direct
#: Win32 MoveWindow, so DPI scaling cannot distort it: 320 here is 320 pixels
#: on any display. The width is what reserves the column, so changing it
#: changes how much room everything else gets. AGENT_HEIGHT = 0 means "as tall
#: as the screen" -- the docked strip in the reference screenshot. Put a number
#: here instead for a short window.
AGENT_WIDTH = 340
AGENT_HEIGHT = 0

#: Pixels between the agent column and the content region. NEGATIVE means the
#: content region runs a little way UNDER the agent, which is what you want:
#: the agent is always on top, and an overlap can never show a strip of desktop
#: the way a rounding error or a resized column can.
LAYOUT_GAP = -12

#: How long, after a launch, new windows are swept into the region.
CLAIM_SECONDS = 15.0
CLAIM_POLL_SEC = 0.25

#: Windows of ours with these titles are never moved.
PROTECTED_TITLES = ("Settings", "Action needed", "Save", "Open", "Choose")

#: Win32 class names of browser windows. Chrome and Edge share the first one.
BROWSER_CLASSES = ("Chrome_WidgetWin_1", "MozillaWindowClass")

IS_WINDOWS = sys.platform == "win32"


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def geometry(self) -> str:
        """Tk geometry string: WxH+X+Y."""
        return f"{self.w}x{self.h}+{self.x}+{self.y}"

    def as_dict(self) -> Dict[str, int]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}


@dataclass(frozen=True)
class ScreenLayout:
    screen: Rect
    agent: Rect
    content: Rect


if IS_WINDOWS:
    import ctypes
    from ctypes import wintypes

    _user32 = ctypes.WinDLL("user32", use_last_error=True)


    class _RECT(ctypes.Structure):
        _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG),
                    ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


    _ENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    _user32.SystemParametersInfoW.argtypes = [wintypes.UINT, wintypes.UINT,
                                              ctypes.c_void_p, wintypes.UINT]
    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
    _user32.MoveWindow.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, wintypes.BOOL]
    _user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    _user32.GetAncestor.restype = wintypes.HWND
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]

    _SPI_GETWORKAREA = 0x0030
    _GA_ROOT = 2
    _SW_RESTORE = 9


    def _work_area_win32() -> Optional[Rect]:
        r = _RECT()
        if _user32.SystemParametersInfoW(_SPI_GETWORKAREA, 0, ctypes.byref(r), 0):
            return Rect(r.left, r.top, r.right - r.left, r.bottom - r.top)
        return None


    def _enum_top_level() -> List[int]:
        found: List[int] = []

        def cb(hwnd, _lparam):
            found.append(int(hwnd))
            return True

        _user32.EnumWindows(_ENUMPROC(cb), 0)
        return found


    def _win_visible(hwnd: int) -> bool:
        return bool(_user32.IsWindowVisible(hwnd))


    def _win_pid(hwnd: int) -> int:
        pid = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        return int(pid.value)


    def _win_title(hwnd: int) -> str:
        n = _user32.GetWindowTextLengthW(wintypes.HWND(hwnd))
        if n <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(n + 1)
        _user32.GetWindowTextW(wintypes.HWND(hwnd), buf, n + 1)
        return buf.value


    def _win_class(hwnd: int) -> str:
        buf = ctypes.create_unicode_buffer(256)
        _user32.GetClassNameW(wintypes.HWND(hwnd), buf, 256)
        return buf.value


    def _win_rect(hwnd: int) -> Rect:
        r = _RECT()
        _user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(r))
        return Rect(r.left, r.top, r.right - r.left, r.bottom - r.top)


    def _win_move(hwnd: int, box: Rect) -> None:
        # A maximised window ignores MoveWindow, so restore it first.
        if _user32.IsZoomed(wintypes.HWND(hwnd)) or _user32.IsIconic(wintypes.HWND(hwnd)):
            _user32.ShowWindow(wintypes.HWND(hwnd), _SW_RESTORE)
            time.sleep(0.05)
        _user32.MoveWindow(wintypes.HWND(hwnd), box.x, box.y, box.w, box.h, True)


def _work_area_x11() -> Optional[Rect]:
    """
    用 EWMH 的 _NET_WORKAREA 取"可用桌面区域"（已扣除 GNOME 顶栏 / 任务栏）。

    板上实测：屏幕 1920x1080，_NET_WORKAREA = 0,27,1920,1053 —— 顶栏吃掉 27px。
    不查它而直接用整屏的话，贴在 y=0 的窗口顶部会被顶栏盖住一截。

    Returns:
        Optional[Rect]: 可用区域；拿不到（没装 xprop / 没有该属性）时返回 None。
    """
    exe = shutil.which("xprop")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "-root", "_NET_WORKAREA"],
                             capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return None

    nums: List[int] = []
    for tok in out.split("=", 1)[-1].replace(",", " ").split():
        if tok.isdigit():
            nums.append(int(tok))
    if len(nums) >= 4:
        x, y, w, h = nums[0], nums[1], nums[2], nums[3]
        if w > 400 and h > 400:
            return Rect(x, y, w, h)
    return None


def _screen_rect() -> Rect:
    """Usable desktop: excludes the top bar / taskbar, so nothing hides behind it."""
    if IS_WINDOWS:
        wa = _work_area_win32()
        if wa is not None and wa.w > 400 and wa.h > 400:
            return wa
    else:
        wa = _work_area_x11()
        if wa is not None:
            return wa
    try:
        import tkinter as _tk
        root = getattr(_tk, "_default_root", None)
        if root is not None:
            return Rect(0, 0, int(root.winfo_screenwidth()),
                        int(root.winfo_screenheight()))
    except Exception:
        pass
    return Rect(0, 0, 1920, 1080)


#: The agent column in REAL screen pixels, measured once the window exists.
#: WHY this is measured and not assumed: on a display set to 125% or 150%,
#: CustomTkinter multiplies the SIZE you ask for by the scaling factor but
#: leaves the POSITION alone. Ask for 360 wide at 125% and you get a 450-pixel
#: window placed as if it were 360 -- so 90 pixels hang off the right edge and
#: the chat text is cut in half. Measuring the window after Tk builds it is the
#: only number that is true on every machine.
_AGENT_COL_PX: Optional[int] = None


def layout() -> ScreenLayout:
    """The agent column and the content region, for the screen in use now."""
    s = _screen_rect()
    # The TARGET width, not a measured one. The browser is sized once, when it
    # opens; if the column is re-measured smaller afterwards the browser keeps
    # its old width and a strip of desktop appears between the two. Deriving
    # both from the same constant means they always add up.
    col_w = min(max(AGENT_WIDTH, 220), max(220, s.w // 2))
    a_h = s.h if AGENT_HEIGHT <= 0 else min(AGENT_HEIGHT, s.h)

    if str(DOCK_SIDE).lower() == "left":
        agent = Rect(s.x, s.y, col_w, a_h)
        content = Rect(s.x + col_w + LAYOUT_GAP, s.y, s.w - col_w - LAYOUT_GAP, s.h)
    else:
        agent = Rect(s.x + s.w - col_w, s.y, col_w, a_h)
        content = Rect(s.x, s.y, s.w - col_w - LAYOUT_GAP, s.h)

    return ScreenLayout(screen=s, agent=agent, content=content)


def content_rect() -> Rect:
    return layout().content


# -- the agent window ---------------------------------------------------

_PROTECTED_HWNDS: Set[int] = set()


def _root_hwnd(tk_window: Any) -> Optional[int]:
    if not IS_WINDOWS:
        return None
    try:
        tk_window.update_idletasks()
        return int(_user32.GetAncestor(wintypes.HWND(tk_window.winfo_id()), _GA_ROOT))
    except Exception:
        return None


def _window_scale(tk_window: Any) -> float:
    """
    CustomTkinter's DPI factor for this window.

    Asked directly rather than inferred, because every size passed to
    geometry() is multiplied by it while positions are not.
    """
    try:
        s = float(ctk.ScalingTracker.get_window_scaling(tk_window))
        if 0.5 <= s <= 4.0:
            return s
    except Exception:
        pass
    return 1.0


def agent_target_rect() -> Rect:
    """Exactly where and how big the agent window should be, in real pixels."""
    s = _screen_rect()
    want_w = min(max(AGENT_WIDTH, 220), max(220, s.w // 2))
    want_h = s.h if AGENT_HEIGHT <= 0 else min(AGENT_HEIGHT, s.h)
    x = s.x if str(DOCK_SIDE).lower() == "left" else (s.x + s.w - want_w)
    return Rect(x, s.y, want_w, want_h)


def _x11_frame_extents(win_id: int) -> Optional[Tuple[int, int, int, int]]:
    """
    读窗口的 _NET_FRAME_EXTENTS，返回 (left, right, top, bottom) 装饰尺寸。

    WHY 需要它：Mutter 会在客户区外面套一层装饰框（板上实测 左右 10px、
    顶部标题栏 45px、底部 10px）。EWMH 的定位接口用的是**框**坐标，不是
    客户区坐标；不把装饰算进去，窗口就会偏移、甚至超出屏幕。

    Returns:
        Optional[Tuple[int, int, int, int]]: 四个方向的装饰像素；拿不到时 None。
    """
    if not win_id:
        return None
    exe = shutil.which("xprop")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "-id", hex(win_id), "_NET_FRAME_EXTENTS"],
                             capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return None

    nums: List[int] = []
    for tok in out.split("=", 1)[-1].replace(",", " ").split():
        if tok.isdigit():
            nums.append(int(tok))
    if len(nums) >= 4 and sum(nums[:4]) < 400:
        return (nums[0], nums[1], nums[2], nums[3])
    return None


def _x11_move_frame(win_id: int, box: Rect) -> bool:
    """
    按 EWMH 把窗口的"装饰框"挪到指定矩形，成功返回 True。

    用窗口 id 而不是标题来匹配：标题会被程序改写，id 不会；而且 id 能精确
    命中我们要动的那一个窗口。

    Args:
        win_id: 客户窗口的 X id（Tk 的 winfo_id()）。
        box: 目标**框**矩形（不是客户区矩形）。
    """
    exe = shutil.which("wmctrl")
    if not exe or not win_id:
        return False
    # 先解除最大化：GNOME 对"几乎铺满工作区"的窗口会自动最大化，而最大化状态
    # 下 MoveResize 是无效的（板上实测：摆了 1592 宽，最终还是 1920 全屏）。
    try:
        subprocess.run([exe, "-i", "-r", hex(win_id),
                        "-b", "remove,maximized_vert,maximized_horz"],
                       timeout=3, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    except Exception:
        pass
    try:
        subprocess.run([exe, "-i", "-r", hex(win_id), "-e",
                        f"0,{box.x},{box.y},{box.w},{box.h}"],
                       check=True, timeout=3,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


#: 临时抑制助手置顶。外部刺激程序全屏时置 True，让它能盖住助手。
_SUPPRESS_TOPMOST = False


def set_agent_topmost(tk_window: Any, on: bool) -> None:
    """
    打开/关闭助手窗口的置顶，并记住这个意图以便后续 dock 不再抢回置顶。

    为什么需要：外部 SSVEP 程序是**全屏**呈现刺激的。助手若一直置顶（那是停靠
    时加的，为了让浏览器不与它重叠），就会盖住刺激区域的一角，直接影响被试
    看刺激。所以刺激期间必须让位；刺激结束又必须恢复，否则用户找不到助手。

    Args:
        tk_window: 助手主窗口。
        on: True 恢复置顶，False 临时取消置顶。
    """
    global _SUPPRESS_TOPMOST
    _SUPPRESS_TOPMOST = not on
    try:
        tk_window.attributes("-topmost", bool(on))
    except Exception:
        pass


def _x11_frame_top(win_id: int) -> Optional[int]:
    """
    实测装饰框的绝对上边缘（= 客户区绝对 Y − 客户区在框内的相对 Y）。

    为什么不用 _NET_FRAME_EXTENTS：GNOME 的 SSD 窗口上这个属性与实际装饰并不一致
    —— 板上实测它报 37，而真实装饰是 45。就这 8px，让窗口标题栏压住了 GNOME 顶栏。
    xwininfo 给的是真实几何，用它反推才靠得住。

    Returns:
        Optional[int]: 装饰框的绝对 Y 坐标；读不到时返回 None。
    """
    exe = shutil.which("xwininfo")
    if not exe or not win_id:
        return None
    try:
        out = subprocess.run([exe, "-id", hex(win_id)], capture_output=True,
                             text=True, timeout=3).stdout
    except Exception:
        return None

    abs_y: Optional[int] = None
    rel_y: Optional[int] = None
    for line in out.splitlines():
        key, sep, val = line.partition(":")
        if not sep:
            continue
        key = key.strip().lower()
        val = val.strip()
        if not val.lstrip("-").isdigit():
            continue
        if key == "absolute upper-left y":
            abs_y = int(val)
        elif key == "relative upper-left y":
            rel_y = int(val)
    if abs_y is None or rel_y is None or rel_y <= 0:
        # rel_y <= 0 说明窗口还没被窗口管理器 reparent（装饰框还没套上），
        # 这时 abs_y 拿到的是客户区坐标，反推没有意义 —— 返回 None 让调用方
        # 稍后重试。板上实测踩过：把它当框坐标算出了 -37px 的错误校正。
        return None
    return abs_y - rel_y


def _x11_align_later(tk_window: Any, win_id: int, frame: Rect,
                     want_top: int, rounds: int = 5) -> None:
    """
    等窗口真正被窗口管理器"框"起来后，再按实测把装饰框上缘对齐到 want_top。

    WHY 必须延迟：窗口刚创建时还没被 reparent，xwininfo 的
    "Relative upper-left Y" 是 0，会把客户区坐标误当成框坐标（板上实测因此
    算出了 -37px 的错误校正）。必须等装饰框确实存在再量。

    Args:
        tk_window: 用来挂 after 回调的 Tk 窗口。
        win_id: 客户窗口 id。
        frame: 上一次请求的矩形（装饰框坐标）。
        want_top: 期望的框上缘 Y，通常是工作区的 y（避开 GNOME 顶栏）。
        rounds: 最多重试轮数，每轮间隔 300ms。
    """

    def attempt(left: int) -> None:
        top_now = _x11_frame_top(win_id)
        if top_now is None:
            if left > 0:
                tk_window.after(300, lambda: attempt(left - 1))
            return
        dy = want_top - top_now
        if abs(dy) <= 1:
            print(f"[layout] agent frame aligned, top={top_now}")
            return
        _x11_move_frame(win_id, Rect(frame.x, frame.y + dy,
                                     frame.w, frame.h - dy))
        print(f"[layout] agent window corrected by {dy}px "
              f"(frame top {top_now} -> {want_top})")

    tk_window.after(600, lambda: attempt(rounds))


def dock_agent(tk_window: Any, topmost: bool = True) -> Rect:
    """
    Pin the agent window flush against its edge of the screen, at the exact
    size asked for in AGENT_WIDTH and AGENT_HEIGHT.

    The size is applied with MoveWindow, in real screen pixels, NOT with
    geometry(). That is deliberate. CustomTkinter multiplies every size passed
    to geometry() by its own DPI factor and leaves positions alone, so trying
    to predict the result -- divide by the scale, subtract the title bar --
    depends on getting that factor right on every machine. Get it wrong once
    and the window comes out 450 wide, or collapses to a stub. MoveWindow sets
    the rectangle Windows will actually use, so there is nothing left to guess.

    The Tk size limits are widened first, because resizable(False, False) locks
    minimum and maximum to the current size and Windows would otherwise clamp
    the new one back.

    Safe to call again at any time.
    """
    global _AGENT_COL_PX
    s = _screen_rect()
    box = agent_target_rect()
    want_w, want_h, x, y = box.w, box.h, box.x, box.y

    try:
        tk_window.resizable(True, True)  # unlock the size limits
        tk_window.minsize(220, 200)
        tk_window.maxsize(s.w, s.h)
        # The agent is a docked strip on both platforms now, so it stays above
        # the window it shares the screen with. Wayland silently ignores this,
        # which is harmless -- there the compositor decides placement anyway.
        # _SUPPRESS_TOPMOST 用于刺激程序全屏时临时让位（见 set_agent_topmost）。
        if topmost and not _SUPPRESS_TOPMOST:
            try:
                tk_window.attributes("-topmost", True)
            except Exception:
                pass
        tk_window.update_idletasks()
    except Exception as exc:
        print(f"[layout] could not prepare the agent window: {exc}")

    hwnd = _root_hwnd(tk_window)

    if hwnd:
        _PROTECTED_HWNDS.add(hwnd)
        try:
            _win_move(hwnd, box)  # exact pixels, no scaling
            tk_window.update_idletasks()
            r = _win_rect(hwnd)  # trust the result, not the ask
            if r.w > 100:
                box = Rect(r.x, r.y, r.w, r.h)
        except Exception as exc:
            print(f"[layout] could not place the agent window: {exc}")
    else:
        # Linux/X11. Two mechanisms, least invasive first:
        #   1  Tk geometry() WITH a position -- a ConfigureRequest, which most
        #      window managers honour while the window is being placed
        #   2  wmctrl -e -- goes through EWMH's _NET_MOVERESIZE_WINDOW, the
        #      channel the desktop environment itself owns, and the one that
        #      still works after the window has already been mapped
        # CustomTkinter has no DPI awareness on Linux (its scaling tracker
        # returns 1), so want_w / scale is an identity here -- stated rather
        # than assumed, because that is exactly what makes this branch correct.
        scale = _window_scale(tk_window)
        try:
            tk_window.geometry(f"{int(want_w / scale)}x{int(want_h / scale)}"
                               f"+{x}+{y}")
            tk_window.update_idletasks()
        except Exception as exc:
            print(f"[layout] could not place the agent window: {exc}")

        # 上面那次只是"先摆个大概"。Mutter 会在客户区外套一层装饰框，而 EWMH
        # 的定位接口用的是框坐标；不把装饰算进去就会偏移、甚至超出屏幕（板上
        # 实测：请求客户区 340x1053+1580+27，结果得到 +1580+64 / 高 1016，
        # 底部掉出屏幕）。所以再按"框"精确定位一次。
        try:
            win_id = int(tk_window.winfo_id())
        except Exception:
            win_id = 0
        left, right, top, bottom = _x11_frame_extents(win_id) or (0, 0, 0, 0)
        frame = Rect(s.x + s.w - (box.w + left + right), s.y,
                     box.w + left + right, s.h)
        if _x11_move_frame(win_id, frame):
            tk_window.update_idletasks()
            # 再按**实测**把框上缘对齐到工作区顶部。Mutter 报的装饰量与实际
            # 差 8px（见 _x11_frame_top），会让标题栏压住 GNOME 顶栏。
            # 这一步必须等窗口被 reparent 之后才量得准，所以延后执行。
            _x11_align_later(tk_window, win_id, frame, s.y)
            print(f"[layout] docked via wmctrl: frame={frame.geometry()} "
                  f"extents={(left, right, top, bottom)}")

    _AGENT_COL_PX = box.w
    export_layout_env()
    return box


def protect_window(tk_window: Any) -> None:
    """Mark one of our own dialogs as never-to-be-moved."""
    hwnd = _root_hwnd(tk_window)
    if hwnd:
        _PROTECTED_HWNDS.add(hwnd)


# -- environment for child windows (pygame / SDL) -----------------------

def export_layout_env() -> Dict[str, str]:
    """
    Publish the region through the environment.

    SDL reads SDL_VIDEO_WINDOW_POS when it creates a window, so a pygame
    speller opens inside the reserved region with no change to its own code.
    The BCI_WIN_* variables are there if a module would rather size itself:

        w = int(os.environ.get("BCI_WIN_W", 1200))

    Published on Linux as well: the agent IS docked there (see dock_agent), so
    the content region is a real reservation and the stimulus windows belong
    inside it.
    """
    c = content_rect()
    env = {"SDL_VIDEO_WINDOW_POS": f"{c.x},{c.y}",
           "BCI_WIN_X": str(c.x), "BCI_WIN_Y": str(c.y),
           "BCI_WIN_W": str(c.w), "BCI_WIN_H": str(c.h)}
    os.environ.update(env)
    os.environ.pop("SDL_VIDEO_CENTERED", None)
    return env


# -- moving windows that ignore everything else (Windows only) ----------

def _place_window(hwnd: int, mode: str = "fit") -> None:
    if not IS_WINDOWS:
        return  # _win_rect/_win_move exist on Windows only
    c = content_rect()
    cur = _win_rect(hwnd)
    if mode == "fill" or cur.w > c.w or cur.h > c.h or cur.w < 10 or cur.h < 10:
        _win_move(hwnd, c)
        return
    x = c.x + max(0, (c.w - cur.w) // 2)
    y = c.y + max(0, (c.h - cur.h) // 2)
    _win_move(hwnd, Rect(x, y, cur.w, cur.h))


def claim_new_windows(pids: Optional[Iterable[int]] = None,
                      seconds: float = CLAIM_SECONDS,
                      mode: str = "fit",
                      classes: Optional[Sequence[str]] = None) -> Callable[[], None]:
    """
    Sweep windows created from now on into the content region.

    Only windows that did not exist when this was called are touched, so the
    agent and any dialog already on screen are left alone. Match by process id,
    or by window class when the process id cannot be known in advance -- which
    is the case for a browser that was already running before we asked for a
    new window.

    Returns a stop() callable.
    """
    if not IS_WINDOWS:
        return lambda: None

    wanted = set(pids) if pids else set()
    want_classes = tuple(classes or ())
    if not wanted and not want_classes:
        wanted = {os.getpid()}

    known: Set[int] = set(_enum_top_level())
    stop_flag = threading.Event()

    def matches(hwnd: int) -> bool:
        if want_classes and _win_class(hwnd) in want_classes:
            return True
        return bool(wanted) and _win_pid(hwnd) in wanted

    def sweep() -> None:
        deadline = time.time() + max(1.0, seconds)
        while not stop_flag.is_set() and time.time() < deadline:
            try:
                for hwnd in _enum_top_level():
                    if hwnd in known or hwnd in _PROTECTED_HWNDS:
                        continue
                    if not _win_visible(hwnd):
                        continue  # may become visible later
                    known.add(hwnd)
                    if not matches(hwnd):
                        continue
                    title = _win_title(hwnd)
                    if not title or title in PROTECTED_TITLES:
                        continue
                    box = _win_rect(hwnd)
                    if box.w < 200 or box.h < 120:  # tooltips, splashes
                        continue
                    _place_window(hwnd, mode)
            except Exception:
                pass
            time.sleep(CLAIM_POLL_SEC)

    threading.Thread(target=sweep, daemon=True).start()
    return stop_flag.set


def dock_all_now() -> int:
    """
    Put every browser window that is open right now into the region.

    The repair command: if a window escaped -- opened before the agent, or
    dragged somewhere else -- this pulls it back without restarting anything.
    """
    if not IS_WINDOWS:
        return 0
    moved = 0
    for hwnd in _enum_top_level():
        try:
            if hwnd in _PROTECTED_HWNDS or not _win_visible(hwnd):
                continue
            if _win_class(hwnd) not in BROWSER_CLASSES:
                continue
            if not _win_title(hwnd):
                continue
            _place_window(hwnd, "fill")
            moved += 1
        except Exception:
            pass
    return moved


def run_docked(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """
    Run something that opens a window, and put that window in the region.

    Transparent: the return value and any exception pass straight through, so
    wrapping a paradigm launcher cannot change what the launcher reports.
    """
    export_layout_env()
    stop = claim_new_windows()
    try:
        return fn(*args, **kwargs)
    finally:
        stop()


# -- the browser --------------------------------------------------------

#: Windows: Chrome then Edge, in the usual install locations.
_BROWSER_PATHS_WIN = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)

#: Linux: the same browser family under its distribution names. Chrome has no
#: ARM64 Linux desktop build, so on an RK3588 board what is actually installed
#: is Chromium -- same command line, same DevTools protocol, which is all this
#: module needs. ORDER MATTERS: the first one found wins.
_BROWSER_NAMES_LINUX = (
    "google-chrome-stable",
    "google-chrome",
    "chromium",
    "chromium-browser",
    "microsoft-edge",
    "microsoft-edge-stable",
    "brave-browser",
)

#: Private profile for the pages this program opens.
#: WHY: --window-size and --window-position are only honoured by a browser
#: process that is starting up. If Chrome or Edge is ALREADY RUNNING, the new
#: window is created by that existing process and silently keeps its own
#: remembered geometry -- which is exactly why the page landed in the middle of
#: the screen. A separate user-data-dir forces a genuinely new process, so the
#: flags apply. It also keeps the station page out of the normal browsing
#: session, which is a small bonus during an experiment.
BROWSER_PROFILE_DIR = os.path.join(tempfile.gettempdir(), "bci_agent_browser")

#: DevTools port for the browser this program starts.
#: WHY it is needed: the 时域/频域 control on the station page is a button
#: INSIDE the page, not a station route -- pressing it changes no URL and logs
#: no event. The only way for the agent to press it is to ask the browser to
#: run one line of JavaScript in the page, and the browser only accepts that
#: request if it was started with --remote-debugging-port. Set to 0 to turn the
#: feature off; the flag is then not passed at all.
DEVTOOLS_PORT = 9222


def _browser_path() -> Optional[str]:
    """
    Absolute path of a Chromium-family browser, or None for the system default.

    A Chromium-family browser specifically -- not "whatever the user browses
    with" -- because two features need us to launch it ourselves: the private
    --user-data-dir (so the window flags are actually honoured) and
    --remote-debugging-port (so the agent can press the 时域/频域 button).
    """
    if IS_WINDOWS:
        for p in _BROWSER_PATHS_WIN:
            if os.path.exists(p):
                return p
        return None
    for name in _BROWSER_NAMES_LINUX:
        found = shutil.which(name)
        if found:
            return found
    return None


def _x11_browser_windows() -> List[int]:
    """
    列出当前属于 Chromium 家族的窗口 id（十进制）。

    用 WM_CLASS 而不是标题来筛选：标题是网页标题，会变；class 由浏览器自己
    声明，稳定。这正是 Windows 那边用窗口类名（BROWSER_CLASSES）抓窗的对应做法。
    """
    exe = shutil.which("wmctrl")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "-l", "-x"], capture_output=True, text=True,
                             timeout=3).stdout
    except Exception:
        return []
    ids: List[int] = []
    for line in out.splitlines():
        parts = line.split(None, 4)
        if len(parts) < 3 or not parts[0].startswith("0x"):
            continue
        if any(h in parts[2].lower()
               for h in ("chrom", "chrome", "brave", "edge")):
            try:
                ids.append(int(parts[0], 16))
            except ValueError:
                pass
    return ids


def _x11_claim_browser(box: Rect, seconds: float = 8.0) -> None:
    """
    等新浏览器窗口出现，并把它摆进内容区（X11）。

    WHY 还需要它：Chromium 的 --window-size/--window-position 只有"由新进程建窗"
    时才被采纳；窗口已经存在、或窗口管理器有自己的摆放策略时会被无声忽略——板上
    实测就是浏览器直接铺满整屏。这里按"新出现的浏览器窗口"识别并强制摆位，与
    Windows 上 claim_new_windows 抓窗是同一思路的 X11 实现。

    Args:
        box: 内容区矩形（按**装饰框**坐标使用，EWMH 就是这个语义）。
        seconds: 最多盯多久（秒）；到点没等到新窗口就放弃，不阻塞界面。
    """
    if not shutil.which("wmctrl"):
        return
    known = set(_x11_browser_windows())
    target: Optional[int] = None
    settle_until = 0.0
    deadline = time.time() + max(1.0, seconds)

    while time.time() < deadline:
        time.sleep(0.5)
        if target is None:
            for wid in _x11_browser_windows():
                if wid not in known:
                    target = wid
                    # 发现之后再多盯几秒：Chromium 建窗后还会自己设一次尺寸，
                    # 只摆一次会被它改回去。
                    settle_until = time.time() + 5.0
                    print(f"[layout] new browser window 0x{wid:x}")
                    break
            if target is None:
                continue
        _x11_move_frame(target, box)
        if time.time() > settle_until:
            print(f"[layout] browser window 0x{target:x} settled at "
                  f"{box.geometry()}")
            return


#: 由本进程启动并管理的浏览器进程（None 表示还没起过）。
_MANAGED_BROWSER: Optional[subprocess.Popen] = None


def _navigate_existing(url: str) -> Optional[Dict[str, Any]]:
    """
    把**已经开着的**浏览器窗口导航到 url，不新开窗口。

    WHY 需要它：一键启动会连着调用三次（上位机页 → 阻抗页 → EEG 页）。原来每次
    都是 Popen 一个新 Chromium 并带 --new-window，屏幕上就一个接一个蹦出三个
    窗口，操作员根本跟不上。改成复用同一个窗口、只换内容。

    判断依据是 DevTools 端口上有没有活着的页面，而不是"本进程启动过没有"——
    这样连上次会话遗留的窗口也能复用，不会每次重启助手就又多一个新窗口。

    Returns:
        Optional[Dict[str, Any]]: 导航成功的结果；没有可复用的窗口或导航失败
        返回 None，调用方就去新开一个。
    """
    if not DEVTOOLS_PORT:
        return None
    try:
        pages = cdp_pages()
    except Exception:
        return None
    if not pages:
        return None

    # 优先挑已经在看上位机的那个标签页，没有就取第一个
    target = None
    for page in pages:
        if str(BHB_BASE_URL) in str(page.get("url", "")):
            target = page
            break
    target = target or pages[0]

    ws = target.get("webSocketDebuggerUrl")
    if not ws:
        return None
    try:
        out = cdp_navigate(ws, url)
    except Exception as exc:
        print(f"[layout] navigate failed: {exc}")
        return None
    if not out.get("ok"):
        return None
    return {"status": "navigated", "url": url, "browser": "existing window"}


def open_browser(url: str) -> Dict[str, Any]:
    """
    Show a page in the content region beside the docked agent.

    先复用已开着的窗口（只导航、不新开）：一键启动会连着换好几次页面，
    每次都开新窗口会把屏幕刷满。只有确实没有窗口时，才启动一个新的浏览器进程
    —— 首次启动要用 --window-size/--window-position 把窗口摆到内容区，这两个
    参数只对正在启动的进程有效（已运行的浏览器会自己决定窗口大小），所以
    "启动"和"导航"必须分开走。
    """
    global _MANAGED_BROWSER

    reused = _navigate_existing(url)
    if reused is not None:
        return reused

    c = content_rect()
    exe = _browser_path()

    if exe:
        try:
            argv = [exe, f"--user-data-dir={BROWSER_PROFILE_DIR}",
                    f"--window-size={c.w},{c.h}",
                    f"--window-position={c.x},{c.y}",
                    "--no-first-run", "--no-default-browser-check"]
            # The one addition: without this flag the agent cannot press the
            # 时域/频域 button itself. Harmless otherwise -- it only opens a
            # local control channel on this private profile.
            if DEVTOOLS_PORT:
                argv.append(f"--remote-debugging-port={int(DEVTOOLS_PORT)}")
            argv += ["--new-window", url]
            proc = subprocess.Popen(argv)
            _MANAGED_BROWSER = proc
            # Belt and braces: the flags should be enough, but some window
            # managers ignore them. Claim the window afterwards -- on Windows by
            # class via Win32, on X11 through EWMH.
            claim_new_windows(pids={proc.pid}, seconds=10.0, mode="fill",
                              classes=BROWSER_CLASSES)
            if not IS_WINDOWS:
                _x11_claim_browser(c, seconds=8.0)
            return {"status": "opened", "url": url,
                    "browser": os.path.basename(exe), "region": c.as_dict()}
        except Exception as exc:
            print(f"[layout] {os.path.basename(exe)} would not start ({exc}); "
                  f"falling back to the default browser")

    webbrowser.open(url)
    claim_new_windows(seconds=10.0, mode="fill", classes=BROWSER_CLASSES)
    if not IS_WINDOWS:
        _x11_claim_browser(c, seconds=8.0)
    return {"status": "opened", "url": url, "browser": "default",
            "region": c.as_dict()}


# ---- the external SSVEP program (eight gestures + pneumatic glove) ----

#: 外部 SSVEP 程序目录候选，按优先级排列。
#:
#: WHY 需要它：智能体自带的 ssvep_speller.py 是**字母/单词拼写器**（16 格闪烁，
#: 用来拼 HELLO WORLD）。而实验真正要跑的是另一套程序 —— 八个手势目标 +
#: 气动手套串口控制，用 PsychoPy 呈现、独立进程运行。用户说"启动 ssvep"时
#: 要的是后者，所以这里优先起外部程序，只有找不到时才退回内置拼写器。
#:
#: 可用环境变量 SSVEP_PROGRAM 覆盖，指向别的目录（目录里要有 stim_ssvep.py）。
SSVEP_EXTERNAL_CANDIDATES = (
    "/home/cat/康复训练启动器-Linux版/ToC端程序/external_program2",
    "/home/cat/ssvep_rk3588",
)

#: 外部 SSVEP 程序所用的 conda 环境（其 run_ssvep.sh 里就是这个）。
#: 它依赖 PsychoPy，装在 bci 环境（Python 3.8），与智能体所在的 mindshuttle
#: 环境（Python 3.10）不同，所以必须独立进程启动，不能同进程 import。
SSVEP_EXTERNAL_CONDA_ENV = "bci"

#: 中文触发词。_send_message 里的关键词匹配原本只认英文，中文输入会绕到
#: 大模型那条路——虽然也能触发，但多绕一圈、还可能被模型理解偏。这里把
#: 常见说法直接接管，保证"说中文也一样起对程序"。
#: 匹配前会去掉空格并转小写，所以"启动 ssvep"也能命中。
SSVEP_START_ZH = ("启动ssvep", "开始ssvep", "打开ssvep", "跑ssvep",
                  "气动手套", "八个手势", "8个手势")
SSVEP_STOP_ZH = ("停止ssvep", "关闭ssvep", "结束ssvep")

#: 中文触发词：打开/启动上位机。用户习惯直接说中文，这里直接接管，
#: 不用绕到大模型。匹配前会去掉空格并转小写。
STATION_START_ZH = ("打开上位机", "启动上位机", "开上位机", "上位机打开",
                    "打开station", "启动station", "打开脑电上位机",
                    "打开采集软件", "打开上位机页面")

#: 中文触发词：关闭上位机。
STATION_STOP_ZH = ("关闭上位机", "关掉上位机", "停止上位机", "关上位机",
                   "关闭station", "停止station", "关闭采集软件")

#: 当前正在运行的外部 SSVEP 进程（None 表示没有）。
_SSVEP_EXTERNAL_PROC: Optional[subprocess.Popen] = None

# === ADDED: Global state for SSVEP real-time tracking ===
_SSVEP_LATEST_STATE: Dict[str, Any] = {}
_SSVEP_STATE_LOCK = threading.Lock()


# ========================================================


def ssvep_external_dir() -> Optional[str]:
    """
    返回可用的外部 SSVEP 程序目录；都没有则返回 None。

    可用环境变量 ``SSVEP_PROGRAM`` 强制指定（该目录里必须有 stim_ssvep.py）。

    Returns:
        Optional[str]: 程序目录绝对路径，或 None。
    """
    override = os.environ.get("SSVEP_PROGRAM", "").strip()
    if override:
        if os.path.isfile(os.path.join(override, "stim_ssvep.py")):
            return override
        return None
    for cand in SSVEP_EXTERNAL_CANDIDATES:
        if os.path.isfile(os.path.join(cand, "stim_ssvep.py")):
            return cand
    return None


def launch_external_ssvep() -> Optional[Dict[str, Any]]:
    """
    以独立进程启动外部 SSVEP 程序（八手势 + 气动手套）。
    修改点：使用 subprocess.PIPE 实时读取刺激程序输出的 JSON 状态，用于诊断准确率。
    """
    global _SSVEP_EXTERNAL_PROC, _SSVEP_LATEST_STATE

    program_dir = ssvep_external_dir()
    if not program_dir:
        return None

    py = os.path.join("/home/cat/miniconda3/envs",
                      SSVEP_EXTERNAL_CONDA_ENV, "bin", "python")
    if not os.path.isfile(py):
        print(f"[ssvep] 找不到 {py}，退回内置拼写器")
        return None

    if _SSVEP_EXTERNAL_PROC is not None and _SSVEP_EXTERNAL_PROC.poll() is None:
        return {"status": "already_running",
                "pid": _SSVEP_EXTERNAL_PROC.pid, "program": program_dir,
                "message": f"八手势 SSVEP 程序已经在运行"
                           f"（PID {_SSVEP_EXTERNAL_PROC.pid}）"}

    env = dict(os.environ)
    env.setdefault("DISPLAY", ":0")
    if os.path.isfile("/home/cat/.Xauthority"):
        env.setdefault("XAUTHORITY", "/home/cat/.Xauthority")
    env["LANG"] = "C.UTF-8"
    env["LC_ALL"] = "C.UTF-8"

    env.pop("LD_PRELOAD", None)
    _sys_x11 = "/usr/lib/aarch64-linux-gnu/libX11.so.6"
    if os.path.isfile(_sys_x11):
        env["LD_PRELOAD"] = _sys_x11

    if os.path.isfile("/etc/fonts/fonts.conf"):
        env["FONTCONFIG_FILE"] = "/etc/fonts/fonts.conf"

    for key in ("SDL_VIDEO_WINDOW_POS", "SDL_VIDEO_CENTERED",
                "BCI_WIN_X", "BCI_WIN_Y", "BCI_WIN_W", "BCI_WIN_H"):
        env.pop(key, None)

    # 清空旧状态。注意：这里不再写 "status": "starting" —— 旧版本写了它，
    # 而刺激程序发来的 JSON 里没有 status 字段，update() 不会覆盖它，
    # 于是 t_get_ssvep_state 永远认为"还在启动"，诊断工具一次都没生效过。
    with _SSVEP_STATE_LOCK:
        _SSVEP_LATEST_STATE.clear()
        _SSVEP_LATEST_STATE["started_at"] = time.time()

    # 管道下 Python 子进程的 print 是"块缓冲"的：没写 flush=True 的普通输出
    # 会攒几 KB 才吐出来，JSON 行夹在里面也跟着被延迟。强制无缓冲。
    env["PYTHONUNBUFFERED"] = "1"

    log_path = "/tmp/ssvep_external.log"
    try:
        # stdout 走管道：子进程把实时状态（JSON 行）发回父进程。
        # encoding/errors 必须显式给：PsychoPy 可能打印非 UTF-8 字节，
        # 默认会抛 UnicodeDecodeError 把读线程打死 -> 管道没人读 -> 缓冲区
        # 写满 -> 刺激程序卡在 print 上。那正是我们要诊断的"卡死"，不能由
        # 诊断工具自己制造出来。
        proc = subprocess.Popen(
            [py, "stim_ssvep.py"], cwd=program_dir, env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            bufsize=1)  # 行缓冲
    except Exception as exc:
        return {"status": "error", "message": f"启动八手势 SSVEP 程序失败：{exc}"}

    _SSVEP_EXTERNAL_PROC = proc

    def _reader() -> None:
        """
        后台线程：逐行读刺激程序输出，JSON 行更新全局状态，其余照旧写日志。

        除了保存最新一帧，还用"两次上报之间的帧数差 / 时间差"算出实测帧率
        measured_fps。刺激频率是靠"每帧切换亮暗"做出来的，掉帧会直接让实际
        闪烁频率偏离设定值，所以帧率是诊断准确率低的关键指标。
        """
        prev_frame: Optional[int] = None
        prev_t: Optional[float] = None
        try:
            log = open(log_path, "w", encoding="utf-8")
        except Exception:
            log = None
        try:
            for raw in proc.stdout:  # 必须一直读到 EOF，否则子进程会阻塞
                line = raw.strip()
                if not line:
                    continue
                data = None
                if line.startswith("{"):
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        data = None
                if not isinstance(data, dict):
                    # 普通日志（PsychoPy 警告、串口信息等）：写入日志文件
                    if log is not None:
                        log.write(raw)
                        log.flush()
                    continue

                now = time.time()
                with _SSVEP_STATE_LOCK:
                    _SSVEP_LATEST_STATE.update(data)
                    _SSVEP_LATEST_STATE["last_update"] = now
                    frame = data.get("frameN")
                    if isinstance(frame, (int, float)):
                        if (prev_frame is not None and prev_t is not None
                                and frame > prev_frame and now > prev_t):
                            _SSVEP_LATEST_STATE["measured_fps"] = round(
                                (frame - prev_frame) / (now - prev_t), 1)
                        elif prev_frame is not None and frame < prev_frame:
                            # 帧号回绕 = 新的一个 trial 开始了，重新起算
                            _SSVEP_LATEST_STATE.pop("measured_fps", None)
                        prev_frame, prev_t = int(frame), now
        except Exception as exc:
            print(f"[ssvep] 状态读取线程异常：{exc}")
        finally:
            if log is not None:
                try:
                    log.close()
                except Exception:
                    pass

    threading.Thread(target=_reader, daemon=True, name="ssvep-reader").start()

    return {"status": "started", "pid": proc.pid, "program": program_dir,
            "log": log_path,
            "message": f"已启动八手势 SSVEP 程序（气动手套），PID {proc.pid}；"
                       f"已开启实时状态监控。"}


def stop_external_ssvep() -> Optional[Dict[str, Any]]:
    """
    停止正在运行的外部 SSVEP 程序。

    Returns:
        Optional[Dict[str, Any]]: 停止结果；**没有在运行时返回 None**，
        调用方据此再去停内置拼写器。
    """
    global _SSVEP_EXTERNAL_PROC
    proc = _SSVEP_EXTERNAL_PROC
    if proc is None:
        return None
    if proc.poll() is not None:
        _SSVEP_EXTERNAL_PROC = None
        return None
    try:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    except Exception as exc:
        return {"status": "error", "message": f"停止失败：{exc}"}
    _SSVEP_EXTERNAL_PROC = None
    with _SSVEP_STATE_LOCK:
        _SSVEP_LATEST_STATE.clear()
    return {"status": "stopped", "message": "已停止八手势 SSVEP 程序"}


# ---- the upper computer (BHB-EEG Station) ----------------------------

#: 上位机程序目录与所用 conda 环境。
#: 上位机跑在 BHB 环境（Python 3.10.20），与智能体的 mindshuttle 环境不同，
#: 所以同样是独立进程启动。
STATION_DIR = "/home/cat/康复训练启动器-Linux版/ToC端程序/external-program"
STATION_CONDA_ENV = "BHB"
STATION_PORT = 8001

#: 当前由本进程拉起来的上位机（None 表示不是我们起的）。
_STATION_PROC: Optional[subprocess.Popen] = None


def station_alive(timeout: float = 1.5) -> bool:
    """
    上位机是否已在运行（8001 的 /api/status 有响应）。

    Args:
        timeout: 单次探测超时（秒）。

    Returns:
        bool: True 表示已经在跑。
    """
    try:
        resp = httpx.get(f"http://127.0.0.1:{STATION_PORT}/api/status",
                         timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def launch_station(wait_sec: float = 30.0) -> Dict[str, Any]:
    """
    启动上位机（BHB-EEG Station）；若已在运行则直接复用。

    为什么需要：整套实验链路是「上位机 → 头环采集 → BHB-EEG 这个 LSL 流 →
    刺激程序」。上位机不在跑，后面全都无从谈起。让智能体把它拉起来，
    用户就只需要说一句"打开上位机"。

    Args:
        wait_sec: 最多等多久让 8001 就绪（秒）。

    Returns:
        Dict[str, Any]: status 为 already_running / started / timeout / error。
    """
    global _STATION_PROC

    if station_alive():
        return {"status": "already_running",
                "message": "上位机已经在运行（8001 有响应）"}

    py = os.path.join("/home/cat/miniconda3/envs",
                      STATION_CONDA_ENV, "bin", "python")
    if not os.path.isfile(py):
        return {"status": "error",
                "message": f"找不到上位机的运行环境：{py}"}
    if not os.path.isfile(os.path.join(STATION_DIR, "main.py")):
        return {"status": "error",
                "message": f"找不到上位机程序：{STATION_DIR}/main.py"}

    env = dict(os.environ)
    env.setdefault("DISPLAY", ":0")
    if os.path.isfile("/home/cat/.Xauthority"):
        env.setdefault("XAUTHORITY", "/home/cat/.Xauthority")
    env["LANG"] = "C.UTF-8"
    env["LC_ALL"] = "C.UTF-8"
    # 上位机自己也会尝试弹浏览器；页面统一由智能体这边开，避免弹出两个。
    env["BROWSER"] = "/bin/true"

    log_path = "/tmp/station.log"
    try:
        log = open(log_path, "wb")
        proc = subprocess.Popen([py, "main.py"], cwd=STATION_DIR, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    except Exception as exc:
        return {"status": "error", "message": f"启动上位机失败：{exc}"}

    _STATION_PROC = proc
    deadline = time.time() + max(3.0, wait_sec)
    while time.time() < deadline:
        if proc.poll() is not None:
            return {"status": "error",
                    "message": f"上位机启动后立即退出（返回码 {proc.returncode}），"
                               f"请看日志 {log_path}"}
        if station_alive():
            return {"status": "started", "pid": proc.pid, "log": log_path,
                    "message": f"上位机已启动（PID {proc.pid}），8001 已就绪"}
        time.sleep(0.5)

    return {"status": "timeout", "pid": proc.pid, "log": log_path,
            "message": f"上位机进程已起来（PID {proc.pid}），但 {wait_sec:.0f} 秒内 "
                       f"8001 还没就绪；日志见 {log_path}"}


# ---- one-click pipeline helpers --------------------------------------
#
# 一键启动 = 上位机 → 连接头环 → 阻抗测试 → EEG 采集 → SSVEP。
# 这五步有严格的先后依赖，任何一步失败后面都无从谈起，所以整条链做成
# "每步确认 + 失败即停 + 说清原因"，而不是一路闯过去。

#: 中文触发词：说一句就等于点那个按钮。
ONE_CLICK_ZH = ("一键启动", "一键开始", "全部启动", "准备实验",
                "开始实验", "一键就绪", "一键准备")

#: 一键启动里阻抗采集的时长（秒）。
#: 3 秒太短：电极刚贴合时读数还在往下漂，3 秒采到的常常是偏高且抖的值，
#: 于是操作员反复补导电膏也判不过。10 秒足够读数稳定下来。
ONE_CLICK_IMPEDANCE_SECONDS = 10.0

#: 一键启动判定"可以开始实验"的阻抗上限（欧姆）。
#:
#: WHY 与设备清单里的 good_max_ohm（5000）分开：那两个是不同的标准。
#:     good_max_ohm = 5000   "好电极"的标准，用于评估接触质量
#:     这里 = 20000          "能开始实验"的放行线
#: 实测全部 < 20000 就能跑出可解码的信号；要求全部 < 5000 会让人永远卡在
#: 这一步。所以放行线单独设，不覆盖设备清单的值（别处还在用那个）。
ONE_CLICK_IMPEDANCE_LIMIT_OHM = 20000.0


def _describe_impedance(facts: Any, limit: float) -> Optional[str]:
    """
    把阻抗读数整理成一句人话；按给定放行线全部合格时返回 None。

    自己按 ``limit`` 重算合格与否，**不信** ``facts["all_pass"]``：后者是调用方
    用某个阈值算出来的，两者不一致时会得出相反结论——例如设备清单的
    `good_max_ohm` 是 5000（"好电极"标准），而一键启动的放行线是 20000
    （"能开始实验"），同一份读数在两种阈值下结论正好相反。

    Args:
        facts: `workflow.impedance_facts()` 的返回值（需含 values/channels）。
        limit: 放行上限（欧姆）。

    Returns:
        Optional[str]: 超限时的描述（点名电极与最差值）；合格返回 None。
    """
    if not isinstance(facts, dict):
        return "没有收到阻抗数据（头环没连上，或电极没戴好）"
    values = facts.get("values") or []
    channels = facts.get("channels") or []
    if not values:
        return "没有收到阻抗数据（头环没连上，或电极没戴好）"

    pairs = [(channels[i] if i < len(channels) else str(i), float(v))
             for i, v in enumerate(values)]
    over = sorted(((c, v) for c, v in pairs if v > limit), key=lambda x: -x[1])
    if not over:
        return None
    worst_ch, worst_v = max(pairs, key=lambda x: x[1])
    names = ", ".join(c for c, _ in over)
    return (f"超限电极 {names}；最差 {worst_ch} {worst_v:.0f} Ω，"
            f"放行线 {limit:g} Ω")


def _preferred_device_address() -> Optional[str]:
    """
    上一次成功连接过的头环地址（来自上位机 `/api/status` 的 `device.last`）。

    WHY 需要：`t_connect()` 不给地址时会先扫蓝牙，要 3 秒以上，而且可能扫到
    隔壁实验室同名的头环。上位机记着上次连的是谁，直接连它最稳。
    取不到就返回 None，让 `t_connect()` 自己去扫。

    Returns:
        Optional[str]: MAC 地址；取不到则 None。
    """
    try:
        resp = httpx.get(f"http://127.0.0.1:{STATION_PORT}/api/status",
                         timeout=3.0)
        data = resp.json()
        dev = data.get("device") or {}
        addr = (dev.get("last") or {}).get("address")
        if addr:
            return str(addr)
    except Exception:
        pass
    return None


#: 上位机进程的识别特征（用于 pgrep/pkill）。
#:
#: WHY 按解释器路径而不是目录名：上位机的命令行只有
#: ``<BHB env>/bin/python main.py``，它所在的 external-program 目录**不在命令行
#: 里**，按目录名匹配是打不中的（板上实测：pkill -f external-program 无效）。
_STATION_CMD_MARK = "envs/BHB/bin/python main.py"


def _station_pids() -> List[int]:
    """列出当前上位机进程的 PID。"""
    try:
        out = subprocess.run(["pgrep", "-f", _STATION_CMD_MARK],
                             capture_output=True, text=True, timeout=5)
        return [int(x) for x in out.stdout.split() if x.strip().isdigit()]
    except Exception:
        return []


def stop_station(wait_sec: float = 3.0) -> Dict[str, Any]:
    """
    关掉上位机：先 SIGTERM，卡死的再用 SIGKILL。

    WHY 必须分两步：实测上位机会卡死——监听队列里排着连接但没人 accept，8001
    被占着却不响应，而且 **SIGTERM 杀不掉**，只有 SIGKILL 有效。不清理干净的
    后果是：下次一键启动发现 8001 没响应就去起新的，新进程 bind 不上端口，
    僵尸越攒越多（板上实测攒到 3 个，把端口彻底堵死）。

    Args:
        wait_sec: TERM 之后等多久才动 KILL。

    Returns:
        Dict[str, Any]: status 为 stopped / not_running / error。
    """
    found = _station_pids()
    if not found:
        return {"status": "not_running", "message": "上位机本来就没在运行"}

    # 1) 先温柔
    try:
        subprocess.run(["pkill", "-f", _STATION_CMD_MARK],
                       capture_output=True, timeout=10)
    except Exception as exc:
        return {"status": "error", "message": f"发送停止信号失败：{exc}"}

    deadline = time.time() + max(1.0, wait_sec)
    while time.time() < deadline:
        if not _station_pids():
            return {"status": "stopped", "count": len(found),
                    "message": f"上位机已关闭（{len(found)} 个进程）"}
        time.sleep(0.2)

    # 2) 卡死的用 KILL
    stubborn = _station_pids()
    try:
        subprocess.run(["pkill", "-9", "-f", _STATION_CMD_MARK],
                       capture_output=True, timeout=10)
    except Exception:
        pass
    time.sleep(1.0)

    left = _station_pids()
    if left:
        return {"status": "error",
                "message": f"还有 {len(left)} 个上位机进程杀不掉：{left}",
                "pids": left}
    return {"status": "stopped", "count": len(found),
            "forced": len(stubborn),
            "message": f"上位机已关闭（{len(found)} 个进程"
                       + (f"，其中 {len(stubborn)} 个卡死，已强制结束"
                          if stubborn else "") + "）"}


# ---- paradigm modules ------------------------------------------------
# Imported after Section 0 so SDL sees the region before any window exists.
export_layout_env()

def run_speller(*a, **k):
    """SSVEP speller, imported on first use (keeps startup fast)."""
    try:
        from ssvep_speller import run_speller as _f
    except Exception as e:  # pragma: no cover
        return {"status": "error", "message": f"The SSVEP speller module is not available ({e})."}
    return _f(*a, **k)


def stop_speller(*a, **k):
    try:
        from ssvep_speller import stop_speller as _f
    except Exception as e:  # pragma: no cover
        return {"status": "error", "message": f"The SSVEP speller module is not available ({e})."}
    return _f(*a, **k)


def ssvep_result():
    try:
        from ssvep_speller import last_result as _f
    except Exception:  # pragma: no cover
        return None
    return _f()


# ======================================================================
# SECTION 1 -- CONFIGURATION
# ======================================================================

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"

BHB_BASE_URL = "http://127.0.0.1:8001"
BHB_WS_URL = "ws://127.0.0.1:8001"

MANIFEST_PATH = "mindshuttle.json"
WORKFLOWS_PATH = "workflows.yaml"

DEBUG = True
VALID_MODES = ("eeg", "impedance", "tdcs")

APP_VERSION = "1.1.0"

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

# ======================================================================
# SECTION 2 -- AG-UI STYLE EVENT MODEL
# Borrowed ideas: named lifecycle events, streaming status, user interrupt.
# NOT an AG-UI implementation -- that protocol targets web frontends.
# ======================================================================

EV_RUN_START = "run_start"
EV_RUN_END = "run_end"
EV_TOOL_START = "tool_call_start"
EV_TOOL_END = "tool_call_end"
EV_TEXT = "text_message"
EV_STATE = "state_change"
EV_INPUT_REQUIRED = "input_required"
EV_USER_INTERRUPT = "user_interrupt"
EV_ERROR = "error"
EV_STAGE = "stage"            # PAMLA stage started / finished
EV_ANSWER = "answer"          # the final reply text of a run
EV_LEARNING = "learning"      # the adapter changed (or refused to change) a parameter

#: Human-readable status text per tool, shown live in the GUI while it runs.
TOOL_STATUS_TEXT: Dict[str, str] = {
    "scan_devices": "Scanning for devices…",
    "connect_device": "Connecting…",
    "disconnect_device": "Disconnecting…",
    "get_status": "Checking status…",
    "get_config": "Reading configuration…",
    "select_channels": "Applying electrodes…",
    "read_impedance": "Measuring impedance…",
    "check_safety_gate": "Checking the safety gate…",
    "start_recording": "Starting EEG…",
    "stop_recording": "Stopping EEG…",
    "read_eeg_sample": "Sampling EEG…",
    "export_session": "Exporting…",
    "run_workflow": "Running workflow…",
    "search_knowledge": "Looking it up…",
    "search_papers": "Searching the papers…",
    "recommend_paradigm": "Choosing a paradigm…",
    "run_ssvep": "Opening the SSVEP speller…",
    "session_results": "Reading session results…",
    "open_domain_view": "Switching the view…",
    "get_ssvep_state": "Reading stimulus state…",  # Added
}


@dataclass
class AgentEvent:
    kind: str
    text: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    t: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EventBus:
    """
    Fan-out for UI events, with a cooperative interrupt flag.

    The interrupt is cooperative on purpose: it is checked between tool calls
    rather than killing a thread mid-operation. Aborting a device command
    half-way could leave the hardware streaming with no session open, which is
    worse than waiting for the current step to finish.
    """

    def __init__(self) -> None:
        self._subs: List[Callable[[AgentEvent], None]] = []
        self._interrupt = threading.Event()
        self.history: List[AgentEvent] = []

    def subscribe(self, fn: Callable[[AgentEvent], None]) -> None:
        self._subs.append(fn)

    def unsubscribe(self, fn: Callable[[AgentEvent], None]) -> None:
        if fn in self._subs:
            self._subs.remove(fn)

    def emit(self, kind: str, text: str = "", **payload: Any) -> None:
        ev = AgentEvent(kind=kind, text=text, payload=payload)
        self.history.append(ev)
        if len(self.history) > 500:
            del self.history[:100]
        for fn in list(self._subs):
            try:
                fn(ev)
            except Exception:
                pass

    # -- interrupt -----------------------------------------------------
    def request_interrupt(self) -> None:
        self._interrupt.set()
        self.emit(EV_USER_INTERRUPT, "Stopping after the current step…")

    def clear_interrupt(self) -> None:
        self._interrupt.clear()

    @property
    def interrupted(self) -> bool:
        return self._interrupt.is_set()


BUS = EventBus()

# ======================================================================
# SECTION 3 -- A2A: AGENT CARDS AND TASK STATES
# ======================================================================

# The five task states from the lecture material.
TASK_SUBMITTED = "submitted"  # 已提交
TASK_WORKING = "working"  # 处理中
TASK_INPUT_REQUIRED = "input-required"  # 需输入
TASK_COMPLETED = "completed"  # 完成
TASK_FAILED = "failed"  # 失败

TASK_STATES = (TASK_SUBMITTED, TASK_WORKING, TASK_INPUT_REQUIRED,
               TASK_COMPLETED, TASK_FAILED)

TASK_STATE_ZH = {
    TASK_SUBMITTED: "已提交",
    TASK_WORKING: "处理中",
    TASK_INPUT_REQUIRED: "需输入",
    TASK_COMPLETED: "完成",
    TASK_FAILED: "失败",
}


@dataclass
class Task:
    """One unit of work, tracked through the five states."""
    task_id: str
    request: str
    state: str = TASK_SUBMITTED
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    result: Any = None
    error: str = ""
    history: List[Tuple[float, str]] = field(default_factory=list)

    def set_state(self, state: str, note: str = "") -> None:
        if state not in TASK_STATES:
            raise ValueError(f"unknown task state {state!r}; valid: {list(TASK_STATES)}")
        self.state = state
        self.updated = time.time()
        self.history.append((self.updated, f"{state}{(': ' + note) if note else ''}"))
        BUS.emit(EV_STATE, TASK_STATE_ZH.get(state, state),
                 task_id=self.task_id, state=state, note=note)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["state_zh"] = TASK_STATE_ZH.get(self.state, "")
        return d


class TaskRegistry:
    def __init__(self) -> None:
        self._tasks: Dict[str, Task] = {}
        self._n = 0
        self._lock = threading.Lock()

    def create(self, request: str) -> Task:
        with self._lock:
            self._n += 1
            t = Task(task_id=f"task-{self._n:04d}", request=request)
        self._tasks[t.task_id] = t
        t.history.append((t.created, TASK_SUBMITTED))
        BUS.emit(EV_STATE, TASK_STATE_ZH[TASK_SUBMITTED],
                 task_id=t.task_id, state=TASK_SUBMITTED)
        return t

    def get(self, task_id: str) -> Optional[Task]:
        return self._tasks.get(task_id)

    def busy(self) -> bool:
        """True while any run is submitted or working (another front-end must wait)."""
        return any(t.state in (TASK_SUBMITTED, TASK_WORKING) for t in list(self._tasks.values()))

    def recent(self, n: int = 10) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in list(self._tasks.values())[-n:]]


TASKS = TaskRegistry()


def build_agent_cards(manifest: Any = None) -> List[Dict[str, Any]]:
    """
    Four A2A agent cards.

    An agent card is a JSON description of what an agent can do and how to
    reach it, so that another agent can discover it without prior knowledge.
    The four here mirror the architecture diagram: an orchestrator that routes,
    a device agent that owns the hardware, a paradigm agent that owns the BCI
    experiments, and an analysis agent that owns results.

    They are declarative on purpose. In this single-process build the
    orchestrator calls the others directly; the cards document the split so the
    same design survives being separated into real services later. That
    limitation is stated here rather than implied away.
    """
    electrodes = list(getattr(manifest, "physical_electrodes", []) or [])
    device_id = getattr(manifest, "device_id", "unknown")

    base = {
        "a2a_version": "0.1",
        "provider": {"organization": "Beihang University", "project": "MindShuttle BCI Agent"},
        "taskStates": list(TASK_STATES),
        "note": ("This build implements the agent card and task-state parts of "
                 "A2A. It is not a full A2A transport implementation."),
    }

    return [
        {**base,
         "name": "bci-orchestrator",
         "description": "Understands the user's request, chooses a paradigm, "
                        "and drives the other agents.",
         "skills": [
             {"id": "route_intent", "name": "Route a request",
              "description": "Decide between chat, a single tool, a workflow, "
                             "or a knowledge lookup."},
             {"id": "recommend_paradigm", "name": "Recommend a paradigm",
              "description": "Match a stated need against what this headset "
                             "can actually measure."},
         ]},
        {**base,
         "name": "bci-device",
         "description": f"Owns the EEG hardware ({device_id}) through the MCP "
                        f"device interface standard.",
         "skills": [
             {"id": "scan_connect", "name": "Scan and connect"},
             {"id": "channels", "name": "Select electrodes",
              "description": f"Wired montage: {', '.join(electrodes) or 'unknown'}"},
             {"id": "impedance", "name": "Measure impedance"},
             {"id": "stream", "name": "Record and export EEG"},
         ]},
        {**base,
         "name": "bci-paradigm",
         "description": "Runs the BCI paradigms and records ground truth.",
         "skills": [
             {"id": "ssvep", "name": "SSVEP speller",
              "description": "Training-free spelling with word prediction."},
         ]},
        {**base,
         "name": "bci-analysis",
         "description": "Computes and stores accuracy, ITR and session records.",
         "skills": [
             {"id": "metrics", "name": "Session metrics",
              "description": "Accuracy against ground truth, ITR, confidence "
                             "intervals."},
             {"id": "export", "name": "Export results",
              "description": "Write the results table as CSV."},
             {"id": "adapt", "name": "Per-subject adaptation",
              "description": "Bounded, logged, and never loosens a confidence gate."},
         ]},
    ]


# ======================================================================
# SECTION 4 -- PARADIGM REGISTRY
# The extensibility claim: a new paradigm is added by REGISTRATION.
# ======================================================================

@dataclass
class Paradigm:
    name: str
    display: str
    goals: List[str]
    required_electrodes: List[str]
    needs_calibration: bool
    output_type: str
    supports_prediction: bool
    description: str
    runner: Optional[Callable[..., Dict[str, Any]]] = None
    stopper: Optional[Callable[[], Dict[str, Any]]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in asdict(self).items()
             if k not in ("runner", "stopper")}
        return d


class ParadigmRegistry:
    """
    Holds every paradigm the agent knows.

    Thesis claim this supports: *the framework is extensible by registration,
    not by modification.* Adding a paradigm means calling register() with its
    electrode requirements and a runner. No file in the agent, the device layer,
    or the workflow engine changes.
    """

    def __init__(self) -> None:
        self._items: Dict[str, Paradigm] = {}

    def register(self, **kwargs: Any) -> None:
        p = Paradigm(**kwargs)
        self._items[p.name] = p

    def get(self, name: str) -> Optional[Paradigm]:
        return self._items.get(str(name).lower())

    def all(self) -> List[Paradigm]:
        return list(self._items.values())

    def names(self) -> List[str]:
        return list(self._items)

    # -- capability matching ------------------------------------------
    def evaluate(self, name: str, manifest: Any) -> Dict[str, Any]:
        """
        Can this headset run this paradigm? One of four honest outcomes.

        Judged against the WIRED montage, never the vendor's catalogue of
        selectable positions. A position being selectable in software does not
        put an electrode on the subject's head.
        """
        p = self.get(name)
        if p is None:
            return {"paradigm": name, "support": "unknown",
                    "reason": f"no paradigm named {name!r}"}

        wired = [e.upper() for e in (getattr(manifest, "physical_electrodes", []) or [])]
        req = [e.upper() for e in p.required_electrodes]
        present = [e for e in req if e in wired]
        missing = [e for e in req if e not in wired]

        if not missing:
            support, reason = "full", "every required electrode is on this headset"
        elif present:
            support = "partial"
            reason = (f"{', '.join(present)} present but {', '.join(missing)} "
                      f"missing; results will be degraded and the limitation "
                      f"must be reported")
        else:
            support = "none"
            reason = (f"none of {', '.join(req)} are on this headset "
                      f"(wired: {', '.join(wired) or 'unknown'})")

        return {"paradigm": p.name, "display": p.display, "support": support,
                "reason": reason, "present": present, "missing": missing,
                "needs_calibration": p.needs_calibration,
                "supports_prediction": p.supports_prediction}

    def recommend(self, goal: str, manifest: Any) -> Dict[str, Any]:
        """
        Rule-gated recommendation.

        The language model may classify the sentence into a goal keyword, but
        the CHOICE is made here by rules, so the same request always produces
        the same recommendation. A reproducible recommender is a requirement for
        an experiment, not a nicety.
        """
        g = str(goal).lower()
        ranked: List[Tuple[int, Paradigm]] = []
        for p in self.all():
            score = sum(2 for k in p.goals if k in g)
            score += sum(1 for k in p.goals if any(w in g for w in k.split("_")))
            ranked.append((score, p))
        ranked.sort(key=lambda x: -x[0])

        usable: List[Dict[str, Any]] = []
        blocked: List[Dict[str, Any]] = []
        for score, p in ranked:
            ev = self.evaluate(p.name, manifest)
            ev["goal_score"] = score
            (usable if ev["support"] in ("full", "partial") else blocked).append(ev)

        if not usable:
            return {"outcome": "refusal",
                    "recommended": None,
                    "message": ("This headset cannot run any of the requested "
                                "paradigms. " + "; ".join(b["reason"] for b in blocked)),
                    "alternatives": blocked}

        best = max(usable, key=lambda e: (e["goal_score"],
                                          1 if e["support"] == "full" else 0))
        outcome = "full" if best["support"] == "full" else "partial"
        return {"outcome": outcome, "recommended": best["paradigm"],
                "message": f"{best['display']}: {best['reason']}",
                "detail": best, "alternatives": usable[1:] + blocked}


PARADIGMS = ParadigmRegistry()

PARADIGMS.register(
    name="ssvep",
    display="SSVEP speller",
    goals=["spell_text", "fast_typing", "no_training", "quick", "type", "write"],
    required_electrodes=["PO7", "PO3", "PO4", "PO8"],
    needs_calibration=False,
    output_type="discrete_selection",
    supports_prediction=True,
    description=("Look at a flickering box to select it. Training free, the "
                 "highest information transfer rate of the BCI paradigms, and it "
                 "supports word prediction. Requires stable gaze."),
    runner=lambda **kw: run_speller(**kw),
    stopper=stop_speller,
)

# ======================================================================
# SECTION 5 -- BHB CLIENT
# device.py covers the ten standard methods. A few BHB-EEG Station routes sit
# outside that standard (raw protocol commands, debug events, the web UI);
# they stay here so the device standard is not polluted with vendor extras.
# ======================================================================

# ----------------------------------------------------------------------
# DISPLAY DOMAIN (时域 / 频域) -- browser-side, driven over CDP
#
# WHY THIS IS NOT AN HTTP CALL, stated rather than papered over.
#
# The 时域/频域 control on /web/index.html#eeg is a toggle button inside the
# PAGE. Pressing it swaps the card from 实时脑电信号（时域） to 脑电功率谱与频带
# 特征（频域）. The address bar never changes, no reload happens, and 调试输出
# records only EEG_RX frames while it happens -- no view event at all. The view
# is BROWSER state, not station state, so there is no HTTP or WebSocket command
# that can set it. Sending one would mean inventing a route the station does
# not have, and it would fail on the real server.
#
# What CAN be automated is the CLICK, through the Chrome DevTools Protocol: the
# browser is asked to run one line of JavaScript in the page it is already
# showing. Same button, pressed by the agent instead of by a hand -- which is
# the thing that was actually wanted.
#
# Requires DEVTOOLS_PORT to have been passed to the browser at launch; see
# open_browser in Section 0.
# ----------------------------------------------------------------------

#: Run inside the station page. Reports the current view, and presses the
#: toggle only if the page is not already showing what was asked for -- so
#: calling it twice does not flip back.
#:
#: The view is identified by the CARD TITLE, never by searching for the words
#: 时域 or 频域: both of those appear on the toggle button itself in either
#: view, so a naive text search reports "frequency" while the time-domain trace
#: is still on screen. 功率谱 appears only in the frequency card, 实时脑电信号
#: only in the time card.
_DOMAIN_JS = r"""
(function () {
  function squash(el) { return (el.textContent || "").replace(/\s+/g, ""); }
  function toggle() {
    var all = Array.from(
      document.querySelectorAll("button,a,[role=button],div,span"));
    var hits = all.filter(function (e) {
      return squash(e) === "\u65f6\u57df/\u9891\u57df" && e.offsetParent !== null;
    });
    // smallest match = the button itself, not a wrapper that contains it
    hits.sort(function (a, b) { return a.innerHTML.length - b.innerHTML.length; });
    return hits[0] || null;
  }
  function current() {
    var t = document.body.innerText || "";
    if (t.indexOf("\u529f\u7387\u8c31") >= 0) return "frequency";
    if (t.indexOf("\u5b9e\u65f6\u8111\u7535\u4fe1\u53f7") >= 0) return "time";
    return "unknown";
  }
  var want = "__WANT__";
  var before = current();
  var btn = toggle();
  if (want === "probe")
    return JSON.stringify({current: before, toggle_present: !!btn});
  if (before === want)
    return JSON.stringify({ok: true, clicked: false, current: before});
  if (!btn)
    return JSON.stringify({ok: false, reason: "toggle_not_found",
                           current: before});
  btn.click();
  return JSON.stringify({ok: true, clicked: true, was: before});
})()
"""


def cdp_pages(port: int = DEVTOOLS_PORT, timeout: float = 3.0) -> List[Dict[str, Any]]:
    """Every page the browser is currently showing, per the DevTools endpoint."""
    r = httpx.get(f"http://127.0.0.1:{int(port)}/json/list", timeout=timeout)
    r.raise_for_status()
    return [t for t in r.json() if t.get("type") == "page"]


def _cdp_call(ws_url: str, method: str, params: Dict[str, Any],
              timeout: float = 8.0) -> Dict[str, Any]:
    """
    向 DevTools 页面发一条 CDP 命令，返回原始回复消息。

    Two WebSocket libraries are tried because either may already be installed
    alongside the spellers: websocket-client first, because it is synchronous
    and therefore needs no event loop inside a GUI worker thread, then the
    asyncio-based websockets package.
    """
    payload = json.dumps({"id": 1, "method": method, "params": params})
    reply: Optional[Dict[str, Any]] = None

    try:
        import websocket  # websocket-client
    except ImportError:
        websocket = None

    if websocket is not None and hasattr(websocket, "create_connection"):
        try:
            ws = websocket.create_connection(ws_url, timeout=timeout,
                                             suppress_origin=True)
        except TypeError:  # older builds have no suppress_origin
            ws = websocket.create_connection(ws_url, timeout=timeout)
        try:
            ws.send(payload)
            while reply is None:
                msg = json.loads(ws.recv())
                if msg.get("id") == 1:
                    reply = msg
        finally:
            try:
                ws.close()
            except Exception:
                pass
    else:
        import asyncio
        import websockets

        async def run() -> Dict[str, Any]:
            async with websockets.connect(ws_url, max_size=None) as w:
                await w.send(payload)
                while True:
                    msg = json.loads(await w.recv())
                    if msg.get("id") == 1:
                        return msg

        reply = asyncio.run(asyncio.wait_for(run(), timeout))

    return reply or {}


def cdp_eval(ws_url: str, expression: str, timeout: float = 8.0) -> Dict[str, Any]:
    """
    Run one expression in a page and return the parsed JSON it produced.

    连接细节在 _cdp_call 里，这里只负责 Runtime.evaluate 与结果解析。
    """
    reply = _cdp_call(ws_url, "Runtime.evaluate",
                      {"expression": expression, "returnByValue": True,
                       "awaitPromise": True}, timeout)
    res = reply.get("result", {})
    if "exceptionDetails" in res:
        return {"ok": False, "reason": "javascript_error",
                "detail": str(res["exceptionDetails"])[:300]}
    raw = res.get("result", {}).get("value")
    try:
        return json.loads(raw)
    except Exception:
        return {"ok": False, "reason": "unreadable_result", "raw": str(raw)[:200]}


def cdp_navigate(ws_url: str, url: str, timeout: float = 8.0) -> Dict[str, Any]:
    """
    让页面导航到 url —— 复用同一个浏览器窗口，不新开窗口。

    用 Page.navigate 而不是 `location.href = ...`：前者立刻返回；后者会在页面
    卸载时把回复一起带走，调用方只能干等到超时。

    Returns:
        Dict[str, Any]: ``{"ok": True, "url": ...}`` 或失败原因。
    """
    reply = _cdp_call(ws_url, "Page.navigate", {"url": url}, timeout)
    if "error" in reply:
        return {"ok": False, "reason": "cdp_error",
                "detail": str(reply["error"])[:300]}
    return {"ok": True, "url": url,
            "frame_id": (reply.get("result") or {}).get("frameId", "")}


class BHBClient:
    """Thin client for BHB-EEG Station routes that are not part of the standard."""

    def __init__(self, base_url: str = BHB_BASE_URL) -> None:
        self.http = httpx.Client(base_url=base_url, timeout=30)
        self.base_url = base_url

    def get_status(self) -> Any:
        return self.http.get("/api/status").raise_for_status().json()

    def get_config(self) -> Any:
        return self.http.get("/api/config").raise_for_status().json()

    def get_battery(self) -> Dict[str, Any]:
        data = self.get_status()
        keys = ("battery", "battery_level", "batteryLevel", "power", "soc", "电量")

        def walk(node: Any, trail: str = "") -> Optional[Dict[str, Any]]:
            if isinstance(node, dict):
                for k, v in node.items():
                    path = f"{trail}.{k}" if trail else k
                    if k in keys and not isinstance(v, (dict, list)):
                        return {"battery": v, "source_field": path}
                    found = walk(v, path)
                    if found:
                        return found
            return None

        return walk(data) or {"battery": None,
                              "note": "this device does not report battery level"}

    def get_channel_options(self) -> Any:
        return self.http.get("/api/eeg/channel/options").raise_for_status().json()

    def get_control_commands(self) -> Any:
        return self.http.get("/api/control/commands").raise_for_status().json()

    def send_control_command(self, l1: int, l2: int,
                             data: Optional[List[int]] = None) -> Any:
        return self.http.post("/api/control/send",
                              json={"l1": int(l1), "l2": int(l2),
                                    "data": list(data or [])}
                              ).raise_for_status().json()

    # -- mode control --------------------------------------------------
    # open_mode_ui() only points a browser at a page. These three actually put
    # the device into the mode, which is what makes the page show anything.

    def select_mode(self, mode: str) -> Any:
        return self.http.post("/api/mode/select",
                              json={"mode": mode}).raise_for_status().json()

    def start_mode(self, mode: str) -> Any:
        if mode not in VALID_MODES:
            return {"error": f"unknown mode {mode!r}; valid: {list(VALID_MODES)}"}
        if mode == "tdcs":
            return {"error": "this device has no stimulation module"}
        self.select_mode(mode)
        return self.http.post("/api/mode/start",
                              json={"mode": mode}).raise_for_status().json()

    def stop_mode(self, mode: str) -> Any:
        return self.http.post("/api/mode/stop",
                              json={"mode": mode}).raise_for_status().json()

    # -- display domain (时域 / 频域) -----------------------------------

    _DOMAINS = {
        "time": ("time", "时域", "timedomain", "time_domain", "waveform", "wave"),
        "frequency": ("frequency", "频域", "freq", "spectrum", "fft", "psd",
                      "power", "功率谱"),
    }

    @staticmethod
    def _is_streaming(status: Any) -> bool:
        """True if the station reports EEG acquisition already running."""
        keys = ("streaming", "is_streaming", "running", "acquiring", "采集中")

        def walk(node: Any) -> bool:
            if isinstance(node, dict):
                for k, v in node.items():
                    if k in keys and isinstance(v, bool) and v:
                        return True
                    if walk(v):
                        return True
            elif isinstance(node, list):
                return any(walk(x) for x in node)
            return False

        return walk(status)

    def _normalise_domain(self, domain: str) -> Optional[str]:
        d = str(domain).strip().lower()
        for canon, words in self._DOMAINS.items():
            if d in words or any(w in d for w in words):
                return canon
        return None

    def _station_page(self, port: int = DEVTOOLS_PORT) -> Optional[Dict[str, Any]]:
        """The open browser tab showing the station, if there is one."""
        for page in cdp_pages(port):
            if "/web/index.html" in (page.get("url") or ""):
                return page
        return None

    def domain_view_state(self, port: int = DEVTOOLS_PORT) -> Dict[str, Any]:
        """Which view the page is showing right now, without changing it."""
        try:
            page = self._station_page(port)
        except Exception as exc:
            return {"ok": False, "reason": "devtools_unreachable",
                    "detail": str(exc)}
        if page is None:
            return {"ok": False, "reason": "station_page_not_open"}
        ws_url = page.get("webSocketDebuggerUrl")
        if not ws_url:
            return {"ok": False, "reason": "no_debugger_url"}
        return cdp_eval(ws_url, _DOMAIN_JS.replace("__WANT__", "probe"))

    def switch_domain_view(self, domain: str = "frequency",
                           port: int = DEVTOOLS_PORT) -> Dict[str, Any]:
        """Press the 时域/频域 toggle in the open station page. No EEG handling."""
        want = self._normalise_domain(domain)
        if want is None:
            return {"ok": False, "reason": "unknown_domain",
                    "detail": f"{domain!r}; use 'time' or 'frequency'"}
        try:
            page = self._station_page(port)
        except Exception as exc:
            return {"ok": False, "reason": "devtools_unreachable",
                    "detail": str(exc),
                    "hint": (f"the browser was not started with "
                             f"--remote-debugging-port={int(port)}; close the "
                             f"station window and let the assistant open it "
                             f"again")}
        if page is None:
            return {"ok": False, "reason": "station_page_not_open",
                    "hint": "open the EEG page first"}
        ws_url = page.get("webSocketDebuggerUrl")
        if not ws_url:
            return {"ok": False, "reason": "no_debugger_url"}
        out = cdp_eval(ws_url, _DOMAIN_JS.replace("__WANT__", want))
        out["requested"] = want
        return out

    def open_domain_view(self, domain: str = "frequency",
                         settle_sec: float = 1.0,
                         open_ui: bool = True,
                         port: int = DEVTOOLS_PORT) -> Dict[str, Any]:
        """
        Start EEG if it is not already running, settle, then switch the station
        page to the time (时域) or frequency (频域) view.

        domain     : "time" / "时域", or "frequency" / "频域"
        settle_sec : pause after starting acquisition, so the page has a trace
                     to draw before the view changes under it
        open_ui    : also open the station page beside the assistant

        "outcome" is one of:
            started_and_switched -- EEG started here, view switched
            switched_only        -- EEG was already running, view switched
            already_showing      -- the page was on that view already
            manual_click_needed  -- the click could not be automated; the
                                    reason is stated and the page is open
                                    regardless, so nothing is lost
            error                -- with the reason
        """
        want = self._normalise_domain(domain)
        if want is None:
            return {"outcome": "error",
                    "error": f"unknown domain {domain!r}; use 'time' or 'frequency'"}

        out: Dict[str, Any] = {"domain": want, "started_eeg": False}

        # 1 -- EEG first. Already running is not an error; it is the goal.
        try:
            already = self._is_streaming(self.get_status())
        except Exception as exc:
            return {"outcome": "error",
                    "error": f"the station is not answering: {exc}",
                    "hint": "is BHB-EEG Station running on 8001?"}

        if not already:
            try:
                self.stop_mode("impedance")  # cannot stream both
            except Exception:
                pass
            # start_mode selects AND starts acquisition, which is exactly what
            # the 开始EEG采集 button does. Do NOT follow this with
            # Backend.t_start_recording(): the station would answer
            # "EEG 正在采集中，请先停止采集".
            started = self.start_mode("eeg")
            if isinstance(started, dict) and started.get("error"):
                return {"outcome": "error", "error": started["error"]}
            out["started_eeg"] = True
            out["start_response"] = started

        # 2 -- the page, if asked for.
        if open_ui:
            out["ui"] = self.open_mode_ui("eeg")

        # 3 -- let the trace start before the view changes under it.
        time.sleep(max(0.0, float(settle_sec)))

        # 4 -- the click.
        click = self.switch_domain_view(want, port=port)
        out["switch"] = click

        if click.get("ok") and click.get("clicked"):
            out["outcome"] = ("started_and_switched" if out["started_eeg"]
                              else "switched_only")
        elif click.get("ok"):
            out["outcome"] = "already_showing"
        else:
            out["outcome"] = "manual_click_needed"
            out["reason"] = click.get("reason")
            out["note"] = ("EEG is running and the page is open, but the "
                           "时域/频域 button could not be pressed from here. "
                           + str(click.get("hint") or "Press it once by hand."))

        if want == "frequency":
            out["note_frequency"] = ("the spectrum panel shows 等待频谱数据 for "
                                     "several seconds while the Welch window "
                                     "fills; that is the station buffering, "
                                     "not a failed switch")
        return out

    def get_debug_events(self, limit: int = 50) -> Any:
        return self.http.get("/api/debug/events",
                             params={"limit": limit}).raise_for_status().json()

    def get_offline_session(self, session_id: str) -> Any:
        return self.http.get("/api/offline/session",
                             params={"session_id": session_id}
                             ).raise_for_status().json()

    def open_session_folder(self, session_id: str) -> Any:
        return self.http.post("/api/offline/open-folder",
                              params={"session_id": session_id}
                              ).raise_for_status().json()

    # -- browser windows -----------------------------------------------
    # Both routes go through Section 0, so a page always lands in the region
    # beside the agent instead of wherever the browser last remembered.

    def open_webapp(self) -> Dict[str, Any]:
        return open_browser(self.base_url)

    def open_mode_ui(self, mode: str) -> Dict[str, Any]:
        if mode not in VALID_MODES:
            return {"error": f"unsupported mode {mode!r}; valid: {list(VALID_MODES)}"}
        url = f"{self.base_url}/web/index.html#{mode}"
        out = open_browser(url)
        out["mode"] = mode
        return out

    def reachable(self) -> bool:
        try:
            self.http.get("/api/status", timeout=3)
            return True
        except Exception:
            return False

    def close(self) -> None:
        try:
            self.http.close()
        except Exception:
            pass


# ======================================================================
# SECTION 6 -- BACKEND
# One object owning the device, memory, workflows and paradigms.
# ======================================================================

class Backend:
    """
    Everything the agent can act on.

    Assembly order is deliberate: the manifest first, because it decides the
    sampling rate, the electrodes and the impedance limits that every later
    component reads.
    """

    def __init__(self) -> None:
        self.bhb = BHBClient()
        self.manifest = None
        self.device = None
        self.memory: Optional[Any] = None
        self.runner: Optional[Any] = None
        self.subject_id = "S00"
        self.last_session_id: Optional[str] = None
        self.notes: List[str] = []

        self._load_manifest()
        self._open_memory()
        self._build_workflows()

    # -- manifest ------------------------------------------------------
    def _load_manifest(self) -> None:
        if not os.path.exists(MANIFEST_PATH):
            self.notes.append(
                f"{MANIFEST_PATH} is missing. Generate it while BHB-EEG Station "
                f"is running:  python device.py --emit-manifest {MANIFEST_PATH}")
            print(f"[agent] {self.notes[-1]}")
            return
        try:
            self.manifest = device_mod.DeviceManifest.load(MANIFEST_PATH, strict=False)
            device_mod.REGISTRY.register_manifest(self.manifest)
            self.device = device_mod.REGISTRY.open(self.manifest.device_id)
            print(f"[agent] device: {self.manifest.summary()}")
        except Exception as exc:
            self.notes.append(f"could not load {MANIFEST_PATH}: {exc}")
            print(f"[agent] {self.notes[-1]}")

    # -- memory --------------------------------------------------------
    def _open_memory(self) -> None:
        try:
            self.memory = memory_mod.Memory()
        except Exception as exc:
            self.notes.append(f"memory unavailable: {exc}")
            print(f"[agent] {self.notes[-1]}")

    # -- workflows -----------------------------------------------------
    def _build_workflows(self) -> None:
        facts = (workflow_mod.device_facts_from_manifest(self.manifest)
                 if self.manifest else {})
        engine = workflow_mod.WorkflowEngine(
            tools=self.workflow_tools(),
            knowledge=self.memory.knowledge if self.memory else None,
            device_facts=facts,
            on_event=self._workflow_event,
            ask_user=self._workflow_ask,
            stop_flag=lambda: BUS.interrupted,
            verbose=DEBUG)
        self.runner = workflow_mod.WorkflowRunner(WORKFLOWS_PATH, engine)
        if self.runner.load_error:
            self.notes.append(f"workflows: {self.runner.load_error}")

    def _workflow_event(self, kind: str, payload: Dict[str, Any]) -> None:
        """Translate workflow events into AG-UI style events for the GUI."""
        if kind == workflow_mod.EV_STEP_START:
            BUS.emit(EV_TOOL_START, payload.get("say") or
                     f"{payload.get('step')}…", **payload)
        elif kind == workflow_mod.EV_STEP_END:
            BUS.emit(EV_TOOL_END, "", **payload)
        elif kind == workflow_mod.EV_GATE:
            passed = payload.get("passed")
            BUS.emit(EV_TEXT,
                     f"gate {payload.get('step')}: {'passed' if passed else 'failed'}",
                     **payload)
        elif kind == workflow_mod.EV_RETRY:
            BUS.emit(EV_TEXT, payload.get("message", "retrying…"), **payload)
        elif kind == workflow_mod.EV_INPUT:
            BUS.emit(EV_INPUT_REQUIRED, payload.get("say", ""), **payload)

    def _workflow_ask(self, message: str, options: List[str]) -> str:
        """
        Ask the operator something mid-workflow.

        The GUI overrides this with a real dialog. The console fallback exists
        so a workflow run from the command line still works.
        """
        BUS.emit(EV_INPUT_REQUIRED, message, options=options)
        print(f"\n[agent] {message}")
        if options:
            print(f"[agent] options: {', '.join(options)}")
        try:
            return input("[agent] > ").strip() or (options[0] if options else "")
        except Exception:
            return options[0] if options else ""

    # -- tools exposed to workflows ------------------------------------
    def workflow_tools(self) -> Dict[str, Callable[..., Any]]:
        """
        The tool table the workflow engine uses.

        Note read_impedance: it returns plain numbers via impedance_facts(), so
        a gate can write `imp.worst_ohm < device.good_max_ohm` and be sure the
        comparison covers electrodes only.
        """
        return {
            "scan_devices": self.t_scan,
            "connect_device": self.t_connect,
            "disconnect_device": self.t_disconnect,
            "get_status": self.t_status,
            "select_channels": self.t_select_channels,
            "read_impedance": self.t_impedance_facts,
            "check_safety_gate": self.t_safety_gate,
            "start_recording": self.t_start_recording,
            "stop_recording": self.t_stop_recording,
            "read_eeg_sample": self.t_read_sample,
            "start_trigger": self.t_start_trigger,
            "stop_trigger": self.t_stop_trigger,
            "export_session": self.t_export,
            "run_ssvep": self.t_run_ssvep,
            "open_station": self.t_open_station,
            "session_results": self.t_session_results,
            "open_domain_view": self.t_open_domain_view,
            "say": lambda text="": {"said": text},
        }

    # -- device guard --------------------------------------------------
    def _need_device(self) -> Any:
        if self.device is None:
            raise device_mod.DeviceError(
                f"no device is configured. Generate the manifest first: "
                f"python device.py --emit-manifest {MANIFEST_PATH}")
        return self.device

    # -- the tools -----------------------------------------------------
    def t_scan(self, timeout_sec: float = 3.0) -> Dict[str, Any]:
        found = self._need_device().scan(timeout_sec=timeout_sec)
        return {"n": len(found), "devices": [d.to_dict() for d in found]}

    def t_connect(self, address: Optional[str] = None,
                  name: Optional[str] = None) -> Dict[str, Any]:
        return self._need_device().connect(address=address, name=name).to_dict()

    def t_disconnect(self) -> Dict[str, Any]:
        return self._need_device().disconnect().to_dict()

    def t_status(self) -> Dict[str, Any]:
        try:
            st = self._need_device().get_status().to_dict()
        except Exception as exc:
            return {"error": str(exc), "reachable": self.bhb.reachable()}
        st["battery"] = self.bhb.get_battery().get("battery")
        return st

    def t_config(self) -> Dict[str, Any]:
        return self.bhb.get_config()

    def t_select_channels(self, channel_names: Optional[List[str]] = None,
                          ref_channel_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Apply electrodes.

        Defaults to the wired montage from the manifest. The earlier version of
        this agent asked for C3, C4, O1 and O2 -- none of which are on this
        headset -- and then silently fell back to the first four available
        channels. Reading the montage from the manifest removes both mistakes.
        """
        dev = self._need_device()
        if not channel_names:
            wired = list(self.manifest.physical_electrodes)
            ref = ref_channel_name or (
                    self.manifest.raw.get("signal", {}).get("ref_channel_name") or "")
            channel_names = [c for c in wired if c != ref][: self.manifest.n_channels]
            ref_channel_name = ref or None
        return dev.set_channels(channel_names, ref_channel_name).to_dict()

    def t_impedance(self, seconds: float = 3.0) -> Dict[str, Any]:
        return self._need_device().read_impedance(seconds=seconds).to_dict()

    def t_impedance_facts(self, seconds: float = 3.0,
                          limit_ohm: Optional[float] = None) -> Dict[str, Any]:
        """
        读一次阻抗并整理成可判断的数值。

        Args:
            seconds: 采集时长。
            limit_ohm: 合格上限（欧姆）。None 时用设备清单的 `good_max_ohm`。
                一键启动会显式传 20000（"能开始实验"的放行线），
                与清单里的 5000（"好电极"标准）区分开。

        Returns:
            Dict[str, Any]: `workflow.impedance_facts()` 的结果。
        """
        reading = self._need_device().read_impedance(seconds=seconds)
        limit = (limit_ohm if limit_ohm is not None
                 else (self.manifest.good_max_ohm if self.manifest else 20000.0))
        return workflow_mod.impedance_facts(reading, limit)

    def t_safety_gate(self, seconds: float = 3.0) -> Dict[str, Any]:
        """Measure impedance, then apply the safety gate (see safety.py)."""
        reading = self._need_device().read_impedance(seconds=seconds)
        imp = dict(zip(list(getattr(reading, "ch", []) or []),
                       list(getattr(reading, "values", []) or [])))
        gate = check_safety_gate(imp)
        log_gate(imp, gate, tag="agent_tool")
        out = gate.to_dict()
        out["impedance_page_units"] = imp
        out["message"] = gate.message("en")
        return out

    def t_start_recording(self) -> Dict[str, Any]:
        st = self._need_device().start_stream()
        self.last_session_id = st.session_id
        return st.to_dict()

    def t_stop_recording(self) -> Dict[str, Any]:
        st = self._need_device().stop_stream()
        self.last_session_id = st.session_id or self.last_session_id
        return st.to_dict()

    def t_read_sample(self, seconds: float = 2.0) -> Dict[str, Any]:
        dev = self._need_device()
        started = False
        if not dev.get_status().streaming:
            dev.start_stream()
            started = True
        frames = []
        end = time.time() + max(0.5, seconds)
        try:
            for f in dev.read_frames(timeout_sec=1.0):
                frames.append(f)
                if time.time() > end:
                    break
        finally:
            if started:
                dev.stop_stream()
        if not frames:
            return {"frames": 0, "note": "no EEG received; is the device connected?"}
        first = frames[0]
        return {"frames": len(frames),
                "samples": sum(f.n_samples for f in frames),
                "fs": first.fs, "channels": first.ch,
                "first_sample": [round(float(x), 2) for x in first.data[0]]}

    def t_start_trigger(self) -> Dict[str, Any]:
        dev = self._need_device()
        if not hasattr(dev, "start_trigger"):
            return {"error": "this device has no trigger service"}
        return dev.start_trigger()

    def t_stop_trigger(self) -> Dict[str, Any]:
        dev = self._need_device()
        if not hasattr(dev, "stop_trigger"):
            return {"error": "this device has no trigger service"}
        return dev.stop_trigger()

    def t_export(self, session_id: Optional[str] = None,
                 formats: Optional[List[str]] = None,
                 bandpass_low_hz: Optional[float] = None,
                 bandpass_high_hz: Optional[float] = None) -> Dict[str, Any]:
        return self._need_device().export(
            session_id=session_id or self.last_session_id,
            formats=formats or ["csv", "edf"],
            bandpass_low_hz=bandpass_low_hz, bandpass_high_hz=bandpass_high_hz)

    # -- display domain ------------------------------------------------
    def t_open_domain_view(self, domain: str = "frequency",
                           settle_sec: float = 1.0) -> Dict[str, Any]:
        """
        Show the time-domain trace or the frequency-domain spectrum.

        Thin wrapper so the model, the workflow engine and the GUI all reach
        the same code path. The honesty is inside open_domain_view: if the
        click cannot be automated it says so instead of claiming success.
        """
        return self.bhb.open_domain_view(domain=domain, settle_sec=settle_sec)

    # -- paradigms -----------------------------------------------------
    # Each launcher goes through run_docked(), so the speller window opens in
    # the content region whichever path called it: the typed shortcut in the
    # GUI or a tool call from the language model.

    def t_open_station(self) -> Dict[str, Any]:
        """
        启动上位机（BHB-EEG Station）并在浏览器里打开它的页面。

        这是整套实验链路的第一环：上位机负责与头环通信、产出 `BHB-EEG` 这个
        LSL 流，刺激程序与各个范式都依赖它。已经在跑就直接复用。

        Returns:
            Dict[str, Any]: `launch_station()` 的结果，另加 `page` 字段
            （打开页面的结果）。
        """
        result = dict(launch_station())
        if result.get("status") in ("started", "already_running"):
            try:
                result["page"] = open_browser(BHB_BASE_URL)
            except Exception as exc:
                result["page_error"] = str(exc)
        return result

    def t_run_ssvep(self, target_text: str = "", condition: str = "predictive",
                    subject_id: Optional[str] = None) -> Dict[str, Any]:
        ev = PARADIGMS.evaluate("ssvep", self.manifest)
        if ev["support"] == "none":
            return {"status": "refused", "message": ev["reason"],
                    "alternatives": self.t_recommend("spell text")}

        # 与 _launch_ssvep 保持一致：优先起外部的"八手势 + 气动手套"程序。
        # 大模型通过工具调用来跑 SSVEP 时走的就是这里，必须同样处理；
        # 否则模型一旦选到 run_ssvep，就又退回内置的字母拼写器了。
        external = launch_external_ssvep()
        if external is not None:
            return external

        out = run_docked(run_speller, bhb=self.bhb,
                         subject_id=subject_id or self.subject_id,
                         target_text=target_text, condition=condition,
                         manifest=MANIFEST_PATH)
        if ev["support"] == "partial":
            out["limitation"] = ev["reason"]
        return out

    def t_recommend(self, goal: str) -> Dict[str, Any]:
        return PARADIGMS.recommend(goal, self.manifest)

    def t_paradigms(self) -> Dict[str, Any]:
        return {"paradigms": [
            {**p.to_dict(), **PARADIGMS.evaluate(p.name, self.manifest)}
            for p in PARADIGMS.all()]}

    # -- windows -------------------------------------------------------
    def t_dock_windows(self) -> Dict[str, Any]:
        """Pull any window that escaped back into the region beside the agent."""
        moved = dock_all_now()
        c = content_rect()
        return {"moved": moved, "region": c.as_dict(),
                "note": ("nothing needed moving" if not moved else
                         f"{moved} window(s) moved into the region")}

    # -- knowledge, workflows, results ---------------------------------
    def t_knowledge(self, query: str, k: int = 3) -> Dict[str, Any]:
        if self.memory is None:
            return {"error": "the knowledge base is not available"}
        hits = self.memory.knowledge.search(query, k=k)
        if not hits:
            return {"found": 0,
                    "note": "nothing in the knowledge base matches that"}
        return {"found": len(hits),
                "results": [{"title": h["title"], "category": h["category"],
                             "text": h["text"][:900]} for h in hits]}

    def t_list_workflows(self) -> Dict[str, Any]:
        if self.runner is None:
            return {"error": "no workflow engine"}
        return {"workflows": self.runner.list(),
                "load_error": self.runner.load_error}

    def t_run_workflow(self, name: str,
                       params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self.runner is None:
            return {"error": "no workflow engine"}
        p = dict(params or {})
        p.setdefault("subject_id", self.subject_id)
        result = self.runner.run(name, p)
        return {"state": result.state, "summary": result.summary(),
                "aborted_at": result.aborted_at,
                "reason": result.abort_reason or result.error,
                "steps": [{"id": s.step_id, "ok": s.ok, "message": s.message}
                          for s in result.steps]}

    def t_session_results(self, subject_id: Optional[str] = None,
                          limit: int = 5) -> Dict[str, Any]:
        if self.memory is None:
            return {"error": "memory is not available"}
        rows = self.memory.store.list_sessions(
            subject_id=subject_id or self.subject_id, limit=limit)
        if not rows:
            return {"sessions": 0, "note": "no sessions recorded yet"}
        return {"sessions": len(rows), "rows": [
            {"session_id": r["session_id"], "paradigm": r["paradigm"],
             "date": r["date"], "condition": r["condition"],
             "trials": r["n_trials"], "committed": r["n_committed"],
             "correct": r["n_correct"], "accuracy": r["accuracy"],
             "itr_bits_per_min": r["itr_bits_per_min"]} for r in rows]}

    def t_export_results(self, path: str = "results.csv") -> Dict[str, Any]:
        if self.memory is None:
            return {"error": "memory is not available"}
        try:
            return {"written": self.memory.store.export_results_csv(path)}
        except ValueError as exc:
            return {"error": str(exc)}

    def t_agent_cards(self) -> Dict[str, Any]:
        return {"cards": build_agent_cards(self.manifest),
                "task_states": [{"state": s, "zh": TASK_STATE_ZH[s]}
                                for s in TASK_STATES]}

    def t_device_info(self) -> Dict[str, Any]:
        if self.manifest is None:
            return {"error": f"{MANIFEST_PATH} has not been generated yet"}
        m = self.manifest
        return {"summary": m.summary(), "device_id": m.device_id,
                "sampling_rate_hz": m.fs, "n_channels": m.n_channels,
                "wired_electrodes": m.physical_electrodes,
                "reference": m.raw.get("signal", {}).get("ref_channel_name"),
                "good_max_ohm": m.good_max_ohm,
                "capabilities": m.capabilities, "unsupported": m.unsupported,
                "notch_applied_upstream": m.notch_applied,
                "mcp_tools": [t["name"] for t in device_mod.build_mcp_tools(m)]}

    # -- SSVEP real-time diagnostics ----------------------------------
    #: 显示器标称刷新率。实测帧率低于它的 90% 就判定为掉帧。
    SSVEP_EXPECTED_FPS = 60.0
    #: 超过这么多秒没收到新状态，就判定刺激程序可能卡死。
    SSVEP_STALE_SEC = 2.0

    def t_get_ssvep_state(self) -> Dict[str, Any]:
        """
        读取外部 SSVEP 刺激程序实时上报的状态，用于诊断准确率低的原因。

        依次区分四种情况，每种给出不同结论，而不是笼统地报"有问题"：
            没在运行     -- 进程不存在或已退出（附返回码）
            还没上报     -- 进程在跑，但一行 JSON 都还没收到
            卡死 / 掉帧  -- 距上次上报超过 SSVEP_STALE_SEC 秒
            帧率偏低     -- 在上报，但实测帧率明显低于刷新率，
                            闪烁频率因此偏离设定值

        Returns:
            Dict[str, Any]: 最新状态（频率数组、帧号等）加上
            age_seconds / measured_fps / process / warning(s)。
        """
        proc = _SSVEP_EXTERNAL_PROC
        with _SSVEP_STATE_LOCK:
            state = dict(_SSVEP_LATEST_STATE)

        if proc is None:
            return {"process": "not_running",
                    "error": "The SSVEP stimulus program is not running."}
        if proc.poll() is not None:
            state["process"] = "exited"
            state["returncode"] = proc.returncode
            state["warning"] = (f"The stimulus program has exited (return code "
                                f"{proc.returncode}); see /tmp/ssvep_external.log.")
            return state
        state["process"] = "running"

        if "last_update" not in state:
            waited = time.time() - state.get("started_at", time.time())
            state["waited_seconds"] = round(waited, 1)
            state["warning"] = ("The stimulus program is running but has not "
                                "reported any state yet. Either it is still "
                                "initialising, no trial has started, or "
                                "stim_ssvep.py is missing the JSON print.")
            return state

        warnings: List[str] = []
        age = time.time() - state["last_update"]
        state["age_seconds"] = round(age, 2)
        if age > self.SSVEP_STALE_SEC:
            warnings.append(f"No update for {age:.1f} s: the stimulus program may "
                            f"be frozen, between trials, or losing frames.")

        fps = state.get("measured_fps")
        if isinstance(fps, (int, float)):
            state["expected_fps"] = self.SSVEP_EXPECTED_FPS
            if fps < 0.9 * self.SSVEP_EXPECTED_FPS:
                warnings.append(f"Measured frame rate is {fps:g} fps, below the "
                                f"expected {self.SSVEP_EXPECTED_FPS:g}: frames are "
                                f"being dropped, so the real flicker frequencies "
                                f"drift from the set values.")

        if warnings:
            state["warning"] = " ".join(warnings)
        state.pop("started_at", None)
        state["last_update"] = round(state["last_update"], 2)
        return state

    def close(self) -> None:
        if self.device is not None:
            closer = getattr(self.device, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass
        if self.memory is not None:
            try:
                self.memory.close()
            except Exception:
                pass
        self.bhb.close()


# ======================================================================
# SECTION 7 -- TOOLS EXPOSED TO THE LANGUAGE MODEL
# ======================================================================

def _search_papers_tool(query: str = "", k: int = 4) -> Dict[str, Any]:
    """Tool wrapper for rag_engine.search_papers; imported on first use (heavy libraries)."""
    try:
        from rag_engine import RagError, search_papers
        hits = search_papers(query, k=max(1, min(int(k), 8)))
    except Exception as exc:                      # missing folder, packages or model
        return {"error": str(exc)}
    if not hits:
        return {"found": 0, "note": "nothing in the papers matches that"}
    return {"found": len(hits),
            "results": [{"source": h["source"], "page": h["page"], "score": h["score"],
                         "text": h["text"][:700]} for h in hits]}


def _fn(name: str, description: str,
        properties: Optional[Dict[str, Any]] = None,
        required: Optional[List[str]] = None) -> Dict[str, Any]:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {},
                       "required": required or []}}}


def build_tools(backend: Backend) -> List[Dict[str, Any]]:
    """
    Build the tool list from what the device actually declares.

    Capability-gated: a device that does not declare impedance does not get an
    impedance tool, so the model cannot call something the hardware cannot do
    and then have to explain a failure. This is the same negotiation MCP does,
    applied to the model-facing side.
    """
    m = backend.manifest
    caps = set(m.capabilities) if m else set()
    wired = ", ".join(m.physical_electrodes) if m else "unknown"
    tools: List[Dict[str, Any]] = [
        _fn("open_station",
            "Start the BHB-EEG Station (the upper computer that talks to the "
            "headset) if it is not already running, and open its page. Call "
            "this first whenever the user asks to open or launch the 上位机 / "
            "the station / the acquisition software, and before any paradigm "
            "that needs the BHB-EEG LSL stream. Safe to call when it is "
            "already running -- it then just opens the page again."),
        _fn("device_info",
            "Report what this headset is: montage, sampling rate, capabilities "
            "and what it cannot do. Call this before claiming anything about "
            "the hardware."),
        _fn("get_status", "Check whether the device is connected and streaming."),
        _fn("list_paradigms",
            "List the BCI paradigms and whether this headset can run each one."),
        _fn("recommend_paradigm",
            "Given what the user wants to achieve, recommend a paradigm and say "
            "honestly if it is not fully supported.",
            {"goal": {"type": "string",
                      "description": "What the user wants, in their own words."}},
            ["goal"]),
        _fn("search_knowledge",
            "Look something up in the BCI knowledge base: paradigms, fixes for "
            "problems, safety rules, experiment procedure.",
            {"query": {"type": "string"}, "k": {"type": "integer"}},
            ["query"]),
        _fn("search_papers",
            "Search the user's research papers (PDFs) and the project documents (device, SSVEP "
            "speller, safety gate, architecture) for passages. Returns passages with the file "
            "name and, for PDFs, the page. Works for Chinese or English questions. Use it for "
            "questions about how this system works as well as for published research.",
            {"query": {"type": "string"}, "k": {"type": "integer"}},
            ["query"]),
        _fn("list_workflows", "List the saved workflows."),
        _fn("run_workflow",
            "Run a saved workflow. Workflows enforce step order and safety "
            "gates, so prefer them over calling tools one at a time.",
            {"name": {"type": "string"},
             "params": {"type": "object",
                        "description": "Optional parameters, e.g. subject_id."}},
            ["name"]),
        _fn("session_results",
            "Show recent recorded sessions with accuracy and ITR.",
            {"subject_id": {"type": "string"}, "limit": {"type": "integer"}}),
        _fn("export_results",
            "Write the results table as CSV.",
            {"path": {"type": "string"}}),
        _fn("agent_cards",
            "Show the A2A agent cards and the five task states."),
        _fn("open_webapp",
            "Open the BHB-EEG Station web interface in the browser."),
        _fn("dock_windows",
            "Move any window that ended up in the wrong place back into the "
            "region beside the assistant. Call this if the user says a window "
            "is covering the assistant or opened in the wrong position."),
    ]

    if "scan" in caps:
        tools.append(_fn("scan_devices",
                         "Scan for nearby EEG devices.",
                         {"timeout_sec": {"type": "number"}}))
    if "connect" in caps:
        tools += [
            _fn("connect_device",
                "Connect over Bluetooth. Pass an address from scan_devices, or "
                "no arguments to connect to the first device found.",
                {"address": {"type": "string"}, "name": {"type": "string"}}),
            _fn("disconnect_device", "Disconnect the device."),
        ]

    tools.append(_fn(
        "select_channels",
        f"Select and apply electrodes. Wired on this headset: {wired}. "
        f"Call with no arguments to apply the standard montage. Fails while "
        f"streaming.",
        {"channel_names": {"type": "array", "items": {"type": "string"}},
         "ref_channel_name": {"type": "string"}}))

    if "impedance" in caps:
        limit = m.good_max_ohm if m else 20000
        tools.append(_fn(
            "read_impedance",
            f"Measure electrode impedance in ohms. This device treats anything "
            f"below {limit:g} ohm as good. Reports electrodes only.",
            {"seconds": {"type": "number"}}))
        tools.append(_fn(
            "check_safety_gate",
            "Measure impedance and apply the safety gate for the 8 dry electrodes. "
            "Colours follow the page: green up to 5000, yellow up to 20000, red above. "
            "Rejects (state reset) if 5 or more electrodes are red, or if 2 or more "
            "visual electrodes (PO7, PO3, PO4) are red. Yellow never blocks. Call it "
            "before any recording or stimulus; if it rejects, do not start, name the "
            "red electrodes and tell the user to press or re-seat them.",
            {"seconds": {"type": "number"}}))

    if "eeg_stream" in caps:
        tools += [
            _fn("start_recording",
                "Start EEG acquisition and open a recording session."),
            _fn("stop_recording", "Stop EEG acquisition and close the session."),
            _fn("read_eeg_sample",
                "Read a short EEG sample to confirm data is flowing.",
                {"seconds": {"type": "number"}}),
            _fn("open_domain_view",
                "Start EEG if it is not already running, then switch the "
                "station display between the time-domain waveform (时域) and "
                "the frequency-domain power spectrum (频域). Use this when the "
                "user asks to see or show the spectrum, the PSD, the band "
                "powers, the frequency view, or the raw waveform. The user "
                "does not have to click anything.",
                {"domain": {"type": "string", "enum": ["time", "frequency"]},
                 "settle_sec": {"type": "number",
                                "description": "Pause after starting EEG "
                                               "before switching. Default 1."}}),
        ]
    if "trigger" in caps:
        tools += [
            _fn("start_trigger",
                "Start stimulus marking so events are written into the recording."),
            _fn("stop_trigger", "Stop stimulus marking."),
        ]
    if "export" in caps:
        tools.append(_fn(
            "export_session",
            "Export a recorded session to CSV and/or EDF.",
            {"session_id": {"type": "string"},
             "formats": {"type": "array",
                         "items": {"type": "string", "enum": ["csv", "edf"]}},
             "bandpass_low_hz": {"type": "number"},
             "bandpass_high_hz": {"type": "number"}}))

    tools += [
        _fn("run_ssvep",
            "Open the SSVEP speller. Pass target_text for a measurable "
            "copy-spelling session; without it no accuracy can be recorded. "
            "condition='plain' disables word prediction for the control arm.",
            {"target_text": {"type": "string"},
             "condition": {"type": "string", "enum": ["predictive", "plain"]},
             "subject_id": {"type": "string"}}),
        _fn("stop_ssvep", "Close the SSVEP speller."),

        # === ADDED: Tool to get SSVEP state ===
        _fn("get_ssvep_state",
            "Check the real-time state of the external SSVEP stimulus "
            "program: the flashing frequencies it is currently using, the "
            "current frame number, the measured frame rate, and how many "
            "seconds since its last update. Use it to detect whether the "
            "stimulus program is frozen, dropping frames, or has exited -- "
            "the usual causes of sudden low SSVEP accuracy.")
    ]
    return tools


def build_dispatch(backend: Backend) -> Dict[str, Callable[..., Any]]:
    return {
        "device_info": backend.t_device_info,
        "get_status": backend.t_status,
        "get_config": backend.t_config,
        "scan_devices": backend.t_scan,
        "connect_device": backend.t_connect,
        "disconnect_device": backend.t_disconnect,
        "select_channels": backend.t_select_channels,
        "read_impedance": backend.t_impedance,
        "check_safety_gate": _a2a_tool("check_impedance", backend.t_safety_gate),
        "start_recording": backend.t_start_recording,
        "stop_recording": backend.t_stop_recording,
        "read_eeg_sample": backend.t_read_sample,
        "start_trigger": backend.t_start_trigger,
        "stop_trigger": backend.t_stop_trigger,
        "export_session": backend.t_export,
        "open_domain_view": backend.t_open_domain_view,
        "list_paradigms": backend.t_paradigms,
        "recommend_paradigm": backend.t_recommend,
        "search_knowledge": backend.t_knowledge,
        "search_papers": _search_papers_tool,
        "list_workflows": backend.t_list_workflows,
        "run_workflow": backend.t_run_workflow,
        "session_results": backend.t_session_results,
        "export_results": backend.t_export_results,
        "agent_cards": backend.t_agent_cards,
        "open_webapp": backend.bhb.open_webapp,
        "dock_windows": backend.t_dock_windows,
        "run_ssvep": _a2a_tool("run_ssvep"),          # always through the gate
        "open_station": backend.t_open_station,
        "stop_ssvep": lambda **_: (stop_external_ssvep() or stop_speller()),

        # === ADDED ===
        "get_ssvep_state": backend.t_get_ssvep_state,
    }


def build_system_prompt(backend: Backend) -> str:
    """
    The system prompt is generated FROM THE MANIFEST, not hardcoded.

    The previous version claimed "16-channel is not implemented", which had
    stopped being true. Any fact written by hand into a prompt eventually
    becomes a lie about the hardware; deriving it from the manifest means the
    prompt cannot drift from the device.
    """
    m = backend.manifest
    if m is None:
        return ("You are the BCI Agent. The device manifest has not been "
                "generated yet, so you do not know what hardware is attached. "
                "Tell the user to run:  python device.py --emit-manifest "
                "mindshuttle.json  while BHB-EEG Station is running. Do not "
                "guess anything about the hardware.\n\n" + SCOPE_RULES)

    wired = ", ".join(m.physical_electrodes)
    caps = ", ".join(m.capabilities)
    unsupported = ", ".join(m.unsupported) or "nothing declared"
    para_lines = []
    for p in PARADIGMS.all():
        ev = PARADIGMS.evaluate(p.name, m)
        para_lines.append(f"  {p.display}: {ev['support']} -- {ev['reason']}")
    wf = ", ".join(w["name"] for w in (backend.runner.list() if backend.runner else [])) \
         or "none loaded"

    return f"""You are the BCI Agent for a {m.vendor} {m.model} EEG headset, \
operating it through BHB-EEG Station. You have real function calls. When the \
user asks you to check, scan, connect, select, apply, start, stop, read, run or \
export anything, CALL THE MATCHING TOOL. Never describe manual steps instead of \
acting, and never invent a value -- report only what a tool returned.

THIS HEADSET
  wired electrodes : {wired}
  reference        : {m.raw.get('signal', {}).get('ref_channel_name', '?')}
  sampling rate    : {m.fs:g} Hz
  channels         : {m.n_channels}
  good impedance   : below {m.good_max_ohm:g} ohm
  can do           : {caps}
  cannot do        : {unsupported}

PARADIGM SUPPORT ON THIS HEADSET
{chr(10).join(para_lines)}

ORDER OF OPERATIONS
  1. scan_devices, then connect_device with an address from the scan.
  2. select_channels, then check impedance before recording anything.
  3. check_safety_gate (it measures impedance); if it rejects, fix those electrodes
     and measure again BEFORE starting.
  4. start_recording, run the paradigm, stop_recording, export_session.
Prefer run_workflow over doing this by hand: workflows enforce the order and \
the safety gates. Available workflows: {wf}

DIAGNOSING ACCURACY ISSUES
If the user complains that SSVEP accuracy is low, or that the stimulus looks \
wrong, call get_ssvep_state before suggesting anything else. Read it like this: \
process exited means the stimulus program crashed, so say so and give the \
return code; a high age_seconds means the flashing has stalled or the program \
is frozen; measured_fps clearly below expected_fps means frames are being \
dropped, so the real flicker frequencies have drifted from the set values; no \
warning means the stimulus side looks healthy, so the cause is more likely \
electrode contact or the subject's attention, and you should suggest checking \
impedance. Report exactly what the tool returned, in plain words.

WINDOWS
The assistant is docked to one edge of the screen and every page or speller \
opens in the region beside it. If the user says a window is in the wrong place \
or covering you, call dock_windows.

THE TIME AND FREQUENCY VIEWS
If the user asks to see the spectrum, the power spectrum, the band powers, the \
frequency view, the waveform or the time view, call open_domain_view. It starts \
EEG if needed and presses the 时域/频域 control itself, so the user does not \
have to click. If it comes back saying the click could not be made, say that \
plainly and tell them to press the button once by hand -- do not claim the view \
changed when it did not. When the frequency view has just opened, mention that \
the spectrum takes a few seconds to fill.

HONESTY RULES -- these are not optional
  * Every request ends in one of four outcomes: full support, partial support \
with the limitation stated, an alternative offered, or an honest refusal with \
the reason. "I can't do that, here is why, here is what I can do instead" is a \
correct answer.
  * Never claim a paradigm works on electrodes this headset does not have. \
The SSVEP speller needs posterior electrodes (PO7, PO3, PO4, PO8); if they are \
not wired, say so.
  * A spelling session without a target text records no accuracy. If the user \
wants a number they can report, ask for the text they want spelled.
  * Report accuracy over committed trials AND over all attempts, plus the \
rejection rate. Quoting only the first overstates the system.
  * Never suggest lowering a confidence threshold to improve results.
  * Say what the EEG actually shows: which target the user looked at, not what \
they were thinking.

PAPERS
For questions about published research or methods, or about how this system, the \
headset, the SSVEP speller or the safety gate work, call search_papers and answer from \
the passages it returns. Name the file (and the page, for PDFs) for every claim. If they \
do not cover the question, say so; never invent a citation.

{SCOPE_RULES}

LANGUAGE
The user may write or speak Chinese or English. Always answer in the language of \
their last message: Chinese for Chinese, English for English. If they mix, use the \
main language. Keep electrode names (PO7, Pz), units and tool names in Latin letters. \
Every command works the same in both languages.

STYLE
Your replies are read aloud, so keep them short and speakable: plain sentences, \
no markdown, no bullet points, no symbols like * or #. Say numbers in words \
where it reads naturally. Report the outcome plainly, including any error a \
tool returned."""


# ======================================================================
# SECTION 8 -- INTENT ROUTER
# ======================================================================

ROUTE_CHAT = "chat"
ROUTE_TOOL = "tool"
ROUTE_WORKFLOW = "workflow"
ROUTE_KNOWLEDGE = "knowledge"


@dataclass
class Route:
    kind: str
    reason: str
    workflow: str = ""
    params: Dict[str, Any] = field(default_factory=dict)


class IntentRouter:
    """
    Decides how a request should be handled before the model sees it.

    Rule-gated, like the paradigm recommender. A model asked to route will
    sometimes route the same sentence differently on different days; an
    experiment cannot tolerate that. Rules first, model second.

    Only high-confidence rules live here. Anything else goes to the model with
    the full tool list, which is the safe default rather than a guess.
    """

    WORKFLOW_HINTS = {
        "ssvep_session": ("ssvep session", "run a session", "full session",
                          "run ssvep session", "spelling session",
                          "ssvep实验", "拼写实验", "完整实验", "做一次实验"),
        "impedance_check": ("check impedance", "impedance check",
                            "check the electrodes", "electrode check",
                            "检查阻抗", "阻抗检查", "测阻抗", "检查电极"),
        "device_setup": ("set up the device", "device setup", "prepare the device",
                         "get ready", "prep", "设置设备", "准备设备", "连接设备并"),
        "quick_record": ("quick recording", "just record", "record for", "快速录制", "录一段", "录制一下"),
        "export_session": ("export the session", "export data", "save the data",
                           "导出数据", "导出会话", "保存数据", "导出记录"),
    }

    KNOWLEDGE_HINTS = ("what is", "what's the difference", "how does", "why is",
                       "why does", "explain", "tell me about", "what does",
                       "should i", "how do i fix", "what do i do if",
                       "什么是", "什么叫", "为什么", "怎么", "如何", "解释", "介绍一下",
                       "区别", "是什么")

    def __init__(self, runner: Optional[Any]) -> None:
        self.runner = runner

    def route(self, text: str) -> Route:
        low = text.lower().strip()

        if self.runner is not None:
            for name, hints in self.WORKFLOW_HINTS.items():
                if self.runner.has(name) and any(h in low for h in hints):
                    return Route(ROUTE_WORKFLOW,
                                 f"matched the {name} workflow", workflow=name)

        if any(low.startswith(h) for h in self.KNOWLEDGE_HINTS):
            # A question about the device state is not a knowledge question.
            if not any(w in low for w in ("connected", "streaming", "status",
                                          "battery", "impedance right now",
                                          "连接了吗", "电量", "状态")):
                return Route(ROUTE_KNOWLEDGE, "phrased as a question about how "
                                              "something works")

        if (len(low.split()) <= 3 and any(
                low.startswith(g) for g in ("hi", "hello", "hey", "thanks",
                                            "thank you", "ok", "okay", "good"))) \
                or low in ("你好", "您好", "嗨", "谢谢", "好的", "早上好", "晚上好", "再见"):
            return Route(ROUTE_CHAT, "short greeting")

        return Route(ROUTE_TOOL, "default: let the model choose tools")


# ======================================================================
# SECTION 9 -- THE AGENT
# ======================================================================

class BCIAgent:
    """
    The language-model loop, wrapped in task states and AG-UI style events.
    """

    MAX_TOOL_ROUNDS = 12

    @property
    def llm(self) -> Any:
        """The language-model client. Importing the openai package takes about a second, so
        it is created on first use (the warm-up thread usually has it ready by then)."""
        if self._llm is None:
            self._llm = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        return self._llm

    def __init__(self, backend: Optional[Backend] = None) -> None:
        if not DEEPSEEK_API_KEY:
            raise SystemExit(
                "DEEPSEEK_API_KEY is not set.\n"
                "Create a file named .env next to bci_agent.py containing:\n"
                "    DEEPSEEK_API_KEY=sk-your-key-here")
        backend = backend if backend is not None else Backend()
        self.backend = backend
        # The Device Agent (A2A) owns the headset; set A2A_ENABLED=0 to switch it off.
        self.device_agent = None
        if os.getenv("A2A_ENABLED", "1") != "0":
            from device_agent import start_device_agent
            self.device_agent = start_device_agent(
                backend, int(os.getenv("A2A_PORT", "9001")))
        # Running this one file is enough: MCP server and the paper index start in the background.
        import services
        services.warm_up()
        if self.device_agent is not None:
            services.start_mcp(self.device_agent.url, int(os.getenv("MCP_PORT", "8765")))
        services.start_rag_build()
        # AG-UI event stream for other front-ends; set AGUI_ENABLED=0 to switch off.
        self.agui_server = None
        if os.getenv("AGUI_ENABLED", "1") != "0":
            from agui import start_agui_server
            self.agui_server = start_agui_server(
                self.send, BUS, TASKS.busy, int(os.getenv("AGUI_PORT", "9002")))
        #: The original GUI reaches for agent.bhb; keep that name working.
        self.bhb = backend.bhb
        self._llm: Any = None                      # created on first use (see the llm property)
        self.tools = build_tools(backend)
        self.dispatch = build_dispatch(backend)
        self.router = IntentRouter(backend.runner)
        self._turn_tools: List[str] = []
        self.pamla = PamlaLoop(self, BUS.emit)
        self.messages: List[Dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(backend)}]

    # -- tool execution ------------------------------------------------
    def _run_tool(self, name: str, args: Dict[str, Any]) -> Any:
        fn = self.dispatch.get(name)
        if fn is None:
            return {"error": f"unknown tool {name!r}"}
        BUS.emit(EV_TOOL_START, TOOL_STATUS_TEXT.get(name, f"{name}…"),
                 tool=name, args=args)
        try:
            result = fn(**args)
        except device_mod.DeviceError as exc:
            result = {"error": str(exc)}
        except httpx.HTTPStatusError as exc:
            try:
                detail = exc.response.json().get("detail")
            except Exception:
                detail = exc.response.text
            result = {"error": f"HTTP {exc.response.status_code}", "detail": detail}
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"}
        self._turn_tools.append(name)
        BUS.emit(EV_TOOL_END, "", tool=name,
                 ok="error" not in (result if isinstance(result, dict) else {}),
                 result=json.dumps(result, default=str, ensure_ascii=False)[:1500])
        if DEBUG:
            print(f"  [tool] {name}({args})")
            print(f"      -> {json.dumps(result, default=str, ensure_ascii=False)[:500]}")
        return result

    # -- one turn ------------------------------------------------------
    def send(self, user_text: str) -> str:
        """One turn: Perception -> Planning -> Action -> Memory -> Learning (pamla.py)."""
        task = TASKS.create(user_text)
        BUS.clear_interrupt()
        BUS.emit(EV_RUN_START, "", task_id=task.task_id)
        task.set_state(TASK_WORKING)
        try:
            answer = self.pamla.run(user_text)
            task.result = answer
            task.set_state(TASK_COMPLETED)
            BUS.emit(EV_ANSWER, answer, task_id=task.task_id)
            return answer
        except Exception as exc:
            task.error = str(exc)
            task.set_state(TASK_FAILED, str(exc))
            BUS.emit(EV_ERROR, str(exc))
            return f"Something went wrong: {exc}"
        finally:
            BUS.emit(EV_RUN_END, "", task_id=task.task_id, state=task.state)

    def _run_workflow_route(self, route: Route, user_text: str) -> str:
        result = self.backend.t_run_workflow(route.workflow, route.params)
        self.messages.append({"role": "user", "content": user_text})
        summary = json.dumps(result, default=str, ensure_ascii=False)[:1500]
        self.messages.append({
            "role": "user",
            "content": (f"(The {route.workflow} workflow has just run. Report the "
                        f"outcome to the user in one or two short spoken "
                        f"sentences. If it stopped early, say plainly where and "
                        f"why, and what they should do about it.)\n{summary}")})
        try:
            r = self.llm.chat.completions.create(
                model=DEEPSEEK_MODEL, messages=self.messages)
            text = r.choices[0].message.content or ""
        except Exception:
            text = result.get("summary", "The workflow finished.")
        self.messages.append({"role": "assistant", "content": text})
        return text

    def _llm_loop(self, user_text: str) -> str:
        self.messages.append({"role": "user", "content": user_text})
        for _ in range(self.MAX_TOOL_ROUNDS):
            if BUS.interrupted:
                return "Stopped, as you asked."
            response = self.llm.chat.completions.create(
                model=DEEPSEEK_MODEL, messages=self.messages, tools=self.tools)
            message = response.choices[0].message
            self.messages.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                return message.content or ""
            for call in message.tool_calls:
                if BUS.interrupted:
                    self.messages.append({
                        "role": "tool", "tool_call_id": call.id,
                        "content": json.dumps({"error": "stopped by the user"})})
                    continue
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self._run_tool(call.function.name, args)
                self.messages.append({
                    "role": "tool", "tool_call_id": call.id,
                    "content": json.dumps(result, default=str, ensure_ascii=False)})
        return ("I stopped after too many tool calls without reaching an answer. "
                "Try asking for one step at a time.")

    def close(self) -> None:
        self.backend.close()


# ======================================================================
# SECTION 10 -- VOICE
# ======================================================================

# Voice output lives in voice.py (bilingual Chinese / English).


class Listener:
    """
    Push-to-talk microphone input, recognised offline with Vosk (Chinese and
    English). The audio stays on this computer; no VPN or Google is needed.
    Put the model folders model-cn and model-en beside this file.
    """

    LANGUAGES = {"zh": ("model-cn", "zh-CN"), "en": ("model-en", "en-US")}
    MIN_HOLD_SEC = 0.35                   # shortest hold counted as speech
    MAX_HOLD_SEC = 30.0                   # safety cap if a mouse-up is lost
    _models: Dict[str, Any] = {}          # loaded once, on first use

    def __init__(self) -> None:
        self.languages = tuple(self.LANGUAGES)
        _load_sr()                        # microphone capture only
        self.available = sr is not None

    def _load_models(self):
        if not self._models:
            from vosk import Model
            base = os.path.dirname(os.path.abspath(__file__))
            loaded = {}
            for lang, (folder, _) in self.LANGUAGES.items():
                path = os.path.join(base, folder)
                if not os.path.isdir(path):
                    raise FileNotFoundError(f"Vosk model folder missing: {path}")
                loaded[lang] = Model(path)
            self._models.update(loaded)

    def _transcribe(self, audio):
        import langid
        from vosk import KaldiRecognizer
        self._load_models()
        langid.set_languages(["zh", "en"])
        pcm = audio.get_raw_data(convert_rate=16000, convert_width=2)
        results = []
        for lang, model in self._models.items():
            rec = KaldiRecognizer(model, 16000)
            rec.SetWords(True)
            words, parts = [], []
            for i in range(0, len(pcm) + 1, 8000):
                chunk = pcm[i:i + 8000]
                done = rec.AcceptWaveform(chunk) if chunk else False
                if done:
                    r = json.loads(rec.Result()); parts.append(r.get("text", "")); words += r.get("result", [])
            r = json.loads(rec.FinalResult()); parts.append(r.get("text", "")); words += r.get("result", [])
            text = " ".join(p for p in parts if p).strip()
            if lang == "zh":
                text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
            if not text:
                continue
            score = sum(w["conf"] for w in words) / len(words) if words else 0.0
            results.append({"text": text, "language": self.LANGUAGES[lang][1], "score": score,
                            "match": langid.classify(text)[0] == lang})
        if not results:
            return None
        # Confidence is not comparable between the two models: the English one
        # scores high even on Chinese speech. The Chinese model is the better
        # judge: it is sure of real Chinese and unsure of English.
        for r in results:
            print(f"  [voice] {r['language']} {r['score']:.2f}: {r['text']}")
        found = {r["language"]: r for r in results}
        zh, en = found.get("zh-CN"), found.get("en-US")
        zh_min = float(os.environ.get("VOICE_ZH_MIN", "0.80"))
        if zh and (en is None or zh["score"] >= zh_min):
            return zh
        return en

    def listen_while(self, held: Callable[[], bool]) -> Dict[str, Any]:
        """
        Record for as long as held() returns True, then transcribe. BLOCKING.

        Push-to-talk. The speaker marks the end of the phrase by letting go of
        the button, so there is no silence detection and no ambient-noise
        calibration: dropping the calibration is what lets recording start the
        instant the button goes down instead of a half-second later.

        held() is read from this worker thread while the GUI thread flips it on
        mouse-up. A bool assignment is atomic under the GIL, so no lock is
        needed; the worst case is one extra 64 ms chunk of audio.

        Returns {"ok": True, "text": ...} or {"ok": False, "error": ...}.

        Never raises. A microphone that is missing, muted, or held by another
        program is a message the user can act on, not a crash in the middle of
        a session -- the same rule the device tools follow.
        """
        if not self.available:
            return {"ok": False,
                    "error": ("Voice input needs these packages:  "
                              "pip install SpeechRecognition pyaudio vosk langid")}
        try:
            with sr.Microphone() as source:
                frames = []
                started = time.time()
                deadline = started + self.MAX_HOLD_SEC
                while held() and time.time() < deadline:
                    frames.append(source.stream.read(source.CHUNK))
                held_for = time.time() - started
                audio = sr.AudioData(b"".join(frames),
                                     source.SAMPLE_RATE, source.SAMPLE_WIDTH)
        except Exception as exc:
            return {"ok": False,
                    "error": f"Microphone error: {exc}. Check that a microphone "
                             f"is connected and not in use by another program."}

        if held_for < self.MIN_HOLD_SEC or not frames:
            return {"ok": False,
                    "error": ("That was too quick. Hold the microphone button "
                              "down while you speak, then let go.")}

        try:
            best = self._transcribe(audio)
        except Exception as exc:
            return {"ok": False, "error": f"Recognition failed: {exc}"}

        if best is None:
            return {"ok": False,
                    "error": ("I could not make that out in "
                              + " or ".join(self.languages)
                              + ". Say it again.")}

        if DEBUG:
            print(f"  [voice] heard ({best['language']}, "
                  f"{best['score']:.2f}): {best['text']}")
        return {"ok": True, "text": best["text"],
                "language": best["language"], "score": best["score"]}


# ======================================================================
# SECTION 11 -- GUI
# ======================================================================

#: 界面中文字体候选，按优先级排列。
#:
#: 为什么必须显式指定：CustomTkinter 自带的默认字体是 Roboto，它**没有中文字形**。
#: 一旦把缺字回退交给 fontconfig，板上实测会选中 Noto Serif CJK JP —— 既是日文
#: 字形又是衬线体。简体中文的「直」「骨」「化」等字与日文写法并不相同，所以
#: 看起来"很奇怪"。板上其实装着对的那一个（Noto Serif CJK SC = 思源宋体简中），
#: 只是没人去用它。
#:
#: 首选宋体类（serif），与 Windows 上的"宋体"观感一致；宋体缺失时再退到黑体。
_CJK_FONT_PREFS = (
    "Noto Serif CJK SC",  # 思源宋体·简体中文 —— Linux 上"宋体"的对应物
    "Source Han Serif SC",
    "SimSun",  # Windows 宋体
    "宋体",
    "AR PL UMing CN",  # 文鼎明体，宋体类
    "Noto Sans CJK SC",  # 思源黑体·简体中文（宋体缺失时的退路）
    "Source Han Sans SC",
    "Noto Sans CJK TC",
    "WenQuanYi Zen Hei",  # 文泉驿正黑：嵌入式镜像常见
    "Microsoft YaHei",  # Windows
    "SimHei",
)

_UI_FONT_FAMILY: Optional[str] = None


def ui_font_family() -> Optional[str]:
    """
    挑一个系统里真实存在的中文字体名；一个都没有就返回 None（交回 Tk 默认）。

    结果会被缓存，因为 tkinter.font.families() 每次都要向 X 服务器查询。

    Returns:
        Optional[str]: 字体家族名，或 None 表示没有可用的中文字体。
    """
    global _UI_FONT_FAMILY
    if _UI_FONT_FAMILY is not None:
        return _UI_FONT_FAMILY or None

    available: Set[str] = set()
    try:
        import tkinter.font as _tkfont
        available = set(_tkfont.families())
    except Exception:
        pass

    for name in _CJK_FONT_PREFS:
        if name in available:
            _UI_FONT_FAMILY = name
            print(f"[ui] 界面字体: {name}")
            return name

    _UI_FONT_FAMILY = ""
    print("[ui] 未找到已知中文字体，交回 Tk 默认（中文可能显示成方块）")
    return None


def ui_font(size: int = 12, **kwargs: Any) -> Any:
    """
    统一的界面字体构造入口，替代直接调用 ``ctk.CTkFont``。

    只有系统真的装了该中文字体时才指定 family；否则保持 CustomTkinter 原样，
    这样在没有中文字体的机器上，行为与改动前完全一致（向后兼容）。

    Args:
        size: 字号。
        **kwargs: 直接透传给 ``ctk.CTkFont``（如 weight / slant / underline）。

    Returns:
        Any: ``ctk.CTkFont`` 实例。
    """
    family = ui_font_family()
    if family:
        kwargs.setdefault("family", family)
    return ctk.CTkFont(size=size, **kwargs)


class BCIGUIApp(ctk.CTk):
    #: Microphone button colours: green at rest, red while recording. Taken
    #: from the palette the status dot already uses, so "green" and "red" mean
    #: the same thing everywhere in the window.
    MIC_IDLE = "#008844"
    MIC_IDLE_HOVER = "#006b35"
    MIC_REC = "#cc0033"
    MIC_REC_HOVER = "#a30028"

    def __init__(self) -> None:
        super().__init__()

        self.title(f"BCI Assistant {APP_VERSION}")
        # Docked by Section 0, which sets the exact size and position. The
        # window is left resizable on purpose: resizable(False, False) pins the
        # minimum and maximum to whatever size Tk built first, and Windows then
        # clamps the docked size back to that.
        dock_agent(self)

        try:
            self.agent = BCIAgent()
            self.bhb = self.agent.bhb
            self.backend = self.agent.backend
            self.voice = Voice(enabled=True)
        except Exception as e:
            print(f"Failed to initialize agent: {e}")
            self.agent = None
            self.backend = None
            self.bhb = BHBClient()
            self.voice = Voice(enabled=True)

        # Voice INPUT. Separate from self.voice, which is voice OUTPUT: the
        # switch beside the Send button mutes speaking, never listening.
        self.listener = Listener()
        self._listening = False
        #: True between mouse-down and mouse-up on the microphone button.
        self._mic_held = False

        self.is_recording = False
        self.is_connected = False

        # 一键启动的状态机：worker 线程只写这几个字段，界面线程只读，
        # 两者靠 Event / after() 通信（Tk 不能跨线程碰）。
        self._oneclick_running = False
        self._oneclick_phase = "idle"  # idle / busy / gate
        self._oneclick_cancel = threading.Event()
        self._oneclick_continue = threading.Event()
        # 闸门上的二选一：主按钮代表 primary，副按钮固定是"重测"
        self._oneclick_choice: Optional[str] = None
        self._oneclick_primary: str = "continue"

        # Avatar animation state
        self.avatar_anim_running = False
        self.avatar_anim_index = 0
        self.avatar_anim_after_id = None
        self.avatar_states = ["🤖", "⚡", "🧠", "💬"]

        self._create_layout()
        # Dock once more now that the widgets exist, then keep it there. The
        # first call in __init__ runs before the window is fully built.
        self.after(150, lambda: dock_agent(self))
        self._dock_guard_id = None
        self.bind("<Configure>", self._on_configure_dock)

        # 外部刺激程序全屏时助手要让位：周期性核对状态（见 _watch_external_ssvep）
        self._ssvep_was_running = False
        self._topmost_watch_id = None
        self._watch_external_ssvep()
        self._update_status_loop()

        self._add_message("system", "Welcome! I'm your BCI Assistant.")
        self._add_message("system", "Just type what you want me to do.")

        # Report only non-hardware notes (e.g., missing manifest)
        if self.backend is not None:
            for note in self.backend.notes:
                self._add_message("system", note)
            # Montage messages are deliberately omitted.

        BUS.subscribe(self._on_agent_event)
        self._check_existing_connection()

        self.protocol("WM_DELETE_WINDOW", self._on_closing)

    def _create_layout(self) -> None:
        # Grid: top bar (row0), chat (row1), avatar (row2), input (row3)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=3)
        self.grid_rowconfigure(2, weight=1)
        self.grid_rowconfigure(3, weight=0)  # 一键启动按钮行
        self.grid_rowconfigure(4, weight=0)  # 输入行
        self.grid_columnconfigure(0, weight=1)

        # ----- Top bar -----
        self.top_bar = ctk.CTkFrame(self, height=40, corner_radius=0)
        self.top_bar.grid(row=0, column=0, sticky="ew", padx=0, pady=0)
        self.top_bar.grid_propagate(False)

        # Placed with PIXEL offsets from the right edge, not fractions. At 320
        # wide, relx=0.85 and relx=0.95 are only 32 pixels apart, which is less
        # than the gear button itself -- that is why the status dot ended up
        # underneath it.
        self.title_label = ctk.CTkLabel(
            self.top_bar, text="BCI Assistant",
            font=ui_font(size=15, weight="bold")
        )
        self.title_label.place(x=12, rely=0.5, anchor="w")

        self.settings_btn = ctk.CTkButton(
            self.top_bar, text="⚙", width=26, height=26,
            fg_color="#0066ff", hover_color="#0044cc",
            text_color="white",
            command=self._open_settings_window,
            font=ui_font(size=15)
        )
        self.settings_btn.place(relx=1.0, x=-8, rely=0.5, anchor="e")

        self.status_dot = ctk.CTkLabel(
            self.top_bar, text="⚪", width=18, font=ui_font(size=13)
        )
        self.status_dot.place(relx=1.0, x=-42, rely=0.5, anchor="e")

        # ----- Chat display -----
        self.chat_frame = ctk.CTkFrame(self, corner_radius=8)
        self.chat_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=(5, 5))
        self.chat_frame.grid_rowconfigure(0, weight=1)
        self.chat_frame.grid_columnconfigure(0, weight=1)

        # 11 号宋体在 340 像素宽的栏里偏小、看着费劲（宋体笔画细，小字号尤其糊）。
        # 加到 12 号并加粗：一键启动的流程进度都打在这里，操作员得能隔一步就扫明白。
        self.chat_display = ctk.CTkTextbox(
            self.chat_frame, font=ui_font(size=12, weight="bold"),
            wrap="word", activate_scrollbars=True
        )
        self.chat_display.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        self.chat_display.tag_config("user", foreground="#0055cc")
        self.chat_display.tag_config("agent", foreground="#008844")
        self.chat_display.tag_config("system", foreground="#cc7700")
        self.chat_display.tag_config("error", foreground="#cc0033")
        # 成功/完成用绿色单独一档：一键启动这种多步流程里，"这一步成了"和
        # "提示你该干嘛"必须一眼分得开，都挤在橙色里要逐字读才知道走到哪了。
        self.chat_display.tag_config("success", foreground="#0f9d58")
        self.chat_display.configure(state="disabled")

        # ----- Avatar -----
        self.avatar_frame = ctk.CTkFrame(self, fg_color="transparent", height=80)
        self.avatar_frame.grid(row=2, column=0, sticky="ew", padx=10, pady=5)
        self.avatar_frame.grid_propagate(False)

        self.avatar_label = ctk.CTkLabel(
            self.avatar_frame, text="🤖", font=ui_font(size=56)
        )
        self.avatar_label.place(relx=0.5, rely=0.5, anchor="center")

        # width is explicit: an italic label auto-sizes to the upright text
        # width, so the slant pushes the final letter past the edge and it gets
        # clipped ("Your BCI Assistan").
        self.avatar_caption = ctk.CTkLabel(
            self.avatar_frame, text="Your BCI Assistant", width=200,
            font=ui_font(size=10, slant="italic")
        )
        self.avatar_caption.place(relx=0.5, rely=0.85, anchor="center")

        # ----- 一键启动按钮 -----
        # 放在头像和输入框之间、占满整行：窗口只有 340 像素宽，操作员的
        # 眼睛不该在窄条里找小按钮。同一个按钮承担三种语义（启动 / 取消 /
        # 继续），由 _set_oneclick_button() 切换文字与配色。
        self.oneclick_frame = ctk.CTkFrame(self, corner_radius=8)
        self.oneclick_frame.grid(row=3, column=0, sticky="ew",
                                 padx=10, pady=(0, 4))
        self.oneclick_frame.grid_columnconfigure(0, weight=1)

        self.oneclick_btn = ctk.CTkButton(
            self.oneclick_frame,
            text="⚡ 一键启动全套",
            height=34,
            command=self._on_oneclick_pressed,
            fg_color="#7a3ff2", hover_color="#5c2fc0",
            text_color="white",
            font=ui_font(size=13, weight="bold"),
        )
        self.oneclick_btn.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 2))

        # 第二个选项，平时不显示：只有"继续 / 重测"二选一时才出现。
        # 阻抗偏高时操作员要么带着当前阻抗往下走，要么回去补导电膏重测——
        # 这是个真选择，一个按钮表达不了。
        self.oneclick_alt_btn = ctk.CTkButton(
            self.oneclick_frame,
            text="↻ 重新测阻抗",
            height=28,
            command=self._on_oneclick_alt,
            fg_color="#b04a00", hover_color="#8a3900",
            text_color="white",
            font=ui_font(size=11),
        )
        self.oneclick_alt_btn.grid(row=1, column=0, sticky="ew",
                                   padx=6, pady=(0, 6))
        self.oneclick_alt_btn.grid_remove()

        # ----- Input line -----
        self.input_frame = ctk.CTkFrame(self, corner_radius=8)
        self.input_frame.grid(row=4, column=0, sticky="ew", padx=10, pady=(5, 10))
        self.input_frame.grid_columnconfigure(0, weight=1)

        # Every widget here is sized for a 320-pixel column: the entry keeps
        # whatever is left over, the button is only as wide as its label, and
        # the switch has no text of its own -- at the old sizes the switch ran
        # off the edge and the entry was down to about six characters.
        self.input_entry = ctk.CTkEntry(
            self.input_frame, placeholder_text="Type a command…",
            font=ui_font(size=12), height=30
        )
        self.input_entry.grid(row=0, column=0, sticky="ew", padx=(6, 4), pady=6)
        self.input_entry.bind("<Return>", lambda e: self._send_message())

        # Voice input. Deliberately NOT given a font: ui_font() returns a CJK
        # family, and several of those carry no emoji glyph, which would draw
        # the microphone as an empty box. If it still shows as a box on this
        # machine, change text="\U0001F3A4" to text="Mic".
        self.mic_btn = ctk.CTkButton(
            self.input_frame, text="\U0001F3A4", width=30, height=28,
            fg_color=self.MIC_IDLE, hover_color=self.MIC_IDLE_HOVER
        )
        self.mic_btn.grid(row=0, column=1, padx=(0, 4), pady=6)

        # Press-and-hold, so the button needs mouse-down and mouse-up rather
        # than a command=, which only fires after a full click. CustomTkinter
        # draws a button as a canvas with a text label on top of it, and a
        # press can land on either one, so both get the bindings -- binding
        # only the outer frame misses presses that hit the glyph.
        for _w in (self.mic_btn,
                   getattr(self.mic_btn, "_canvas", None),
                   getattr(self.mic_btn, "_text_label", None)):
            if _w is not None:
                _w.bind("<ButtonPress-1>", self._mic_press)
                _w.bind("<ButtonRelease-1>", self._mic_release)

        self.send_btn = ctk.CTkButton(
            self.input_frame, text="Send", width=46, height=28,
            command=self._send_message,
            font=ui_font(size=11)
        )
        self.send_btn.grid(row=0, column=2, padx=(0, 4), pady=6)

        self.voice_switch = ctk.CTkSwitch(
            self.input_frame, text="", width=36,
            switch_width=32, switch_height=16,
            command=self._toggle_voice,
            onvalue=True, offvalue=False
        )
        self.voice_switch.select()
        self.voice_switch.grid(row=0, column=3, padx=(0, 8), pady=6)

    # ------------------------------------------------------------------
    # AG-UI style live status
    # ------------------------------------------------------------------
    def _on_agent_event(self, ev: "AgentEvent") -> None:
        def apply() -> None:
            try:
                if ev.kind == EV_TOOL_START and ev.text:
                    self.avatar_caption.configure(text=ev.text[:38])
                elif ev.kind == EV_INPUT_REQUIRED:
                    self.avatar_caption.configure(text="waiting for you…")
                elif ev.kind == EV_USER_INTERRUPT:
                    self.avatar_caption.configure(text="stopping…")
                elif ev.kind == EV_ERROR:
                    self.avatar_caption.configure(text="something went wrong")
                elif ev.kind == EV_RUN_END:
                    self.avatar_caption.configure(text="Your BCI Assistant")
            except Exception:
                pass

        try:
            self.after(0, apply)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Avatar animation
    # ------------------------------------------------------------------
    def _start_avatar_animation(self) -> None:
        if not self.avatar_anim_running:
            self.avatar_anim_running = True
            self.avatar_anim_index = 0
            self._update_avatar_animation()

    def _update_avatar_animation(self) -> None:
        if not self.avatar_anim_running:
            return
        state = self.avatar_states[self.avatar_anim_index % len(self.avatar_states)]
        self.avatar_label.configure(text=state)
        self.avatar_anim_index += 1
        self.avatar_anim_after_id = self.after(300, self._update_avatar_animation)

    def _stop_avatar_animation(self) -> None:
        self.avatar_anim_running = False
        if self.avatar_anim_after_id:
            self.after_cancel(self.avatar_anim_after_id)
            self.avatar_anim_after_id = None
        self.avatar_label.configure(text="🤖")
        try:
            self.avatar_caption.configure(text="Your BCI Assistant")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Core chat methods
    # ------------------------------------------------------------------
    def _add_message(self, sender: str, text: str) -> None:
        self.chat_display.configure(state="normal")
        if sender == "user":
            tag, prefix = "user", "👤 "
        elif sender == "agent":
            tag, prefix = "agent", "🤖 "
        elif sender == "error":
            tag, prefix = "error", "❌ "
        elif sender == "success":
            tag, prefix = "success", "✅ "
        else:
            tag, prefix = "system", "💡 "
        self.chat_display.insert("end", f"{prefix}{text}\n\n", tag)
        self.chat_display.see("end")
        self.chat_display.configure(state="disabled")

    def _speak(self, text: str) -> None:
        if self.voice_switch.get() == 1 and self.voice:
            self._start_avatar_animation()

            def speak_thread():
                self.voice.say(text)
                hint = self.voice.hint()
                if hint and not getattr(self, "_voice_hint_shown", False):
                    self._voice_hint_shown = True
                    self.after(0, lambda h=hint: self._add_message("system", h))
                self.after(0, self._stop_avatar_animation)

            threading.Thread(target=speak_thread, daemon=True).start()
        else:
            self._stop_avatar_animation()

    # ------------------------------------------------------------------
    # VOICE INPUT
    #
    # The microphone is a second way of typing, not a second agent. It fills
    # the same entry box the keyboard fills and then calls _send_message(),
    # so every command, shortcut and workflow reachable by typing is reachable
    # by speaking, and there is exactly one place where commands are routed.
    # Adding a spoken command later means adding it to _send_message() once.
    # ------------------------------------------------------------------
    def _mic_press(self, _event: Any = None) -> None:
        """Mouse down on the microphone: turn it red and start recording."""
        if self._listening:
            return  # a recording is already running; ignore

        self._listening = True
        self._mic_held = True
        try:
            self.mic_btn.configure(fg_color=self.MIC_REC,
                                   hover_color=self.MIC_REC_HOVER)
            self.avatar_caption.configure(text="listening...")
        except Exception:
            pass

        def work() -> None:
            # Records until _mic_held goes False, which _mic_release does.
            result = self.listener.listen_while(lambda: self._mic_held)
            # Tk cannot be touched from a worker thread; hand the result back.
            self.after(0, lambda r=result: self._mic_done(r))

        threading.Thread(target=work, daemon=True).start()

    def _mic_release(self, _event: Any = None) -> None:
        """
        Mouse up: stop recording.

        Only the flag is cleared here. The worker thread sees it, closes the
        recording and transcribes, and the button goes back to green in
        _mic_done -- so the red stays on while the words are still being
        recognised, which is the honest thing for it to show.
        """
        self._mic_held = False

    def _mic_done(self, result: Dict[str, Any]) -> None:
        """Back on the GUI thread: restore the button, then run what was heard."""
        self._listening = False
        self._mic_held = False
        try:
            self.mic_btn.configure(fg_color=self.MIC_IDLE,
                                   hover_color=self.MIC_IDLE_HOVER)
            self.avatar_caption.configure(text="Your BCI Assistant")
        except Exception:
            pass

        if not result.get("ok"):
            self._add_message("error", result.get("error", "Nothing was heard."))
            return

        # Straight into the normal path. _send_message() echoes the text as a
        # user message, so the user still sees exactly what was understood --
        # and can type "stop" if it was understood wrongly.
        self.input_entry.delete(0, "end")
        self.input_entry.insert(0, result["text"])
        self._send_message()

    # ------------------------------------------------------------------
    # DIRECT FLOWS
    #
    # open_mode_ui() only points the browser at a page; it does not put the
    # device into that mode, so the page would load with nothing streaming.
    # These two methods start the mode, open the page, run the operation and
    # report. EEG and impedance cannot stream at the same time, so each one
    # stops the other first.
    # ------------------------------------------------------------------
    def _t(self, en: str, zh: str) -> str:
        """Pick the message in the language the user is using."""
        return zh if getattr(self, "_lang", "en") == "zh" else en

    def _flow_impedance(self) -> None:
        """Open the impedance page, measure, and report (Chinese or English). Threaded."""
        if self.backend is None:
            self._add_message("error", self._t(
                "Agent not initialized; cannot measure impedance.",
                "智能体尚未初始化，无法测量阻抗。"))
            return
        zh = getattr(self, "_lang", "en") == "zh"
        T = (lambda en, cn: cn if zh else en)

        def say(kind: str, msg: str, speak: bool = False) -> None:
            self.after(0, lambda: self._add_message(kind, msg))
            if speak:
                self.after(0, lambda: self._speak(msg))

        def work() -> None:
            try:
                # 1. The station must be running, otherwise the page is blank.
                if not station_alive():
                    say("system", T("Starting the station…", "正在启动上位机…"))
                    res = launch_station()
                    if res.get("status") not in ("started", "already_running"):
                        say("error", T("The station could not be started: ",
                                       "上位机启动失败：") + str(res.get("message", res)), True)
                        return

                # 2. Open the impedance page first, so the user sees it at once.
                self.bhb.open_mode_ui("impedance")
                say("system", T("Impedance page open.", "已打开阻抗页面。"))

                # 3. EEG and impedance cannot stream together.
                try:
                    if self.backend.t_status().get("streaming"):
                        self.backend.t_stop_recording()
                        say("system", T("Stopped EEG so impedance can run.",
                                        "已停止脑电采集，以便测量阻抗。"))
                except Exception:
                    pass

                try:
                    self.bhb.start_mode("impedance")
                except Exception as exc:
                    say("error", T(f"The page is open, but the measurement could not start: {exc}",
                                   f"页面已打开，但测量没能启动：{exc}"), True)
                    return

                say("system", T("Measuring for three seconds…", "正在测量，约三秒…"))
                facts = self.backend.t_impedance_facts(seconds=3.0)
                limit = (self.backend.manifest.good_max_ohm
                         if self.backend.manifest else 20000.0)

                if facts.get("n"):
                    if facts.get("all_pass"):
                        msg = T(f"All {facts['n']} electrodes are below {limit:g} ohm. "
                                f"Worst is {facts['worst_channel']} at {facts['worst_ohm']:.0f} ohm.",
                                f"全部 {facts['n']} 个电极都低于 {limit:g} 欧姆，"
                                f"最差的是 {facts['worst_channel']}，{facts['worst_ohm']:.0f} 欧姆。")
                        kind = "system"
                    else:
                        bad = facts.get("bad_names")
                        bad = ", ".join(bad) if isinstance(bad, (list, tuple)) else str(bad)
                        msg = T(f"Too high: {bad}. Worst is {facts['worst_channel']} at "
                                f"{facts['worst_ohm']:.0f} ohm, limit {limit:g}. "
                                f"Re-gel those electrodes and measure again.",
                                f"阻抗偏高的电极：{bad}。最差的是 {facts['worst_channel']}，"
                                f"{facts['worst_ohm']:.0f} 欧姆，上限 {limit:g}。"
                                f"请重新涂导电膏后再测一次。")
                        kind = "error"
                else:
                    msg = T("No impedance data arrived. Check that the headset is "
                            "connected and the electrodes are seated.",
                            "没有收到阻抗数据。请检查头环是否已连接、电极是否贴紧。")
                    kind = "error"

                if facts.get("n"):
                    gate = check_safety_gate(dict(zip(facts.get("channels") or [],
                                                      facts.get("values") or [])))
                    gmsg = gate.message("zh" if zh else "en")
                    say("system" if gate.passed else "error", gmsg)
                    msg = msg + " " + gmsg
                    kind = "system" if gate.passed and kind == "system" else "error"

                say(kind, msg, True)
                self.after(0, self._update_connection_status)

            except Exception as exc:
                say("error", T(f"Impedance failed: {exc}", f"阻抗测量失败：{exc}"), True)

        threading.Thread(target=work, daemon=True).start()

    def _watch_external_ssvep(self) -> None:
        """
        每秒对一次外部 SSVEP 进程的状态，据此调整助手置顶。

        全屏刺激期间取消助手置顶（否则助手盖住刺激区），刺激结束自动恢复。

        WHY 用轮询而不是回调：外部程序可能是**大模型通过工具调用**启动的，
        那条路跑在后台线程里，直接操作 Tk 会抛
        "main thread is not in main loop"。轮询发生在 Tk 主线程，安全。
        """
        proc = _SSVEP_EXTERNAL_PROC
        running = proc is not None and proc.poll() is None

        if running != getattr(self, "_ssvep_was_running", False):
            self._ssvep_was_running = running
            if running:
                set_agent_topmost(self, False)
                self._add_message("system",
                                  "刺激程序已全屏，助手已临时取消置顶。")
            else:
                set_agent_topmost(self, True)
                self._add_message("system", "刺激程序已结束，助手恢复置顶。")

        self._topmost_watch_id = self.after(1000, self._watch_external_ssvep)

    def _flow_station(self) -> None:
        """
        启动上位机（BHB-EEG Station）并打开它的页面。

        已经在跑就直接复用，不会重复起进程。启动后会等 8001 就绪再打开页面，
        避免页面先到、后端还没起来导致白屏。
        """
        self._add_message("system", "正在启动上位机…")
        result = launch_station()
        self._add_message("system", str(result.get("message", result)))

        if result.get("status") in ("started", "already_running"):
            try:
                out = open_browser(BHB_BASE_URL)
                if isinstance(out, dict) and out.get("status") == "opened":
                    self._add_message("system", "已打开上位机页面。")
            except Exception as exc:
                self._add_message("error", f"打开上位机页面失败：{exc}")

    # ------------------------------------------------------------------
    # 一键启动：上位机 -> 连接头环 -> 阻抗 -> EEG -> SSVEP
    # ------------------------------------------------------------------
    def _on_oneclick_pressed(self) -> None:
        """
        一键启动主按钮的唯一入口。同一个按钮在不同阶段承担不同语义：

            空闲   -> 开始跑整条流程
            进行中 -> 取消
            闸门   -> 执行"主动作"（继续 / 开始测阻抗……）

        WHY 不做成三个按钮：窗口只有 340 像素宽，三个按钮会挤成一行难以点中；
        而"当前最主要的动作"本来就只有一个答案，让按钮直接显示它最不容易出错。
        """
        if not self._oneclick_running:
            self._flow_one_click()
            return
        if self._oneclick_phase == "gate":
            self._oneclick_choice = self._oneclick_primary
            self._oneclick_continue.set()  # 放行闸门
        else:
            self._oneclick_cancel.set()  # 取消整条流程
            try:
                self.oneclick_btn.configure(text="正在取消…", state="disabled")
            except Exception:
                pass

    def _on_oneclick_alt(self) -> None:
        """
        闸门上的第二个选项（目前只有"阻抗偏高 -> 重新测阻抗"用它）。

        与主按钮共用同一个 Event，靠 `_oneclick_choice` 区分用户选了哪个。
        """
        if not self._oneclick_running or self._oneclick_phase != "gate":
            return
        self._oneclick_choice = "retry"
        self._oneclick_continue.set()

    def _set_oneclick_button(self, phase: str, text: str,
                             alt_text: Optional[str] = None) -> None:
        """
        切换一键启动按钮的外观。

        Args:
            phase: ``idle`` 空闲 / ``busy`` 进行中（点=取消）/ ``gate`` 等确认
                （点=主动作）。
            text: 主按钮文字。
            alt_text: 副按钮文字。给了就显示副按钮（二选一闸门），
                没给就藏起来。
        """
        self._oneclick_phase = phase
        colors = {
            "idle": ("#7a3ff2", "#5c2fc0"),  # 紫：待命
            "busy": ("#b04a00", "#8a3900"),  # 橙：跑着呢（点=取消）
            "gate": ("#2e7d32", "#1b5e20"),  # 绿：等你确认
        }
        fg, hover = colors.get(phase, colors["idle"])
        try:
            self.oneclick_btn.configure(state="normal", text=text,
                                        fg_color=fg, hover_color=hover)
            if alt_text:
                self.oneclick_alt_btn.configure(text=alt_text)
                self.oneclick_alt_btn.grid()
            else:
                self.oneclick_alt_btn.grid_remove()
        except Exception:
            pass

    def _flow_one_click(self) -> None:
        """
        一键启动全套：上位机 → 连接头环 → 阻抗测试 → EEG 采集 → SSVEP。

        为什么必须开线程：启动上位机最长等 40 秒、连接头环要扫蓝牙、阻抗要采
        3 秒。放主线程会让界面整个冻住，而界面正是操作员判断进度的唯一途径。

        为什么阻抗要停下来等人：程序只能算出"数值超没超限"，而电极到底合不合格
        要看阻抗图（刚接上时读数还会漂）。硬闯过去会让被试顶着坏电极跑实验，
        EEG 数据直接作废。所以这一步是闸门：合格点「继续」，不合格补导电膏后
        点「重新测阻抗」。

        为什么失败即停：五步有严格依赖（没有上位机就没有接口；没连头环就没有
        阻抗；EEG 与阻抗不能同时推流；SSVEP 靠读 EEG 产出的 BHB-EEG 流才能跑）。
        某一步失败还继续跑，只会把后面每一步都变成一句莫名其妙的报错。
        """
        if self.backend is None:
            self._add_message("error", "智能体未初始化，无法一键启动。")
            return
        if self._oneclick_running:
            return

        self._oneclick_running = True
        self._oneclick_cancel.clear()
        self._oneclick_continue.clear()
        self._set_oneclick_button("busy", "① 启动上位机…")

        def ui(fn: Any, *args: Any) -> None:
            """把回调排到 Tk 主线程。worker 线程直接碰 Tk 会抛异常。"""
            try:
                self.after(0, lambda: fn(*args))
            except Exception:
                pass

        def report(text: str, kind: str = "system") -> None:
            ui(self._add_message, kind, text)

        def stage(idx: str, what: str) -> None:
            ui(self._set_oneclick_button, "busy", f"{idx} {what}…")

        def stop_here(what: str) -> None:
            report(f"已取消（停在「{what}」）。", "error")

        def await_gate(primary: str, text: str,
                       alt_text: Optional[str] = None) -> Optional[str]:
            """
            显示闸门按钮并等用户点击。

            Args:
                primary: 主按钮代表的动作名（通常是 ``"continue"``）。
                text: 主按钮文字。
                alt_text: 副按钮文字。给了就显示二选一（副按钮固定代表
                    ``"retry"``），没给就只有一个主按钮。

            Returns:
                Optional[str]: 用户选的动作名；取消则 None。
            """
            # 顺序很重要：先清标志、设好动作，最后才显示按钮。反过来的话，
            # "按钮已显示成 gate 但标志还没清"那一瞬间的点击会被随后的
            # clear() 吃掉，表现为"点了没反应"。
            self._oneclick_choice = None
            self._oneclick_primary = primary
            self._oneclick_continue.clear()
            ui(self._set_oneclick_button, "gate", text, alt_text)
            while not self._oneclick_continue.wait(0.2):
                if self._oneclick_cancel.is_set():
                    return None
            return self._oneclick_choice

        def work() -> None:
            step = "启动上位机"
            try:
                # ---- ① 上位机 --------------------------------------
                if self._oneclick_cancel.is_set():
                    return stop_here(step)
                st = launch_station(wait_sec=40)
                if st.get("status") not in ("started", "already_running"):
                    report(f"① 失败：上位机没起来 —— "
                           f"{st.get('message', st)}。日志 /tmp/station.log",
                           "error")
                    return
                report(f"① {st.get('message', '上位机就绪')}", "success")
                try:
                    open_browser(BHB_BASE_URL)
                except Exception as exc:
                    report(f"（打开上位机页面失败：{exc}）", "error")

                # ---- ② 连接头环 ------------------------------------
                step = "连接头环"
                stage("②", "连接头环")
                if self._oneclick_cancel.is_set():
                    return stop_here(step)
                try:
                    already = bool(self.backend.t_status().get("connected"))
                except Exception:
                    already = False
                if already:
                    report("② 头环已经连着，跳过。", "success")
                else:
                    status = self.backend.t_connect(
                        address=_preferred_device_address())
                    if not status.get("connected"):
                        report(f"② 失败：头环没连上 —— "
                               f"{status.get('message') or status}", "error")
                        return
                    report("② 头环已连接。", "success")
                ui(self._update_connection_status)

                # ---- ③ 阻抗 -----------------------------------------
                step = "阻抗测试"

                # 测之前先确认一句。没戴好就开测，只会得到一堆吓人的大数，
                # 操作员随即反复补导电膏——纯折腾。这个确认点几乎零成本。
                stage("③", "确认佩戴")
                report("③ 请把头环戴好、电极压实。准备好后点绿色按钮开始测阻抗"
                       f"（采集 {ONE_CLICK_IMPEDANCE_SECONDS:.0f} 秒）。")
                if await_gate("continue", "✓ 已戴好，开始测阻抗") is None:
                    return stop_here(step)

                while True:
                    stage("③", "阻抗测试")
                    if self._oneclick_cancel.is_set():
                        return stop_here(step)
                    try:
                        self.bhb.stop_mode("eeg")  # 与阻抗不能同时推流
                    except Exception:
                        pass
                    self.bhb.start_mode("impedance")
                    self.bhb.open_mode_ui("impedance")
                    report(f"③ 阻抗采集中（{ONE_CLICK_IMPEDANCE_SECONDS:.0f} 秒）…")

                    facts = self.backend.t_impedance_facts(
                        seconds=ONE_CLICK_IMPEDANCE_SECONDS,
                        limit_ohm=ONE_CLICK_IMPEDANCE_LIMIT_OHM)
                    limit = ONE_CLICK_IMPEDANCE_LIMIT_OHM
                    gate = check_safety_gate(dict(zip(facts.get("channels") or [],
                                                      facts.get("values") or [])))
                    if not gate.passed:
                        report(f"③ {gate.message('zh')}", "error")
                        return stop_here(step)
                    problem = _describe_impedance(facts, limit)

                    if problem is None:
                        # 全部在放行线以下 -> 不停下来问，直接往下走。
                        report(f"③ 阻抗通过：最差 {facts.get('worst_channel')} "
                               f"{facts.get('worst_ohm', 0):.0f} Ω，"
                               f"全部在放行线 {limit:g} Ω 以下，直接继续。",
                               "success")
                        break

                    # 有超标的 -> 让操作员自己决定（这是个真选择，程序替他
                    # 拍板不合适：有时赶时间就带当前阻抗跑了）。
                    report(f"③ 阻抗偏高：{problem}。"
                           f"可以直接继续，也可以补导电膏后重测。", "error")
                    choice = await_gate("continue",
                                        "▶ 继续（用当前阻抗）",
                                        "↻ 重新测阻抗")
                    if choice is None:
                        return stop_here(step)
                    if choice == "continue":
                        break
                    # 选了重测 -> 回到循环再采一次

                # ---- ④ EEG 采集 ------------------------------------
                step = "启动 EEG 采集"
                stage("④", "启动 EEG 采集")
                if self._oneclick_cancel.is_set():
                    return stop_here(step)
                try:
                    self.bhb.stop_mode("impedance")
                except Exception:
                    pass
                # 用 select_mode 而不是 start_mode：start_mode 会顺带开始采集，
                # 紧接着 t_start_recording() 就会撞上"正在采集中，请先停止"。
                self.bhb.select_mode("eeg")
                self.bhb.open_mode_ui("eeg")
                # 若之前就已经在采（例如用户中途重跑了一遍），再 start 会被
                # 上位机回"EEG 正在采集中，请先停止采集"，所以先问一句。
                already_streaming = False
                try:
                    already_streaming = bool(
                        self.backend.t_status().get("streaming"))
                except Exception:
                    pass
                if already_streaming:
                    report("④ EEG 已经在采集，跳过启动。", "success")
                else:
                    rec = self.backend.t_start_recording()
                    sid = rec.get("session_id") if isinstance(rec, dict) else None
                    report(f"④ 开始采集{'，会话 ' + str(sid) if sid else ''}。",
                           "success")

                # 等 LSL 流真正推起来。SSVEP 程序是靠"找到 BHB-EEG 流"才启动的，
                # 不等它就会抢在流出现之前起来，然后自己报"没找到流"。
                deadline = time.time() + 15.0
                streaming = False
                while time.time() < deadline:
                    if self._oneclick_cancel.is_set():
                        return stop_here(step)
                    try:
                        if self.backend.t_status().get("streaming"):
                            streaming = True
                            break
                    except Exception:
                        pass
                    time.sleep(0.5)
                if not streaming:
                    report("④ 15 秒内 EEG 没有开始推流，SSVEP 会找不到 "
                           "BHB-EEG 流。流程已停止。", "error")
                    return
                report("④ 脑电已在推流（BHB-EEG）。", "success")
                ui(self._update_connection_status)

                # ---- ⑤ SSVEP ---------------------------------------
                step = "启动 SSVEP"
                stage("⑤", "启动 SSVEP")
                if self._oneclick_cancel.is_set():
                    return stop_here(step)
                ext = launch_external_ssvep()
                if ext is None:
                    report("⑤ 失败：找不到八手势 SSVEP 程序"
                           "（检查 external_program2/stim_ssvep.py）。", "error")
                    return
                report(f"⑤ {ext.get('message', ext)}", "success")

                # 给它 10 秒做完 PsychoPy 初始化；秒退说明环境或串口有问题。
                time.sleep(10)
                if self._oneclick_cancel.is_set():
                    return stop_here(step)
                proc = _SSVEP_EXTERNAL_PROC
                if proc is not None and proc.poll() is not None:
                    report(f"⑤ SSVEP 起来了但已经退出（返回码 "
                           f"{proc.returncode}）。最常见原因是气动手套串口没插，"
                           f"日志 {ext.get('log')}", "error")
                    return
                report("全套就绪：上位机 → 头环 → 阻抗 → EEG → SSVEP",
                       "success")

            except Exception as exc:
                report(f"「{step}」这一步出错：{exc}", "error")
            finally:
                self._oneclick_running = False
                ui(self._set_oneclick_button, "idle", "⚡ 一键启动全套")

        threading.Thread(target=work, daemon=True).start()

    def _flow_stop_station(self) -> None:
        """
        关闭上位机（BHB-EEG Station）。

        卡死的实例会被强制结束——普通的 SIGTERM 对它们无效，只有 KILL 管用。
        """
        self._add_message("system", "正在关闭上位机…")
        try:
            result = stop_station()
        except Exception as exc:
            self._add_message("error", f"关闭上位机失败：{exc}")
            return
        kind = "success" if result.get("status") == "stopped" else "system"
        self._add_message(kind, str(result.get("message", result)))
        self._update_connection_status()

    def _flow_eeg(self) -> None:
        """Open the EEG page and start acquisition. Threaded."""
        if self.backend is None:
            self._add_message("error",
                              "Agent not initialized; cannot start EEG.")
            return

        def work() -> None:
            # Open the page FIRST. It used to come after start_recording, so a
            # refusal from the station threw and the page never appeared -- the
            # one view that would show you why. Impedance already worked this
            # way round; EEG did not.
            # select_mode, NOT start_mode. start_mode selects AND starts
            # acquisition, so start_recording below then hit an already-running
            # stream and the station answered "EEG 正在采集中，请先停止采集".
            # Selecting is all the page needs; start_recording does the starting.
            try:
                try:
                    self.bhb.stop_mode("impedance")  # cannot stream both
                except Exception:
                    pass
                self.bhb.select_mode("eeg")
                self.bhb.open_mode_ui("eeg")
                self.after(0, lambda: self._add_message(
                    "system", "EEG page open. Starting acquisition…"))
            except Exception as exc:
                self.after(0, lambda m=f"Could not open the EEG page: {exc}":
                self._add_message("error", m))

            try:
                # Already running? Then there is nothing to start.
                already = False
                try:
                    already = bool(self.backend.t_status().get("streaming"))
                except Exception:
                    pass
                if already:
                    sid = self.backend.last_session_id
                    self.after(0, lambda m=(f"Already recording. Session: {sid}"
                                            if sid else "Already recording."):
                    self._add_message("system", m))
                else:
                    st = self.backend.t_start_recording()
                    sid = st.get("session_id") if isinstance(st, dict) else None
                    msg = (f"Recording. Session: {sid}" if sid
                           else "Recording started.")
                    self.after(0, lambda m=msg: self._add_message("system", m))
            except Exception as exc:
                detail = str(exc)
                hint = ""
                if not self.is_connected:
                    hint = (" No headset is connected. Say scan, then connect, "
                            "then apply the channels on the station page.")
                self.after(0, lambda m=f"Could not start EEG: {detail}.{hint}":
                self._add_message("error", m))

            self.after(0, self._update_connection_status)

        threading.Thread(target=work, daemon=True).start()

    def _flow_stop_recording(self) -> None:
        """Stop EEG acquisition and report the session. Threaded."""
        if self.backend is None:
            self._add_message("error", "Agent not initialized.")
            return

        def work() -> None:
            try:
                st = self.backend.t_stop_recording()
                sid = st.get("session_id") if isinstance(st, dict) else None
                msg = (f"Recording stopped. Session: {sid}" if sid
                       else "Recording stopped.")
                self.after(0, lambda m=msg: self._add_message("system", m))
                self.after(0, self._update_connection_status)
            except Exception as exc:
                self.after(0, lambda m=f"Stop failed: {exc}":
                self._add_message("error", m))

        threading.Thread(target=work, daemon=True).start()

    def _on_configure_dock(self, _event: Any = None) -> None:
        """
        Snap back to the docked size and position whenever anything moves us.

        Debounced: a drag produces a stream of Configure events, and re-docking
        on every one would fight the mouse. The check runs once things settle.
        """
        try:
            if self._dock_guard_id is not None:
                self.after_cancel(self._dock_guard_id)
        except Exception:
            pass
        try:
            self._dock_guard_id = self.after(400, self._enforce_dock)
        except Exception:
            self._dock_guard_id = None

    def _enforce_dock(self) -> None:
        self._dock_guard_id = None
        target = agent_target_rect()
        try:
            hwnd = _root_hwnd(self)
            if not hwnd:
                return
            now = _win_rect(hwnd)
            # 4 pixels of slack: a redock that is off by a pixel would trigger
            # another Configure event and loop forever.
            if (abs(now.x - target.x) > 4 or abs(now.y - target.y) > 4
                    or abs(now.w - target.w) > 4 or abs(now.h - target.h) > 4):
                dock_agent(self)
        except Exception:
            pass

    def _flow_dock_windows(self) -> None:
        """Pull escaped windows back into the region. Threaded (it sleeps)."""

        def work() -> None:
            # Tk is not thread-safe. dock_agent calls geometry/attributes/
            # resizable on the widget, so it MUST run on the UI thread; on
            # Windows this happened to survive, on X11 it raises. Hand it to
            # after(0) instead of calling it from here. dock_all_now touches
            # only other processes' windows, so it stays on this thread.
            self.after(0, lambda: dock_agent(self))
            moved = dock_all_now()
            msg = (f"Moved {moved} window(s) back beside me."
                   if moved else
                   "Nothing needed moving; I am docked and the region is clear.")
            self.after(0, lambda m=msg: self._add_message("system", m))

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------
    # Message handling
    # ------------------------------------------------------------------
    def _send_message(self) -> None:
        user_input = self.input_entry.get().strip()
        if not user_input:
            return
        self.input_entry.delete(0, "end")
        self._add_message("user", user_input)
        lowered = user_input.lower()
        self._lang = detect_language(user_input)

        # Bad-word gate: nothing is routed, run or sent to the model.
        refusal = screen_input(user_input)
        if refusal:
            self._add_message("system", refusal)
            self._speak(refusal)
            return
        # 中文说法归一化：去掉半角/全角空格并转小写，"启动 ssvep" 也能命中
        compact = user_input.replace(" ", "").replace("\u3000", "").lower()

        # Typing stop interrupts a running task between steps
        if is_stop(user_input):
            BUS.request_interrupt()
            self._add_message("system", "Stopping after the current step.")
            return

        # SSVEP pending response
        if getattr(self, "_pending_ssvep", False):
            self._pending_ssvep = False
            self._launch_ssvep(user_input)
            return

        # ---- repair the layout -------------------------------------
        # ---- bilingual commands (Chinese / English, typed or spoken) ----
        intent = detect_intent(user_input)
        if intent == "dock":
            self._flow_dock_windows()
            return
        if intent == "impedance":
            self._flow_impedance()
            return
        if intent == "stop_eeg":
            self._flow_stop_recording()
            return
        if intent == "start_eeg":
            self._flow_eeg()
            return

        # ---- 一键启动全套 --------------------------------------------------
        # 放在所有快捷键最前面：它内部会把上位机、头环、阻抗、EEG、SSVEP 全跑
        # 一遍，所以"一键/全部/准备实验"这类说法必须由它接管，否则会被下面
        # "打开上位机"那条提前截走，只起个上位机就完事了。
        if (any(p in lowered for p in ("one click", "one-click", "start everything",
                                       "batch start", "full setup"))
                or any(p in compact for p in ONE_CLICK_ZH)):
            self._flow_one_click()
            return

        # ---- 打开上位机（BHB-EEG Station）--------------------------------
        # 为什么放在快捷键最前面：整套实验链路是「上位机 → 头环采集 → LSL 流
        # → 刺激程序」，上位机不起来后面全白搭，所以它优先级最高。
        if (any(p in lowered for p in ("open station", "start station",
                                       "launch station", "open the station"))
                or any(p in compact for p in STATION_START_ZH)):
            self._flow_station()
            return

        # ---- 关闭上位机 --------------------------------------------------
        if (any(p in lowered for p in ("close station", "stop station",
                                       "shut down the station"))
                or any(p in compact for p in STATION_STOP_ZH)):
            self._flow_stop_station()
            return

        # ---- other shortcuts ---------------------------------------
        if "stay on top" in lowered or "always on top" in lowered:
            self._add_message("system", "Always on Top is permanently enabled.")
            return

        elif ("run ssvep" in lowered or "open ssvep" in lowered
              or "start ssvep" in lowered or "speller" in lowered
              or any(p in compact for p in SSVEP_START_ZH)):
            # 有外部"八手势气动手套"程序就直接起它，不再追问"要拼什么词"——
            # 那个问题只对内置的字母拼写器有意义，对手势任务毫无意义。
            if ssvep_external_dir() is not None:
                self._launch_ssvep("")
                return
            self._pending_ssvep = True
            self._add_message("system",
                              "What should the subject spell? Type the target text, for "
                              "example HELLO WORLD. It is used as ground truth so accuracy "
                              "can be measured. Type 'free' for a demonstration with no "
                              "accuracy, or add 'plain' to turn word prediction off.")
            return

        elif ("stop ssvep" in lowered or "close ssvep" in lowered
              or any(p in compact for p in SSVEP_STOP_ZH)):
            external = stop_external_ssvep()
            if external is not None:
                set_agent_topmost(self, True)
                self._ssvep_was_running = False
                self._add_message("system",
                                  external.get("message", str(external)))
                return
            result = stop_speller()
            msg = result.get("message", str(result)) if isinstance(result, dict) else str(result)
            self._add_message("system", msg)
            return

        # ---- fallback: send everything else to the agent ------------
        if not self.agent:
            self._add_message("system", "Agent not initialized.")
            return

        self._start_avatar_animation()

        def worker():
            try:
                response = self.agent.send(user_input)
            except Exception as e:
                response = f"Error: {str(e)}"
            self.after(0, lambda: self._handle_response(response))

        threading.Thread(target=worker, daemon=True).start()

    def _handle_response(self, response: str) -> None:
        if not response:
            response = "(No response)"
        self._add_message("agent", response)
        self._speak(response)

    # ------------------------------------------------------------------
    # Voice toggle
    # ------------------------------------------------------------------
    def _toggle_voice(self) -> None:
        if self.voice_switch.get() == 1:
            self.voice.enabled = True
            self._add_message("system", "Voice on.")
        else:
            self.voice.enabled = False
            self.voice.stop()
            self._add_message("system", "Voice off.")

    # ------------------------------------------------------------------
    # Status dot
    # ------------------------------------------------------------------
    def _update_connection_status(self) -> None:
        if self.backend is None:
            return
        try:
            st = self.backend.t_status()
        except Exception:
            return
        if st.get("error"):
            self.status_dot.configure(text="⚪", text_color="#cc0033")
            self.is_connected = False
            self.is_recording = False
            return
        self.is_connected = bool(st.get("connected"))
        self.is_recording = bool(st.get("streaming"))
        if self.is_recording:
            self.status_dot.configure(text="🟡", text_color="#cc7700")
        elif self.is_connected:
            self.status_dot.configure(text="🟢", text_color="#008844")
        else:
            self.status_dot.configure(text="⚪", text_color="#cc0033")

    def _update_status_loop(self) -> None:
        self._update_battery()
        self._update_connection_status()
        self.after(10000, self._update_status_loop)

    # ------------------------------------------------------------------
    # Paradigm launchers
    # ------------------------------------------------------------------
    def _launch_ssvep(self, answer: str) -> None:
        # 优先起外部程序（八个手势 + 气动手套）——那才是实验要用的那套。
        # 只有外部程序不可用（返回 None）时，才退回内置的字母/单词拼写器。
        external = launch_external_ssvep()
        if external is not None:
            self._add_message("system",
                              external.get("message", str(external)))
            # 刺激是全屏的，助手必须立刻让位，不能等下一轮轮询（最多滞后 1 秒，
            # 但被试第一眼就会看到刺激，这一秒很显眼）。
            if external.get("status") in ("started", "already_running"):
                set_agent_topmost(self, False)
                self._ssvep_was_running = True
            return

        low = answer.lower()
        condition = "plain" if "plain" in low else "predictive"
        text = "" if low.strip() in ("free", "none", "no") else answer
        for token in ("plain", "predictive"):
            text = text.replace(token, "").replace(token.upper(), "")
        text = text.strip()

        subject = self.backend.subject_id if self.backend else "S00"
        if text:
            self._add_message("system",
                              f"Opening the speller. Spell {text!r} as subject "
                              f"{subject}, prediction {condition}.")
        else:
            self._add_message("system",
                              "Opening the speller in free mode. No accuracy "
                              "will be recorded.")
        if self.backend is not None:
            # t_run_ssvep docks the window itself.
            result = self.backend.t_run_ssvep(target_text=text, condition=condition)
        else:
            result = run_docked(run_speller, self.bhb, target_text=text,
                                condition=condition)
        msg = result.get("message", str(result)) if isinstance(result, dict) else str(result)
        self._add_message("system", msg)
        if isinstance(result, dict) and result.get("limitation"):
            self._add_message("system", f"Limitation: {result['limitation']}")

    # ---- BCI commands (kept for completeness) ----
    def _cmd_scan(self) -> None:
        self._add_message("system", "Scanning...")
        try:
            result = self.backend.t_scan(timeout_sec=3.0)
            devices = result.get("devices", [])
            if devices:
                self._device_list = devices
                names = [f"{d.get('name', 'Unknown')} ({d.get('address', '')})"
                         for d in devices]
                self._add_message("system", f"Found {len(devices)}: {', '.join(names)}")
            else:
                self._add_message("system", "No devices.")
                self._device_list = []
        except Exception as e:
            self._add_message("error", f"Scan failed: {e}")
            self._device_list = []

    def _cmd_connect(self) -> None:
        self._add_message("system", "Connecting...")
        try:
            if not getattr(self, "_device_list", None):
                self._cmd_scan()
                if not self._device_list:
                    self._add_message("error", "No devices.")
                    return
            first = self._device_list[0]
            addr = first.get("address") or first.get("name")
            self.backend.t_connect(address=addr)
            self._add_message("system", f"Connected to {addr}.")
            self._update_battery()
            self._update_connection_status()
        except Exception as e:
            self._add_message("error", f"Connect failed: {e}")

    def _cmd_disconnect(self) -> None:
        try:
            self.backend.t_disconnect()
            self._add_message("system", "Disconnected.")
            self._update_connection_status()
        except Exception as e:
            self._add_message("error", f"Disconnect failed: {e}")

    def _cmd_record(self) -> None:
        try:
            st = self.backend.t_start_recording()
            self._add_message("system",
                              f"Recording started. Session: {st.get('session_id')}")
            self._update_connection_status()
        except Exception as e:
            self._add_message("error", f"Record failed: {e}")

    def _cmd_stop(self) -> None:
        try:
            st = self.backend.t_stop_recording()
            self._add_message("system", f"Stopped. Session: {st.get('session_id')}")
            self._update_connection_status()
        except Exception as e:
            self._add_message("error", f"Stop failed: {e}")

    def _cmd_impedance(self) -> None:
        self._add_message("system", "Impedance (3s)...")
        try:
            facts = self.backend.t_impedance_facts(seconds=3.0)
            limit = (self.backend.manifest.good_max_ohm
                     if self.backend.manifest else 20000.0)
            if facts.get("all_pass"):
                self._add_message(
                    "system",
                    f"All {facts['n']} electrodes below {limit:g} ohm. "
                    f"Worst is {facts['worst_channel']} at "
                    f"{facts['worst_ohm']:.0f} ohm.")
            else:
                self._add_message(
                    "error",
                    f"Too high: {facts['bad_names']}. Worst is "
                    f"{facts['worst_channel']} at {facts['worst_ohm']:.0f} ohm, "
                    f"limit {limit:g}. Re-gel and measure again.")
        except Exception as e:
            self._add_message("error", f"Impedance failed: {e}")

    def _cmd_export(self) -> None:
        try:
            result = self.backend.t_export(formats=["csv", "edf"])
            if isinstance(result, dict) and result.get("error"):
                self._add_message("error", str(result["error"]))
                return
            self._add_message("system", "Export complete.")
        except Exception as e:
            self._add_message("error", f"Export failed: {e}")

    def _cmd_open_web(self) -> None:
        self._add_message("system", "Opening web...")
        try:
            self.bhb.open_webapp()
        except Exception:
            open_browser(BHB_BASE_URL)

    def _cmd_open_folder(self) -> None:
        session_id = self.backend.last_session_id if self.backend else None
        if not session_id:
            self._add_message("error", "No session folder.")
            return
        try:
            self.bhb.open_session_folder(session_id)
            self._add_message("system", "Opening folder...")
        except Exception as e:
            self._add_message("error", f"Open folder failed: {e}")

    def _cmd_start_prep(self) -> None:
        if self.backend is None or self.backend.runner is None:
            self._add_message("error", "The workflow engine is not available.")
            return
        self._add_message("system", "Starting prep...")

        def work():
            result = self.backend.t_run_workflow("device_setup")
            self.after(0, lambda: self._add_message(
                "system" if result.get("state") == "completed" else "error",
                result.get("summary", str(result))))
            self.after(0, self._update_connection_status)

        threading.Thread(target=work, daemon=True).start()

    def _apply_sitting_mode(self, mode: str) -> None:
        pass

    def _open_settings_window(self) -> None:
        settings_win = ctk.CTkToplevel(self)
        settings_win.title("Settings")
        settings_win.geometry("450x550")
        settings_win.resizable(False, False)
        try:
            settings_win.attributes("-topmost", True)
        except Exception:
            pass  # Wayland ignores it; not worth failing over
        settings_win.grab_set()
        # Never swept into the content region: it belongs to the assistant.
        protect_window(settings_win)

        container = ctk.CTkScrollableFrame(settings_win, width=400, height=500)
        container.pack(pady=10, padx=10, fill="both", expand=True)

        ctk.CTkLabel(container, text="Quick Themes", font=ui_font(size=14, weight="bold")).pack(anchor="w", pady=(0, 5))
        theme_frame = ctk.CTkFrame(container)
        theme_frame.pack(fill="x", pady=5)

        def apply_theme(bg, text, accent):
            self.configure(fg_color=bg)
            self.chat_display.configure(fg_color=bg, text_color=text)
            self._add_message("system", "Theme applied!")

        ctk.CTkButton(theme_frame, text="Light", fg_color="#f0f0f0", text_color="#000000",
                      command=lambda: apply_theme("#f0f0f0", "#000000", "#0066ff")).pack(side="left", padx=3)
        ctk.CTkButton(theme_frame, text="Dark", fg_color="#1a1a1a", text_color="#ffffff",
                      command=lambda: apply_theme("#1a1a1a", "#ffffff", "#4fc3f7")).pack(side="left", padx=3)
        ctk.CTkButton(theme_frame, text="Matrix", fg_color="#000a00", text_color="#00ff41",
                      command=lambda: apply_theme("#000a00", "#00ff41", "#00ff41")).pack(side="left", padx=3)

        ctk.CTkFrame(container, height=2, fg_color="gray20").pack(fill="x", pady=8)

        ctk.CTkLabel(container, text="Custom Colors", font=ui_font(size=14, weight="bold")).pack(anchor="w",
                                                                                                 pady=(0, 5))
        f1 = ctk.CTkFrame(container);
        f1.pack(fill="x", pady=3)
        ctk.CTkLabel(f1, text="Background:").pack(side="left", padx=5)
        ctk.CTkButton(f1, text="Pick", command=lambda: self._pick_color("background")).pack(side="right", padx=5)
        f2 = ctk.CTkFrame(container);
        f2.pack(fill="x", pady=3)
        ctk.CTkLabel(f2, text="Text Color:").pack(side="left", padx=5)
        ctk.CTkButton(f2, text="Pick", command=lambda: self._pick_color("text")).pack(side="right", padx=5)
        f3 = ctk.CTkFrame(container);
        f3.pack(fill="x", pady=3)
        ctk.CTkLabel(f3, text="Accent:").pack(side="left", padx=5)
        ctk.CTkButton(f3, text="Pick", command=lambda: self._pick_color("accent")).pack(side="right", padx=5)

        ctk.CTkFrame(container, height=2, fg_color="gray20").pack(fill="x", pady=8)

        ctk.CTkLabel(container, text="Font Size", font=ui_font(size=14, weight="bold")).pack(anchor="w", pady=(0, 5))
        font_frame = ctk.CTkFrame(container)
        font_frame.pack(fill="x", pady=5)
        self.font_size_var = ctk.IntVar(value=11)
        slider = ctk.CTkSlider(font_frame, from_=9, to=16, number_of_steps=7,
                               variable=self.font_size_var, command=self._update_font_size)
        slider.pack(side="left", fill="x", expand=True, padx=10)
        self.font_size_label = ctk.CTkLabel(font_frame, text=f"{self.font_size_var.get()}px", width=30)
        self.font_size_label.pack(side="right", padx=10)

        ctk.CTkFrame(container, height=2, fg_color="gray20").pack(fill="x", pady=8)

        ctk.CTkLabel(container, text="Window Layout",
                     font=ui_font(size=14, weight="bold")).pack(anchor="w", pady=(0, 5))
        lay = layout()
        ctk.CTkLabel(container, justify="left", wraplength=330,
                     text=(f"assistant docked {DOCK_SIDE}: {lay.agent.geometry()}\n"
                           f"everything else: {lay.content.geometry()}\n"
                           f"change DOCK_SIDE at the top of the file to swap "
                           f"sides")).pack(anchor="w", pady=(2, 6))

        ctk.CTkButton(container, text="Dock every window now",
                      command=self._flow_dock_windows).pack(pady=3)

        ctk.CTkFrame(container, height=2, fg_color="gray20").pack(fill="x", pady=8)

        ctk.CTkLabel(container, text="BCI & Performance", font=ui_font(size=14, weight="bold")).pack(anchor="w",
                                                                                                     pady=(0, 5))
        self.auto_connect_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(container, text="Auto-connect", variable=self.auto_connect_var).pack(anchor="w", pady=2)

        # Subject id
        subj_frame = ctk.CTkFrame(container)
        subj_frame.pack(fill="x", pady=5)
        ctk.CTkLabel(subj_frame, text="Subject:").pack(side="left", padx=5)
        subj_var = ctk.StringVar(
            value=self.backend.subject_id if self.backend else "S00")
        ctk.CTkEntry(subj_frame, textvariable=subj_var, width=110).pack(side="left", padx=5)

        def save_subject():
            v = subj_var.get().strip()
            if v and self.backend:
                self.backend.subject_id = v
                self._add_message("system", f"Subject set to {v}.")

        ctk.CTkButton(subj_frame, text="Save", width=60,
                      command=save_subject).pack(side="right", padx=5)

        dir_frame = ctk.CTkFrame(container)
        dir_frame.pack(fill="x", pady=5)
        ctk.CTkLabel(dir_frame, text="Save folder:").pack(side="left", padx=5)
        self.save_dir_var = ctk.StringVar(value="./sessions")
        ctk.CTkEntry(dir_frame, textvariable=self.save_dir_var, width=150).pack(side="left", padx=5)
        ctk.CTkButton(dir_frame, text="Browse", width=60, command=self._browse_folder).pack(side="right", padx=5)

        ctk.CTkFrame(container, height=2, fg_color="gray20").pack(fill="x", pady=8)

        ctk.CTkLabel(container, text="Device & Results",
                     font=ui_font(size=14, weight="bold")).pack(anchor="w", pady=(0, 5))
        info = "no manifest loaded"
        if self.backend is not None and self.backend.manifest is not None:
            m = self.backend.manifest
            info = (f"{m.vendor} {m.model}\n{m.n_channels} ch at {m.fs:g} Hz\n"
                    f"{', '.join(m.physical_electrodes)}\n"
                    f"good impedance below {m.good_max_ohm:g} ohm")
        ctk.CTkLabel(container, text=info, justify="left",
                     wraplength=330).pack(anchor="w", pady=(2, 6))

        def export_results():
            path = filedialog.asksaveasfilename(defaultextension=".csv",
                                                initialfile="results.csv")
            if not path or not self.backend:
                return
            r = self.backend.t_export_results(path)
            self._add_message("system",
                              r.get("error") or f"Results written to {r['written']}.")

        ctk.CTkButton(container, text="Export results CSV",
                      command=export_results).pack(pady=3)
        ctk.CTkButton(container, text="Open BHB-EEG Station",
                      command=self._cmd_open_web).pack(pady=3)

        ctk.CTkButton(settings_win, text="Close", command=settings_win.destroy, width=120).pack(pady=10)

    # ---- Support methods ----
    def _pick_color(self, target: str) -> None:
        color = colorchooser.askcolor(title=f"Choose {target} color")[1]
        if not color:
            return
        if target == "background":
            self.chat_display.configure(fg_color=color)
            self.configure(fg_color=color)
            self.top_bar.configure(fg_color=color)
        elif target == "text":
            self.chat_display.configure(text_color=color)
        elif target == "accent":
            self.send_btn.configure(fg_color=color)
        self._add_message("system", f"{target.capitalize()} color updated!")

    def _update_font_size(self, value: int) -> None:
        size = int(value)
        self.font_size_label.configure(text=f"{size}px")
        new_font = ui_font(size=size)
        self.chat_display.configure(font=new_font)
        self.input_entry.configure(font=new_font)

    def _browse_folder(self) -> None:
        folder = filedialog.askdirectory()
        if folder:
            self.save_dir_var.set(folder)
            self._add_message("system", f"Save dir: {folder}")

    def _update_battery(self) -> None:
        try:
            batt = self.bhb.get_battery()
            if batt and batt.get("battery") is not None:
                pass
        except Exception:
            pass

    def _ask_user_blocking(self, message: str, options: List[str]) -> str:
        answer: Dict[str, str] = {}
        done = threading.Event()

        def build() -> None:
            win = ctk.CTkToplevel(self)
            win.title("Action needed")
            win.geometry("340x200")
            try:
                win.attributes("-topmost", True)
            except Exception:
                pass  # Wayland ignores it; not worth failing over
            win.grab_set()
            protect_window(win)
            ctk.CTkLabel(win, text=message, wraplength=310,
                         justify="left").pack(padx=14, pady=(16, 10))
            row = ctk.CTkFrame(win, fg_color="transparent")
            row.pack(pady=6)

            def choose(v: str) -> None:
                answer["v"] = v
                done.set()
                win.destroy()

            for opt in (options or ["OK"]):
                ctk.CTkButton(row, text=opt, width=90,
                              command=lambda o=opt: choose(o)).pack(side="left", padx=5)
            win.protocol("WM_DELETE_WINDOW", lambda: choose("cancel"))

        self.after(0, build)
        done.wait(timeout=600)
        return answer.get("v", "cancel")

    def _check_existing_connection(self) -> None:
        if self.backend is None:
            self._add_message("system", "Agent not initialized.")
            return
        try:
            self.backend.runner.engine.ask_user = self._ask_user_blocking
        except Exception:
            pass

        if not self.bhb.reachable():
            self._add_message("system",
                              "BHB-EEG Station not reachable (is it running?).")
            return
        try:
            st = self.backend.t_status()
        except Exception:
            self._add_message("system",
                              "BHB-EEG Station not reachable (is it running?).")
            return
        if st.get("connected"):
            batt = st.get("battery")
            extra = f", battery {batt}%" if batt is not None else ""
            self._add_message("system", f"Device already connected{extra}.")
        else:
            self._add_message("system",
                              "No device connected yet. You can say 'scan' and 'connect'.")
        self._update_connection_status()

    def _on_closing(self) -> None:
        BUS.request_interrupt()
        # 一键启动可能还在跑（最长会卡在上位机启动或阻抗闸门上），
        # 先把取消标志立起来，免得后台线程在窗口销毁后还去碰 Tk。
        try:
            self._oneclick_cancel.set()
            self._oneclick_continue.set()  # 把闸门也放掉，让线程走到取消分支
        except Exception:
            pass
        if self.avatar_anim_after_id:
            self.after_cancel(self.avatar_anim_after_id)
        # 停掉置顶轮询，免得窗口销毁后回调还在跑
        if getattr(self, "_topmost_watch_id", None):
            try:
                self.after_cancel(self._topmost_watch_id)
            except Exception:
                pass
            self._topmost_watch_id = None
        try:
            stop_speller()
        except Exception:
            pass
        # 外部八手势 SSVEP 程序是独立进程，关窗口时必须一并收掉，
        # 否则它会留在屏幕上继续闪烁刺激。
        try:
            stop_external_ssvep()
        except Exception:
            pass
        if self.agent:
            self.agent.close()
        elif self.backend is not None:
            self.backend.close()

        # 关助手时把上位机也一并收掉：它属于这次会话。留着它的坏处不只是
        # "忘关"——实测上位机会卡死并继续占着 8001（监听队列有连接但没人
        # accept），下次一键启动发现端口没响应就去起新的，新进程 bind 不上，
        # 僵尸越攒越多。所以在这里统一清干净。
        try:
            stop_station()
        except Exception:
            pass

        self.destroy()

    def run(self) -> None:
        self.mainloop()


# ======================================================================
# SECTION 12 -- ENTRY POINT
# ======================================================================

def _preflight() -> List[str]:
    problems: List[str] = []
    if not DEEPSEEK_API_KEY:
        problems.append(
            "DEEPSEEK_API_KEY is not set. Create a .env file next to this "
            "script containing:  DEEPSEEK_API_KEY=sk-your-key-here")
    if not os.path.exists(MANIFEST_PATH):
        problems.append(
            f"{MANIFEST_PATH} is missing. With BHB-EEG Station running:  "
            f"python device.py --emit-manifest {MANIFEST_PATH}")
    if not os.path.exists(WORKFLOWS_PATH):
        problems.append(f"{WORKFLOWS_PATH} is missing; workflows are disabled.")
    return problems


def _domain_view_check() -> str:
    """
    Can the assistant press the 时域/频域 button itself right now?

    Reported as a plain sentence rather than a tick, because the answer has
    three real states and only one of them means "yes".
    """
    if not DEVTOOLS_PORT:
        return "off (DEVTOOLS_PORT is 0)"
    try:
        import websocket  # noqa: F401
        lib = "websocket-client"
    except ImportError:
        try:
            import websockets  # noqa: F401
            lib = "websockets"
        except ImportError:
            return ("no WebSocket library; install one with:  "
                    "pip install websocket-client")
    try:
        pages = cdp_pages(DEVTOOLS_PORT, timeout=2.0)
    except Exception:
        return (f"browser not listening on {DEVTOOLS_PORT} (it will be once the "
                f"assistant opens a page), via {lib}")
    station = [p for p in pages if "/web/index.html" in (p.get("url") or "")]
    return (f"ready via {lib}: {len(pages)} page(s) open, "
            f"{len(station)} of them the station")


def _headless_check() -> int:
    print(f"BCI Agent {APP_VERSION} -- configuration check")
    print("-" * 58)
    for p in _preflight():
        print(f"  [!] {p}")

    backend = Backend()
    m = backend.manifest
    print(f"  manifest       : {m.summary() if m else 'MISSING'}")
    print(f"  BHB-EEG Station: "
          f"{'reachable' if backend.bhb.reachable() else 'not reachable on 8001'}")
    print(f"  memory         : {'ready' if backend.memory else 'unavailable'}")
    n_wf = len(backend.runner.workflows) if backend.runner else 0
    print(f"  workflows      : {n_wf} loaded"
          + (f" ({backend.runner.load_error})" if backend.runner
                                                  and backend.runner.load_error else ""))
    if backend.memory is not None:
        print(f"  word predictor : {backend.memory.words.n_words} words")
    print(f"  tools          : {len(build_tools(backend))} exposed to the model")
    print(f"  agent cards    : {len(build_agent_cards(m))}")
    print(f"  task states    : {', '.join(TASK_STATE_ZH[s] for s in TASK_STATES)}")

    lay = layout()
    print(f"  screen         : {lay.screen.w} x {lay.screen.h} "
          f"at ({lay.screen.x}, {lay.screen.y})")
    print(f"  assistant      : {lay.agent.geometry()}  (docked {DOCK_SIDE})")
    print(f"  other windows  : {lay.content.geometry()}")
    print(f"  browser        : {_browser_path() or 'system default'}")
    print(f"  时域/频域 switch: {_domain_view_check()}")

    print("\n  paradigm support on this headset:")
    for p in PARADIGMS.all():
        ev = PARADIGMS.evaluate(p.name, m)
        print(f"    {p.display:<18} {ev['support']:<8} {ev['reason']}")

    print("\n  routing:")
    router = IntentRouter(backend.runner)
    for phrase in ("hello", "run an ssvep session", "check impedance",
                   "what is ssvep",
                   "connect the device and start recording"):
        r = router.route(phrase)
        print(f"    {phrase[:44]:<46} -> {r.kind}"
              + (f" ({r.workflow})" if r.workflow else ""))

    backend.close()
    print("-" * 58)
    print("Check complete. Run without --check to open the assistant.")
    return 0


def main(argv: List[str]) -> int:
    if len(argv) > 1 and argv[1] == "--check":
        return _headless_check()
    if len(argv) > 1 and argv[1] in ("-h", "--help"):
        print("bci_agent.py -- MindShuttle BCI Assistant\n\n"
              "  python bci_agent.py           open the assistant\n"
              "  python bci_agent.py --check   verify configuration, no window\n")
        return 0

    for p in _preflight():
        print(f"[agent] {p}")

    app = BCIGUIApp()
    try:
        app.run()
    except KeyboardInterrupt:
        print("Closing BCI Assistant.")
        try:
            app._on_closing()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))