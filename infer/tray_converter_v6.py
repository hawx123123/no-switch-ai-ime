# -*- coding: utf-8 -*-
"""AI 无切换中英混输 v6.3 — 暗夜圆角浮窗版（边打边实时预测 · 适配 Steam / CAD / PS / 微信）
核心体验（纯CPU · 0显存 · ~180MB内存 · 短词 12-18ms）：
  1. 像素级暗夜圆角皮肤：Windows 11 原生 DWM 硬件抗锯齿圆角 + 软阴影 + 薄荷青圆角首选胶囊 [AI]/[EN] + 悬停高亮候选区；
  2. 4 种零门槛选词方式（浮窗弹出期间）：
     - 选首选 #1：按【Tab】、日常软件【双击空格】、按数字【1】、或鼠标点击；
     - 选候选区 #2~#7：直接按主键盘数字【2~7】（短词和带空格句子全部支持，小键盘数字正常打数字！）、
       或按【↑/↓/←/→】切换高亮后按【Tab / Enter / Space】上屏、或直接鼠标点击（不抢焦点！）；
     - 不转换保留英文：按【Esc】隐藏或直接【Enter】发出。
  3. 智能场景防打架：
     - 切回搜狗/微软拼音（0x0804）时自动避让休眠，仅在英文键盘（ENG, 0x0409）下激活；
     - AutoCAD / PS / Blender / Steam 游戏：单字母命令 (e/l/v/b)、2 字母 CAD 命令 (tr/co/ro) 与 WASD 走位绝不弹窗，
       文字框/聊天框敲满 3 字母自动浮现【置顶不抢焦点】卡片，单按 Tab 或 1~7 上屏，双击空格自动休眠！
     - 兼容远程桌面 / 远控 / 驱动键盘（仅过滤自身 OUR_EXTRA_INFO，不误杀 LLKHF_INJECTED）。
"""
from __future__ import annotations

import atexit
import ctypes
from ctypes import wintypes
import json
import os
import queue
import re
import sys
import threading
import time
import tkinter as tk
from tkinter import font as tkfont
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


APP_DIR = _get_app_dir()
if not getattr(sys, "frozen", False) and str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# Enable Per-Monitor DPI awareness BEFORE creating any Tk window
try:
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import jieba
from common.case_postproc import normalize_mixed_proper_nouns
from common.en_complete import EnglishWordPredictor
from common.norm_eval import has_cjk
from common.user_dict import UserLexicon
from common.user_freq import UserFreqStore
from infer.engine_v3 import EngineV3

jieba.setLogLevel(20)

# Win32 constants
WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
WM_HOTKEY = 0x0312

MOD_ALT = 0x0001
MOD_NOREPEAT = 0x4000
VK_BACK = 0x08
VK_TAB = 0x09
VK_RETURN = 0x0D
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_CAPITAL = 0x14
VK_ESCAPE = 0x1B
VK_SPACE = 0x20
VK_END = 0x23
VK_HOME = 0x24
VK_LEFT = 0x25
VK_UP = 0x26
VK_RIGHT = 0x27
VK_DOWN = 0x28
VK_LWIN = 0x5B
VK_RWIN = 0x5C
VK_C = 0x43
VK_Q = 0x51
VK_V = 0x56
VK_OEM_1 = 0xBA       # ; :
VK_OEM_2 = 0xBF       # / ?
VK_OEM_MINUS = 0xBD   # - _
VK_OEM_PERIOD = 0xBE  # . >
VK_OEM_COMMA = 0xBC   # , <
VK_OEM_7 = 0xDE       # ' "

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
EXTENDED_VKS = {VK_END, VK_HOME, VK_LEFT, VK_UP, VK_RIGHT, VK_DOWN, 0x2D, 0x2E}
OUR_EXTRA_INFO = 0x5636494D  # "V6IM"

INPUT_KEYBOARD = 1
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

GWL_EXSTYLE = -20
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
HWND_TOPMOST = -1
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040

# DWM attributes for crisp Windows 11 native rounded corners & border
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWA_BORDER_COLOR = 34
DWMWCP_ROUND = 2

# Code editors & terminals: silent by default (Alt+Q still works on demand)
SILENT_CODE_EXES = {
    "code.exe", "cursor.exe", "windsurf.exe", "pycharm64.exe", "idea64.exe",
    "webstorm64.exe", "clion64.exe", "devenv.exe", "windowsterminal.exe",
    "cmd.exe", "powershell.exe", "pwsh.exe", "mintty.exe", "alacritty.exe",
}

# CAD / Adobe / DCC / Actual Games (NOT steam.exe / steamwebhelper.exe chat client!):
CAD_GAME_EXES = {
    "acad.exe", "acadlt.exe", "zwcad.exe", "gcad.exe", "revit.exe", "rhino.exe",
    "sketchup.exe", "3dsmax.exe", "maya.exe", "blender.exe", "c4d.exe", "cinema 4d.exe",
    "photoshop.exe", "illustrator.exe", "afterfx.exe", "adobe premiere pro.exe",
    "indesign.exe", "lightroom.exe", "figma.exe",
    "cs2.exe", "csgo.exe", "dota2.exe",
    "valorant-win64-shipping.exe", "riotclientservices.exe", "league of legends.exe",
    "tslgame.exe", "overwatch.exe", "r5apex.exe", "naraka.exe", "yuanshen.exe",
    "starrail.exe", "zenlesszonezero.exe", "b1-win64-shipping.exe", "eldenring.exe",
    "cyberpunk2077.exe", "bg3.exe", "bg3_dx11.exe", "palworld-win64-shipping.exe",
    "helldivers2.exe", "monsterhunterwilds.exe", "gta5.exe", "rdr2.exe",
    "minecraft.exe", "javaw.exe",
}
CAD_GAME_SUBSTRS = ("-win64-shipping", "ue4game", "ue5game", "unityplayer", "steamapps\\common")

# Reference dark floating card palette (matched to user's reference screenshot)
BG_APP = "#14181B"
BG_PANEL = "#1C2126"
BG_CARD = "#1F2428"          # Sleek dark charcoal card
BORDER_CARD = "#333B42"      # Subtle 1px rim
PILL_AI = "#73CBB9"          # Mint-teal hero pill
PILL_AI_TEXT = "#111C1A"     # Deep crisp dark text on mint pill
PILL_AI_NUM = "#2A584F"      # Subtle index '1' on mint pill
PILL_AI_BADGE_RIM = "#244D45"
PILL_EN = "#3B4C5E"          # Slate-blue pill for L0 English
PILL_EN_TEXT = "#EAF2F8"
PILL_UNSEL = "#2A3036"       # Soft dark pill when #1 is not highlighted
PILL_HOVER = "#2B333A"       # Soft hover highlight on candidate 2..7
TXT_MAIN = "#E8EEF3"
TXT_MUTED = "#8A949E"
TXT_DIM = "#6F7A84"

# Strict 64-bit Win32 structures & signatures
user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
imm32 = ctypes.windll.imm32
dwmapi = getattr(ctypes.windll, "dwmapi", None)

WM_IME_CONTROL = 0x0283
IMC_GETCONVERSIONMODE = 0x0001
IMC_GETOPENSTATUS = 0x0005

LRESULT = ctypes.c_ssize_t
ULONG_PTR = ctypes.c_size_t


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class GUITHREADINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hwndActive", wintypes.HWND),
        ("hwndFocus", wintypes.HWND),
        ("hwndCapture", wintypes.HWND),
        ("hwndMenuOwner", wintypes.HWND),
        ("hwndMoveSize", wintypes.HWND),
        ("hwndCaret", wintypes.HWND),
        ("rcCaret", wintypes.RECT),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]


HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
user32.SetWindowsHookExW.restype = wintypes.HHOOK
user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
user32.CallNextHookEx.restype = LRESULT
user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
user32.UnhookWindowsHookEx.restype = wintypes.BOOL
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.GetKeyState.argtypes = [ctypes.c_int]
user32.GetKeyState.restype = ctypes.c_short
user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
user32.MapVirtualKeyW.restype = wintypes.UINT
user32.keybd_event.argtypes = [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ULONG_PTR]
user32.keybd_event.restype = None
user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT
user32.GetForegroundWindow.argtypes = []
user32.GetForegroundWindow.restype = wintypes.HWND
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.SetForegroundWindow.restype = wintypes.BOOL
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.GetKeyboardLayout.argtypes = [wintypes.DWORD]
user32.GetKeyboardLayout.restype = wintypes.HKL
imm32.ImmGetDefaultIMEWnd.argtypes = [wintypes.HWND]
imm32.ImmGetDefaultIMEWnd.restype = wintypes.HWND
user32.SendMessageTimeoutW.argtypes = [
    wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
    wintypes.UINT, wintypes.UINT, ctypes.POINTER(ctypes.c_size_t),
]
user32.SendMessageTimeoutW.restype = ctypes.c_ssize_t
user32.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(GUITHREADINFO)]
user32.GetGUIThreadInfo.restype = wintypes.BOOL
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
user32.ClientToScreen.restype = wintypes.BOOL
user32.GetParent.argtypes = [wintypes.HWND]
user32.GetParent.restype = wintypes.HWND
user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.GetWindowLongW.restype = ctypes.c_long
user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
user32.SetWindowLongW.restype = ctypes.c_long
user32.SetWindowPos.argtypes = [
    wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT
]
user32.SetWindowPos.restype = wintypes.BOOL
user32.OpenClipboard.argtypes = [wintypes.HWND]
user32.OpenClipboard.restype = wintypes.BOOL
user32.EmptyClipboard.argtypes = []
user32.EmptyClipboard.restype = wintypes.BOOL
user32.GetClipboardData.argtypes = [wintypes.UINT]
user32.GetClipboardData.restype = wintypes.HANDLE
user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
user32.SetClipboardData.restype = wintypes.HANDLE
user32.CloseClipboard.argtypes = []
user32.CloseClipboard.restype = wintypes.BOOL
user32.GetClipboardSequenceNumber.argtypes = []
user32.GetClipboardSequenceNumber.restype = wintypes.DWORD

kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL
kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
kernel32.GlobalLock.restype = ctypes.c_void_p
kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
kernel32.GlobalUnlock.restype = wintypes.BOOL
kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
kernel32.GlobalFree.restype = wintypes.HGLOBAL

_RE_LAST_CJK = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
_RE_HAS_VOWEL = re.compile(r"[aeiouüv]", re.IGNORECASE)


def _set_below_normal():
    try:
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def _is_key_down(vk: int) -> bool:
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def _send_backspaces(count: int):
    """Send N real-duration Backspace keystrokes so Win11 Notepad (WinUI3), Steam, CAD, and Electron NEVER drop a key."""
    if count <= 0:
        return
    sc = user32.MapVirtualKeyW(VK_BACK, 0) & 0xFF
    for _ in range(count):
        user32.keybd_event(VK_BACK, sc, 0, OUR_EXTRA_INFO)
        time.sleep(0.005)
        user32.keybd_event(VK_BACK, sc, KEYEVENTF_KEYUP, OUR_EXTRA_INFO)
        time.sleep(0.005)


def _key_combo(vks: List[int]):
    for vk in vks:
        sc = user32.MapVirtualKeyW(vk, 0) & 0xFF
        fl = KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0
        user32.keybd_event(vk, sc, fl, OUR_EXTRA_INFO)
        time.sleep(0.012)
    time.sleep(0.018)
    for vk in reversed(vks):
        sc = user32.MapVirtualKeyW(vk, 0) & 0xFF
        fl = (KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0) | KEYEVENTF_KEYUP
        user32.keybd_event(vk, sc, fl, OUR_EXTRA_INFO)
        time.sleep(0.01)


def _win32_get_clip(retries: int = 8) -> Optional[str]:
    for _ in range(retries):
        if user32.OpenClipboard(None):
            try:
                h = user32.GetClipboardData(CF_UNICODETEXT)
                if not h:
                    return ""
                ptr = kernel32.GlobalLock(h)
                if not ptr:
                    return ""
                try:
                    return ctypes.wstring_at(ptr)
                finally:
                    kernel32.GlobalUnlock(h)
            finally:
                user32.CloseClipboard()
        time.sleep(0.01)
    return None


def _win32_set_clip(text: str, retries: int = 8) -> bool:
    data = (text + "\0").encode("utf-16-le")
    for _ in range(retries):
        if user32.OpenClipboard(None):
            try:
                user32.EmptyClipboard()
                hmem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
                if not hmem:
                    return False
                ptr = kernel32.GlobalLock(hmem)
                if not ptr:
                    kernel32.GlobalFree(hmem)
                    return False
                try:
                    ctypes.memmove(ptr, data, len(data))
                finally:
                    kernel32.GlobalUnlock(hmem)
                if not user32.SetClipboardData(CF_UNICODETEXT, hmem):
                    kernel32.GlobalFree(hmem)
                    return False
                return True
            finally:
                user32.CloseClipboard()
        time.sleep(0.01)
    return False


def _get_cursor_pos() -> Tuple[int, int]:
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def _get_caret_or_cursor_pos(fg_hwnd: int) -> Tuple[int, int]:
    try:
        if fg_hwnd:
            pid = wintypes.DWORD()
            tid = user32.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(pid))
            gti = GUITHREADINFO()
            gti.cbSize = ctypes.sizeof(GUITHREADINFO)
            if tid and user32.GetGUIThreadInfo(tid, ctypes.byref(gti)):
                if gti.hwndCaret and (gti.rcCaret.right > gti.rcCaret.left or gti.rcCaret.bottom > gti.rcCaret.top):
                    pt = wintypes.POINT(gti.rcCaret.left, gti.rcCaret.bottom)
                    if user32.ClientToScreen(gti.hwndCaret, ctypes.byref(pt)):
                        if pt.x > 0 or pt.y > 0:
                            return int(pt.x), int(pt.y) + 8
    except Exception:
        pass
    mx, my = _get_cursor_pos()
    return mx + 14, my + 24


def _is_chinese_ime_composing(hwnd: int, lang_id: int) -> bool:
    """Return True ONLY when a Chinese/CJK IME is genuinely open in native composing mode.
    Returns False for US English (0x0409), Sogou/Pinyin English mode (Shift), AND Steam/DirectX games where IME is closed!
    """
    if lang_id == 0x0409:
        return False
    try:
        ime_hwnd = imm32.ImmGetDefaultIMEWnd(hwnd)
        if not ime_hwnd:
            return False
        open_st = ctypes.c_size_t(0)
        ok1 = user32.SendMessageTimeoutW(
            ime_hwnd, WM_IME_CONTROL, IMC_GETOPENSTATUS, 0, 0x0002, 35, ctypes.byref(open_st)
        )
        if not ok1 or int(open_st.value) == 0:
            return False
        conv_mode = ctypes.c_size_t(0)
        ok2 = user32.SendMessageTimeoutW(
            ime_hwnd, WM_IME_CONTROL, IMC_GETCONVERSIONMODE, 0, 0x0002, 35, ctypes.byref(conv_mode)
        )
        if ok2:
            # Bit 0 (IME_CMODE_NATIVE = 0x0001): 1 = Chinese mode, 0 = English mode inside Sogou/Pinyin!
            return bool(int(conv_mode.value) & 0x0001)
        return True
    except Exception:
        return False


def _get_foreground_info() -> Tuple[int, str, str, int, int, bool]:
    """Return (hwnd, exe_name_lower, full_path_lower, pid, lang_id_low16, cn_ime_active)."""
    try:
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return 0, "", "", 0, 0x0409, False
        pid = wintypes.DWORD()
        tid = user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        pid_val = int(pid.value)
        hkl = user32.GetKeyboardLayout(tid) if tid else 0x0409
        lang_id = int(hkl) & 0xFFFF
        cn_active = _is_chinese_ime_composing(int(hwnd), lang_id)
        h = kernel32.OpenProcess(0x1000, False, pid_val)
        if not h:
            return int(hwnd), "", "", pid_val, lang_id, cn_active
        try:
            buf = ctypes.create_unicode_buffer(320)
            sz = wintypes.DWORD(320)
            ok = kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(sz))
            if not ok:
                return int(hwnd), "", "", pid_val, lang_id, cn_active
            full = buf.value.lower()
            return int(hwnd), Path(full).name.lower(), full, pid_val, lang_id, cn_active
        finally:
            kernel32.CloseHandle(h)
    except Exception:
        return 0, "", "", 0, 0x0409, False


def _classify_app(exe_name: str, full_path: str) -> str:
    if exe_name in SILENT_CODE_EXES:
        return "code"
    if exe_name in CAD_GAME_EXES:
        return "cad_game"
    norm = full_path.replace("/", "\\")
    for sub in CAD_GAME_SUBSTRS:
        if sub in norm:
            return "cad_game"
    return "normal"


def _vk_to_char(vk: int, shift_down: bool, caps_on: bool) -> Optional[str]:
    if 0x41 <= vk <= 0x5A:
        ch = chr(vk)
        upper = shift_down ^ caps_on
        return ch if upper else ch.lower()
    if 0x30 <= vk <= 0x39:
        if not shift_down:
            return chr(vk)
        # Support @ (Shift+2) and # (Shift+3) for emails/tags inside pre-edit
        if vk == 0x32:
            return "@"
        if vk == 0x33:
            return "#"
        return None
    if 0x60 <= vk <= 0x69:
        return chr(ord("0") + (vk - 0x60))
    if vk == VK_SPACE and not shift_down:
        return " "
    if vk == VK_OEM_MINUS:
        return "_" if shift_down else "-"
    if vk == VK_OEM_7 and not shift_down:
        return "'"
    if vk == VK_OEM_PERIOD and not shift_down:
        return "."
    if vk == VK_OEM_COMMA and not shift_down:
        return ","
    if vk == VK_OEM_1:
        return ":" if shift_down else ";"
    if vk == VK_OEM_2:
        return "?" if shift_down else "/"
    return None


def _should_show_live_popup(buf: str, app_kind: str) -> bool:
    s = buf.strip()
    if not s or app_kind == "code":
        return False
    if len(s) < 2:
        return False
    if app_kind == "cad_game":
        if len(s) < 3:
            return False
        low = s.lower().replace(" ", "")
        if len(low) <= 4 and set(low).issubset({"w", "a", "s", "d"}):
            return False
        if not _RE_HAS_VOWEL.search(s):
            return False
    return True


def _apply_win11_noactivate_rounded(win: tk.Toplevel):
    """Apply WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW + Win11 native rounded corners & shadow."""
    try:
        win.update_idletasks()
        hwnd = win.winfo_id()
        parent = user32.GetParent(hwnd)
        target = parent if parent else hwnd
        ex = user32.GetWindowLongW(target, GWL_EXSTYLE)
        user32.SetWindowLongW(target, GWL_EXSTYLE, ex | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
        if dwmapi is not None:
            pref = ctypes.c_int(DWMWCP_ROUND)
            dwmapi.DwmSetWindowAttribute(
                wintypes.HWND(target),
                wintypes.DWORD(DWMWA_WINDOW_CORNER_PREFERENCE),
                ctypes.byref(pref),
                ctypes.sizeof(pref),
            )
            # Subtle #364048 border in BGR (0x00484036)
            bcol = ctypes.c_uint32(0x00484036)
            dwmapi.DwmSetWindowAttribute(
                wintypes.HWND(target),
                wintypes.DWORD(DWMWA_BORDER_COLOR),
                ctypes.byref(bcol),
                ctypes.sizeof(bcol),
            )
        user32.SetWindowPos(
            target, HWND_TOPMOST, 0, 0, 0, 0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
        )
    except Exception:
        pass


def _draw_round_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, r: float, **kwargs):
    """Draw a smooth rounded rectangle on tk.Canvas."""
    r = min(r, (x2 - x1) / 2.0, (y2 - y1) / 2.0)
    pts = [
        x1 + r, y1,
        x2 - r, y1,
        x2, y1,
        x2, y1 + r,
        x2, y2 - r,
        x2, y2,
        x2 - r, y2,
        x1 + r, y2,
        x1, y2,
        x1, y2 - r,
        x1, y1 + r,
        x1, y1,
    ]
    return canvas.create_polygon(pts, smooth=True, splinesteps=12, **kwargs)


class LiveOverlayIME:
    """Sleek Windows 11 rounded dark live-as-you-type 7-candidate assistant."""

    def __init__(self, root: tk.Tk, onnx_dir: Path):
        self.root = root
        self.onnx_dir = onnx_dir
        self.engine: Optional[EngineV3] = None
        self.user_dict = UserLexicon(APP_DIR / "user_dict.json")
        self.user_freq = UserFreqStore(APP_DIR / "user_freq.json")
        self.en_pred = EnglishWordPredictor(top_n=20000)

        self.ev_queue: queue.Queue = queue.Queue()
        self.own_pid = os.getpid()
        self.enabled = True
        self.enable_preedit = True       # Desktop apps: hold letters in card, commit cleanly with ZERO backspaces!
        self.enable_dblspace = True
        self.enable_tab = True
        self.enable_digit_pick = True
        self.only_eng_layout = True

        # Live buffer & prediction state
        self.buf_lock = threading.Lock()
        self._buf: str = ""
        self._buf_preedit: bool = False  # True if chars in _buf were swallowed (need 0 backspaces!)
        self._buf_hwnd: int = 0
        self._buf_app: str = ""
        self._buf_app_kind: str = "normal"
        self.popup_visible: bool = False
        self.busy: bool = False

        self._pred_seq: int = 0
        self._debounce_job: Optional[str] = None
        self._pred_for_buf: str = ""
        self.all_choices: List[str] = []
        self.selected_idx: int = 0
        self.hover_idx: int = -1
        self.cur_core: str = ""
        self.cur_route: str = "L2_SLM_MIX"
        self.cur_ms: float = 0.0
        self._hit_boxes: List[Tuple[int, float, float, float, float]] = []

        # Hook state
        self._hook_handle = None
        self._hook_proc = None
        self._hook_tid = 0
        self._hook_ok = False
        self._key_hits = 0
        self._pressed_vks: set[int] = set()
        self._last_vk_ts: Dict[int, float] = {}
        self._last_key_ts: float = 0.0
        self._last_space_ts: float = 0.0
        self._fg_hwnd: int = 0
        self._fg_exe: str = ""
        self._fg_kind: str = "normal"
        self._fg_is_self: bool = False
        self._fg_lang_id: int = 0x0409
        self._fg_cn_ime_active: bool = False

        self.var_enabled = tk.BooleanVar(value=True)
        self.var_preedit = tk.BooleanVar(value=True)
        self.var_dblspace = tk.BooleanVar(value=True)
        self.var_tab = tk.BooleanVar(value=True)
        self.var_digit = tk.BooleanVar(value=True)
        self.var_only_eng = tk.BooleanVar(value=True)

        self.root.title("AI 无切换中英混输 v6.5（不删字预编辑 + 词频自学习 · Steam / CAD / Office）")
        self.root.geometry("700x475")
        self.root.configure(bg=BG_APP)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_status_ui()
        self._build_canvas_card()
        self._load_async()
        self.root.after(12, self._poll_events)
        self.root.after(180, self._update_live_diag)
        atexit.register(self._cleanup_hook)

    def _log(self, msg: str):
        try:
            with open(APP_DIR / "tray_live.log", "a", encoding="utf-8") as f:
                f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        except Exception:
            pass

    # ---------- Control window ----------
    def _build_status_ui(self):
        f = tk.Frame(self.root, bg=BG_APP, padx=18, pady=14)
        f.pack(fill="both", expand=True)

        hdr = tk.Frame(f, bg=BG_APP)
        hdr.pack(fill="x")
        tk.Label(hdr, text="AI 无切换中英混输 · v6.5 日用开源版", fg=PILL_AI, bg=BG_APP, font=("Microsoft YaHei UI", 13, "bold")).pack(side="left")
        tk.Label(hdr, text="纯CPU · 0显存 · 免Shift切换", fg=TXT_MUTED, bg=BG_APP, font=("Microsoft YaHei UI", 9)).pack(side="right", pady=(4, 0))

        self.lbl_state = tk.Label(f, text="⏳ 正在加载并预热 v6 (8+2L×512d INT8) 本地模型...", fg="#F0C674", bg=BG_APP, font=("Microsoft YaHei UI", 10))
        self.lbl_state.pack(anchor="w", pady=(8, 8))

        sw = tk.Frame(f, bg=BG_PANEL, padx=12, pady=8, highlightbackground=BORDER_CARD, highlightthickness=1)
        sw.pack(fill="x", pady=(0, 10))

        def _sync():
            self.enabled = bool(self.var_enabled.get())
            self.enable_preedit = bool(self.var_preedit.get())
            self.enable_dblspace = bool(self.var_dblspace.get())
            self.enable_tab = bool(self.var_tab.get())
            self.enable_digit_pick = bool(self.var_digit.get())
            self.only_eng_layout = bool(self.var_only_eng.get())

        row_sw1 = tk.Frame(sw, bg=BG_PANEL)
        row_sw1.pack(fill="x")
        for var, txt in (
            (self.var_enabled, "总开关"),
            (self.var_preedit, "日常软件:不删字预编辑"),
            (self.var_dblspace, "双击空格上屏"),
            (self.var_tab, "Tab上屏"),
            (self.var_digit, "1~7选候选"),
        ):
            tk.Checkbutton(
                row_sw1, text=txt, variable=var, command=_sync,
                fg=TXT_MAIN, bg=BG_PANEL, selectcolor="#14181B",
                activebackground=BG_PANEL, activeforeground=PILL_AI,
                font=("Microsoft YaHei UI", 9, "bold"),
            ).pack(side="left", padx=(0, 10))

        row_sw2 = tk.Frame(sw, bg=BG_PANEL)
        row_sw2.pack(fill="x", pady=(4, 0))
        tk.Checkbutton(
            row_sw2, text="智能避让中文输入法（搜狗/微信中文输入态自动休眠；英文键盘、Steam/CAD 自动激活）",
            variable=self.var_only_eng, command=_sync,
            fg=PILL_AI, bg=BG_PANEL, selectcolor="#14181B",
            activebackground=BG_PANEL, activeforeground=PILL_AI,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left")

        tips = (
            "【v6.5 分场景双轨设计（解放 Shift · 不删字 · 越用越懂你）】\n"
            "  1. 日常打字（记事本 / 微信 / Office / 浏览器 / Steam 聊天）：默认【不删字预编辑模式】！\n"
            "     • 字母先留在暗夜圆角卡片里组词，不落进文档，彻底零退格、绝不残留原字母！\n"
            "     • 选 #1 首选：按【Tab】、【连敲两下空格】、主键盘【1】或鼠标点击；\n"
            "     • 选 #2~#7 ：直接按主键盘【2~7】、或【↑/↓/←/→】切高亮再按空格/Tab/回车、或鼠标直点；\n"
            "     • 原样上屏英文（如 hello world）：直接按【Enter】一次性落盘；按【Esc】取消清空。\n"
            "  2. AutoCAD / Photoshop / Blender / Steam 游戏：自动切为【零拦键直通】！\n"
            "     • 单字母命令 (e/l/v/b)、2 字母 CAD 命令 (tr/co/ro) 与 WASD 走位 0.00ms 直通绝不卡手；\n"
            "     • 文字框 / 游戏聊天框打满 3 字母自动出置顶不抢焦点卡片，按 Tab 或 1~7 上屏。\n"
            "  3. 个人词频自学习：每次选过一次同音词（如 bupian→不骗），下次自动置顶（保存在 user_freq.json）。"
        )
        tk.Label(
            f, text=tips, fg=TXT_MAIN, bg=BG_PANEL, justify="left",
            font=("Microsoft YaHei UI", 9), padx=12, pady=10,
            highlightbackground=BORDER_CARD, highlightthickness=1,
        ).pack(fill="x")

        self.lbl_diag = tk.Label(f, text="监听状态：初始化中...", fg="#7EE787", bg=BG_APP, font=("Consolas", 9))
        self.lbl_diag.pack(anchor="w", pady=(8, 2))

        btm = tk.Frame(f, bg=BG_APP)
        btm.pack(fill="x", pady=(4, 0))
        self.lbl_last = tk.Label(btm, text="最近上屏：尚未触发", fg=TXT_MUTED, bg=BG_APP, font=("Microsoft YaHei UI", 9))
        self.lbl_last.pack(side="left")

        tk.Button(
            btm, text="打开热词本", command=self._open_user_dict,
            bg="#283038", fg=TXT_MAIN, relief="flat", padx=10, pady=2,
            font=("Microsoft YaHei UI", 9), cursor="hand2",
        ).pack(side="right")

        tk.Button(
            btm, text="预览皮肤", command=self._test_popup_btn,
            bg="#283038", fg=PILL_AI, relief="flat", padx=10, pady=2,
            font=("Microsoft YaHei UI", 9), cursor="hand2",
        ).pack(side="right", padx=(0, 8))

    def _test_popup_btn(self):
        if self.engine is None:
            return
        if self.popup_visible and self.cur_core == "wo ba dong hua jia":
            self._hide_card()
            return
        sample_cands = ["我把动画加", "我把", "我爸", "我吧", "握把", "我", "卧"]
        self._buf_app_kind = "normal"
        self.cur_core = "wo ba dong hua jia"
        self.all_choices = sample_cands
        self.selected_idx = 0
        self.hover_idx = -1
        self.cur_route = "L2_SLM_MIX"
        self.cur_ms = 16.0
        self._render_canvas_card(0)
        self.lbl_last.config(text="[皮肤预览] 点击「预览皮肤」或按 Esc 关闭预览卡片")

    # ---------- Sleek Win11 Rounded Canvas Floating Card ----------
    def _build_canvas_card(self):
        pop = tk.Toplevel(self.root)
        self.popup = pop
        pop.withdraw()
        pop.overrideredirect(True)
        pop.attributes("-topmost", True)
        pop.configure(bg=BG_CARD)

        self.f_pinyin = tkfont.Font(family="Segoe UI", size=10)
        self.f_page = tkfont.Font(family="Consolas", size=9)
        self.f_hero_num = tkfont.Font(family="Segoe UI", size=10)
        self.f_hero_txt = tkfont.Font(family="Microsoft YaHei UI", size=13, weight="bold")
        self.f_badge = tkfont.Font(family="Consolas", size=8, weight="bold")
        self.f_cand_num = tkfont.Font(family="Segoe UI", size=10)
        self.f_cand_txt = tkfont.Font(family="Microsoft YaHei UI", size=12)

        self.canvas = tk.Canvas(pop, bg=BG_CARD, highlightthickness=0, bd=0, cursor="hand2")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

    def _hit_test(self, x: float, y: float) -> int:
        for idx, x1, y1, x2, y2 in self._hit_boxes:
            if x1 <= x <= x2 and y1 <= y <= y2:
                return idx
        return -1

    def _on_canvas_motion(self, event):
        idx = self._hit_test(event.x, event.y)
        if idx != self.hover_idx:
            self.hover_idx = idx
            if self.popup_visible:
                self._redraw_canvas()

    def _on_canvas_leave(self, _event):
        if self.hover_idx != -1:
            self.hover_idx = -1
            if self.popup_visible:
                self._redraw_canvas()

    def _on_canvas_click(self, event):
        idx = self._hit_test(event.x, event.y)
        if idx >= 0:
            if not self._buf:
                self._hide_card()
            else:
                self._commit_live(idx)

    def _redraw_canvas(self) -> Tuple[int, int]:
        """Render the exact reference dark rounded UI onto self.canvas and return (width, height)."""
        c = self.canvas
        c.delete("all")
        self._hit_boxes = []

        if not self.all_choices:
            return 280, 110

        pad_x = 18
        pad_top = 12
        core = self.cur_core
        top1 = self.all_choices[0]
        row3 = self.all_choices[1:7]
        is_en = (self.cur_route == "L0_EN_LOCK") or (not has_cjk(top1))
        badge_str = "EN" if is_en else "AI"

        # Measure Row 1 (pinyin + 1 / N)
        page_str = f"{self.selected_idx + 1} / {len(self.all_choices)}"
        w_pinyin = self.f_pinyin.measure(core)
        w_page = self.f_page.measure(page_str)
        w_row1 = w_pinyin + 36 + w_page

        # Measure Row 2 (Hero rounded mint pill: "1  <top1>  [AI]")
        w_num1 = self.f_hero_num.measure("1")
        w_top1 = self.f_hero_txt.measure(top1)
        w_badge_txt = self.f_badge.measure(badge_str)
        badge_w = w_badge_txt + 12
        badge_h = 19
        pill_pad_x = 12
        pill_w = pill_pad_x + w_num1 + 9 + w_top1 + 10 + badge_w + pill_pad_x
        pill_h = 38

        # Measure Row 3 (Candidates 2..7)
        row3_items = []
        x_cursor = pad_x - 6
        for i, txt in enumerate(row3, start=1):
            num_s = str(i + 1)
            wn = self.f_cand_num.measure(num_s)
            wt = self.f_cand_txt.measure(txt)
            box_w = 8 + wn + 6 + wt + 10
            row3_items.append((i, num_s, txt, x_cursor, box_w, wn))
            x_cursor += box_w + 6
        w_row3 = (x_cursor - pad_x) if row3_items else 0

        total_w = int(max(320, min(720, max(w_row1, pill_w, w_row3) + pad_x * 2)))
        y_row1 = pad_top
        y_row2 = y_row1 + 26
        y_row3 = y_row2 + pill_h + 11
        total_h = int((y_row3 + 34 + 10) if row3_items else (y_row2 + pill_h + 14))

        c.config(width=total_w, height=total_h)

        # ---- Draw Row 1: Pinyin + Page Counter ----
        c.create_text(pad_x, y_row1 + 9, text=core, anchor="w", fill=TXT_MUTED, font=self.f_pinyin)
        c.create_text(total_w - pad_x, y_row1 + 9, text=page_str, anchor="e", fill=TXT_DIM, font=self.f_page)

        # ---- Draw Row 2: Hero Rounded Pill (#1) ----
        sel0 = (self.selected_idx == 0)
        hov0 = (self.hover_idx == 0)
        if sel0:
            pbg = PILL_EN if is_en else PILL_AI
            pfg = PILL_EN_TEXT if is_en else PILL_AI_TEXT
            pnum = "#C7D8E8" if is_en else PILL_AI_NUM
            brim = "#89A5C0" if is_en else PILL_AI_BADGE_RIM
        else:
            pbg = PILL_HOVER if hov0 else PILL_UNSEL
            pfg = TXT_MAIN
            pnum = TXT_MUTED
            brim = "#4B5560"

        px1, py1 = pad_x - 2, y_row2
        px2, py2 = px1 + pill_w, y_row2 + pill_h
        _draw_round_rect(c, px1, py1, px2, py2, 8, fill=pbg, outline="")
        self._hit_boxes.append((0, px1, py1, px2, py2))

        cy2 = (py1 + py2) / 2.0
        cur_x = px1 + pill_pad_x
        c.create_text(cur_x, cy2, text="1", anchor="w", fill=pnum, font=self.f_hero_num)
        cur_x += w_num1 + 9
        c.create_text(cur_x, cy2, text=top1, anchor="w", fill=pfg, font=self.f_hero_txt)
        cur_x += w_top1 + 10

        # Rounded [AI] / [EN] badge inside hero pill
        bx1, by1 = cur_x, cy2 - badge_h / 2.0
        bx2, by2 = bx1 + badge_w, cy2 + badge_h / 2.0
        _draw_round_rect(c, bx1, by1, bx2, by2, 4, fill="", outline=brim, width=1.2)
        c.create_text((bx1 + bx2) / 2.0, cy2, text=badge_str, anchor="center", fill=pfg, font=self.f_badge)

        # ---- Draw Row 3: Candidates 2..7 ----
        if row3_items:
            ry1, ry2 = y_row3, y_row3 + 32
            cy3 = (ry1 + ry2) / 2.0
            for idx, num_s, txt, ix, bw, wn in row3_items:
                if ix + bw > total_w - 6:
                    break
                is_sel = (self.selected_idx == idx)
                is_hov = (self.hover_idx == idx)
                if is_sel:
                    _draw_round_rect(c, ix, ry1, ix + bw, ry2, 6, fill=PILL_AI, outline="")
                    nf, tf = PILL_AI_NUM, PILL_AI_TEXT
                elif is_hov:
                    _draw_round_rect(c, ix, ry1, ix + bw, ry2, 6, fill=PILL_HOVER, outline="")
                    nf, tf = TXT_MUTED, TXT_MAIN
                else:
                    nf, tf = TXT_DIM, TXT_MAIN
                c.create_text(ix + 8, cy3, text=num_s, anchor="w", fill=nf, font=self.f_cand_num)
                c.create_text(ix + 8 + wn + 6, cy3, text=txt, anchor="w", fill=tf, font=self.f_cand_txt)
                self._hit_boxes.append((idx, ix, ry1, ix + bw, ry2))

        return total_w, total_h

    def _render_canvas_card(self, fg_hwnd: int):
        w, h = self._redraw_canvas()
        if not self.popup_visible:
            self.popup.deiconify()
            self.popup.update_idletasks()
            cx, cy = _get_caret_or_cursor_pos(fg_hwnd)
            sw, sh = self.popup.winfo_screenwidth(), self.popup.winfo_screenheight()
            x = min(max(10, cx), max(10, sw - w - 16))
            y = min(max(10, cy), max(10, sh - h - 56))
            self.popup.geometry(f"{w}x{h}+{x}+{y}")
            _apply_win11_noactivate_rounded(self.popup)
            self.popup_visible = True
        else:
            sw = self.popup.winfo_screenwidth()
            cur_x = self.popup.winfo_x()
            cur_y = self.popup.winfo_y()
            x = min(cur_x, max(10, sw - w - 16))
            self.popup.geometry(f"{w}x{h}+{x}+{cur_y}")

    def _update_live_diag(self):
        if not self.root.winfo_exists():
            return
        hwnd, exe, full, pid_val, lang_id, cn_active = _get_foreground_info()
        if hwnd and hwnd != self._fg_hwnd:
            with self.buf_lock:
                if self._buf:
                    self._buf = ""
                    self._hide_card()
        self._fg_hwnd = hwnd
        self._fg_exe = exe
        self._fg_kind = _classify_app(exe, full)
        self._fg_is_self = (pid_val == self.own_pid)
        self._fg_lang_id = lang_id
        # Never block Steam games / CAD even if Windows reports 0x0804 with weird IME state
        self._fg_cn_ime_active = bool(cn_active) and (self._fg_kind != "cad_game")

        if self.only_eng_layout and self._fg_cn_ime_active and self.popup_visible:
            with self.buf_lock:
                self._buf = ""
            self._hide_card()

        hk = "正常" if self._hook_ok else "加载模型中..."
        kb_tag = "中文IME避让" if (self.only_eng_layout and self._fg_cn_ime_active) else ("ENG" if lang_id == 0x0409 else "英文态激活")
        kind_zh = {
            "normal": "不删字预编辑" if self.enable_preedit else "直通+双击空格",
            "cad_game": "CAD/游戏零拦键(Tab)",
            "code": "代码静默",
        }.get(self._fg_kind, "")
        with self.buf_lock:
            cur_b = self._buf
        self.lbl_diag.config(
            text=f"监听:{hk} (按键:{self._key_hits}) | 状态:{kb_tag} | 前台:{self._fg_exe or '-'} ({kind_zh}) | 缓冲:{cur_b!r}"
        )
        self.root.after(160, self._update_live_diag)

    def _open_user_dict(self):
        p = APP_DIR / "user_dict.json"
        if not p.exists():
            p.write_text('{\n  "aliases": {},\n  "proper_nouns": []\n}\n', encoding="utf-8")
        try:
            os.startfile(str(p))
        except Exception:
            pass

    def _load_async(self):
        def _w():
            t0 = time.perf_counter()
            jieba.initialize()
            eng = EngineV3(self.onnx_dir, num_threads=4, beam_size=6)
            eng.predict("bupian", context="", beam_size=6, use_cache=False)
            ms = (time.perf_counter() - t0) * 1000
            self.engine = eng
            self.ev_queue.put(("ENGINE_READY", ms))
        threading.Thread(target=_w, daemon=True).start()

    # ---------- Ultra-fast low-level keyboard hook ----------
    def _start_hook_thread(self):
        def _loop():
            self._hook_tid = kernel32.GetCurrentThreadId()

            def _ll_cb(nCode: int, wParam: int, lParam: int) -> int:
                try:
                    if nCode >= 0 and self.enabled and not self.busy:
                        kb = ctypes.cast(lParam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                        if int(kb.dwExtraInfo) == OUR_EXTRA_INFO:
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        vk = int(kb.vkCode)
                        is_down = wParam in (WM_KEYDOWN, WM_SYSKEYDOWN)
                        is_up = wParam in (WM_KEYUP, WM_SYSKEYUP)

                        if is_up:
                            self._pressed_vks.discard(vk)
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)
                        if not is_down:
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        now = time.monotonic()
                        is_repeat = (vk in self._pressed_vks) and ((now - self._last_vk_ts.get(vk, 0.0)) < 0.12)
                        self._pressed_vks.add(vk)
                        self._last_vk_ts[vk] = now

                        # Fast foreground check (< 0.01ms)
                        cur_fg = int(user32.GetForegroundWindow() or 0)
                        if cur_fg != self._fg_hwnd:
                            self._fg_hwnd = cur_fg
                            with self.buf_lock:
                                if self._buf:
                                    self._buf = ""
                                    self._last_space_ts = 0.0
                                    self.ev_queue.put(("HIDE", 0))
                            pid_w = wintypes.DWORD()
                            tid = user32.GetWindowThreadProcessId(cur_fg, ctypes.byref(pid_w)) if cur_fg else 0
                            self._fg_is_self = (int(pid_w.value) == self.own_pid)
                            if tid:
                                self._fg_lang_id = int(user32.GetKeyboardLayout(tid)) & 0xFFFF

                        if self._fg_is_self:
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        # Auto-yield ONLY when a Chinese IME is actually composing in Chinese mode!
                        # Works seamlessly in ENG (0x0409), Sogou English mode (Shift), AND Steam games (0x0804 IME closed)!
                        if self.only_eng_layout and self._fg_cn_ime_active:
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        self._key_hits += 1

                        with self.buf_lock:
                            if self._buf and (now - self._last_key_ts) > 10.0:
                                self._buf = ""
                                self._last_space_ts = 0.0
                                self.ev_queue.put(("HIDE", 0))

                        if is_repeat and self._fg_kind == "cad_game" and vk != VK_BACK:
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        ctrl_down = _is_key_down(VK_CONTROL)
                        alt_down = _is_key_down(VK_MENU)
                        shift_down = _is_key_down(VK_SHIFT)
                        win_down = _is_key_down(VK_LWIN) or _is_key_down(VK_RWIN)

                        if vk in (VK_SHIFT, VK_CONTROL, VK_MENU, VK_LWIN, VK_RWIN, VK_CAPITAL, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5):
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        if ctrl_down or alt_down or win_down:
                            with self.buf_lock:
                                if self._buf:
                                    self._buf = ""
                                    self._last_space_ts = 0.0
                                    self.ev_queue.put(("HIDE", 0))
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        # Decide whether current window uses Zero-Backspace Pre-Edit Mode (desktop apps)
                        # vs Zero-Intercept Passthrough (AutoCAD / PS / Blender / Steam Games / Code!)
                        use_preedit = self.enable_preedit and (self._fg_kind == "normal")

                        # ---- Candidate selection & navigation keys while floating card is visible ----
                        if self.popup_visible or (self._buf_preedit and self._buf):
                            if vk == VK_ESCAPE:
                                with self.buf_lock:
                                    self._buf = ""
                                    self._buf_preedit = False
                                    self._last_space_ts = 0.0
                                self.ev_queue.put(("HIDE", 0))
                                return 1
                            if vk in (VK_DOWN, VK_RIGHT) and not shift_down:
                                self.ev_queue.put(("CYCLE", 1))
                                return 1
                            if vk in (VK_UP, VK_LEFT) and not shift_down:
                                self.ev_queue.put(("CYCLE", -1))
                                return 1
                            # If user highlighted candidate #2..#7 with arrows, Space or Enter confirms it!
                            if self.selected_idx > 0 and vk in (VK_SPACE, VK_RETURN) and not shift_down:
                                self.ev_queue.put(("COMMIT_CUR", 0))
                                return 1
                            # In Pre-Edit mode, Enter (when #1 is selected) commits RAW English verbatim!
                            if self._buf_preedit and vk == VK_RETURN and not shift_down:
                                self.ev_queue.put(("COMMIT_RAW", 0))
                                return 1
                            # Top-row 1..7 selects candidate #1..#7 directly (works on BOTH short words AND spaced sentences!)
                            if self.enable_digit_pick and self.popup_visible and not shift_down and (0x31 <= vk <= 0x37):
                                idx_want = vk - 0x31
                                with self.buf_lock:
                                    cur_b = self._buf
                                in_number = bool(cur_b and cur_b[-1].isdigit())
                                if (not in_number) and idx_want < len(self.all_choices):
                                    self.ev_queue.put(("COMMIT_LIVE", idx_want))
                                    return 1

                        # ---- Tab commit (works everywhere: WeChat, Browser, Office, CAD, PS, Steam!) ----
                        if vk == VK_TAB and not shift_down and self.enable_tab:
                            with self.buf_lock:
                                cur_s = self._buf.strip()
                                is_pe = self._buf_preedit
                            if is_pe and cur_s:
                                self.ev_queue.put(("COMMIT_CUR", 0))
                                return 1
                            if _should_show_live_popup(cur_s, self._fg_kind):
                                self.ev_queue.put(("COMMIT_CUR", 0))
                                return 1
                            with self.buf_lock:
                                self._buf = ""
                                self._buf_preedit = False
                                self._last_space_ts = 0.0
                            self.ev_queue.put(("HIDE", 0))
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        # ---- Double-Space commit (desktop chat/browser/docs; auto-off in CAD/PS/Games!) ----
                        if vk == VK_SPACE and not shift_down:
                            with self.buf_lock:
                                cur_raw = self._buf
                                is_pe = self._buf_preedit
                            if (
                                self.enable_dblspace
                                and self._fg_kind == "normal"
                                and len(cur_raw.strip()) >= 2
                                and self._last_space_ts > 0.0
                                and (now - self._last_space_ts) <= 0.40
                            ):
                                self._last_space_ts = 0.0
                                self.ev_queue.put(("COMMIT_CUR", 0))
                                return 1
                            with self.buf_lock:
                                if self._buf and len(self._buf) < 90:
                                    if self._fg_kind == "cad_game" and len(self._buf.strip()) <= 2:
                                        self._buf = ""
                                        self._buf_preedit = False
                                        self._last_space_ts = 0.0
                                        self.ev_queue.put(("HIDE", 0))
                                    else:
                                        self._buf += " "
                                        self._last_key_ts = now
                                        self._last_space_ts = now
                                        self.ev_queue.put(("BUF_CHANGED", self._fg_hwnd))
                                        if is_pe:
                                            return 1  # Keep space inside pre-edit card!
                                else:
                                    self._last_space_ts = 0.0
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        # ---- Enter / navigation resets passthrough buffer & passes straight through ----
                        if vk in (VK_RETURN, VK_HOME, VK_END, VK_LEFT, VK_RIGHT, VK_UP, VK_DOWN, VK_ESCAPE):
                            with self.buf_lock:
                                if self._buf:
                                    self._buf = ""
                                    self._buf_preedit = False
                                    self._last_space_ts = 0.0
                                    self.ev_queue.put(("HIDE", 0))
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        # ---- Backspace updates live buffer (swallowed in Pre-Edit so document text is NEVER harmed!) ----
                        if vk == VK_BACK:
                            with self.buf_lock:
                                if self._buf:
                                    is_pe = self._buf_preedit
                                    self._buf = self._buf[:-1]
                                    self._last_key_ts = now
                                    self._last_space_ts = 0.0
                                    if not self._buf:
                                        self._buf_preedit = False
                                        self.ev_queue.put(("HIDE", 0))
                                    elif is_pe or _should_show_live_popup(self._buf, self._fg_kind):
                                        self.ev_queue.put(("BUF_CHANGED", self._fg_hwnd))
                                    else:
                                        self.ev_queue.put(("HIDE", 0))
                                    if is_pe:
                                        return 1
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        # ---- Printable character ----
                        caps_on = bool(user32.GetKeyState(VK_CAPITAL) & 1)
                        ch = _vk_to_char(vk, shift_down, caps_on)
                        if ch is not None:
                            with self.buf_lock:
                                was_empty = (len(self._buf) == 0)
                                # Pre-Edit ONLY starts on A-Z letters (so standalone Excel numbers '12345' pass straight through!)
                                start_pe = use_preedit and was_empty and (0x41 <= vk <= 0x5A)
                                continue_pe = (not was_empty) and self._buf_preedit
                                if start_pe or continue_pe:
                                    if len(self._buf) >= 90:
                                        self._buf = ""
                                    self._buf += ch
                                    self._buf_preedit = True
                                    self._buf_hwnd = self._fg_hwnd
                                    self._buf_app = self._fg_exe
                                    self._buf_app_kind = self._fg_kind
                                    self._last_key_ts = now
                                    self._last_space_ts = 0.0
                                    self.ev_queue.put(("BUF_CHANGED", self._fg_hwnd))
                                    return 1  # Swallow key -> ZERO raw letters spill into Notepad/WeChat/Excel!
                                elif use_preedit and was_empty:
                                    # Standalone digits/punctuation in Excel/Notepad: pass straight through without polluting _buf!
                                    show_now = False
                                else:
                                    # Zero-intercept passthrough (CAD/PS/Steam Games, Code, or Pre-Edit unchecked)
                                    if len(self._buf) >= 90:
                                        self._buf = ""
                                    self._buf += ch
                                    self._buf_preedit = False
                                    self._buf_hwnd = self._fg_hwnd
                                    self._buf_app = self._fg_exe
                                    self._buf_app_kind = self._fg_kind
                                    self._last_key_ts = now
                                    self._last_space_ts = 0.0
                                    show_now = _should_show_live_popup(self._buf, self._fg_kind)
                            if show_now:
                                self.ev_queue.put(("BUF_CHANGED", self._fg_hwnd))
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)
                except Exception:
                    pass
                return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

            self._hook_proc = HOOKPROC(_ll_cb)
            hmod = kernel32.GetModuleHandleW(None)
            self._hook_handle = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._hook_proc, hmod, 0)
            if not self._hook_handle:
                self._hook_handle = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._hook_proc, None, 0)
            self._hook_ok = bool(self._hook_handle)
            self._log(f"HOOK_MOUNTED ok={self._hook_ok} handle={self._hook_handle}")

            user32.RegisterHotKey(None, 1, MOD_ALT | MOD_NOREPEAT, VK_Q)
            msg = wintypes.MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY and msg.wParam == 1 and self.enabled:
                    self.ev_queue.put(("ALTQ_FALLBACK", 0))
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
            user32.UnregisterHotKey(None, 1)
            self._cleanup_hook()

        threading.Thread(target=_loop, daemon=True).start()

    def _cleanup_hook(self):
        if self._hook_handle:
            try:
                user32.UnhookWindowsHookEx(self._hook_handle)
            except Exception:
                pass
            self._hook_handle = None
            self._hook_ok = False

    def _on_close(self):
        self._hide_card()
        self._cleanup_hook()
        if self._hook_tid:
            try:
                user32.PostThreadMessageW(self._hook_tid, 0x0012, 0, 0)
            except Exception:
                pass
        self.root.destroy()

    # ---------- Main-thread event loop & background inference ----------
    def _poll_events(self):
        try:
            while True:
                ev, arg = self.ev_queue.get_nowait()
                if ev == "ENGINE_READY":
                    ms = float(arg)
                    if not self._hook_ok:
                        self._start_hook_thread()
                    self._log(f"ENGINE_READY ms={ms:.0f}")
                    self.lbl_state.config(
                        text=f"✅ v6 INT8 就绪 ({ms:.0f}ms | 0MB显存) · 暗夜圆角实时预测已启动", fg=PILL_AI
                    )
                elif ev == "LIVE_RESULT":
                    seq, core, choices, route, ms, fg_hwnd = arg
                    self._on_live_result(seq, core, choices, route, ms, fg_hwnd)
                elif ev == "BUF_CHANGED":
                    self._schedule_live_predict(int(arg))
                elif ev == "HIDE":
                    self._hide_card()
                elif ev == "CYCLE":
                    self._cycle_selection(int(arg))
                elif ev == "COMMIT_CUR":
                    self._commit_live(self.selected_idx)
                elif ev == "COMMIT_LIVE":
                    self._commit_live(int(arg))
                elif ev == "COMMIT_RAW":
                    self._commit_raw_english()
                elif ev == "ALTQ_FALLBACK":
                    self._handle_altq_fallback()
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(12, self._poll_events)

    def _schedule_live_predict(self, fg_hwnd: int):
        if self.engine is None:
            return
        # In Pre-Edit mode, show/update the raw pinyin immediately on 1st keystroke (zero blind typing!)
        with self.buf_lock:
            raw_now = self._buf
            is_pe = self._buf_preedit
        if is_pe and raw_now:
            self.cur_core = raw_now
            if len(raw_now.strip()) == 1:
                self.all_choices = [raw_now.strip()]
                self.selected_idx = 0
                self.cur_route = "L0_EN_LOCK"
                self._render_canvas_card(fg_hwnd)
                return
            elif self.popup_visible:
                # Instant echo of newly typed char in card header before ONNX finishes ~15ms later
                self._redraw_canvas()
        if self._debounce_job is not None:
            try:
                self.root.after_cancel(self._debounce_job)
            except Exception:
                pass
        self._debounce_job = self.root.after(35, lambda: self._run_live_predict(fg_hwnd))

    def _compute_candidates(self, core: str) -> Tuple[List[str], str, float]:
        beam = 6 if len(core) <= 24 else 3
        res = self.engine.predict(core, context="", beam_size=beam, use_cache=True)
        route = str(res.get("route", "L2_SLM_MIX"))
        ms = float(res.get("latency_ms", 0.0))
        raw_cands = list(res.get("candidates", [core]))

        if route == "L0_EN_LOCK":
            cands = raw_cands
        else:
            cands = []
            seen = set()
            for c in raw_cands:
                p = self.user_dict.apply(normalize_mixed_proper_nouns(str(c), core), core)
                if p and p not in seen:
                    seen.add(p)
                    cands.append(p)
            cands = cands or [core]

        top1 = cands[0]
        full_en, word_en = self.en_pred.suggest_for_input(core, top1)
        row3: List[str] = []
        seen2 = {top1}
        for x in (full_en + word_en[:2] + cands[1:7]):
            if x and x not in seen2:
                seen2.add(x)
                row3.append(x)
        if len(row3) < 6 and route != "L0_EN_LOCK" and has_cjk(top1):
            words = [w for w in jieba.lcut(top1) if w.strip()]
            if len(words) >= 2:
                for piece in (words[0], "".join(words[:2]), top1[0]):
                    if piece and piece != top1 and piece not in seen2 and len(piece) <= 12:
                        seen2.add(piece)
                        row3.append(piece)
            elif len(top1) >= 2 and top1[0] not in seen2:
                row3.append(top1[0])
        merged = [top1] + row3[:6]
        # Apply local self-learning user frequency (previously selected words move to #1!)
        merged = self.user_freq.rerank(core, merged)[:7]
        return merged, route, ms

    def _run_live_predict(self, fg_hwnd: int):
        self._debounce_job = None
        if self.engine is None or self.busy:
            return
        with self.buf_lock:
            raw = self._buf
            kind = self._buf_app_kind
            is_pe = self._buf_preedit
        core = raw.strip()
        if not core:
            self._hide_card()
            return
        if (not is_pe) and (not _should_show_live_popup(core, kind)):
            self._hide_card()
            return

        self._pred_seq += 1
        seq = self._pred_seq

        def _worker():
            try:
                choices, route, ms = self._compute_candidates(core)
                self.ev_queue.put(("LIVE_RESULT", (seq, core, choices, route, ms, fg_hwnd)))
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _on_live_result(self, seq: int, core: str, choices: List[str], route: str, ms: float, fg_hwnd: int):
        if seq != self._pred_seq or self.busy:
            return
        with self.buf_lock:
            if self._buf.strip() != core:
                return
            is_pe = self._buf_preedit
        if (not is_pe) and route == "L0_EN_LOCK" and len(choices) <= 1:
            self._hide_card()
            return

        self._pred_for_buf = core
        self.cur_core = core
        self.all_choices = choices
        self.selected_idx = 0
        self.hover_idx = -1
        self.cur_route = route
        self.cur_ms = ms
        self._render_canvas_card(fg_hwnd)

    def _cycle_selection(self, delta: int):
        if not self.popup_visible or not self.all_choices:
            return
        self.selected_idx = (self.selected_idx + delta) % len(self.all_choices)
        self._redraw_canvas()

    def _hide_card(self):
        self.popup_visible = False
        self.hover_idx = -1
        if self._debounce_job is not None:
            try:
                self.root.after_cancel(self._debounce_job)
            except Exception:
                pass
            self._debounce_job = None
        if self.popup is not None:
            try:
                self.popup.withdraw()
            except Exception:
                pass

    # ---------- Instant in-place commit ----------
    def _paste_via_win32(self, text: str, target_hwnd: int):
        saved = _win32_get_clip()
        cur_hwnd = int(user32.GetForegroundWindow() or 0)
        if target_hwnd and cur_hwnd != target_hwnd:
            try:
                user32.SetForegroundWindow(target_hwnd)
                time.sleep(0.02)
            except Exception:
                pass
        _win32_set_clip(text)
        time.sleep(0.015)
        _key_combo([VK_CONTROL, VK_V])
        time.sleep(0.065)
        if saved is not None:
            _win32_set_clip(saved)

    def _commit_raw_english(self):
        """Pre-Edit Enter: commit the raw typed English letters verbatim (ZERO backspaces!)."""
        if self.busy:
            return
        with self.buf_lock:
            raw = self._buf
            target_hwnd = self._buf_hwnd
            app = self._buf_app
            self._buf = ""
            self._buf_preedit = False
            self._last_space_ts = 0.0
        if not raw:
            self._hide_card()
            return
        self.busy = True
        try:
            self._hide_card()
            self._paste_via_win32(raw, target_hwnd)
            self.lbl_last.config(text=f"[{app or 'app'} · 原文上屏] {raw}")
        finally:
            self.busy = False

    def _commit_live(self, idx_zero: int):
        if self.busy or self.engine is None:
            return
        with self.buf_lock:
            raw = self._buf
            was_preedit = self._buf_preedit
            target_hwnd = self._buf_hwnd
            app = self._buf_app
            self._buf = ""
            self._buf_preedit = False
            self._last_space_ts = 0.0

        core = raw.strip()
        if not core:
            self._hide_card()
            return

        self.busy = True
        try:
            self._hide_card()
            if self._pred_for_buf != core or not self.all_choices:
                choices, route, ms = self._compute_candidates(core)
                self.all_choices = choices
                self.cur_route = route
                self.cur_ms = ms
                self._pred_for_buf = core

            if not (0 <= idx_zero < len(self.all_choices)):
                idx_zero = 0
            chosen = self.all_choices[idx_zero]
            lead_sp = raw[: len(raw) - len(raw.lstrip(" "))]
            final_txt = lead_sp + chosen

            # Record self-learning frequency (skip single-letter raw fallbacks)
            if len(core) >= 2 and chosen != core:
                self.user_freq.record(core, chosen)

            cur_hwnd = int(user32.GetForegroundWindow() or 0)
            if target_hwnd and cur_hwnd != target_hwnd:
                try:
                    user32.SetForegroundWindow(target_hwnd)
                    time.sleep(0.025)
                except Exception:
                    pass
            if not was_preedit:
                # Passthrough mode (CAD / PS / Steam Games): erase typed ASCII with real-duration Backspaces
                time.sleep(0.025)
                _send_backspaces(len(raw))
                time.sleep(0.04)
            else:
                # Pre-Edit mode (Notepad / WeChat / Office / Browser): ZERO backspaces needed!
                time.sleep(0.015)
            self._paste_via_win32(final_txt, target_hwnd)
            tag = "不删字" if was_preedit else "直通"
            self.lbl_last.config(text=f"[{app or 'app'} · {tag} · {self.cur_ms:.0f}ms] {core}  →  {chosen}")
        finally:
            self.busy = False

    def _handle_altq_fallback(self):
        if self.busy or self.engine is None:
            return
        self.busy = True
        try:
            self._hide_card()
            hwnd, app, _, _, _, _ = _get_foreground_info()
            saved = _win32_get_clip()
            user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, OUR_EXTRA_INFO)
            time.sleep(0.03)

            seq0 = int(user32.GetClipboardSequenceNumber())
            _key_combo([VK_SHIFT, VK_HOME])
            time.sleep(0.025)
            _key_combo([VK_CONTROL, VK_C])
            deadline = time.monotonic() + 0.18
            got = ""
            while time.monotonic() < deadline:
                if int(user32.GetClipboardSequenceNumber()) != seq0:
                    time.sleep(0.01)
                    got = _win32_get_clip() or ""
                    break
                time.sleep(0.01)

            if not got.strip():
                if saved is not None:
                    _win32_set_clip(saved)
                return

            last_idx = -1
            for m in _RE_LAST_CJK.finditer(got):
                last_idx = m.end()
            prefix_zh = got[:last_idx] if last_idx > 0 else ""
            tail = got[last_idx:] if last_idx > 0 else got
            core = tail.strip()
            if len(core) < 2:
                if saved is not None:
                    _win32_set_clip(saved)
                return

            choices, _, ms = self._compute_candidates(core)
            chosen = choices[0]
            if prefix_zh and chosen and _RE_LAST_CJK.match(chosen[0]):
                rep = prefix_zh + chosen
            elif prefix_zh:
                rep = prefix_zh + " " + chosen
            else:
                rep = chosen
            _win32_set_clip(rep)
            time.sleep(0.02)
            _key_combo([VK_CONTROL, VK_V])
            time.sleep(0.065)
            if saved is not None:
                _win32_set_clip(saved)
            self.lbl_last.config(text=f"[{app or 'app'} · Alt+Q · {ms:.0f}ms] {core}  →  {chosen}")
        finally:
            self.busy = False


def _locate_onnx_dir() -> Path:
    for d in ("onnx_v6_prod", "onnx_v5_prod", "onnx_v4_prod", "onnx_v3_prod"):
        p = APP_DIR / d
        if (p / "model_a_encoder_int8.onnx").exists() or (p / "model_a_encoder.onnx").exists():
            return p
    raise FileNotFoundError(f"未在 {APP_DIR} 找到 onnx_v6_prod 模型目录！")


def main():
    _set_below_normal()
    onnx_dir = _locate_onnx_dir()
    if "--self-test" in sys.argv:
        old_clip = _win32_get_clip()
        assert _win32_set_clip("AI混输v6_3_OK"), "Win32 SetClipboard failed"
        assert _win32_get_clip() == "AI混输v6_3_OK", "Win32 GetClipboard failed"
        if old_clip is not None:
            _win32_set_clip(old_clip)

        assert not _should_show_live_popup("e", "cad_game")
        assert not _should_show_live_popup("tr", "cad_game")
        assert not _should_show_live_popup("wasd", "cad_game")
        assert _should_show_live_popup("bupian", "cad_game")
        assert _should_show_live_popup("bu", "normal")
        assert not _should_show_live_popup("bupian", "code")

        ud = UserLexicon(APP_DIR / "user_dict.json")
        ep = EnglishWordPredictor(top_n=20000)
        eng = EngineV3(onnx_dir, num_threads=4, beam_size=6)
        r1 = eng.predict("bupian", context="", beam_size=6, use_cache=False)
        r2 = eng.predict("e", context="", beam_size=6, use_cache=False)
        r3 = eng.predict("jintian xiawu qu Starb", context="", beam_size=6, use_cache=False)
        full_en, word_en = ep.suggest_for_input("jintian xiawu qu Starb", r3["candidates"][0])
        assert "不偏" in r1["candidates"] and "不骗" in r1["candidates"], r1
        assert r2["route"] == "L0_EN_LOCK" and r2["candidates"][0] == "e", r2
        assert any("Starbucks" in x for x in full_en + word_en), (full_en, word_en)

        def _dummy_cb(nCode, wParam, lParam):
            return user32.CallNextHookEx(None, nCode, wParam, lParam)
        p_cb = HOOKPROC(_dummy_cb)
        hh = user32.SetWindowsHookExW(WH_KEYBOARD_LL, p_cb, kernel32.GetModuleHandleW(None), 0)
        assert hh, "SetWindowsHookExW failed!"
        user32.UnhookWindowsHookEx(hh)

        out = {
            "status": "OK",
            "mode": "PREEDIT_SELFLEARN_V6_5",
            "app_dir": str(APP_DIR),
            "win32_clip": "OK",
            "ll_hook": "OK",
            "bupian": r1["candidates"][:6],
            "bupian_ms": round(float(r1["latency_ms"]), 1),
            "e_route": r2["route"],
            "en_sug": full_en[:2],
        }
        (APP_DIR / "_selftest_ok.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    root = tk.Tk()
    LiveOverlayIME(root, onnx_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
