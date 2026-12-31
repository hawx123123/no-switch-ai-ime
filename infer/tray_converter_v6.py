# -*- coding: utf-8 -*-
"""流韵输入法 · FluxIME v12.2（中英三强融合：v12.0 双通道统一底座 + Apache-2.0 UER-102M + v9.0-Qwen4L）
核心特性（纯CPU · 0显存 · ~411-444MB内存 · 谷歌手感极简单行5候选 · 零剪贴板破坏）：
  1. 两阶段异步智能推理：首阶段 ~13ms 极速出词，停顿 130ms 后 UER-102M 102M 语义重排静默精修；
  2. 原生 Win32 SendInput(KEYEVENTF_UNICODE) ~1ms 无感上屏，不污染/不覆盖用户截图与剪贴板；
  3. 谷歌拼音克制极简体验：单行 5 候选、DPI 自适应、智能中文标点、v 模式计算/日期(v128*64, vrq, vsj)；
  4. 分场景双轨护盾：日常办公零退格预编辑，AutoCAD/PS/Blender 与 PC/Steam 游戏零误弹。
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

from common.case_postproc import clean_cjk_stray_spaces, normalize_mixed_proper_nouns
from common.en_complete import EnglishWordPredictor
from common.ime_extras import (
    build_southern_fuzzy_map,
    decode_double_pinyin_to_full,
    expand_v_and_shortcuts,
    suggest_emojis,
)
from common.l0_guard import CODE_KEYWORDS, STRONG_EN_WORDS, VALID_PINYIN, can_segment_pinyin
from common.norm_eval import has_cjk
from common.settings_store import SettingsStore
from common.span_shield import restore_cli_flag_spacing, run_with_span_shield
from common.user_dict import UserLexicon
from common.user_freq import UserFreqStore
from common.win_tray import WindowsTrayIcon
from infer.engine_v3 import EngineV3
from infer.ime_bridge_server import ImeBridgeServer, _enumerate_pinyin_segmentations
try:
    from common.rime_octagram import RimeOctagramEngine
except Exception:
    RimeOctagramEngine = None  # type: ignore

# Zero-jieba lean startup (saves ~65 MB RAM!)

# Win32 constants
WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
WM_HOTKEY = 0x0312
WM_APP_REBIND_HOTKEY = 0x8001

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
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
VK_PRIOR = 0x21  # PageUp
VK_NEXT = 0x22   # PageDown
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
VK_W = 0x57
VK_F9 = 0x78
VK_MULTIPLY = 0x6A    # Numpad *
VK_ADD = 0x6B         # Numpad +
VK_SUBTRACT = 0x6D    # Numpad -
VK_DECIMAL = 0x6E     # Numpad .
VK_DIVIDE = 0x6F      # Numpad /
VK_OEM_1 = 0xBA       # ; :
VK_OEM_PLUS = 0xBB    # = + (main keyboard)
VK_OEM_COMMA = 0xBC   # , <
VK_OEM_MINUS = 0xBD   # - _ (main keyboard)
VK_OEM_PERIOD = 0xBE  # . >
VK_OEM_2 = 0xBF       # / ?
VK_OEM_3 = 0xC0       # ` ~ (zero-Shift inline English/acronym pin inside preedit!)
VK_OEM_4 = 0xDB       # [ {
VK_OEM_6 = 0xDD       # ] }
VK_OEM_7 = 0xDE       # ' "

INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
EXTENDED_VKS = {VK_END, VK_HOME, VK_LEFT, VK_UP, VK_RIGHT, VK_DOWN, 0x2D, 0x2E}
OUR_EXTRA_INFO = 0x5636494D  # "V6IM"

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
SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040

DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWA_BORDER_COLOR = 34
DWMWCP_ROUND = 2

WM_IME_CONTROL = 0x0283
IMC_GETCONVERSIONMODE = 0x0001
IMC_GETOPENSTATUS = 0x0005

PAGE_SIZE = 5

_SMART_ZH_PUNCT_MAP = {",": "，", ".": "。", "?": "？", "!": "！", ";": "；", ":": "："}
_COLON_PROTOCOL_PREFIXES = {"http", "https", "ftp", "ftps", "file", "ssh", "mailto", "ws", "wss", "c", "d", "e", "f", "g"}

# Developer IDEs & terminals: zero-intercept passthrough (Space/code never intercepted!),
# non-intrusive floating bar wakes ONLY on multi-syllable Chinese pinyin (commit via Tab — zero Shift!)
DEV_CODE_EXES = {
    "code.exe", "cursor.exe", "windsurf.exe", "pycharm64.exe", "idea64.exe",
    "webstorm64.exe", "clion64.exe", "devenv.exe", "windowsterminal.exe",
    "cmd.exe", "powershell.exe", "pwsh.exe", "mintty.exe", "alacritty.exe",
}

# Windows system/process managers: 100% silent zero-popup passthrough
SYSTEM_SILENT_EXES = {
    "taskmgr.exe", "procexp.exe", "procexp64.exe", "processhacker.exe",
    "systeminformer.exe", "regedit.exe", "mmc.exe", "perfmon.exe",
    "resmon.exe", "msconfig.exe", "eventvwr.exe",
}
SILENT_CODE_EXES = DEV_CODE_EXES | SYSTEM_SILENT_EXES

# CAD / Adobe / DCC apps (zero-intercept passthrough for e/l/tr/v/b; live card at >=3 letters in text boxes)
CAD_EXES = {
    "acad.exe", "acadlt.exe", "zwcad.exe", "gcad.exe", "revit.exe", "rhino.exe",
    "sketchup.exe", "3dsmax.exe", "maya.exe", "blender.exe", "c4d.exe", "cinema 4d.exe",
    "photoshop.exe", "illustrator.exe", "afterfx.exe", "adobe premiere pro.exe",
    "indesign.exe", "lightroom.exe", "figma.exe",
}

# PC / Steam Games (Game Chat Gate: 100% silent during combat/WASD/1234/QWER; activates ONLY after pressing Enter/chat key!)
GAME_EXES = {
    "cs2.exe", "csgo.exe", "dota2.exe",
    "valorant-win64-shipping.exe", "riotclientservices.exe", "league of legends.exe",
    "tslgame.exe", "overwatch.exe", "r5apex.exe", "naraka.exe", "yuanshen.exe",
    "starrail.exe", "zenlesszonezero.exe", "b1-win64-shipping.exe", "eldenring.exe",
    "cyberpunk2077.exe", "bg3.exe", "bg3_dx11.exe", "palworld-win64-shipping.exe",
    "helldivers2.exe", "monsterhunterwilds.exe", "gta5.exe", "rdr2.exe",
    "minecraft.exe", "javaw.exe", "deltaforceclient-win64-shipping.exe",
    "marvel-win64-shipping.exe", "poe2.exe", "pathofexile.exe", "destiny2.exe",
    "warframe.x64.exe", "rustclient.exe", "escapefromtarkov.exe",
}
GAME_SUBSTRS = (
    "-win64-shipping", "ue4game", "ue5game", "unityplayer",
    "steamapps\\common", "epic games\\", "wegamelauncher", "riot games\\", "xboxgames\\",
)

# Classic Google Pinyin Light White Palette (crisp white card + Google Blue #1A73E8 + clean ink #202124)
BG_APP = "#F8F9FA"
BG_PANEL = "#FFFFFF"
BG_INPUT = "#FFFFFF"
BG_CARD = "#FFFFFF"
BORDER_CARD = "#D2DAE2"
PILL_AI = "#1A73E8"
PILL_AI_TEXT = "#FFFFFF"
PILL_AI_NUM = "#D2E3FC"
PILL_AI_BADGE_RIM = "#1557B0"
PILL_EN = "#E8F0FE"
PILL_EN_TEXT = "#1967D2"
PILL_UNSEL = "#F1F3F4"
PILL_HOVER = "#E8F0FE"
TXT_MAIN = "#202124"
TXT_MUTED = "#5F6368"
TXT_DIM = "#80868B"

# Human-readable option maps for Settings UI (Google Pinyin restraint)
COMMIT_OPTIONS = [
    ("space_and_tab", "单空格 + Tab（谷歌/搜狗手感，推荐）"),
    ("tab_and_dblspace", "Tab + 双击空格（整句带空格混输）"),
]
PAGE_OPTIONS = [
    ("minus_equal", "主键盘 - / + (=) 翻页（推荐）"),
    ("comma_period", "主键盘 , / . 翻页"),
    ("bracket", "主键盘 [ / ] 翻页"),
    ("none", "关闭键盘翻页（仅鼠标点翻页）"),
]
FALLBACK_OPTIONS = [
    ("none", "关闭兜底热键（推荐，零冲突）"),
    ("alt_q", "Alt + Q"),
    ("alt_w", "Alt + W"),
    ("f9", "F9 单键"),
]
GAME_GATE_OPTIONS = [
    ("enter_only", "按 Enter 打开聊天框后才激活（防战斗误弹，推荐）"),
    ("enter_y_t", "按 Enter / Y / T 打开聊天框后激活（适配 CS2 / MC）"),
    ("always", "游戏内随时激活（敲满 3 字母弹出）"),
]

# Win32 API setup
user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
imm32 = ctypes.windll.imm32
dwmapi = getattr(ctypes.windll, "dwmapi", None)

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


class MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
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


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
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
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_UNION),
    ]


MONITOR_DEFAULTTONEAREST = 2
HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.PostMessageW.restype = wintypes.BOOL
user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.PostThreadMessageW.restype = wintypes.BOOL
user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
user32.RegisterHotKey.restype = wintypes.BOOL
user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
user32.UnregisterHotKey.restype = wintypes.BOOL
user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
user32.GetMessageW.restype = wintypes.BOOL
user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.TranslateMessage.restype = wintypes.BOOL
user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.DispatchMessageW.restype = LRESULT
user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
user32.GetCursorPos.restype = wintypes.BOOL
user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
user32.MessageBoxW.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT]
user32.MessageBoxW.restype = ctypes.c_int

kernel32.GetCurrentThreadId.argtypes = []
kernel32.GetCurrentThreadId.restype = wintypes.DWORD
kernel32.GetCurrentProcess.argtypes = []
kernel32.GetCurrentProcess.restype = wintypes.HANDLE
kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel32.SetPriorityClass.restype = wintypes.BOOL

user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
user32.MonitorFromPoint.restype = wintypes.HANDLE
user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
user32.MonitorFromWindow.restype = wintypes.HANDLE
user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MONITORINFO)]
user32.GetMonitorInfoW.restype = wintypes.BOOL
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowRect.restype = wintypes.BOOL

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
    """Keep interactive IME at ABOVE_NORMAL priority (never BELOW_NORMAL!) so Chrome/AV spikes never stall typing."""
    try:
        # 0x00008000 = ABOVE_NORMAL_PRIORITY_CLASS (fallback NORMAL 0x20)
        if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00008000):
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00000020)
    except Exception:
        pass


_SINGLE_INSTANCE_MUTEX = None
_BRIDGE_MUTEX = None
_STOP_BRIDGE_EVENT = None
_STOP_BRIDGE_EVENT_NAME = "Local\\FluxIME_StopBridge_v12"


def _create_named_mutex(name: str):
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    k32.CreateMutexW.restype = wintypes.HANDLE
    h = k32.CreateMutexW(None, False, name)
    err = ctypes.get_last_error()
    return h, err


def _signal_stop_bridge_and_wait(timeout_s: float = 2.5) -> None:
    """Ask any headless `--bridge-only` daemon to exit cleanly so the GUI/Portable Assistant can take over."""
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        k32.OpenEventW.restype = wintypes.HANDLE
        k32.SetEvent.argtypes = [wintypes.HANDLE]
        k32.SetEvent.restype = wintypes.BOOL
        EVENT_MODIFY_STATE = 0x0002
        ev = k32.OpenEventW(EVENT_MODIFY_STATE, False, _STOP_BRIDGE_EVENT_NAME)
        if ev:
            k32.SetEvent(ev)
            k32.CloseHandle(ev)
            # Wait briefly for headless bridge to release the backend mutex
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                h, err = _create_named_mutex("Local\\FluxIME_Backend_v12")
                if err != 183:
                    if h:
                        k32.CloseHandle(h)
                    break
                if h:
                    k32.CloseHandle(h)
                time.sleep(0.1)
    except Exception:
        pass


def _acquire_single_instance_mutex(is_bridge_only: bool = False) -> bool:
    """Split Backend vs TrayUI single-instance lock with graceful takeover (NEVER silently fail on old bridge!)."""
    global _SINGLE_INSTANCE_MUTEX, _BRIDGE_MUTEX, _STOP_BRIDGE_EVENT
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if is_bridge_only:
            # Do not start a headless bridge if a GUI or another bridge already holds Backend
            h_b, err_b = _create_named_mutex("Local\\FluxIME_Backend_v12")
            if err_b == 183:
                if h_b:
                    k32.CloseHandle(h_b)
                return False
            _BRIDGE_MUTEX = h_b
            k32.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
            k32.CreateEventW.restype = wintypes.HANDLE
            _STOP_BRIDGE_EVENT = k32.CreateEventW(None, True, False, _STOP_BRIDGE_EVENT_NAME)
            return True

        # GUI / Portable Assistant launch:
        h_ui, err_ui = _create_named_mutex("Local\\FluxIME_TrayUI_v12")
        if err_ui == 183:
            if h_ui:
                k32.CloseHandle(h_ui)
            try:
                user32.MessageBoxW(
                    None,
                    "流韵输入法 · FluxIME 已在运行中。\n请查看任务栏右下角托盘图标（或点击 ^ 展开隐藏图标）即可唤醒主界面。",
                    "流韵输入法 · FluxIME",
                    0x00000040,  # MB_ICONINFORMATION
                )
            except Exception:
                pass
            return False
        _SINGLE_INSTANCE_MUTEX = h_ui

        # Gracefully take over if a headless `--bridge-only` daemon holds the backend lock!
        _signal_stop_bridge_and_wait(timeout_s=2.5)
        h_b, err_b = _create_named_mutex("Local\\FluxIME_Backend_v12")
        if err_b != 183:
            _BRIDGE_MUTEX = h_b
        elif h_b:
            k32.CloseHandle(h_b)
        return True
    except Exception:
        return True


def _is_key_down(vk: int) -> bool:
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def _send_backspaces(count: int):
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


def _send_unicode_text(text: str) -> bool:
    """Atomically inject Unicode text via Win32 SendInput(KEYEVENTF_UNICODE) (~1ms, ZERO clipboard touch!)."""
    if not text:
        return True
    try:
        # Encode as UTF-16LE code units so BMP + surrogate pairs (e.g. Emoji) are sent accurately
        raw_u16 = text.encode("utf-16-le")
        n_units = len(raw_u16) // 2
        if n_units <= 0:
            return True
        arr_t = INPUT * (n_units * 2)
        inputs = arr_t()
        idx = 0
        for i in range(0, len(raw_u16), 2):
            code_unit = raw_u16[i] | (raw_u16[i + 1] << 8)
            inputs[idx].type = INPUT_KEYBOARD
            inputs[idx].ki.wVk = 0
            inputs[idx].ki.wScan = code_unit
            inputs[idx].ki.dwFlags = KEYEVENTF_UNICODE
            inputs[idx].ki.time = 0
            inputs[idx].ki.dwExtraInfo = OUR_EXTRA_INFO
            idx += 1
            inputs[idx].type = INPUT_KEYBOARD
            inputs[idx].ki.wVk = 0
            inputs[idx].ki.wScan = code_unit
            inputs[idx].ki.dwFlags = KEYEVENTF_UNICODE | KEYEVENTF_KEYUP
            inputs[idx].ki.time = 0
            inputs[idx].ki.dwExtraInfo = OUR_EXTRA_INFO
            idx += 1
        sent = int(user32.SendInput(idx, inputs, ctypes.sizeof(INPUT)))
        return sent == idx
    except Exception:
        return False


def _win32_get_clip(retries: int = 8) -> Optional[str]:
    for _ in range(retries):
        if user32.OpenClipboard(None):
            try:
                if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
                    return None
                h = user32.GetClipboardData(CF_UNICODETEXT)
                if not h:
                    return None
                ptr = kernel32.GlobalLock(h)
                if not ptr:
                    return None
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


def _get_monitor_work_rect(x: int, y: int, fg_hwnd: int = 0) -> Tuple[int, int, int, int]:
    """Return (left, top, right, bottom) work area of the monitor containing (x, y) (or fg_hwnd)."""
    try:
        hmon = user32.MonitorFromPoint(wintypes.POINT(int(x), int(y)), MONITOR_DEFAULTTONEAREST)
        if not hmon and fg_hwnd:
            hmon = user32.MonitorFromWindow(fg_hwnd, MONITOR_DEFAULTTONEAREST)
        if hmon:
            mi = MONITORINFO()
            mi.cbSize = ctypes.sizeof(MONITORINFO)
            if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                rc = mi.rcWork
                return int(rc.left), int(rc.top), int(rc.right), int(rc.bottom)
    except Exception:
        pass
    return 0, 0, 1920, 1080


SWP_NOZORDER = 0x0004


def _move_popup_win32(win: tk.Toplevel, x: int, y: int, w: int, h: int, first_show: bool = False):
    """Move & resize popup via a SINGLE atomic Win32 SetWindowPos call (no conflicting Tk geometry -> ZERO flicker!)."""
    try:
        hwnd = win.winfo_id()
        parent = user32.GetParent(hwnd)
        target = parent if parent else hwnd
        flags = (SWP_NOACTIVATE | SWP_SHOWWINDOW) if first_show else (SWP_NOACTIVATE | SWP_NOZORDER)
        user32.SetWindowPos(
            target,
            HWND_TOPMOST,
            int(x),
            int(y),
            int(w),
            int(h),
            flags,
        )
    except Exception:
        try:
            win.geometry(f"{int(w)}x{int(h)}+{int(x)}+{int(y)}")
        except Exception:
            pass


_LAST_CARET_BY_HWND: Dict[int, Tuple[int, int, float]] = {}
_CARET_CACHE_MAX = 64
_CARET_CACHE_TTL_S = 30.0


def _get_caret_or_cursor_pos(fg_hwnd: int) -> Tuple[int, int]:
    now = time.monotonic()
    win_rc = None
    try:
        if fg_hwnd:
            rc = wintypes.RECT()
            if user32.GetWindowRect(fg_hwnd, ctypes.byref(rc)) and (rc.right > rc.left) and (rc.bottom > rc.top):
                win_rc = rc
    except Exception:
        pass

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
                        # Reject bogus (0,0) or top-titlebar dummy carets reported transiently by Chromium/Electron!
                        valid_pt = (pt.x != 0 or pt.y != 0)
                        if valid_pt and win_rc is not None:
                            if not (win_rc.left - 8 <= pt.x <= win_rc.right + 8 and win_rc.top + 24 <= pt.y <= win_rc.bottom + 8):
                                valid_pt = False
                        if valid_pt:
                            pos = (int(pt.x), int(pt.y) + 8)
                            _LAST_CARET_BY_HWND[fg_hwnd] = (pos[0], pos[1], now)
                            if len(_LAST_CARET_BY_HWND) > _CARET_CACHE_MAX:
                                stale = [k for k, v in _LAST_CARET_BY_HWND.items() if (now - v[2]) > _CARET_CACHE_TTL_S]
                                for k in stale:
                                    _LAST_CARET_BY_HWND.pop(k, None)
                                while len(_LAST_CARET_BY_HWND) > _CARET_CACHE_MAX:
                                    oldest = min(_LAST_CARET_BY_HWND.items(), key=lambda kv: kv[1][2])[0]
                                    _LAST_CARET_BY_HWND.pop(oldest, None)
                            return pos
    except Exception:
        pass

    # Reuse last valid caret in this exact window (within 30s TTL) so transient caret miss NEVER jumps popup!
    if fg_hwnd and fg_hwnd in _LAST_CARET_BY_HWND:
        lx, ly, lts = _LAST_CARET_BY_HWND[fg_hwnd]
        if (now - lts) <= _CARET_CACHE_TTL_S:
            if win_rc is None or (win_rc.left - 20 <= lx <= win_rc.right + 20 and win_rc.top <= ly <= win_rc.bottom + 20):
                return lx, ly
        else:
            _LAST_CARET_BY_HWND.pop(fg_hwnd, None)

    mx, my = _get_cursor_pos()
    # If mouse is outside fg_hwnd (e.g. parked at screen top-right corner!) or on another monitor, anchor cleanly inside fg_hwnd!
    if win_rc is not None:
        if not (win_rc.left <= mx <= win_rc.right and win_rc.top + 36 <= my <= win_rc.bottom):
            return int(win_rc.left + max(24, (win_rc.right - win_rc.left) // 4)), int(win_rc.top + max(60, (win_rc.bottom - win_rc.top) // 2))
    return mx + 14, my + 24


def _is_chinese_ime_composing(hwnd: int, lang_id: int) -> bool:
    """Return True whenever ANY non-English (e.g. 0x0804 Chinese) IME layout is selected,
    even if that third-party IME is currently toggled to its English sub-mode!
    FluxIME activates strictly on pure English (0x0409) keyboard layout to never conflict."""
    if lang_id == 0x0409 or (lang_id & 0xFF) == 0x09:
        return False
    # Any Chinese (0x0804 / 0x0404 / 0x0C04) or CJK IME layout selected -> yield completely!
    if (lang_id & 0xFF) in (0x04, 0x11, 0x12):
        return True
    try:
        ime_hwnd = imm32.ImmGetDefaultIMEWnd(hwnd)
        if not ime_hwnd:
            return False
        open_st = ctypes.c_size_t(0)
        ok1 = user32.SendMessageTimeoutW(
            ime_hwnd, WM_IME_CONTROL, IMC_GETOPENSTATUS, 0, 0x0002, 35, ctypes.byref(open_st)
        )
        return bool(ok1 and int(open_st.value) != 0)
    except Exception:
        return False


def _get_foreground_info() -> Tuple[int, str, str, int, int, bool]:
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


def _classify_app(
    exe_name: str,
    full_path: str,
    extra_cad_exes: Optional[set[str]] = None,
    extra_game_exes: Optional[set[str]] = None,
) -> str:
    """Return 'silent', 'code', 'cad', 'game', or 'normal'."""
    if exe_name in SYSTEM_SILENT_EXES:
        return "silent"
    if exe_name in DEV_CODE_EXES:
        return "code"
    if exe_name in CAD_EXES or (extra_cad_exes and exe_name in extra_cad_exes):
        return "cad"
    if exe_name in GAME_EXES or (extra_game_exes and exe_name in extra_game_exes):
        return "game"
    norm = full_path.replace("/", "\\")
    for sub in GAME_SUBSTRS:
        if sub in norm:
            return "game"
    return "normal"


def _vk_to_char(vk: int, shift_down: bool, caps_on: bool) -> Optional[str]:
    if 0x41 <= vk <= 0x5A:
        ch = chr(vk)
        upper = shift_down ^ caps_on
        return ch if upper else ch.lower()
    if 0x30 <= vk <= 0x39:
        if not shift_down:
            return chr(vk)
        _shift_digits = {
            0x31: "!",
            0x32: "@",
            0x33: "#",
            0x34: "$",
            0x35: "%",
            0x36: "^",
            0x37: "&",
            0x38: "*",
            0x39: "(",
            0x30: ")",
        }
        return _shift_digits.get(vk)
    if 0x60 <= vk <= 0x69:
        return chr(ord("0") + (vk - 0x60))
    if vk == VK_MULTIPLY:
        return "*"
    if vk == VK_ADD:
        return "+"
    if vk == VK_SUBTRACT:
        return "-"
    if vk == VK_DECIMAL:
        return "."
    if vk == VK_DIVIDE:
        return "/"
    if vk == VK_SPACE and not shift_down:
        return " "
    if vk == VK_OEM_MINUS:
        return "_" if shift_down else "-"
    if vk == VK_OEM_PLUS:
        return "+" if shift_down else "="
    if vk == VK_OEM_7:
        return '"' if shift_down else "'"
    if vk == VK_OEM_PERIOD:
        return ">" if shift_down else "."
    if vk == VK_OEM_COMMA:
        return "<" if shift_down else ","
    if vk == VK_OEM_1:
        return ":" if shift_down else ";"
    if vk == VK_OEM_2:
        return "?" if shift_down else "/"
    if vk == VK_OEM_3:
        return "~" if shift_down else "`"
    return None


def _has_native_text_caret(fg_hwnd: int) -> bool:
    """Return True if the foreground window exposes an active Win32 text caret (e.g. text input box / CAD MTEXT)."""
    try:
        if not fg_hwnd:
            return False
        pid = wintypes.DWORD()
        tid = user32.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(pid))
        if not tid:
            return False
        gti = GUITHREADINFO()
        gti.cbSize = ctypes.sizeof(GUITHREADINFO)
        if user32.GetGUIThreadInfo(tid, ctypes.byref(gti)):
            return bool(gti.hwndCaret) and (gti.rcCaret.right > gti.rcCaret.left or gti.rcCaret.bottom > gti.rcCaret.top)
    except Exception:
        pass
    return False


def _should_show_live_popup(buf: str, app_kind: str) -> bool:
    s = buf.strip()
    if not s or app_kind == "silent":
        return False
    # Must start with an ASCII letter (prevents digits like 1/2/3/4 weapon keys or CAD coordinates 100,200 triggering!)
    if not ("a" <= s[0].lower() <= "z"):
        return False
    if len(s) < 2:
        return False
    if app_kind == "code":
        # Smart IDE / Terminal Zero-Shift mode: NEVER intercept code/keywords/camelCase/flags;
        # wake non-intrusively ONLY on clean lowercase multi-syllable Chinese pinyin (or glued pinyin+brand like `xiufubug`),
        # commit with Tab while Space stays pure code!
        if len(s) < 4 or (not s.islower()) or (not s.isalpha()):
            return False
        if s in CODE_KEYWORDS or s in STRONG_EN_WORDS:
            return False
        if can_segment_pinyin(s):
            return True
        # Allow glued Chinese+tech (`xiufubug`, `gaibug`, `daochuexcel`) where prefix>=4 is valid pinyin
        for cut in range(4, min(len(s) - 2, 16) + 1):
            if can_segment_pinyin(s[:cut]) and s[cut:] in ("bug", "bugs", "api", "app", "sdk", "sql", "pdf", "excel", "python", "git", "pr", "ui", "ux", "ai", "json", "yaml", "css", "html", "log", "code"):
                return True
        return False
    if app_kind in ("cad", "game"):
        if len(s) < 3:
            return False
        low = s.lower().replace(" ", "")
        if len(low) <= 4 and set(low).issubset({"w", "a", "s", "d"}):
            return False
        if not _RE_HAS_VOWEL.search(s):
            return False
    return True


def _apply_win11_noactivate_rounded(win: tk.Toplevel, show: bool = False):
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
            bcol = ctypes.c_uint32(0x00E4D8CC)  # COLORREF BGR for crisp light cool-gray border #CCD8E4
            dwmapi.DwmSetWindowAttribute(
                wintypes.HWND(target),
                wintypes.DWORD(DWMWA_BORDER_COLOR),
                ctypes.byref(bcol),
                ctypes.sizeof(bcol),
            )
        flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED
        if show:
            flags |= SWP_SHOWWINDOW
        user32.SetWindowPos(target, HWND_TOPMOST, 0, 0, 0, 0, flags)
    except Exception:
        pass


def _draw_round_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, r: float, **kwargs):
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


_RE_PURE_HANZI_SEG = re.compile(r"^[\u4e00-\u9fff]+$")


def _segment_pinyin_syllables(py_str: str) -> List[str]:
    """Segment a clean lowercase pinyin string (e.g. 'zhiyi' or 'zhi yi') into Mandarin syllables
    using DP preferring the fewest (longest valid) syllables."""
    s = (py_str or "").strip().lower()
    if not s or not s.isascii():
        return []
    parts = [p for p in re.split(r"[\s']+", s) if p]
    out: List[str] = []
    for part in parts:
        if not part.isalpha():
            return []
        n = len(part)
        # dp[i] = (min_syllables_from_i, next_idx)
        dp: List[Optional[Tuple[int, int]]] = [None] * (n + 1)
        dp[n] = (0, n)
        for i in range(n - 1, -1, -1):
            best: Optional[Tuple[int, int]] = None
            for j in range(min(n, i + 6), i, -1):
                if part[i:j] in VALID_PINYIN and dp[j] is not None:
                    cand = (dp[j][0] + 1, j)
                    if best is None or cand[0] < best[0]:
                        best = cand
            dp[i] = best
        if dp[0] is None:
            return []
        idx = 0
        while idx < n:
            nxt = dp[idx][1]  # type: ignore[index]
            out.append(part[idx:nxt])
            idx = nxt
    return out


def _consume_pinyin_prefix(py_str: str, n_hanzi: int) -> Optional[Tuple[str, str]]:
    """If py_str cleanly segments into M > n_hanzi Mandarin syllables, return (consumed_py, remaining_py)."""
    if n_hanzi <= 0:
        return None
    syls = _segment_pinyin_syllables(py_str)
    if len(syls) <= n_hanzi:
        return None
    return ("".join(syls[:n_hanzi]), "".join(syls[n_hanzi:]))


def _page_vk_pair(page_keys_mode: str) -> Tuple[int, int]:
    """Return (prev_vk, next_vk) for candidate paging."""
    if page_keys_mode == "minus_equal":
        return VK_OEM_MINUS, VK_OEM_PLUS
    if page_keys_mode == "comma_period":
        return VK_OEM_COMMA, VK_OEM_PERIOD
    if page_keys_mode == "bracket":
        return VK_OEM_4, VK_OEM_6
    return 0, 0


def _fallback_hotkey_spec(mode: str) -> Tuple[int, int]:
    if mode == "alt_q":
        return MOD_ALT | MOD_NOREPEAT, VK_Q
    if mode == "alt_w":
        return MOD_ALT | MOD_NOREPEAT, VK_W
    if mode == "f9":
        return MOD_NOREPEAT, VK_F9
    return 0, 0


class LiveOverlayIME:
    """v6.6: Multi-page (+/-) dark rounded AI IME with persistent Hotkey Settings Control Page."""

    def __init__(self, root: tk.Tk, onnx_dir: Path):
        self.root = root
        self.onnx_dir = onnx_dir
        self.engine: Optional[EngineV3] = None
        self.settings = SettingsStore(APP_DIR / "settings.json")
        self.user_dict = UserLexicon(APP_DIR / "user_dict.json")
        self.user_freq = UserFreqStore(APP_DIR / "user_freq.json")
        self.en_pred = EnglishWordPredictor(top_n=20000)

        self.ev_queue: queue.Queue = queue.Queue()
        self.own_pid = os.getpid()

        # Live runtime flags synced from self.settings
        self.enabled: bool = True
        self.enable_preedit: bool = True
        self.enable_single_space: bool = True
        self.enable_dblspace: bool = False
        self.enable_tab: bool = True
        self.enable_digit_pick: bool = True
        self.only_eng_layout: bool = True
        self.page_keys_mode: str = "minus_equal"
        self.fallback_mode: str = "none"
        self.game_chat_gate: str = "enter_only"
        self.smart_zh_punct: bool = True
        self.extra_cad_exes: set[str] = set()
        self.extra_game_exes: set[str] = set()
        self._apply_settings_to_runtime()

        # Live buffer & prediction state
        self.buf_lock = threading.Lock()
        self._buf: str = ""
        self._locked_prefix: str = ""  # Prefix-committed Hanzi during partial word composition (e.g. "知" in "知 | yi")
        self._locked_src_parts: List[Tuple[str, str]] = []  # [(consumed_py, chosen_zh), ...] for Backspace & auto-learn
        self._buf_preedit: bool = False
        self._buf_hwnd: int = 0
        self._buf_app: str = ""
        self._buf_app_kind: str = "normal"
        # Per-HWND rolling 24-char committed context (fixes `context=""` hardcoding across single-space phrases!)
        self._hwnd_ctx: Dict[int, str] = {}
        self._game_chat_open: bool = False
        self._game_chat_ts: float = 0.0
        self._game_open_vk: int = 0
        self._game_open_ts: float = 0.0
        self._fg_has_caret: bool = False
        self.popup_visible: bool = False
        self.busy: bool = False
        self._tray: Optional[WindowsTrayIcon] = None
        self._is_hidden_to_tray: bool = False
        self._tray_balloon_shown: bool = False
        self._quitting: bool = False
        self.bridge_only_mode: bool = ("--bridge-only" in sys.argv)
        self.game_override_mode: bool = False
        self._bridge_srv: Optional[ImeBridgeServer] = None
        self._rime_engine = None

        self._pred_seq: int = 0
        self._debounce_job: Optional[str] = None
        self._refine_job: Optional[str] = None
        self._pending_refine_scored: List[Tuple[str, float]] = []
        self._pred_for_buf: str = ""
        self.all_choices: List[str] = []
        self.selected_idx: int = 0  # Global index across all pages (page_idx = selected_idx // PAGE_SIZE)
        self.hover_action: Tuple[str, int] = ("", -1)  # ("cand", global_idx) or ("page", -1/+1)
        self.cur_core: str = ""
        self.cur_route: str = "L2_SLM_MIX"
        self.cur_ms: float = 0.0
        self._hit_boxes: List[Tuple[str, int, float, float, float, float]] = []

        # Single persistent background worker (latest-slot preemption, zero thread sprawl!)
        self._worker_cond = threading.Condition()
        self._worker_slot: Optional[Tuple] = None
        self._worker_stop: bool = False
        self._worker_thread = threading.Thread(target=self._predict_worker_loop, daemon=True)
        self._worker_thread.start()

        # Hook state
        self._hook_handle = None
        self._hook_proc = None
        self._hook_tid = 0
        self._hook_ok = False
        self._key_hits = 0
        self._pressed_vks: set[int] = set()
        self._swallowed_vks: set[int] = set()
        self._last_vk_ts: Dict[int, float] = {}
        self._last_key_ts: float = 0.0
        self._last_space_ts: float = 0.0
        self._fg_hwnd: int = 0
        self._diag_last_hwnd: int = 0
        self._hwnd_meta_cache: Dict[int, Tuple[str, str, int, str]] = {}
        self._fg_exe: str = ""
        self._fg_kind: str = "normal"
        self._fg_is_self: bool = False
        self._fg_lang_id: int = 0x0409
        self._fg_cn_ime_active: bool = False

        is_v13_dir = any(
            (self.onnx_dir / fn).exists()
            for fn in ("uer102m_bi_q8_0.gguf", "uer102m_bi_q5_k_m.gguf", "uer102m_bi.gguf")
        )
        has_v12 = (self.onnx_dir.parent / "onnx_v12_unified" / "v12_unified_int8.onnx").exists() or (self.onnx_dir / "onnx_v12_unified" / "v12_unified_int8.onnx").exists()
        has_v11 = (self.onnx_dir.parent / "onnx_v11_charlm" / "v11_charlm_int8.onnx").exists() or (self.onnx_dir / "onnx_v11_charlm" / "v11_charlm_int8.onnx").exists()
        has_uer = (self.onnx_dir.parent / "onnx_uer_gpt2" / "uer_gpt2_int8.onnx").exists() or (self.onnx_dir / "onnx_uer_gpt2" / "uer_gpt2_int8.onnx").exists()
        is_v12_dir = (self.onnx_dir / "v12_unified_config.json").exists()
        is_v9_dir = (self.onnx_dir / "v9_model_config.json").exists()
        if is_v13_dir:
            self._ver_tag = "v13.1-统一单脑"
        elif is_v9_dir and has_v12 and has_uer:
            self._ver_tag = "v12.3-中英三强融合"
        elif is_v9_dir and has_v11 and has_uer:
            self._ver_tag = "v12.1-三强融合"
        elif is_v12_dir:
            self._ver_tag = "v12.0-Unified"
        elif is_v9_dir and has_v11:
            self._ver_tag = "v11.0-双擎"
        elif is_v9_dir:
            self._ver_tag = "v9.0-Qwen4L"
        else:
            self._ver_tag = "v8.1-Synergy"
        self.root.title(f"流韵输入法 · FluxIME {self._ver_tag}（纯CPU零显存 · 托盘常驻 · 谷歌手感）")
        self.root.geometry("760x660")
        self.root.configure(bg=BG_APP)
        ico_main = self._locate_asset("fluxime.ico")
        if ico_main is not None:
            try:
                self.root.iconbitmap(str(ico_main))
            except Exception:
                pass
        # Clicking '×' or Minimize hides cleanly to Windows bottom-right system tray (like other IMEs)
        self.root.protocol("WM_DELETE_WINDOW", self._hide_to_tray)
        self.root.bind("<Unmap>", self._on_root_unmap)

        self._build_main_ui()
        self._build_canvas_card()
        self._build_system_tray()
        if "--tray" in sys.argv or "--minimized" in sys.argv:
            self._is_hidden_to_tray = True
            self._tray_balloon_shown = True
            self.root.withdraw()
        self._load_async()
        self.root.after(12, self._poll_events)
        self.root.after(160, self._update_live_diag)
        atexit.register(self._cleanup_hook)

    def _apply_settings_to_runtime(self):
        d = self.settings.data
        self.enabled = bool(d.get("enabled", True))
        self.enable_preedit = bool(d.get("preedit_mode", True))
        cm = str(d.get("commit_mode", "space_and_tab"))
        self.enable_single_space = (cm == "space_and_tab")
        self.enable_tab = cm in ("space_and_tab", "tab_and_dblspace", "tab_only")
        self.enable_dblspace = cm in ("tab_and_dblspace", "dblspace_only")
        self.page_keys_mode = str(d.get("page_keys", "minus_equal"))
        self.enable_digit_pick = bool(d.get("digit_pick", True))
        self.fallback_mode = str(d.get("fallback_hotkey", "none"))
        self.game_chat_gate = str(d.get("game_chat_gate", "enter_only"))
        self.only_eng_layout = bool(d.get("auto_yield_cn_ime", True))
        self.smart_zh_punct = bool(d.get("smart_zh_punct", True))
        self.extra_cad_exes = self.settings.parse_extra_cad_exes()
        self.extra_game_exes = self.settings.parse_extra_game_exes()
        if hasattr(self, "_hwnd_meta_cache"):
            self._hwnd_meta_cache.clear()
        self.enable_v_mode = bool(d.get("enable_v_mode", True))
        self.enable_date_shortcuts = bool(d.get("enable_date_shortcuts", False))
        self.enable_emoji = bool(d.get("enable_emoji", False))
        self.enable_word_pick = bool(d.get("enable_word_pick", True))
        self.double_pinyin = str(d.get("double_pinyin", "none") or "none")
        self.fuzzy_flags: Dict[str, bool] = {
            k: bool(d.get(f"fuzzy_{k}", False))
            for k in ("zh_z", "ch_c", "sh_s", "n_l", "f_h", "an_ang", "en_eng", "in_ing")
        }
        if self.engine is not None and getattr(self.engine, "charlm_decoder", None) is not None:
            try:
                fmap = build_southern_fuzzy_map(self.engine.charlm_decoder.valid_pinyin, self.fuzzy_flags)
                self.engine.charlm_decoder.set_southern_fuzzy(fmap)
            except Exception:
                pass

    def _log(self, msg: str):
        try:
            with open(APP_DIR / "tray_live.log", "a", encoding="utf-8") as f:
                f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        except Exception:
            pass

    # ---------- Modern Dark 2-Tab Control Window ----------
    def _build_main_ui(self):
        outer = tk.Frame(self.root, bg=BG_APP, padx=18, pady=12)
        outer.pack(fill="both", expand=True)

        # Header + Tab Switcher
        hdr = tk.Frame(outer, bg=BG_APP)
        hdr.pack(fill="x", pady=(0, 8))
        tk.Label(hdr, text=f"流韵输入法 · FluxIME {self._ver_tag}", fg=PILL_AI, bg=BG_APP, font=("Microsoft YaHei UI", 13, "bold")).pack(side="left")

        tab_bar = tk.Frame(hdr, bg=BG_PANEL, padx=3, pady=3, highlightbackground=BORDER_CARD, highlightthickness=1)
        tab_bar.pack(side="right")
        self.btn_tab_home = tk.Button(
            tab_bar, text=" 状态与总览 ", command=lambda: self._switch_tab("home"),
            relief="flat", bd=0, padx=10, pady=3, font=("Microsoft YaHei UI", 9, "bold"), cursor="hand2",
        )
        self.btn_tab_home.pack(side="left", padx=(0, 3))
        self.btn_tab_keys = tk.Button(
            tab_bar, text=" 快捷键与设置 ", command=lambda: self._switch_tab("keys"),
            relief="flat", bd=0, padx=10, pady=3, font=("Microsoft YaHei UI", 9, "bold"), cursor="hand2",
        )
        self.btn_tab_keys.pack(side="left")

        self.lbl_state = tk.Label(outer, text=f"⏳ 正在加载并预热 流韵 FluxIME {self._ver_tag} 本地纯 CPU 引擎...", fg="#B06000", bg=BG_APP, font=("Microsoft YaHei UI", 9))
        self.lbl_state.pack(anchor="w", pady=(0, 8))

        # Container for Tab pages
        self.tab_container = tk.Frame(outer, bg=BG_APP)
        self.tab_container.pack(fill="both", expand=True)

        self.page_home = tk.Frame(self.tab_container, bg=BG_APP)
        self.page_keys = tk.Frame(self.tab_container, bg=BG_APP)

        self._build_home_tab(self.page_home)
        self._build_keys_tab(self.page_keys)
        self._switch_tab("home")

    def _switch_tab(self, which: str):
        self.page_home.pack_forget()
        self.page_keys.pack_forget()
        if which == "home":
            self.page_home.pack(fill="both", expand=True)
            self.btn_tab_home.config(bg=PILL_AI, fg=PILL_AI_TEXT)
            self.btn_tab_keys.config(bg=BG_PANEL, fg=TXT_MUTED)
            self._refresh_home_summary()
        else:
            self.page_keys.pack(fill="both", expand=True)
            self.btn_tab_keys.config(bg=PILL_AI, fg=PILL_AI_TEXT)
            self.btn_tab_home.config(bg=BG_PANEL, fg=TXT_MUTED)

    def _build_home_tab(self, parent: tk.Frame):
        # Master switch quick row
        top_bar = tk.Frame(parent, bg=BG_PANEL, padx=12, pady=8, highlightbackground=BORDER_CARD, highlightthickness=1)
        top_bar.pack(fill="x", pady=(0, 10))
        self.var_enabled = tk.BooleanVar(value=self.enabled)

        def _toggle_master():
            self.settings.set_many({"enabled": bool(self.var_enabled.get())})
            self._apply_settings_to_runtime()
            self._sync_tray_state()

        tk.Checkbutton(
            top_bar, text="总开关：启用 流韵 FluxIME 混输", variable=self.var_enabled, command=_toggle_master,
            fg=TXT_MAIN, bg=BG_PANEL, selectcolor=BG_INPUT,
            activebackground=BG_PANEL, activeforeground=PILL_AI,
            font=("Microsoft YaHei UI", 10, "bold"),
        ).pack(side="left")

        tk.Button(
            top_bar, text="去改快捷键 →", command=lambda: self._switch_tab("keys"),
            bg="#E8F0FE", fg=PILL_AI, relief="flat", padx=10, pady=2,
            font=("Microsoft YaHei UI", 9), cursor="hand2",
        ).pack(side="right")
        self.btn_game_mode = tk.Button(
            top_bar, text="🎮 一键游戏无注入模式 (Ctrl+Alt+G)", command=self._toggle_game_mode,
            bg="#FEF7E0", fg="#B06000", relief="flat", padx=10, pady=2,
            font=("Microsoft YaHei UI", 9), cursor="hand2",
        )
        self.btn_game_mode.pack(side="right", padx=(0, 8))

        self.lbl_summary = tk.Label(
            parent, text="", fg=TXT_MAIN, bg=BG_PANEL, justify="left", anchor="w",
            font=("Microsoft YaHei UI", 9), padx=14, pady=12,
            highlightbackground=BORDER_CARD, highlightthickness=1,
        )
        self.lbl_summary.pack(fill="x")

        self.lbl_diag = tk.Label(parent, text="监听状态：初始化中...", fg="#137333", bg=BG_APP, font=("Consolas", 9))
        self.lbl_diag.pack(anchor="w", pady=(10, 4))

        btm = tk.Frame(parent, bg=BG_APP)
        btm.pack(fill="x", pady=(4, 0))
        self.lbl_last = tk.Label(btm, text="最近上屏：尚未触发（最小化或点×将隐藏到任务栏右下角托盘）", fg=TXT_MUTED, bg=BG_APP, font=("Microsoft YaHei UI", 9))
        self.lbl_last.pack(side="left")

        tk.Button(
            btm, text="彻底退出", command=self._on_close,
            bg="#FCE8E6", fg="#C5221F", relief="flat", padx=9, pady=3,
            font=("Microsoft YaHei UI", 9, "bold"), cursor="hand2",
        ).pack(side="right")
        tk.Button(
            btm, text="隐藏到托盘", command=self._hide_to_tray,
            bg="#E8F0FE", fg=PILL_AI, relief="flat", padx=9, pady=3,
            font=("Microsoft YaHei UI", 9), cursor="hand2",
        ).pack(side="right", padx=(0, 6))
        tk.Button(
            btm, text="打开专项词库", command=self._open_dicts_dir,
            bg="#E6F4EA", fg="#137333", relief="flat", padx=9, pady=3,
            font=("Microsoft YaHei UI", 9), cursor="hand2",
        ).pack(side="right", padx=(0, 6))
        tk.Button(
            btm, text="打开热词本", command=self._open_user_dict,
            bg="#F1F3F4", fg=TXT_MAIN, relief="flat", padx=9, pady=3,
            font=("Microsoft YaHei UI", 9), cursor="hand2",
        ).pack(side="right", padx=(0, 6))

        # Quick-Add Personal/Domain Word Bar (`词条` + `拼音` -> appends directly to dicts/personal_quick.txt!)
        qbar = tk.Frame(parent, bg=BG_PANEL, padx=10, pady=6, highlightbackground=BORDER_CARD, highlightthickness=1)
        qbar.pack(fill="x", pady=(8, 0))
        tk.Label(qbar, text="快捷加词：", fg=TXT_MAIN, bg=BG_PANEL, font=("Microsoft YaHei UI", 9, "bold")).pack(side="left")
        self.var_qword = tk.StringVar(value="")
        self.var_qpy = tk.StringVar(value="")
        tk.Entry(
            qbar, textvariable=self.var_qword, width=14,
            bg=BG_INPUT, fg=TXT_MAIN, insertbackground=PILL_AI, relief="flat",
            highlightthickness=1, highlightbackground=BORDER_CARD, font=("Microsoft YaHei UI", 9),
        ).pack(side="left", padx=(4, 6))
        tk.Label(qbar, text="拼音：", fg=TXT_MUTED, bg=BG_PANEL, font=("Microsoft YaHei UI", 9)).pack(side="left")
        tk.Entry(
            qbar, textvariable=self.var_qpy, width=16,
            bg=BG_INPUT, fg=TXT_MAIN, insertbackground=PILL_AI, relief="flat",
            highlightthickness=1, highlightbackground=BORDER_CARD, font=("Consolas", 9),
        ).pack(side="left", padx=(4, 8))
        tk.Button(
            qbar, text="+ 加入个人词库", command=self._quick_add_dict_word,
            bg="#E8F0FE", fg=PILL_AI, relief="flat", padx=10, pady=2,
            font=("Microsoft YaHei UI", 9, "bold"), cursor="hand2",
        ).pack(side="left")
        self.lbl_qdict_info = tk.Label(qbar, text="例：流韵输入法 / liuyunshurufa", fg=TXT_DIM, bg=BG_PANEL, font=("Microsoft YaHei UI", 8))
        self.lbl_qdict_info.pack(side="right")

    def _refresh_home_summary(self):
        cm_label = dict(COMMIT_OPTIONS).get(self.settings.get("commit_mode"), COMMIT_OPTIONS[0][1])
        pg_label = dict(PAGE_OPTIONS).get(self.settings.get("page_keys"), PAGE_OPTIONS[0][1])
        fb_label = dict(FALLBACK_OPTIONS).get(self.settings.get("fallback_hotkey"), FALLBACK_OPTIONS[0][1])
        gg_label = dict(GAME_GATE_OPTIONS).get(self.settings.get("game_chat_gate"), GAME_GATE_OPTIONS[0][1])
        pe_str = "开启（字母不落盘、零退格，原生 SendInput 不动剪贴板）" if self.enable_preedit else "关闭（直通退格模式）"
        dg_str = f"开启（主键盘 1~{PAGE_SIZE} 直选当前页，Ctrl+1~{PAGE_SIZE} 忘记错词）" if self.enable_digit_pick else "关闭"
        yd_str = "开启（切回系统中文输入法时自动休眠）" if self.only_eng_layout else "关闭"
        sp_str = "开启（中文后敲 , . ? ! ; : 自动上屏全角标点）" if self.smart_zh_punct else "关闭"
        txt = (
            "【当前快捷键与谷歌手感配置总览】\n"
            f"  • 首选上屏触发键   ：{cm_label}\n"
            f"  • 候选词上下翻页   ：{pg_label}  （也可点 ‹ / › 或 ↑↓←→）\n"
            f"  • 候选数字直选     ：{dg_str}\n"
            f"  • 智能中文标点     ：{sp_str}\n"
            f"  • 游戏内防误弹机制 ：{gg_label}\n"
            f"  • 日常软件预编辑   ：{pe_str}\n"
            f"  • 兜底强转热键     ：{fb_label}  |  原样英文上屏：Enter  |  大写锁定：直通英文\n"
            f"  • 智能避让中文输入 ：{yd_str}\n\n"
            "【三强融合 + 场景特性】\n"
            "  • 纯中文长短句：v11 CharLM 13ms 首帧出词 + UER-102M 102M 语义重排静默精修；中英混输自动走 v9.0；\n"
            "  • 记事本 / 微信 / Office / 浏览器：v 模式支持 v128*64 计算器、v1234 大写金额、vrq/vsj/vxq 日期时间；\n"
            "  • AutoCAD / PS / Blender 与 PC/Steam 游戏：快捷键 100% 静默放行，不破坏剪贴板截图。"
        )
        self.lbl_summary.config(text=txt)

    def _build_keys_tab(self, parent: tk.Frame):
        box = tk.Frame(parent, bg=BG_PANEL, padx=16, pady=12, highlightbackground=BORDER_CARD, highlightthickness=1)
        box.pack(fill="both", expand=True)

        # Tkinter vars bound to SettingsStore
        self.var_commit = tk.StringVar(value=dict(COMMIT_OPTIONS).get(self.settings.get("commit_mode"), COMMIT_OPTIONS[0][1]))
        self.var_page = tk.StringVar(value=dict(PAGE_OPTIONS).get(self.settings.get("page_keys"), PAGE_OPTIONS[0][1]))
        self.var_fallback = tk.StringVar(value=dict(FALLBACK_OPTIONS).get(self.settings.get("fallback_hotkey"), FALLBACK_OPTIONS[0][1]))
        self.var_game_gate = tk.StringVar(value=dict(GAME_GATE_OPTIONS).get(self.settings.get("game_chat_gate"), GAME_GATE_OPTIONS[0][1]))
        self.var_preedit = tk.BooleanVar(value=self.enable_preedit)
        self.var_digit = tk.BooleanVar(value=self.enable_digit_pick)
        self.var_yield = tk.BooleanVar(value=self.only_eng_layout)
        self.var_smart_punct = tk.BooleanVar(value=self.smart_zh_punct)
        self.var_extra_cad = tk.StringVar(value=str(self.settings.get("extra_cad_exes", "") or self.settings.get("extra_cad_game_exes", "")))
        self.var_extra_game = tk.StringVar(value=str(self.settings.get("extra_game_exes", "")))
        self._sp_options = [
            ("none", "全拼（默认，免Shift中英混输最准）"),
            ("xiaohe", "小鹤双拼"),
            ("zrm", "自然码双拼"),
            ("ms", "微软双拼"),
            ("sogou", "搜狗双拼"),
        ]
        self.var_sp = tk.StringVar(value=dict(self._sp_options).get(self.double_pinyin, self._sp_options[0][1]))
        self.var_v_mode = tk.BooleanVar(value=self.enable_v_mode)
        self.var_date_sc = tk.BooleanVar(value=self.enable_date_shortcuts)
        self.var_emoji = tk.BooleanVar(value=self.enable_emoji)
        self.var_word_pick = tk.BooleanVar(value=self.enable_word_pick)
        self.var_fuzzy: Dict[str, tk.BooleanVar] = {
            k: tk.BooleanVar(value=self.fuzzy_flags.get(k, False))
            for k in ("zh_z", "ch_c", "sh_s", "n_l", "f_h", "an_ang", "en_eng", "in_ing")
        }

        def _add_option_row(row_idx: int, label_txt: str, var: tk.StringVar, choices: List[Tuple[str, str]]):
            tk.Label(box, text=label_txt, fg=TXT_MAIN, bg=BG_PANEL, font=("Microsoft YaHei UI", 9, "bold")).grid(
                row=row_idx, column=0, sticky="w", pady=5, padx=(0, 14)
            )
            labels = [lbl for _, lbl in choices]
            om = tk.OptionMenu(box, var, *labels)
            om.config(
                bg="#F1F3F4", fg=TXT_MAIN, activebackground="#E8F0FE", activeforeground=PILL_AI,
                highlightthickness=1, highlightbackground=BORDER_CARD, relief="flat",
                font=("Microsoft YaHei UI", 9), width=34, anchor="w",
            )
            om["menu"].config(bg="#FFFFFF", fg=TXT_MAIN, activebackground=PILL_AI, activeforeground=PILL_AI_TEXT)
            om.grid(row=row_idx, column=1, sticky="w", pady=5)

        _add_option_row(0, "首选上屏键：", self.var_commit, COMMIT_OPTIONS)
        _add_option_row(1, "候选上下翻页键：", self.var_page, PAGE_OPTIONS)
        _add_option_row(2, "游戏内防误弹门控：", self.var_game_gate, GAME_GATE_OPTIONS)
        _add_option_row(3, "兜底强转热键：", self.var_fallback, FALLBACK_OPTIONS)
        _add_option_row(4, "拼音方案（默认全拼）：", self.var_sp, self._sp_options)

        # Checkboxes row 1
        chk_f = tk.Frame(box, bg=BG_PANEL)
        chk_f.grid(row=5, column=0, columnspan=2, sticky="w", pady=(5, 2))
        for var, txt in (
            (self.var_preedit, "不删字预编辑"),
            (self.var_digit, f"1~{PAGE_SIZE} 选词"),
            (self.var_smart_punct, "智能中文标点"),
            (self.var_yield, "避让系统中文态"),
            (self.var_word_pick, "[ / ] 以词定字"),
        ):
            tk.Checkbutton(
                chk_f, text=txt, variable=var,
                fg=TXT_MAIN, bg=BG_PANEL, selectcolor=BG_INPUT,
                activebackground=BG_PANEL, activeforeground=PILL_AI,
                font=("Microsoft YaHei UI", 9),
            ).pack(side="left", padx=(0, 10))

        # Checkboxes row 2 (Google Pinyin restraint: v-mode ON, bare date/emoji OFF by default!)
        chk_f2 = tk.Frame(box, bg=BG_PANEL)
        chk_f2.grid(row=6, column=0, columnspan=2, sticky="w", pady=(2, 4))
        for var, txt in (
            (self.var_v_mode, "v 模式计算/日期(v128*64, vrq, vsj)"),
            (self.var_date_sc, "裸简拼日期(rq/sj/xq)"),
            (self.var_emoji, "Emoji 联想(默认关)"),
        ):
            tk.Checkbutton(
                chk_f2, text=txt, variable=var,
                fg=TXT_MAIN, bg=BG_PANEL, selectcolor=BG_INPUT,
                activebackground=BG_PANEL, activeforeground=PILL_AI,
                font=("Microsoft YaHei UI", 9),
            ).pack(side="left", padx=(0, 12))

        # Southern Fuzzy Pinyin checkboxes (default ALL OFF)
        fz_f = tk.Frame(box, bg=BG_PANEL)
        fz_f.grid(row=7, column=0, columnspan=2, sticky="w", pady=(2, 4))
        tk.Label(fz_f, text="模糊音：", fg=TXT_MUTED, bg=BG_PANEL, font=("Microsoft YaHei UI", 8, "bold")).pack(side="left", padx=(0, 6))
        for fk, flbl in (
            ("zh_z", "zh/z"), ("ch_c", "ch/c"), ("sh_s", "sh/s"), ("n_l", "n/l"),
            ("f_h", "f/h"), ("an_ang", "an/ang"), ("en_eng", "en/eng"), ("in_ing", "in/ing"),
        ):
            tk.Checkbutton(
                fz_f, text=flbl, variable=self.var_fuzzy[fk],
                fg=TXT_MAIN, bg=BG_PANEL, selectcolor=BG_INPUT,
                activebackground=BG_PANEL, activeforeground=PILL_AI,
                font=("Microsoft YaHei UI", 8),
            ).pack(side="left", padx=(0, 6))

        # Separate CAD vs Game custom whitelists (zero misrouting!)
        tk.Label(box, text="自定义 CAD/设计进程：", fg=TXT_MAIN, bg=BG_PANEL, font=("Microsoft YaHei UI", 9, "bold")).grid(
            row=8, column=0, sticky="w", pady=(5, 2), padx=(0, 14)
        )
        tk.Entry(
            box, textvariable=self.var_extra_cad, width=42,
            bg=BG_INPUT, fg=TXT_MAIN, insertbackground=PILL_AI, relief="flat",
            highlightthickness=1, highlightbackground=BORDER_CARD, font=("Consolas", 9),
        ).grid(row=8, column=1, sticky="we", pady=(5, 2))

        tk.Label(box, text="自定义游戏进程：", fg=TXT_MAIN, bg=BG_PANEL, font=("Microsoft YaHei UI", 9, "bold")).grid(
            row=9, column=0, sticky="w", pady=(4, 2), padx=(0, 14)
        )
        tk.Entry(
            box, textvariable=self.var_extra_game, width=42,
            bg=BG_INPUT, fg=TXT_MAIN, insertbackground=PILL_AI, relief="flat",
            highlightthickness=1, highlightbackground=BORDER_CARD, font=("Consolas", 9),
        ).grid(row=9, column=1, sticky="we", pady=(4, 2))
        tk.Label(
            box, text=f"（逗号分隔 exe 名；候选框弹出时 Ctrl+1~{PAGE_SIZE} 可一键忘记误学错词）",
            fg=TXT_DIM, bg=BG_PANEL, font=("Microsoft YaHei UI", 8),
        ).grid(row=10, column=0, columnspan=2, sticky="w", pady=(0, 6))

        # Action buttons
        act = tk.Frame(box, bg=BG_PANEL)
        act.grid(row=11, column=0, columnspan=2, sticky="we", pady=(4, 0))
        self.lbl_save_msg = tk.Label(act, text="修改后点击“保存并立即生效”，自动写入 settings.json", fg=TXT_MUTED, bg=BG_PANEL, font=("Microsoft YaHei UI", 9))
        self.lbl_save_msg.pack(side="left")

        tk.Button(
            act, text="保存并立即生效", command=self._save_keys_tab,
            bg=PILL_AI, fg=PILL_AI_TEXT, relief="flat", padx=14, pady=4,
            font=("Microsoft YaHei UI", 9, "bold"), cursor="hand2",
        ).pack(side="right")
        tk.Button(
            act, text="恢复默认", command=self._reset_keys_tab,
            bg="#F1F3F4", fg=TXT_MAIN, relief="flat", padx=10, pady=4,
            font=("Microsoft YaHei UI", 9), cursor="hand2",
        ).pack(side="right", padx=(0, 8))

    def _rev_lookup(self, choices: List[Tuple[str, str]], label: str) -> str:
        for k, lbl in choices:
            if lbl == label:
                return k
        return choices[0][0]

    def _save_keys_tab(self):
        old_fb = self.fallback_mode
        updates = {
            "enabled": bool(self.var_enabled.get()),
            "preedit_mode": bool(self.var_preedit.get()),
            "commit_mode": self._rev_lookup(COMMIT_OPTIONS, self.var_commit.get()),
            "page_keys": self._rev_lookup(PAGE_OPTIONS, self.var_page.get()),
            "digit_pick": bool(self.var_digit.get()),
            "fallback_hotkey": self._rev_lookup(FALLBACK_OPTIONS, self.var_fallback.get()),
            "game_chat_gate": self._rev_lookup(GAME_GATE_OPTIONS, self.var_game_gate.get()),
            "auto_yield_cn_ime": bool(self.var_yield.get()),
            "smart_zh_punct": bool(self.var_smart_punct.get()),
            "extra_cad_exes": self.var_extra_cad.get().strip(),
            "extra_game_exes": self.var_extra_game.get().strip(),
            "extra_cad_game_exes": "",
            "double_pinyin": self._rev_lookup(self._sp_options, self.var_sp.get()),
            "enable_v_mode": bool(self.var_v_mode.get()),
            "enable_date_shortcuts": bool(self.var_date_sc.get()),
            "enable_emoji": bool(self.var_emoji.get()),
            "enable_word_pick": bool(self.var_word_pick.get()),
            **{f"fuzzy_{k}": bool(v.get()) for k, v in self.var_fuzzy.items()},
        }
        self.settings.set_many(updates)
        self._apply_settings_to_runtime()
        self._refresh_home_summary()
        if self.fallback_mode != old_fb and self._hook_tid:
            try:
                user32.PostThreadMessageW(self._hook_tid, WM_APP_REBIND_HOTKEY, 0, 0)
            except Exception:
                pass
        self.lbl_save_msg.config(text="✅ 已保存到 settings.json 并立即生效！", fg=PILL_AI)

    def _reset_keys_tab(self):
        self.settings.reset()
        self._apply_settings_to_runtime()
        self.var_enabled.set(self.enabled)
        self.var_preedit.set(self.enable_preedit)
        self.var_commit.set(dict(COMMIT_OPTIONS).get(self.settings.get("commit_mode"), COMMIT_OPTIONS[0][1]))
        self.var_page.set(dict(PAGE_OPTIONS).get(self.settings.get("page_keys"), PAGE_OPTIONS[0][1]))
        self.var_fallback.set(dict(FALLBACK_OPTIONS).get(self.settings.get("fallback_hotkey"), FALLBACK_OPTIONS[0][1]))
        self.var_game_gate.set(dict(GAME_GATE_OPTIONS).get(self.settings.get("game_chat_gate"), GAME_GATE_OPTIONS[0][1]))
        self.var_digit.set(self.enable_digit_pick)
        self.var_yield.set(self.only_eng_layout)
        self.var_smart_punct.set(self.smart_zh_punct)
        self.var_extra_cad.set("")
        self.var_extra_game.set("")
        self.var_sp.set(dict(self._sp_options).get(self.double_pinyin, self._sp_options[0][1]))
        self.var_v_mode.set(self.enable_v_mode)
        self.var_date_sc.set(self.enable_date_shortcuts)
        self.var_emoji.set(self.enable_emoji)
        self.var_word_pick.set(self.enable_word_pick)
        for k, v in self.var_fuzzy.items():
            v.set(False)
        self._refresh_home_summary()
        if self._hook_tid:
            try:
                user32.PostThreadMessageW(self._hook_tid, WM_APP_REBIND_HOTKEY, 0, 0)
            except Exception:
                pass
        self.lbl_save_msg.config(text="✅ 已恢复默认谷歌手感配置！", fg=PILL_AI)

    # ---------- Compact Google Pinyin Single-Row DPI-Scaled Rounded Dark Canvas Card ----------
    def _build_canvas_card(self):
        pop = tk.Toplevel(self.root)
        self.popup = pop
        pop.withdraw()
        pop.overrideredirect(True)
        pop.attributes("-topmost", True)
        pop.configure(bg=BG_CARD)

        self.f_pinyin = tkfont.Font(family="Segoe UI", size=10)
        self.f_page = tkfont.Font(family="Consolas", size=9)
        self.f_cand_num = tkfont.Font(family="Segoe UI", size=10)
        self.f_cand_txt = tkfont.Font(family="Microsoft YaHei UI", size=12)
        self.f_cand_sel = tkfont.Font(family="Microsoft YaHei UI", size=12, weight="bold")

        self.canvas = tk.Canvas(pop, bg=BG_CARD, highlightthickness=0, bd=0, cursor="hand2")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        # Apply WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW BEFORE first deiconify -> ZERO focus steal / game minimize!
        _apply_win11_noactivate_rounded(pop, show=False)
        self._win11_style_applied = True

    def _hit_test(self, x: float, y: float) -> Tuple[str, int]:
        for kind, val, x1, y1, x2, y2 in self._hit_boxes:
            if x1 <= x <= x2 and y1 <= y <= y2:
                return kind, val
        return "", -1

    def _on_canvas_motion(self, event):
        act = self._hit_test(event.x, event.y)
        if act != self.hover_action:
            self.hover_action = act
            if self.popup_visible:
                self._redraw_canvas()

    def _on_canvas_leave(self, _event):
        if self.hover_action != ("", -1):
            self.hover_action = ("", -1)
            if self.popup_visible:
                self._redraw_canvas()

    def _on_canvas_click(self, event):
        kind, val = self._hit_test(event.x, event.y)
        if kind == "page":
            self._turn_page(val)
        elif kind == "cand":
            if not self._buf:
                self._hide_card()
            else:
                self._commit_live(val)

    def _redraw_canvas(self) -> Tuple[int, int]:
        c = self.canvas
        self._hit_boxes = []

        if not self.all_choices:
            c.delete("all")
            return 340, 74

        total_n = len(self.all_choices)
        total_pages = max(1, (total_n + PAGE_SIZE - 1) // PAGE_SIZE)
        self.selected_idx = max(0, min(self.selected_idx, total_n - 1))
        page_idx = self.selected_idx // PAGE_SIZE
        local_sel = self.selected_idx % PAGE_SIZE

        page_start = page_idx * PAGE_SIZE
        page_slice = self.all_choices[page_start : page_start + PAGE_SIZE]

        # DPI-aware vertical metrics derived from actual Tk font linespace (never clips at 125%/150%/200% DPI!)
        lh_py = max(16, int(self.f_pinyin.metrics("linespace")))
        lh_cand = max(22, int(self.f_cand_sel.metrics("linespace")))
        pad_x = 14
        pad_top = 8
        pad_btm = 9
        row1_h = lh_py + 4
        row_gap = 6
        pill_h = lh_cand + 10

        core = self.cur_core
        disp_core = f"{self._locked_prefix} | {core}" if self._locked_prefix else core
        page_str = f"{page_idx + 1}/{total_pages}"
        w_pinyin = self.f_pinyin.measure(disp_core)
        w_page = self.f_page.measure(page_str)
        chev_extra = 38 if total_pages > 1 else 0
        w_row1 = w_pinyin + 28 + w_page + chev_extra

        # Measure single-row Google Pinyin horizontal candidates (1..PAGE_SIZE)
        cand_items = []
        x_cursor = pad_x - 4
        for loc_i, txt in enumerate(page_slice):
            num_s = str(loc_i + 1)
            is_sel = (local_sel == loc_i)
            wn = self.f_cand_num.measure(num_s)
            wt = (self.f_cand_sel if is_sel else self.f_cand_txt).measure(txt)
            box_w = 8 + wn + 5 + wt + 10
            cand_items.append((loc_i, num_s, txt, x_cursor, box_w, wn))
            x_cursor += box_w + 5
        w_row2 = (x_cursor - pad_x + 4) if cand_items else 0

        # Smooth monotonic quantized width tiers (multiples of 80px) so typing rarely resizes DWM surface -> ZERO flicker!
        raw_w = int(max(w_row1, w_row2) + pad_x * 2)
        quant_w = max(320, ((raw_w + 79) // 80) * 80)
        total_w = max(getattr(self, "_session_w", 320), quant_w)
        # Cap cleanly to active monitor width - 28px so long sentences never spill off screen
        ml, _mt, mr, _mb = _get_monitor_work_rect(
            getattr(self, "_popup_pos", (0, 0))[0],
            getattr(self, "_popup_pos", (0, 0))[1],
            self._buf_hwnd,
        )
        max_mon_w = max(480, (mr - ml) - 28)
        total_w = min(total_w, max_mon_w)
        self._session_w = total_w

        y_row1 = pad_top
        y_row2 = y_row1 + row1_h + row_gap
        total_h = y_row2 + pill_h + pad_btm

        if getattr(self, "_canvas_wh", None) != (total_w, total_h):
            c.config(width=total_w, height=total_h)
            self._canvas_wh = (total_w, total_h)

        # Double-buffered atomic tag swap: draw complete new frame ON TOP of previous frame, then delete old -> NEVER blank!
        # Crisp Classic Google Pinyin pure-white card with subtle 1px border
        c.create_rectangle(0, 0, total_w, total_h, fill=BG_CARD, outline=BORDER_CARD, width=1, tags=("cur_f",))

        # ---- Row 1: Classic Google Blue Preedit Pinyin + Subtle Page Controls (< 1/N >) ----
        cy1 = y_row1 + row1_h / 2.0
        c.create_text(
            pad_x, cy1, text=disp_core, anchor="w",
            fill=PILL_AI,
            font=self.f_pinyin, tags=("cur_f",),
        )
        if total_pages > 1:
            rx = total_w - pad_x
            nxt_hov = (self.hover_action == ("page", 1))
            nxt_col = PILL_AI if (page_idx + 1 < total_pages and nxt_hov) else (TXT_MUTED if page_idx + 1 < total_pages else "#BDC1C6")
            c.create_text(rx, cy1, text="›", anchor="e", fill=nxt_col, font=("Segoe UI", 11, "bold"), tags=("cur_f",))
            self._hit_boxes.append(("page", 1, rx - 15, y_row1 - 2, rx + 4, y_row1 + row1_h + 2))
            rx -= 14
            c.create_text(rx, cy1, text=page_str, anchor="e", fill=TXT_DIM, font=self.f_page, tags=("cur_f",))
            rx -= w_page + 6
            prv_hov = (self.hover_action == ("page", -1))
            prv_col = PILL_AI if (page_idx > 0 and prv_hov) else (TXT_MUTED if page_idx > 0 else "#BDC1C6")
            c.create_text(rx, cy1, text="‹", anchor="e", fill=prv_col, font=("Segoe UI", 11, "bold"), tags=("cur_f",))
            self._hit_boxes.append(("page", -1, rx - 15, y_row1 - 2, rx + 4, y_row1 + row1_h + 2))
        else:
            c.create_text(total_w - pad_x, cy1, text=page_str, anchor="e", fill=TXT_DIM, font=self.f_page, tags=("cur_f",))

        # Subtle Google Material hairline divider
        div_y = y_row1 + row1_h + 2
        c.create_line(pad_x, div_y, total_w - pad_x, div_y, fill="#E8EAED", width=1, tags=("cur_f",))

        # ---- Row 2: Single Horizontal Row of 1..5 Candidates ----
        ry1, ry2 = y_row2, y_row2 + pill_h
        cy2 = (ry1 + ry2) / 2.0
        for loc_i, num_s, txt, ix, bw, wn in cand_items:
            if loc_i > 0 and (ix + bw > total_w - 6):
                break
            g_idx = page_start + loc_i
            is_sel = (local_sel == loc_i)
            is_hov = (self.hover_action == ("cand", g_idx))
            is_en_item = (self.cur_route == "L0_EN_LOCK" and g_idx == 0) or (not has_cjk(txt))
            if is_sel:
                pbg = PILL_EN if is_en_item else PILL_AI
                nf = "#5F6368" if is_en_item else PILL_AI_NUM
                tf = PILL_EN_TEXT if is_en_item else PILL_AI_TEXT
                ri = _draw_round_rect(c, ix, ry1, ix + bw, ry2, 7, fill=pbg, outline="")
                c.addtag_withtag("cur_f", ri)
                tfont = self.f_cand_sel
            elif is_hov:
                ri = _draw_round_rect(c, ix, ry1, ix + bw, ry2, 7, fill=PILL_HOVER, outline="")
                c.addtag_withtag("cur_f", ri)
                nf, tf = TXT_MUTED, TXT_MAIN
                tfont = self.f_cand_txt
            else:
                nf, tf = TXT_DIM, TXT_MAIN
                tfont = self.f_cand_txt
            c.create_text(ix + 8, cy2, text=num_s, anchor="w", fill=nf, font=self.f_cand_num, tags=("cur_f",))
            c.create_text(ix + 8 + wn + 5, cy2, text=txt, anchor="w", fill=tf, font=tfont, tags=("cur_f",))
            self._hit_boxes.append(("cand", g_idx, ix, ry1, ix + bw, ry2))

        # Delete previous frame cleanly after new frame is fully drawn
        c.delete("old_f")
        c.addtag_withtag("old_f", "cur_f")
        c.dtag("old_f", "cur_f")

        return total_w, total_h

    def _render_canvas_card(self, fg_hwnd: int):
        w, h = self._redraw_canvas()
        if not self.popup_visible:
            cx, cy = _get_caret_or_cursor_pos(fg_hwnd)
            ml, mt, mr, mb = _get_monitor_work_rect(cx, cy, fg_hwnd)
            x = min(max(ml + 10, cx), max(ml + 10, mr - w - 12))
            if cy + h + 12 > mb:
                y = max(mt + 10, cy - h - 36)
            else:
                y = max(mt + 10, cy)
            self._popup_pos = (x, y)
            self._last_popup_rect = (x, y, w, h)
            if not getattr(self, "_win11_style_applied", False):
                _apply_win11_noactivate_rounded(self.popup, show=False)
                self._win11_style_applied = True
            self.popup.geometry(f"{int(w)}x{int(h)}+{int(x)}+{int(y)}")
            self.popup.deiconify()
            _move_popup_win32(self.popup, x, y, w, h, first_show=True)
            self.popup_visible = True
        else:
            cur_x, cur_y = getattr(self, "_popup_pos", (self.popup.winfo_x(), self.popup.winfo_y()))
            ml, mt, mr, mb = _get_monitor_work_rect(cur_x, cur_y, fg_hwnd)
            x = min(max(ml + 10, cur_x), max(ml + 10, mr - w - 12))
            y = min(max(mt + 10, cur_y), max(mt + 10, mb - h - 12))
            self._popup_pos = (x, y)
            new_rect = (x, y, w, h)
            if new_rect != getattr(self, "_last_popup_rect", None):
                self._last_popup_rect = new_rect
                _move_popup_win32(self.popup, x, y, w, h, first_show=False)

    def _turn_page(self, delta_pages: int):
        if not self.popup_visible or not self.all_choices:
            return
        total_n = len(self.all_choices)
        total_pages = max(1, (total_n + PAGE_SIZE - 1) // PAGE_SIZE)
        if total_pages <= 1:
            return
        cur_p = self.selected_idx // PAGE_SIZE
        new_p = max(0, min(total_pages - 1, cur_p + delta_pages))
        if new_p != cur_p:
            self.selected_idx = new_p * PAGE_SIZE
            self.hover_action = ("", -1)
            self._render_canvas_card(self._buf_hwnd)

    def _reset_buffer_locked(self, notify_hide: bool = True) -> bool:
        """Clear all active composition buffer state. Caller MUST hold `self.buf_lock`."""
        had_any = bool(self._buf or self._locked_prefix or self._locked_src_parts or self._buf_preedit)
        self._buf = ""
        self._locked_prefix = ""
        self._locked_src_parts = []
        self._buf_preedit = False
        self._last_space_ts = 0.0
        self._pending_refine_scored = []
        if had_any and notify_hide:
            self.ev_queue.put(("HIDE", 0))
        return had_any

    def _lookup_hwnd_meta_fast(self, hwnd: int) -> Tuple[str, str, int, str]:
        """Fast cached HWND -> (exe, full, pid, kind) lookup safe inside WH_KEYBOARD_LL (< 0.1ms)."""
        if not hwnd:
            return "", "", 0, "normal"
        cached = self._hwnd_meta_cache.get(hwnd)
        if cached is not None:
            exe, full, pid_val, _old_kind = cached
            kind = "game" if self.game_override_mode else _classify_app(exe, full, self.extra_cad_exes, self.extra_game_exes)
            return exe, full, pid_val, kind
        pid_w = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_w))
        pid_val = int(pid_w.value)
        exe, full = "", ""
        h = kernel32.OpenProcess(0x1000, False, pid_val) if pid_val else 0
        if h:
            try:
                buf = ctypes.create_unicode_buffer(320)
                sz = wintypes.DWORD(320)
                if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(sz)):
                    full = buf.value.lower()
                    exe = Path(full).name.lower()
            finally:
                kernel32.CloseHandle(h)
        kind = "game" if self.game_override_mode else _classify_app(exe, full, self.extra_cad_exes, self.extra_game_exes)
        if len(self._hwnd_meta_cache) >= 64:
            self._hwnd_meta_cache.clear()
        self._hwnd_meta_cache[hwnd] = (exe, full, pid_val, kind)
        return exe, full, pid_val, kind

    def _update_live_diag(self):
        if not self.root.winfo_exists():
            return
        try:
            hwnd, exe, full, pid_val, lang_id, cn_active = _get_foreground_info()
            need_hide = False
            if hwnd and hwnd != self._diag_last_hwnd:
                self._diag_last_hwnd = hwnd
                with self.buf_lock:
                    if self._reset_buffer_locked(notify_hide=False):
                        need_hide = True
                self._game_chat_open = False
                self._game_open_vk = 0
            self._fg_hwnd = hwnd
            self._fg_exe = exe
            self._fg_kind = "game" if self.game_override_mode else _classify_app(exe, full, self.extra_cad_exes, self.extra_game_exes)
            self._fg_is_self = (pid_val == self.own_pid)
            self._fg_lang_id = lang_id
            self._fg_has_caret = _has_native_text_caret(hwnd) if hwnd else False
            self._fg_cn_ime_active = bool(cn_active) and (self._fg_kind not in ("cad", "game"))
            if hwnd:
                self._hwnd_meta_cache[hwnd] = (exe, full, pid_val, self._fg_kind)

            if self.only_eng_layout and self._fg_cn_ime_active and self.popup_visible:
                with self.buf_lock:
                    self._reset_buffer_locked(notify_hide=False)
                need_hide = True

            if need_hide:
                self._hide_card()

            hk = "正常" if self._hook_ok else "加载模型中..."
            kb_tag = "中文IME避让" if (self.only_eng_layout and self._fg_cn_ime_active) else ("ENG" if lang_id == 0x0409 else "英文态激活")
            game_st = "游戏聊天已激活" if self._game_chat_open else "游戏战斗静默(按Enter开聊)"
            kind_zh = {
                "normal": ("单空格+不删字" if self.enable_single_space else "不删字预编辑") if self.enable_preedit else "直通退格",
                "cad": "CAD/PS零拦键(Tab)",
                "game": game_st,
                "code": "代码静默",
            }.get(self._fg_kind, "")
            with self.buf_lock:
                cur_b = self._buf
            self.lbl_diag.config(
                text=f"监听:{hk} (按键:{self._key_hits}) | 状态:{kb_tag} | 前台:{self._fg_exe or '-'} ({kind_zh}) | 缓冲:{cur_b!r}"
            )
        except Exception as exc:
            self._log(f"DIAG_ERR {exc}")
        finally:
            if self.root.winfo_exists():
                self.root.after(160, self._update_live_diag)

    def _open_dicts_dir(self):
        d = APP_DIR / "dicts"
        d.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(d))
        except Exception:
            pass

    def _quick_add_dict_word(self):
        w = self.var_qword.get().strip()
        py = self.var_qpy.get().strip().lower()
        if len(w) < 2:
            self.lbl_qdict_info.config(text="请输入至少 2 字词条", fg="#B06000")
            return
        d = APP_DIR / "dicts"
        d.mkdir(parents=True, exist_ok=True)
        fp = d / "personal_quick.txt"
        line = f"{w}\t{py}\t4.2\n" if py else f"{w}\n"
        try:
            with fp.open("a", encoding="utf-8") as f:
                f.write(line)
            if self.engine is not None and getattr(self.engine, "domain_lexicon", None) is not None:
                self.engine.domain_lexicon.reload(force=True)
                cnt = self.engine.domain_lexicon.total_entries
                self.lbl_qdict_info.config(text=f"✅ 已添加「{w}」(当前共 {cnt} 条)", fg="#137333")
            else:
                self.lbl_qdict_info.config(text=f"✅ 已写入 personal_quick.txt：「{w}」", fg="#137333")
            self.var_qword.set("")
            self.var_qpy.set("")
        except Exception as e:
            self.lbl_qdict_info.config(text=f"写入失败: {e}", fg="#C5221F")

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
            try:
                t0 = time.perf_counter()
                rime = _locate_rime_engine()
                eng = EngineV3(self.onnx_dir, num_threads=4, beam_size=5, rime_engine=rime, rime_pure_zh_bonus=3.5, en_pred=self.en_pred)
                eng.predict("bupian", context="", beam_size=5, use_cache=False, rerank=False)
                ms = (time.perf_counter() - t0) * 1000
                self.engine = eng
                self._rime_engine = rime
                # Rehydrate 1-Shot Span-Level learned phrases (`aiduanju -> AI短剧`) into WFST lexicon immediately!
                try:
                    self.user_freq.hydrate_domain_lexicon(getattr(eng, "domain_lexicon", None))
                except Exception:
                    pass
                if getattr(eng, "charlm_decoder", None) is not None and any(self.fuzzy_flags.values()):
                    try:
                        eng.charlm_decoder.set_southern_fuzzy(build_southern_fuzzy_map(eng.charlm_decoder.valid_pinyin, self.fuzzy_flags))
                    except Exception:
                        pass
                # Start shared local Named-Pipe + HTTP bridge for native TSF shell (zero extra RAM!)
                try:
                    srv = ImeBridgeServer(eng, user_dict=self.user_dict, user_freq=self.user_freq, en_pred=self.en_pred)
                    srv.start()
                    self._bridge_srv = srv
                except Exception as exc:
                    self._log(f"BRIDGE_ERR {exc}")
                self.ev_queue.put(("ENGINE_READY", ms))
            except Exception as exc:
                self._log(f"ENGINE_LOAD_ERR {exc}")
                self.ev_queue.put(("ENGINE_ERROR", str(exc)))
        threading.Thread(target=_w, daemon=True).start()

    # ---------- Ultra-fast low-level keyboard hook ----------
    def _register_fallback_hk(self):
        user32.UnregisterHotKey(None, 1)
        mod, vk = _fallback_hotkey_spec(self.fallback_mode)
        if vk:
            user32.RegisterHotKey(None, 1, mod, vk)

    def _start_hook_thread(self):
        def _loop():
            self._hook_tid = kernel32.GetCurrentThreadId()

            def _ll_cb(nCode: int, wParam: int, lParam: int) -> int:
                try:
                    if nCode >= 0:
                        kb = ctypes.cast(lParam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                        if int(kb.dwExtraInfo) == OUR_EXTRA_INFO:
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        vk = int(kb.vkCode)
                        is_down = wParam in (WM_KEYDOWN, WM_SYSKEYDOWN)
                        is_up = wParam in (WM_KEYUP, WM_SYSKEYUP)

                        # ALWAYS track KEYUP even while busy/disabled so _pressed_vks NEVER leaks & orphan KEYUPs are suppressed!
                        if is_up:
                            self._pressed_vks.discard(vk)
                            if vk in self._swallowed_vks:
                                self._swallowed_vks.discard(vk)
                                return 1
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        if (not self.enabled) or self.busy or (not is_down):
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        now = time.monotonic()
                        is_repeat = (vk in self._pressed_vks)
                        self._pressed_vks.add(vk)
                        self._last_vk_ts[vk] = now

                        cur_fg = int(user32.GetForegroundWindow() or 0)
                        if cur_fg != self._fg_hwnd:
                            self._fg_hwnd = cur_fg
                            self._game_chat_open = False
                            self._game_open_vk = 0
                            with self.buf_lock:
                                self._reset_buffer_locked(notify_hide=True)
                            exe_f, _full_f, pid_f, kind_f = self._lookup_hwnd_meta_fast(cur_fg)
                            self._fg_exe = exe_f
                            self._fg_kind = kind_f
                            self._fg_is_self = (pid_f == self.own_pid)
                            pid_w = wintypes.DWORD()
                            tid = user32.GetWindowThreadProcessId(cur_fg, ctypes.byref(pid_w)) if cur_fg else 0
                            if tid:
                                lang_id = int(user32.GetKeyboardLayout(tid)) & 0xFFFF
                                self._fg_lang_id = lang_id
                                self._fg_cn_ime_active = ((lang_id & 0xFF) in (0x04, 0x11, 0x12)) and (kind_f not in ("cad", "game"))
                            else:
                                self._fg_cn_ime_active = False

                        if self._fg_is_self:
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        if self.only_eng_layout and self._fg_cn_ime_active:
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        self._key_hits += 1

                        with self.buf_lock:
                            # Generous 30s timeout while candidate popup is actively open (prevents auto-exit during paging!)
                            idle_lim = 30.0 if (self.popup_visible or self._locked_prefix) else 12.0
                            if (self._buf or self._locked_prefix) and (now - self._last_key_ts) > idle_lim:
                                self._reset_buffer_locked(notify_hide=True)

                        if is_repeat and self._fg_kind in ("cad", "game") and vk != VK_BACK:
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        ctrl_down = _is_key_down(VK_CONTROL)
                        alt_down = _is_key_down(VK_MENU)
                        shift_down = _is_key_down(VK_SHIFT)
                        win_down = _is_key_down(VK_LWIN) or _is_key_down(VK_RWIN)

                        if vk in (VK_SHIFT, VK_CONTROL, VK_MENU, VK_LWIN, VK_RWIN, VK_CAPITAL, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5):
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        def _swallow() -> int:
                            self._swallowed_vks.add(vk)
                            return 1

                        # ---- Game Combat Silence Gate: ZERO popups on 1234/QWER/WASD until user presses Enter/T/Y/U! ----
                        if self._fg_kind == "game" and self.game_chat_gate != "always":
                            if self._game_chat_open and (now - self._game_chat_ts) > 12.0 and not self._buf:
                                self._game_chat_open = False
                                self._game_open_vk = 0
                            if not self._game_chat_open:
                                open_vks = (VK_RETURN,) if self.game_chat_gate == "enter_only" else (VK_RETURN, ord("Y"), ord("T"), ord("U"))
                                if vk in open_vks and not (ctrl_down or alt_down or shift_down or win_down):
                                    self._game_chat_open = True
                                    self._game_chat_ts = now
                                    self._game_open_vk = vk
                                    self._game_open_ts = now
                                    with self.buf_lock:
                                        self._reset_buffer_locked(notify_hide=True)
                                return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)
                            else:
                                if (
                                    self._game_open_vk in (ord("Y"), ord("T"), ord("U"))
                                    and vk == self._game_open_vk
                                    and (now - self._game_open_ts) < 0.35
                                    and (is_repeat or not self._buf)
                                ):
                                    return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)
                                self._game_chat_ts = now
                                if vk == VK_RETURN and not shift_down:
                                    self._game_chat_open = False
                                    self._game_open_vk = 0
                                    with self.buf_lock:
                                        self._reset_buffer_locked(notify_hide=False)
                                    self.ev_queue.put(("HIDE", 0))
                                    return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)
                                if vk == VK_ESCAPE:
                                    self._game_chat_open = False
                                    self._game_open_vk = 0
                                    with self.buf_lock:
                                        self._reset_buffer_locked(notify_hide=False)
                                    self.ev_queue.put(("HIDE", 0))
                                    return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        # Ctrl + 1..PAGE_SIZE while candidate popup is visible -> forget a mislearned word from user_freq!
                        if (
                            self.popup_visible
                            and self._fg_kind == "normal"
                            and ctrl_down
                            and (not alt_down)
                            and (not win_down)
                            and (0x31 <= vk <= (0x30 + PAGE_SIZE))
                        ):
                            local_idx = vk - 0x31
                            self._last_key_ts = now
                            self.ev_queue.put(("FORGET_CAND_LOCAL", local_idx))
                            return _swallow()

                        if ctrl_down or alt_down or win_down:
                            with self.buf_lock:
                                self._reset_buffer_locked(notify_hide=True)
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        use_preedit = self.enable_preedit and (self._fg_kind == "normal")

                        # ---- Candidate paging, navigation & selection while card is open ----
                        if self.popup_visible or (self._buf_preedit and (self._buf or self._locked_prefix)):
                            if vk == VK_ESCAPE:
                                with self.buf_lock:
                                    self._reset_buffer_locked(notify_hide=False)
                                self.ev_queue.put(("HIDE", 0))
                                return _swallow()

                            # Check if currently typing a `v` mode expression (e.g. `v128*64`, `v100-50`, `v(15+25)/2`, `vrq`, `vsj`)
                            with self.buf_lock:
                                _cur_b_now = self._buf
                            in_v_expr = (
                                self.enable_v_mode
                                and self._fg_kind == "normal"
                                and bool(_cur_b_now)
                                and _cur_b_now[0] == "v"
                                and (len(_cur_b_now) == 1 or _cur_b_now[1].isdigit() or _cur_b_now[1] == "(")
                            )

                            # Page-Up / Page-Down via configured main-keyboard keys (default `-` / `+`=`=`) + Numpad +/-
                            if self.popup_visible:
                                prev_vk, next_vk = _page_vk_pair(self.page_keys_mode)
                                if (not in_v_expr) and ((prev_vk and vk == prev_vk and not shift_down) or vk == VK_SUBTRACT):
                                    self._last_key_ts = now
                                    self.ev_queue.put(("PAGE", -1))
                                    return _swallow()
                                if (not in_v_expr) and ((next_vk and vk == next_vk and (not shift_down or next_vk == VK_OEM_PLUS)) or vk == VK_ADD):
                                    self._last_key_ts = now
                                    self.ev_queue.put(("PAGE", 1))
                                    return _swallow()
                                if vk == VK_PRIOR and not shift_down:
                                    self._last_key_ts = now
                                    self.ev_queue.put(("PAGE", -1))
                                    return _swallow()
                                if vk == VK_NEXT and not shift_down:
                                    self._last_key_ts = now
                                    self.ev_queue.put(("PAGE", 1))
                                    return _swallow()
                                # `[` / `]` 以词定字 (only when popup open, normal app, and not using bracket paging!)
                                if (
                                    self.enable_word_pick
                                    and self._fg_kind == "normal"
                                    and self.page_keys_mode != "bracket"
                                    and (not shift_down)
                                    and vk in (VK_OEM_4, VK_OEM_6)
                                ):
                                    self._last_key_ts = now
                                    self.ev_queue.put(("WORD_PICK", 0 if vk == VK_OEM_4 else -1))
                                    return _swallow()

                            if vk in (VK_DOWN, VK_RIGHT) and not shift_down:
                                self._last_key_ts = now
                                self.ev_queue.put(("CYCLE", 1))
                                return _swallow()
                            if vk in (VK_UP, VK_LEFT) and not shift_down:
                                self._last_key_ts = now
                                self.ev_queue.put(("CYCLE", -1))
                                return _swallow()

                            # Google Pinyin rule: Enter ALWAYS commits raw Latin when preediting; Space commits highlighted candidate!
                            if self._buf_preedit and vk == VK_RETURN and not shift_down:
                                self.ev_queue.put(("COMMIT_RAW", 0))
                                return _swallow()
                            if self.selected_idx > 0 and vk == VK_SPACE and not shift_down:
                                self.ev_queue.put(("COMMIT_CUR", 0))
                                return _swallow()

                            # Top-row 1..PAGE_SIZE picks slot on current page (resolved safely on Tk main thread!)
                            if (
                                self.enable_digit_pick
                                and self.popup_visible
                                and (not in_v_expr)
                                and not shift_down
                                and (0x31 <= vk <= (0x30 + PAGE_SIZE))
                            ):
                                local_idx = vk - 0x31
                                with self.buf_lock:
                                    cur_b = self._buf
                                in_number = bool(cur_b and cur_b[-1].isdigit())
                                if cur_b and (not in_number):
                                    self.ev_queue.put(("COMMIT_LIVE_LOCAL", local_idx))
                                    return _swallow()

                        # ---- Tab commit ----
                        if vk == VK_TAB and not shift_down and self.enable_tab:
                            with self.buf_lock:
                                cur_s = self._buf.strip()
                                is_pe = self._buf_preedit
                            if is_pe and cur_s:
                                self.ev_queue.put(("COMMIT_CUR", 0))
                                return _swallow()
                            if _should_show_live_popup(cur_s, self._fg_kind):
                                self.ev_queue.put(("COMMIT_CUR", 0))
                                return _swallow()
                            with self.buf_lock:
                                self._reset_buffer_locked(notify_hide=True)
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        # ---- Single-Space / Double-Space commit (desktop ONLY; auto-off in CAD/PS/Games!) ----
                        if vk == VK_SPACE and not shift_down:
                            with self.buf_lock:
                                cur_raw = self._buf
                                is_pe = self._buf_preedit
                            if self.enable_single_space and self._fg_kind == "normal" and cur_raw.strip():
                                self._last_space_ts = 0.0
                                self.ev_queue.put(("COMMIT_SPACE", 0))
                                return _swallow()
                            if (
                                self.enable_dblspace
                                and self._fg_kind == "normal"
                                and len(cur_raw.strip()) >= 2
                                and self._last_space_ts > 0.0
                                and (now - self._last_space_ts) <= 0.40
                            ):
                                self._last_space_ts = 0.0
                                self.ev_queue.put(("COMMIT_CUR", 0))
                                return _swallow()
                            with self.buf_lock:
                                if self._buf and len(self._buf) < 90:
                                    if self._fg_kind == "code" or (self._fg_kind in ("cad", "game") and len(self._buf.strip()) <= 2):
                                        self._reset_buffer_locked(notify_hide=True)
                                    else:
                                        self._buf += " "
                                        self._last_key_ts = now
                                        self._last_space_ts = now
                                        self.ev_queue.put(("BUF_CHANGED", self._fg_hwnd))
                                        if is_pe:
                                            return _swallow()
                                else:
                                    self._last_space_ts = 0.0
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        if vk in (VK_RETURN, VK_HOME, VK_END, VK_LEFT, VK_RIGHT, VK_UP, VK_DOWN, VK_ESCAPE):
                            with self.buf_lock:
                                self._reset_buffer_locked(notify_hide=True)
                                self._hwnd_ctx.pop(self._fg_hwnd, None)
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        if vk == VK_BACK:
                            with self.buf_lock:
                                if self._buf or self._locked_src_parts:
                                    is_pe = self._buf_preedit or bool(self._locked_src_parts)
                                    if self._buf:
                                        self._buf = self._buf[:-1]
                                    if not self._buf and self._locked_src_parts:
                                        prev_py, _prev_zh = self._locked_src_parts.pop()
                                        self._locked_prefix = "".join(zh for _, zh in self._locked_src_parts)
                                        self._buf = prev_py
                                        self._buf_preedit = True
                                    self._last_key_ts = now
                                    self._last_space_ts = 0.0
                                    if not self._buf and not self._locked_prefix:
                                        self._buf_preedit = False
                                        self.ev_queue.put(("HIDE", 0))
                                    elif is_pe or _should_show_live_popup(self._buf, self._fg_kind):
                                        self.ev_queue.put(("BUF_CHANGED", self._fg_hwnd))
                                    else:
                                        self.ev_queue.put(("HIDE", 0))
                                    if is_pe:
                                        return _swallow()
                                else:
                                    # Backspace past empty buffer -> trim 1 char from rolling context
                                    prev_c = self._hwnd_ctx.get(self._fg_hwnd, "")
                                    if prev_c:
                                        self._hwnd_ctx[self._fg_hwnd] = prev_c[:-1]
                            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                        caps_on = bool(user32.GetKeyState(VK_CAPITAL) & 1)
                        ch = _vk_to_char(vk, shift_down, caps_on)
                        if ch is not None:
                            with self.buf_lock:
                                was_empty = (len(self._buf) == 0)
                                # Google Pinyin rule: CapsLock ON on empty buffer -> bypass Chinese preedit for uppercase English!
                                if was_empty and caps_on and (0x41 <= vk <= 0x5A):
                                    return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

                                start_pe = use_preedit and was_empty and (0x41 <= vk <= 0x5A)
                                continue_pe = (not was_empty) and self._buf_preedit

                                # Smart Google Pinyin Chinese punctuation on active preedit (`nihao,` -> `你好，`, `nihao!` -> `你好！`)
                                if (
                                    continue_pe
                                    and self.smart_zh_punct
                                    and ch in _SMART_ZH_PUNCT_MAP
                                    and not (self.enable_v_mode and self._buf.startswith("v") and (len(self._buf) == 1 or self._buf[1].isdigit() or self._buf[1] == "("))
                                ):
                                    b_low = self._buf.strip().lower()
                                    is_url_or_num = (
                                        any(c in b_low for c in ("/", "\\", "@", "://"))
                                        or (ch == ":" and b_low in _COLON_PROTOCOL_PREFIXES)
                                        or (ch == "." and (b_low.startswith("www") or "." in b_low or b_low[-1].isdigit()))
                                    )
                                    if not is_url_or_num:
                                        self.ev_queue.put(("COMMIT_PUNCT", ch))
                                        return _swallow()

                                if start_pe or continue_pe:
                                    if len(self._buf) >= 90:
                                        # Gracefully auto-commit full buffer instead of silently wiping user's sentence!
                                        self.ev_queue.put(("COMMIT_CUR_AND_APPEND", (ch, self._fg_hwnd)))
                                        return _swallow()
                                    self._buf += ch
                                    self._buf_preedit = True
                                    self._buf_hwnd = self._fg_hwnd
                                    self._buf_app = self._fg_exe
                                    self._buf_app_kind = self._fg_kind
                                    self._last_key_ts = now
                                    self._last_space_ts = 0.0
                                    self.ev_queue.put(("BUF_CHANGED", self._fg_hwnd))
                                    return _swallow()
                                elif was_empty and not (0x41 <= vk <= 0x5A):
                                    show_now = False
                                else:
                                    if len(self._buf) >= 90:
                                        self._buf = self._buf[-40:]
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

            self._register_fallback_hk()
            # Register global Ctrl+Alt+G (id=2) with MOD_NOREPEAT so holding keys doesn't rapid-toggle!
            user32.RegisterHotKey(None, 2, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("G"))
            msg = wintypes.MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY and msg.wParam == 1 and self.enabled:
                    self.ev_queue.put(("ALTQ_FALLBACK", 0))
                elif msg.message == WM_HOTKEY and msg.wParam == 2:
                    self.ev_queue.put(("TOGGLE_GAME_MODE", 0))
                elif msg.message == WM_APP_REBIND_HOTKEY:
                    self._register_fallback_hk()
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
            user32.UnregisterHotKey(None, 1)
            user32.UnregisterHotKey(None, 2)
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

    # ---------- Native Windows Bottom-Right System Tray Icon ----------
    def _locate_asset(self, filename: str) -> Optional[Path]:
        for p in (
            APP_DIR / "assets" / filename,
            APP_DIR / "_internal" / "assets" / filename,
            Path(__file__).resolve().parent.parent / "assets" / filename,
        ):
            if p.exists():
                return p
        return None

    def _tray_tooltip_text(self) -> str:
        if self.game_override_mode:
            return f"流韵输入法 · FluxIME {self._ver_tag} [游戏无注入模式]"
        if not self.enabled:
            return f"流韵输入法 · FluxIME {self._ver_tag} [已暂停]"
        return f"流韵输入法 · FluxIME {self._ver_tag}（单击打开主窗口 / 右键菜单）"

    def _sync_tray_state(self):
        if self._tray is not None:
            self._tray.update_state(
                tooltip=self._tray_tooltip_text(),
                enabled=self.enabled,
                game_mode=self.game_override_mode,
            )

    def _build_system_tray(self):
        try:
            tray = WindowsTrayIcon(
                tooltip=self._tray_tooltip_text(),
                icon_path=self._locate_asset("fluxime.ico"),
                icon_game_path=self._locate_asset("fluxime_game.ico"),
                icon_paused_path=self._locate_asset("fluxime_paused.ico"),
                on_restore=lambda: self.ev_queue.put(("TRAY_RESTORE", None)),
                on_toggle_game=lambda: self.ev_queue.put(("TOGGLE_GAME_MODE", None)),
                on_toggle_enabled=lambda: self.ev_queue.put(("TRAY_TOGGLE_ENABLED", None)),
                on_open_dict=lambda: self.ev_queue.put(("TRAY_OPEN_DICT", None)),
                on_quit=lambda: self.ev_queue.put(("TRAY_QUIT", None)),
            )
            if tray.start():
                self._tray = tray
                self._sync_tray_state()
        except Exception as e:
            self._log(f"TRAY_INIT_ERR: {e}")

    def _toggle_game_mode(self):
        self.game_override_mode = not self.game_override_mode
        self._game_chat_open = False
        self._game_open_vk = 0
        with self.buf_lock:
            self._reset_buffer_locked(notify_hide=False)
        self._hide_card()
        if self.game_override_mode:
            # Switch active window to native US English (0x0409) so Weasel/native IME sleeps cleanly during gaming!
            try:
                fg = user32.GetForegroundWindow()
                if fg:
                    user32.PostMessageW(fg, 0x0050, 0, 0x00000409)
            except Exception:
                pass
            if hasattr(self, "btn_game_mode"):
                self.btn_game_mode.config(text="🎮 游戏无注入模式：已开启 (按 Ctrl+Alt+G 退出)", bg="#FDE293", fg="#8A4B00")
        else:
            if hasattr(self, "btn_game_mode"):
                self.btn_game_mode.config(text="🎮 一键游戏无注入模式 (Ctrl+Alt+G)", bg="#FEF7E0", fg="#B06000")
        self._sync_tray_state()
        self._log(f"GAME_OVERRIDE_MODE={self.game_override_mode}")

    def _toggle_enabled_from_tray(self):
        new_val = not self.enabled
        self.var_enabled.set(new_val)
        self.settings.set_many({"enabled": new_val})
        self._apply_settings_to_runtime()
        self._sync_tray_state()

    def _on_root_unmap(self, event=None):
        if self._quitting or self._is_hidden_to_tray:
            return
        try:
            if event is not None and event.widget is self.root and self.root.state() == "iconic":
                self._hide_to_tray()
        except Exception:
            pass

    def _hide_to_tray(self):
        if self._quitting:
            return
        if self._tray is None:
            # Fallback to normal taskbar minimize if tray icon failed to register
            try:
                self.root.iconify()
            except Exception:
                pass
            return
        self._is_hidden_to_tray = True
        try:
            self.root.withdraw()
            if not self._tray_balloon_shown:
                self._tray_balloon_shown = True
                self._tray.show_balloon(
                    "流韵输入法 · FluxIME 已在后台运行",
                    "已隐藏到任务栏右下角托盘图标，单击可恢复主窗口，右键可切换游戏模式或退出。",
                )
        except Exception:
            pass

    def _restore_from_tray(self):
        self._is_hidden_to_tray = False
        try:
            self.root.deiconify()
            self.root.state("normal")
            self.root.lift()
            self.root.focus_force()
        except Exception:
            pass

    def _on_close(self):
        self._quitting = True
        self._hide_card()
        with self._worker_cond:
            self._worker_stop = True
            self._worker_slot = None
            self._worker_cond.notify_all()
        if self._bridge_srv is not None:
            try:
                self._bridge_srv.stop()
            except Exception:
                pass
            self._bridge_srv = None
        if self._rime_engine is not None:
            try:
                self._rime_engine.close()
            except Exception:
                pass
            self._rime_engine = None
        if self._tray is not None:
            try:
                self._tray.stop()
            except Exception:
                pass
            self._tray = None
        try:
            self.user_freq.flush()
        except Exception:
            pass
        self._cleanup_hook()
        if self._hook_tid:
            try:
                user32.PostThreadMessageW(self._hook_tid, 0x0012, 0, 0)
            except Exception:
                pass
        self.root.destroy()

    # ---------- Main-thread event loop & multi-page candidate engine ----------
    def _poll_events(self):
        try:
            while True:
                try:
                    ev, arg = self.ev_queue.get_nowait()
                except queue.Empty:
                    break
                try:
                    if ev == "ENGINE_READY":
                        ms = float(arg)
                        if (not self.bridge_only_mode) and (not self._hook_ok):
                            self._start_hook_thread()
                        self._log(f"ENGINE_READY ms={ms:.0f} bridge_only={self.bridge_only_mode}")
                        uer_tag = (
                            "+C++原生单脑GGUF"
                            if (self.engine is not None and getattr(self.engine, "is_v13_gguf", False))
                            else (
                                "+UER-102M语义重排"
                                if (self.engine is not None and getattr(self.engine, "uer_reranker", None) is not None)
                                else ""
                            )
                        )
                        rime_tag = "+Rime词图" if self._rime_engine is not None else "纯神经"
                        br_tag = "+TSF原生壳纯后端" if self.bridge_only_mode else ("+TSF/管道桥接" if self._bridge_srv is not None else "")
                        self.lbl_state.config(
                            text=f"✅ 流韵 FluxIME {self._ver_tag} ({rime_tag}{uer_tag}{br_tag}) 就绪 ({ms:.0f}ms | 0MB显存)", fg=PILL_AI
                        )
                    elif ev == "ENGINE_ERROR":
                        self.lbl_state.config(text=f"❌ 引擎加载失败：{arg}", fg="#C5221F")
                    elif ev == "LIVE_RESULT":
                        seq, core, choices, route, ms, fg_hwnd, scored_cands = arg
                        self._on_live_result(seq, core, choices, route, ms, fg_hwnd, scored_cands)
                    elif ev == "REFINE_RESULT":
                        seq, core, reranked_top = arg
                        self._on_refine_result(seq, core, reranked_top)
                    elif ev == "BUF_CHANGED":
                        self._schedule_live_predict(int(arg))
                    elif ev == "HIDE":
                        self._hide_card()
                    elif ev == "CYCLE":
                        self._cycle_selection(int(arg))
                    elif ev == "PAGE":
                        self._turn_page(int(arg))
                    elif ev == "COMMIT_CUR":
                        self._commit_live(self.selected_idx, from_single_space=False)
                    elif ev == "COMMIT_CUR_AND_APPEND":
                        next_ch, fg_h = arg
                        self._commit_live(self.selected_idx, from_single_space=False)
                        if next_ch and self.enabled:
                            with self.buf_lock:
                                self._buf = next_ch
                                self._buf_preedit = True
                                self._buf_hwnd = int(fg_h)
                                self._last_key_ts = time.monotonic()
                            self._schedule_live_predict(int(fg_h))
                    elif ev == "COMMIT_SPACE":
                        self._commit_live(self.selected_idx, from_single_space=True)
                    elif ev == "COMMIT_PUNCT":
                        self._commit_with_punct(str(arg))
                    elif ev == "COMMIT_LIVE":
                        self._commit_live(int(arg), from_single_space=False)
                    elif ev == "COMMIT_LIVE_LOCAL":
                        local_i = int(arg)
                        g_want = (self.selected_idx // PAGE_SIZE) * PAGE_SIZE + local_i
                        if g_want < len(self.all_choices):
                            self._commit_live(g_want, from_single_space=False)
                    elif ev == "WORD_PICK":
                        self._commit_word_pick(int(arg))
                    elif ev == "FORGET_CAND":
                        self._forget_candidate(int(arg))
                    elif ev == "FORGET_CAND_LOCAL":
                        local_i = int(arg)
                        g_want = (self.selected_idx // PAGE_SIZE) * PAGE_SIZE + local_i
                        if g_want < len(self.all_choices):
                            self._forget_candidate(g_want)
                    elif ev == "COMMIT_RAW":
                        self._commit_raw_english()
                    elif ev == "ALTQ_FALLBACK":
                        self._handle_altq_fallback()
                    elif ev == "TOGGLE_GAME_MODE":
                        self._toggle_game_mode()
                    elif ev == "TRAY_RESTORE":
                        self._restore_from_tray()
                    elif ev == "TRAY_TOGGLE_ENABLED":
                        self._toggle_enabled_from_tray()
                    elif ev == "TRAY_OPEN_DICT":
                        self._open_user_dict()
                    elif ev == "TRAY_QUIT":
                        self._on_close()
                        return
                except Exception as ev_exc:
                    self._log(f"EVENT_ERR ev={ev} err={ev_exc}")
        finally:
            if (not self._quitting) and self.root.winfo_exists():
                self.root.after(12, self._poll_events)

    def _cancel_refine_timer(self):
        if self._refine_job is not None:
            try:
                self.root.after_cancel(self._refine_job)
            except Exception:
                pass
            self._refine_job = None

    def _schedule_live_predict(self, fg_hwnd: int):
        if self.engine is None:
            return
        self._cancel_refine_timer()
        with self.buf_lock:
            raw_now = self._buf
            is_pe = self._buf_preedit
        if is_pe and raw_now:
            self.cur_core = raw_now
            s1 = raw_now.strip()
            if len(s1) == 1:
                single_syl_map = {
                    "a": ["a", "啊", "阿", "吖", "嗄", "呵", "腌"],
                    "e": ["e", "额", "俄", "恶", "饿", "鹅", "哦"],
                    "o": ["o", "哦", "噢", "喔"],
                }
                self.all_choices = single_syl_map.get(s1, [s1])
                self._pred_for_buf = s1
                self.selected_idx = 0
                self.cur_route = "L0_EN_LOCK"
                self._render_canvas_card(fg_hwnd)
                return
            elif self.popup_visible:
                self._redraw_canvas()
        if self._debounce_job is not None:
            try:
                self.root.after_cancel(self._debounce_job)
            except Exception:
                pass
        self._debounce_job = self.root.after(35, lambda: self._run_live_predict(fg_hwnd))

    def _predict_worker_loop(self):
        """Single persistent background worker with latest-slot preemption (0 thread sprawl!)."""
        while True:
            with self._worker_cond:
                while self._worker_slot is None and not self._worker_stop:
                    self._worker_cond.wait()
                if self._worker_stop:
                    return
                job = self._worker_slot
                self._worker_slot = None
            try:
                kind = job[0]
                if kind == "PREDICT":
                    _, seq, core, fg_hwnd = job
                    if seq != self._pred_seq:
                        continue
                    choices, route, ms, scored_cands = self._compute_candidates(
                        core,
                        cancel_fn=lambda s=seq: s != self._pred_seq,
                        rerank=False,
                    )
                    if route != "CANCELLED" and seq == self._pred_seq:
                        self.ev_queue.put(("LIVE_RESULT", (seq, core, choices, route, ms, fg_hwnd, scored_cands)))
                elif kind == "REFINE":
                    _, seq, core, scored_cands, refine_ctx = job
                    if seq != self._pred_seq or self.engine is None:
                        continue
                    fused = self.engine.rerank_pure_zh(
                        refine_ctx,
                        scored_cands,
                        cancel_fn=lambda s=seq: s != self._pred_seq,
                    )
                    if fused and seq == self._pred_seq:
                        top_list = [t for t, _ in fused if t]
                        if top_list:
                            self.ev_queue.put(("REFINE_RESULT", (seq, core, top_list)))
            except Exception as exc:
                self._log(f"WORKER_ERR {exc}")

    def _commit_word_pick(self, char_pos: int):
        """`[` (char_pos=0) commits first CJK char, `]` (char_pos=-1) commits last CJK char directly (no user_freq pollution)."""
        if not self.popup_visible or not self.all_choices or self.busy:
            return
        idx = max(0, min(self.selected_idx, len(self.all_choices) - 1))
        word = self.all_choices[idx]
        cjk_chars = [ch for ch in word if "\u4e00" <= ch <= "\u9fff"]
        if len(cjk_chars) < 2:
            return
        picked_ch = cjk_chars[0] if char_pos == 0 else cjk_chars[-1]
        with self.buf_lock:
            raw = self._buf
            was_preedit = self._buf_preedit
            locked_prefix = self._locked_prefix
            target_hwnd = self._buf_hwnd
            app = self._buf_app
            self._reset_buffer_locked(notify_hide=False)
        self.busy = True
        try:
            self._hide_card()
            final_txt = locked_prefix + picked_ch
            if not was_preedit and raw:
                _send_backspaces(len(raw))
                time.sleep(0.025)
            self._commit_text_win32(final_txt, target_hwnd)
            self.lbl_last.config(text=f"[{app or 'app'} · 以词定字] {word} → {picked_ch}")
        finally:
            self.busy = False

    def _commit_with_punct(self, ascii_punct: str):
        """Google Pinyin smart punctuation: commit Chinese + full-width punct (`，。？！；：`),
        or keep ASCII punct inside `_buf` when typing pure English / code / filenames (`main.py`)."""
        if self.busy:
            return
        with self.buf_lock:
            raw = self._buf
            fg_hwnd = self._buf_hwnd
        core = raw.strip()
        if not core:
            self._commit_text_win32(ascii_punct, fg_hwnd)
            return
        # Ensure we have up-to-date prediction for `core` before deciding CJK vs English
        if self._pred_for_buf != core or not self.all_choices:
            if self.engine is not None:
                choices, route, ms, _ = self._compute_candidates(core, rerank=False)
                self.all_choices = choices
                self.cur_route = route
                self.cur_ms = ms
                self._pred_for_buf = core
        sel_idx = max(0, min(self.selected_idx, len(self.all_choices) - 1)) if self.all_choices else 0
        sel_txt = self.all_choices[sel_idx] if self.all_choices else core
        if self.cur_route != "L0_EN_LOCK" and has_cjk(sel_txt):
            zh_punct = _SMART_ZH_PUNCT_MAP.get(ascii_punct, ascii_punct)
            self._commit_live(sel_idx, from_single_space=False, punct_suffix=zh_punct)
        else:
            # Pure English / code token (`main.py`, `hello,`): append ASCII punct to buffer cleanly!
            with self.buf_lock:
                self._buf += ascii_punct
                self._last_key_ts = time.monotonic()
            self._schedule_live_predict(fg_hwnd)

    def _forget_candidate(self, choice_idx: int):
        """Ctrl+1..5: remove a mislearned word from user_freq.json and immediately refresh popup."""
        if not self.popup_visible or not self.all_choices or choice_idx >= len(self.all_choices):
            return
        word = self.all_choices[choice_idx]
        core = self.cur_core.strip()
        removed = self.user_freq.forget(
            core, word, domain_lexicon=getattr(self.engine, "domain_lexicon", None)
        )
        if removed:
            self.lbl_last.config(text=f"[已忘记错词] {core} ✕ {word}")
            fg = self._buf_hwnd or int(user32.GetForegroundWindow() or 0)
            self._run_live_predict(fg)
        else:
            self.lbl_last.config(text=f"[提示] '{word}' 不在个人高频记忆中")

    def _compute_candidates(
        self, core: str, cancel_fn=None, rerank: bool = False
    ) -> Tuple[List[str], str, float, List[Tuple[str, float]]]:
        # 0. WeChat/Google `v` mode (`v128*64`, `v1234`, `vrq`, `vsj`, `vxq`) — strictly bypassed in CAD & Games!
        if self._buf_app_kind == "normal":
            v_cands = expand_v_and_shortcuts(
                core,
                enable_v_mode=self.enable_v_mode,
                enable_date_shortcuts=self.enable_date_shortcuts,
            )
            if v_cands:
                out_v = list(v_cands)
                if core not in out_v:
                    out_v.append(core)
                return out_v, "L1_V_SHORTCUT", 0.1, []

        # Optional Double Pinyin front-end conversion (default "none" = full pinyin -> zero impact!)
        query_core = core
        if self._buf_app_kind == "normal" and self.double_pinyin != "none":
            sp_full = decode_double_pinyin_to_full(core, self.double_pinyin, VALID_PINYIN)
            if sp_full:
                query_core = sp_full

        n = len(query_core)
        if getattr(self.engine, "is_v9", False):
            # Snappy live beam: 5 for short/medium words, 6 for long sentences (fast incremental KV-cache!)
            beam = 5 if n <= 14 else 6
        else:
            beam = 6 if n <= 12 else 4
        with self.buf_lock:
            ctx_str = (self._hwnd_ctx.get(self._buf_hwnd, "") + self._locked_prefix)[-24:]
        res = run_with_span_shield(
            self.engine, query_core, context=ctx_str, beam_size=beam, use_cache=True, cancel_fn=cancel_fn, rerank=rerank
        )
        if res.get("cancelled"):
            return [], "CANCELLED", float(res.get("latency_ms", 0.0)), []
        route = str(res.get("route", "L2_SLM_MIX"))
        ms = float(res.get("latency_ms", 0.0))
        raw_cands = list(res.get("candidates", [core]))
        scored_cands: List[Tuple[str, float]] = list(res.get("scored_cands") or [])

        if route in ("L0_EN_LOCK", "L0_EN_PREFIX", "L0_EN_TYPO"):
            cands = raw_cands
        else:
            cands = []
            seen = set()
            for c in raw_cands:
                p = self.user_dict.apply(
                    restore_cli_flag_spacing(clean_cjk_stray_spaces(normalize_mixed_proper_nouns(str(c), core)), core),
                    core,
                )
                if p and p not in seen:
                    seen.add(p)
                    cands.append(p)
            cands = cands or [core]

        top1 = cands[0]
        full_en, word_en = self.en_pred.suggest_for_input(core, top1, limit=5)

        # Standalone non-pinyin English prefix fast promotion (e.g. `pyth` -> `1.pyth 2.Python`, `starb` -> `1.starb 2.Starbucks`,
        # `hel` -> `1.hel 2.help 3.held 4.hello`, `engl` -> `1.engl 2.english`) without hurting Chinese typos (`jintain`) or jianpin (`wsm`)!
        core_s = core.strip()
        if (
            word_en
            and route not in ("L0_EN_LOCK", "L0_EN_TYPO", "L1_JIANPIN_IDIOM_POETRY", "L2_V12_BILINGUAL_DAG", "L2_V13_BILINGUAL_DAG", "L2_V11_CHARLM_GLUED_EN_PREFIX", "L2_V11_CHARLM_GLUED_MIX")
            and " " not in core_s
            and core_s.isascii()
            and core_s.isalpha()
            and len(core_s) >= 3
            and (not can_segment_pinyin(core_s.lower()))
        ):
            merged = [core_s]
            seen2 = {core_s}
            for x in (word_en[:4] + cands):
                if x and x not in seen2:
                    seen2.add(x)
                    merged.append(x)
        else:
            merged = [top1]
            seen2 = {top1}
            for x in (full_en + word_en[:3] + cands[1:]):
                if x and x not in seen2:
                    seen2.add(x)
                    merged.append(x)

        # Full multi-page dictionary homophone & single-character recall (up to 105 candidates!)
        core_clean = core.strip()
        if (
            self._rime_engine is not None
            and route not in ("L0_EN_PREFIX", "L0_EN_TYPO", "L2_V12_BILINGUAL_DAG", "L2_V13_BILINGUAL_DAG", "L2_V11_CHARLM_GLUED_EN_PREFIX", "L2_V11_CHARLM_GLUED_MIX")
            and core_clean
            and core_clean.isascii()
            and core_clean.islower()
            and len(core_clean) <= 28
            and all(("a" <= ch <= "z") or ch in ("'", " ") for ch in core_clean)
        ):
            try:
                should_append_rime = (route != "L0_EN_LOCK") or (len(core_clean) <= 6 and " " not in core_clean)
                if should_append_rime:
                    if hasattr(self._rime_engine, "decode_pinyin_all"):
                        rime_all, _ = self._rime_engine.decode_pinyin_all(core_clean, limit=105)
                    else:
                        rime_all, _ = self._rime_engine.decode_pinyin(core_clean, top_k=30)
                    syls_c = _segment_pinyin_syllables(core_clean)

                    if len(syls_c) == 1 and hasattr(self._rime_engine, "decode_pinyin_all"):
                        exact_singles = [rc for rc in rime_all if rc and len(rc) == 1]
                        exact_set = set(exact_singles)
                        clean_1: List[str] = []
                        seen_1 = set()
                        if route == "L0_EN_LOCK" and top1 and not has_cjk(top1):
                            clean_1.append(top1)
                            seen_1.add(top1)
                        elif top1 in exact_set:
                            clean_1.append(top1)
                            seen_1.add(top1)
                        for ch in exact_singles:
                            if ch not in seen_1:
                                seen_1.add(ch)
                                clean_1.append(ch)
                        for en_w in (full_en + word_en[:2]):
                            if en_w and en_w not in seen_1:
                                seen_1.add(en_w)
                                clean_1.append(en_w)
                        if core_clean not in seen_1:
                            clean_1.append(core_clean)
                        merged = clean_1

                    elif len(syls_c) == 2 and route != "L0_EN_LOCK" and hasattr(self._rime_engine, "decode_pinyin_all"):
                        all_2segs = _enumerate_pinyin_segmentations(core_clean, max_syls=2) or [syls_c]
                        valid_pairs: List[Tuple[set, set]] = []
                        s1_chars_primary: List[str] = []
                        for si, seg2 in enumerate(all_2segs):
                            c1, _ = self._rime_engine.decode_pinyin_all(seg2[0], limit=70)
                            c2, _ = self._rime_engine.decode_pinyin_all(seg2[1], limit=70)
                            if si == 0:
                                s1_chars_primary = c1
                            valid_pairs.append(({c for c in c1 if len(c) == 1}, {c for c in c2 if len(c) == 1}))

                        def _is_valid_2syl(w: str) -> bool:
                            return len(w) == 2 and any((w[0] in a) and (w[1] in b) for a, b in valid_pairs)

                        rime_2char = [rc for rc in rime_all if rc and _is_valid_2syl(rc)]

                        wr = getattr(self.engine, "word_ranker", None)
                        wf_2 = wr.lookup_multi(all_2segs, limit=12) if wr is not None else []
                        wf_2_high = [w for w, wt in wf_2 if wt >= 100]
                        wf_2_low = [w for w, wt in wf_2 if wt < 100]
                        neural_top1 = next((nc for nc in cands if nc and _is_valid_2syl(nc)), None)

                        clean_2: List[str] = []
                        seen_2 = set()
                        # Tier 1: High-frequency verified dictionary words (Wanxiang CC-BY-4.0 + THUOCL: `三个`, `够好`, `候选`, `没事`, `优化`, `攻略`)
                        for w in wf_2_high:
                            if w not in seen_2:
                                seen_2.add(w)
                                clean_2.append(w)
                        # Tier 2: At most ONE neural Top-1 novel compositional word (`zuka`->`租卡`), ZERO neural #2..#5 junk!
                        if neural_top1 and neural_top1 not in seen_2:
                            seen_2.add(neural_top1)
                            clean_2.append(neural_top1)
                        # Tier 3: Remaining lower-freq dictionary words + exact-pronunciation Rime 2-char words
                        for w in wf_2_low + rime_2char[:14]:
                            if w not in seen_2:
                                seen_2.add(w)
                                clean_2.append(w)
                        # Tier 4: First-syllable 70 single characters for flexible composition
                        for fc in s1_chars_primary[:70]:
                            if fc and len(fc) == 1 and fc not in seen_2:
                                seen_2.add(fc)
                                clean_2.append(fc)
                        for rw in rime_2char[14:]:
                            if rw not in seen_2:
                                seen_2.add(rw)
                                clean_2.append(rw)
                        for en_w in (full_en + word_en[:2]):
                            if en_w and en_w not in seen_2:
                                seen_2.add(en_w)
                                clean_2.append(en_w)
                        if core_clean not in seen_2:
                            clean_2.append(core_clean)
                        merged = clean_2

                    else:
                        # For 3-4 syllable pure-Chinese standalone words (`houxuanci`->`候选词`, `youxianji`->`优先级`,
                        # `shurufa`->`输入法`, `xingjiabi`->`性价比`), promote verified exact-syllable dictionary words to head!
                        wr = getattr(self.engine, "word_ranker", None)
                        if (
                            wr is not None
                            and len(syls_c) in (3, 4)
                            and route not in ("L0_EN_LOCK", "L1_JIANPIN_IDIOM_POETRY", "L2_V12_PARTIAL_JP", "L2_V12_FUZZY_DAG", "L2_V13_PARTIAL_JP", "L2_V13_FUZZY_DAG")
                        ):
                            all_34segs = _enumerate_pinyin_segmentations(core_clean, max_syls=4) or [syls_c]
                            wf_34 = wr.lookup_multi(all_34segs, limit=6)
                            if wf_34:
                                promoted = [w for w, _ in wf_34]
                                new_m: List[str] = []
                                seen_p = set()
                                for w in promoted + merged:
                                    if w and w not in seen_p:
                                        seen_p.add(w)
                                        new_m.append(w)
                                merged = new_m
                                seen2 = seen_p
                                # Prevent async Stage-2 UER from demoting an exact verified dictionary term (e.g. `优先级`, `候选词`)
                                scored_cands = []
                        for rc in rime_all:
                            if rc and rc not in seen2:
                                seen2.add(rc)
                                merged.append(rc)
                        if len(syls_c) >= 2 and hasattr(self._rime_engine, "decode_pinyin_all"):
                            first_chars, _ = self._rime_engine.decode_pinyin_all(syls_c[0], limit=70)
                            for fc in first_chars:
                                if fc and len(fc) == 1 and fc not in seen2:
                                    seen2.add(fc)
                                    merged.append(fc)
            except Exception:
                pass

        merged = self.user_freq.rerank(core, merged)[:105]
        if self.enable_emoji and self._buf_app_kind == "normal" and route != "L0_EN_LOCK" and merged:
            emos = suggest_emojis(core, merged[0], limit=2)
            if emos:
                ins_at = min(len(merged), PAGE_SIZE)
                for e_ch in reversed(emos):
                    if e_ch not in merged:
                        merged.insert(ins_at, e_ch)
        return merged[:105], route, ms, scored_cands

    def _run_live_predict(self, fg_hwnd: int):
        self._debounce_job = None
        self._cancel_refine_timer()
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
        with self._worker_cond:
            self._worker_slot = ("PREDICT", seq, core, fg_hwnd)
            self._worker_cond.notify()

    def _on_live_result(
        self,
        seq: int,
        core: str,
        choices: List[str],
        route: str,
        ms: float,
        fg_hwnd: int,
        scored_cands: List[Tuple[str, float]],
    ):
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
        self.hover_action = ("", -1)
        self.cur_route = route
        self.cur_ms = ms
        self._render_canvas_card(fg_hwnd)

        # Two-Stage Async UER-102M Refine: after 130ms typing pause, silently rerank 3+ char pure-ZH beams!
        self._cancel_refine_timer()
        if (
            self.engine is not None
            and getattr(self.engine, "uer_reranker", None) is not None
            and scored_cands
            and len(scored_cands) >= 2
            and len(scored_cands[0][0]) >= 3
        ):
            self._pending_refine_scored = scored_cands
            self._refine_job = self.root.after(130, lambda s=seq, c=core, sc=scored_cands: self._trigger_stage2_refine(s, c, sc))

    def _trigger_stage2_refine(self, seq: int, core: str, scored_cands: List[Tuple[str, float]]):
        self._refine_job = None
        if seq != self._pred_seq or self.busy or not self.popup_visible or self.selected_idx != 0:
            return
        with self.buf_lock:
            refine_ctx = (self._hwnd_ctx.get(self._buf_hwnd, "") + self._locked_prefix)[-24:]
        with self._worker_cond:
            if self._worker_slot is None:
                self._worker_slot = ("REFINE", seq, core, scored_cands, refine_ctx)
                self._worker_cond.notify()

    def _on_refine_result(self, seq: int, core: str, reranked_top: List[str]):
        if seq != self._pred_seq or self.busy or not self.popup_visible or self.selected_idx != 0:
            return
        with self.buf_lock:
            if self._buf.strip() != core:
                return
        if not reranked_top or not self.all_choices:
            return
        # Respect user_freq top pick if user explicitly learned a custom override for this exact pinyin
        new_head = [self.user_dict.apply(clean_cjk_stray_spaces(t), core) for t in reranked_top if t]
        merged_ref: List[str] = []
        seen = set()
        for t in new_head + self.all_choices:
            if t and t not in seen:
                seen.add(t)
                merged_ref.append(t)
        merged_ref = self.user_freq.rerank(core, merged_ref)[:105]
        if merged_ref != self.all_choices:
            self.all_choices = merged_ref
            self.cur_route = "L2_V12_UER_TRI_DAG"
            self._render_canvas_card(self._buf_hwnd)

    def _cycle_selection(self, delta: int):
        if not self.popup_visible or not self.all_choices:
            return
        old_p = self.selected_idx // PAGE_SIZE
        self.selected_idx = (self.selected_idx + delta) % len(self.all_choices)
        new_p = self.selected_idx // PAGE_SIZE
        if new_p != old_p:
            self._render_canvas_card(self._buf_hwnd)
        else:
            self._redraw_canvas()

    def _hide_card(self):
        self.popup_visible = False
        self.hover_action = ("", -1)
        self._last_popup_rect = None
        self._session_w = 320
        self._cancel_refine_timer()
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

    # ---------- Atomic SendInput(KEYEVENTF_UNICODE) Commit (~1ms, ZERO clipboard wipe!) ----------
    def _commit_text_win32(self, text: str, target_hwnd: int):
        if not text:
            return
        cur_hwnd = int(user32.GetForegroundWindow() or 0)
        if target_hwnd and cur_hwnd != target_hwnd:
            try:
                user32.SetForegroundWindow(target_hwnd)
                time.sleep(0.015)
            except Exception:
                pass
        # Primary path (~99.9% of all commits): atomic SendInput(KEYEVENTF_UNICODE) — ~1ms, NEVER touches clipboard!
        if len(text) <= 120 and "\n" not in text and "\r" not in text:
            if _send_unicode_text(text):
                return
        # Safe clipboard fallback ONLY for very long/multi-line strings or if SendInput fails
        self._paste_via_clipboard_safe(text)

    def _paste_via_clipboard_safe(self, text: str):
        saved = _win32_get_clip()
        if not _win32_set_clip(text):
            # Abort cleanly instead of Ctrl+V pasting user's stale clipboard!
            self._log("CLIP_SET_FAILED_ABORT")
            return
        seq_after = int(user32.GetClipboardSequenceNumber())
        time.sleep(0.010)
        _key_combo([VK_CONTROL, VK_V])
        if saved is not None and self.root.winfo_exists():
            def _deferred_restore(old_txt=saved, expected_seq=seq_after):
                try:
                    if int(user32.GetClipboardSequenceNumber()) == expected_seq:
                        _win32_set_clip(old_txt)
                except Exception:
                    pass
            self.root.after(180, _deferred_restore)

    def _commit_raw_english(self):
        if self.busy:
            return
        with self.buf_lock:
            raw = self._buf
            locked_p = self._locked_prefix
            target_hwnd = self._buf_hwnd
            app = self._buf_app
            self._reset_buffer_locked(notify_hide=False)
        full_raw = locked_p + raw
        if not full_raw:
            self._hide_card()
            return
        self.busy = True
        try:
            self._hide_card()
            self._commit_text_win32(full_raw, target_hwnd)
            with self.buf_lock:
                self._hwnd_ctx[target_hwnd] = (self._hwnd_ctx.get(target_hwnd, "") + full_raw)[-24:]
            self.lbl_last.config(text=f"[{app or 'app'} · 原文上屏] {full_raw}")
        finally:
            self.busy = False

    def _commit_live(self, idx_zero: int, from_single_space: bool = False, punct_suffix: str = ""):
        if self.busy or self.engine is None:
            return
        with self.buf_lock:
            raw = self._buf
            was_preedit = self._buf_preedit
            target_hwnd = self._buf_hwnd
            app = self._buf_app

        core = raw.strip()
        if not core:
            with self.buf_lock:
                self._reset_buffer_locked(notify_hide=False)
            self._hide_card()
            return

        self.busy = True
        try:
            if self._pred_for_buf != core or not self.all_choices:
                choices, route, ms, _ = self._compute_candidates(core, rerank=False)
                self.all_choices = choices
                self.cur_route = route
                self.cur_ms = ms
                self._pred_for_buf = core

            if not (0 <= idx_zero < len(self.all_choices)):
                idx_zero = 0
            chosen = self.all_choices[idx_zero]

            # ---- Prefix-Commit Partial Word Composition (e.g. `zhiyi` -> pick `知` -> keep `yi` -> pick `意` -> `知意` + auto-learn!) ----
            if (
                (not punct_suffix)
                and was_preedit
                and chosen
                and _RE_PURE_HANZI_SEG.match(chosen)
                and core.isascii()
                and core.islower()
            ):
                split_res = _consume_pinyin_prefix(core, len(chosen))
                if split_res is not None:
                    consumed_py, rem_py = split_res
                    with self.buf_lock:
                        self._locked_src_parts.append((consumed_py, chosen))
                        self._locked_prefix = "".join(zh for _, zh in self._locked_src_parts)
                        self._buf = rem_py
                        self._buf_preedit = True
                        self._last_key_ts = time.monotonic()
                        self._last_space_ts = 0.0
                    self.selected_idx = 0
                    self.hover_action = ("", -1)
                    self._pred_for_buf = ""
                    self.cur_core = rem_py
                    self.busy = False
                    self._run_live_predict(target_hwnd)
                    return

            # ---- Final commit ----
            with self.buf_lock:
                locked_parts = list(self._locked_src_parts)
                locked_prefix = self._locked_prefix
                self._reset_buffer_locked(notify_hide=False)

            self._hide_card()
            lead_sp = raw[: len(raw) - len(raw.lstrip(" "))] if not locked_prefix else ""
            full_chosen = locked_prefix + chosen
            full_src = "".join(p for p, _ in locked_parts) + core
            trail_en_sp = " " if (from_single_space and (not punct_suffix) and (not has_cjk(full_chosen))) else ""
            final_txt = lead_sp + full_chosen + punct_suffix + trail_en_sp

            # 1-Shot Span-Level Self-Learning:
            # Whenever user picks a non-#1 candidate (e.g. Slot #2 `AI短剧`), composes a partial word,
            # OR pins an inline English span with backtick (``wohenaikan`ai`duanju``), extract minimal changed
            # spans (`aiduanju -> AI短剧`) and inject into BOTH `user_freq.json` AND live WFST `domain_lexicon`!
            top1_cand = self.all_choices[0] if self.all_choices else ""
            has_bt_pin = ("`" in full_src)
            if len(full_src.replace("`", "")) >= 2 and full_chosen != full_src.replace("`", "") and (
                idx_zero > 0 or bool(locked_parts) or has_bt_pin
            ):
                self.user_freq.record_choice_with_diff(
                    full_src,
                    full_chosen,
                    top1=(locked_prefix + top1_cand) if top1_cand else "",
                    domain_lexicon=getattr(self.engine, "domain_lexicon", None),
                )
            if self.engine is not None and getattr(self.engine, "charlm_decoder", None) is not None:
                try:
                    self.engine.charlm_decoder.reset_incremental_cache()
                except Exception:
                    pass

            if not was_preedit:
                cur_hwnd = int(user32.GetForegroundWindow() or 0)
                if target_hwnd and cur_hwnd != target_hwnd:
                    try:
                        user32.SetForegroundWindow(target_hwnd)
                        time.sleep(0.02)
                    except Exception:
                        pass
                time.sleep(0.015)
                _send_backspaces(len(raw))
                time.sleep(0.025)
            self._commit_text_win32(final_txt, target_hwnd)
            with self.buf_lock:
                self._hwnd_ctx[target_hwnd] = (self._hwnd_ctx.get(target_hwnd, "") + full_chosen + punct_suffix)[-24:]
                if len(self._hwnd_ctx) > 32:
                    oldest_k = next(iter(self._hwnd_ctx))
                    if oldest_k != target_hwnd:
                        self._hwnd_ctx.pop(oldest_k, None)
            tag = "反引号直出" if has_bt_pin else ("自造词记住" if locked_parts else ("标点连打" if punct_suffix else ("单空格" if from_single_space else ("不删字" if was_preedit else "直通"))))
            self.lbl_last.config(text=f"[{app or 'app'} · {tag} · {self.cur_ms:.0f}ms] {full_src}  →  {full_chosen}{punct_suffix}")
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

            choices, _, ms, _ = self._compute_candidates(core, rerank=True)
            chosen = choices[0]
            if prefix_zh and chosen and _RE_LAST_CJK.match(chosen[0]):
                rep = prefix_zh + chosen
            elif prefix_zh:
                rep = prefix_zh + " " + chosen
            else:
                rep = chosen
            self._paste_via_clipboard_safe(rep)
            self.lbl_last.config(text=f"[{app or 'app'} · 兜底 · {ms:.0f}ms] {core}  →  {chosen}")
        finally:
            self.busy = False


def _locate_onnx_dir() -> Path:
    if "--onnx-dir" in sys.argv:
        idx = sys.argv.index("--onnx-dir")
        if idx + 1 < len(sys.argv):
            p = Path(sys.argv[idx + 1])
            if not p.is_absolute():
                p = APP_DIR / p
            if p.exists():
                return p
    # Prioritize v13.0 Single-Brain C++ GGUF (`gguf_v13_single_brain` / `gguf_v14_uer_bi_full`) when present!
    for v13_d in ("gguf_v13_single_brain", "gguf_v14_uer_bi_full"):
        p13 = APP_DIR / v13_d
        if any((p13 / fn).exists() for fn in ("uer102m_bi_q8_0.gguf", "uer102m_bi_q5_k_m.gguf", "uer102m_bi.gguf")):
            return p13
    # Next prioritize v12.3 Bilingual Tri-Engine (`onnx_v9_full_4L` + `onnx_v12_unified` + `onnx_uer_gpt2`),
    # falling back to legacy v12.1 Tri-Engine (`onnx_v11_charlm`) if `onnx_v12_unified` is absent!
    has_v12_tri = (
        (APP_DIR / "onnx_v9_full_4L" / "v9_encoder_int8.onnx").exists()
        and (APP_DIR / "onnx_v12_unified" / "v12_unified_int8.onnx").exists()
        and (APP_DIR / "onnx_uer_gpt2" / "uer_gpt2_int8.onnx").exists()
    )
    has_tri = (
        (APP_DIR / "onnx_v9_full_4L" / "v9_encoder_int8.onnx").exists()
        and (APP_DIR / "onnx_v11_charlm" / "v11_charlm_int8.onnx").exists()
        and (APP_DIR / "onnx_uer_gpt2" / "uer_gpt2_int8.onnx").exists()
    )
    if has_v12_tri or has_tri:
        return APP_DIR / "onnx_v9_full_4L"
    for d in ("onnx_v9_full_4L", "onnx_v12_unified", "onnx_v10_8L", "onnx_v9_prod", "onnx_v8_prod", "onnx_v7_prod", "onnx_v6_prod", "onnx_v5_prod"):
        p = APP_DIR / d
        if any(
            (p / fn).exists()
            for fn in (
                "v9_encoder_int8.onnx", "v9_encoder.onnx",
                "v12_unified_int8.onnx", "v12_unified_fp32.onnx",
                "model_a_encoder_int8.onnx", "model_a_encoder.onnx",
            )
        ):
            return p
    raise FileNotFoundError(f"未在 {APP_DIR} 找到 onnx_v9_full_4L / onnx_v12_unified 模型目录！")


def _locate_rime_engine():
    """Auto-detect Rime Wanxiang dictionary pack (`rime_pack/` beside EXE or dev `raw_cache/rime_lmdg/`).
    Works BOTH with the 19 MB Lite dictionary (no .gram needed!) and full Octagram packs."""
    if RimeOctagramEngine is None:
        return None
    candidates = [
        (APP_DIR / "rime_pack" / "rime.dll", APP_DIR / "rime_pack" / "wanxiang_ws"),
        (APP_DIR / "raw_cache" / "rime_lmdg" / "librime_bin" / "dist" / "lib" / "rime.dll", APP_DIR / "raw_cache" / "rime_lmdg" / "wanxiang_lite_ws"),
        (APP_DIR / "raw_cache" / "rime_lmdg" / "librime_bin" / "dist" / "lib" / "rime.dll", APP_DIR / "raw_cache" / "rime_lmdg" / "wanxiang_ws"),
    ]
    for dll, ws in candidates:
        if dll.exists() and (ws / "build" / "wanxiang.table.bin").exists():
            try:
                return RimeOctagramEngine(dll, ws, schema_id="wx_clean", min_log_level=2)
            except Exception:
                return None
    return None


def main():
    _set_below_normal()
    onnx_dir = _locate_onnx_dir()
    if "--self-test" in sys.argv:
        # Clipboard check (gracefully skipped only if Windows desktop is currently locked -> ERROR_ACCESS_DENIED)
        clip_ok = False
        old_clip = _win32_get_clip(retries=2)
        if _win32_set_clip("FluxIME_v12_1_OK", retries=2):
            assert _win32_get_clip(retries=2) == "FluxIME_v12_1_OK", "Win32 GetClipboard mismatch"
            if old_clip is not None:
                _win32_set_clip(old_clip, retries=2)
            clip_ok = True
        assert ctypes.sizeof(INPUT) in (28, 40), f"Unexpected Win32 INPUT struct size: {ctypes.sizeof(INPUT)}"

        assert _page_vk_pair("minus_equal") == (VK_OEM_MINUS, VK_OEM_PLUS)
        assert _page_vk_pair("comma_period") == (VK_OEM_COMMA, VK_OEM_PERIOD)
        assert _page_vk_pair("bracket") == (VK_OEM_4, VK_OEM_6)
        assert not _should_show_live_popup("e", "cad")
        assert not _should_show_live_popup("123a", "game")
        assert _should_show_live_popup("bupian", "game")
        assert _vk_to_char(0x38, True, False) == "*", "Shift+8 must map to '*' for v-mode math!"
        assert _vk_to_char(0x39, True, False) == "(", "Shift+9 must map to '(' for v-mode math!"
        assert _vk_to_char(0x30, True, False) == ")", "Shift+0 must map to ')' for v-mode math!"
        assert _vk_to_char(0x31, True, False) == "!", "Shift+1 must map to '!' for smart Chinese punct!"
        assert _classify_app("mycad.exe", "c:\\mycad.exe", extra_cad_exes={"mycad.exe"}) == "cad"
        assert _classify_app("mygame.exe", "c:\\mygame.exe", extra_game_exes={"mygame.exe"}) == "game"

        # v-mode math & strict date shortcuts (`vrq`/`vsj` active, bare `sj` NOT hijacked by default!)
        v_math = expand_v_and_shortcuts("v128*64", enable_v_mode=True, enable_date_shortcuts=False)
        assert v_math and v_math[0] == "8192", f"Expected v128*64 -> 8192, got {v_math}"
        v_date = expand_v_and_shortcuts("vrq", enable_v_mode=True, enable_date_shortcuts=False)
        assert v_date and len(v_date) >= 1, f"Expected vrq date candidates, got {v_date}"
        bare_sj = expand_v_and_shortcuts("sj", enable_v_mode=True, enable_date_shortcuts=False)
        assert not bare_sj, f"Bare 'sj' must NOT be hijacked when enable_date_shortcuts=False, got {bare_sj}"

        ep = EnglishWordPredictor(top_n=20000)
        rime = _locate_rime_engine()
        eng = EngineV3(onnx_dir, num_threads=4, beam_size=5, rime_engine=rime, rime_pure_zh_bonus=3.5, en_pred=ep)
        if getattr(eng, "is_v13_gguf", False):
            assert getattr(eng, "uer_bi_decoder", None) is not None, "Expected UER-102M-Bi GGUF Decoder loaded in v13.0 Single-Brain!"
            assert "onnxruntime" not in sys.modules, "v13.0 Single-Brain must NOT import onnxruntime (zero CRT clash + lean RAM)!"
        else:
            assert getattr(eng, "v12_decoder", None) is not None, "Expected v12.0 Unified Bilingual Decoder loaded in v12.2 Tri-Engine!"
            assert getattr(eng, "uer_reranker", None) is not None, "Expected Apache-2.0 UER-102M Reranker loaded in v12.2 Tri-Engine!"

        r1 = eng.predict("bupian", context="", beam_size=5, use_cache=False, rerank=False)
        r2 = eng.predict("e", context="", beam_size=5, use_cache=False)
        r3 = eng.predict("jintian xiawu qu Starb", context="", beam_size=5, use_cache=False)
        full_en, word_en = ep.suggest_for_input("jintian xiawu qu Starb", r3["candidates"][0])
        assert "不偏" in r1["candidates"] or "不骗" in r1["candidates"], r1
        assert r2["route"] == "L0_EN_LOCK" and r2["candidates"][0] == "e", r2
        assert any("Starbucks" in x for x in r3["candidates"] + full_en + word_en), (r3, full_en, word_en)

        # Critical bug regression checks (zero whack-a-mole — unified bilingual DAG + English word prediction!):
        r_gl = eng.predict("lvyougonglue", context="", beam_size=5, use_cache=False, rerank=True)
        assert "攻略" in r_gl["pred"] and "<UNK>" not in r_gl["pred"], f"Expected lvyougonglue -> 旅游攻略, got {r_gl}"

        r_ek = eng.predict("woyaoquditieekou", context="", beam_size=5, use_cache=False, rerank=True)
        assert "地铁E口" in r_ek["pred"], f"Expected woyaoquditieekou -> 我要去地铁E口, got {r_ek}"

        r_ak = eng.predict("woyaoquditieakou", context="", beam_size=5, use_cache=False, rerank=True)
        assert "地铁A口" in r_ak["pred"], f"Expected woyaoquditieakou -> 我要去地铁A口, got {r_ak}"

        r_bk = eng.predict("woyaoquditiebkou", context="", beam_size=5, use_cache=False, rerank=True)
        assert any("地铁B口" in c for c in r_bk["candidates"][:2]), f"Expected woyaoquditiebkou -> 我要去地铁B口, got {r_bk}"

        r_dk = eng.predict("woyaoquditiedkou", context="", beam_size=5, use_cache=False, rerank=True)
        assert any("地铁D口" in c for c in r_dk["candidates"][:2]) and "tied" not in r_dk["pred"].lower(), f"Expected woyaoquditiedkou -> 我要去地铁D口 (no tied!), got {r_dk}"

        r_bz = eng.predict("wozaibzhanxuedongxi", context="", beam_size=5, use_cache=False, rerank=True)
        assert "B站" in r_bz["pred"], f"Expected wozaibzhanxuedongxi -> 我在B站学东西, got {r_bz}"

        r_ai = eng.predict("wo hen ai yong ai xie daima", context="", beam_size=5, use_cache=False, rerank=True)
        assert "AI" in r_ai["pred"] and "爱用" in r_ai["pred"], f"Expected wo hen ai yong ai xie daima -> 我很爱用AI写代码, got {r_ai}"

        r_vip = eng.predict("qingshuruvipmima", context="", beam_size=5, use_cache=False, rerank=True)
        assert "请输入" in r_vip["pred"] and "VIP" in r_vip["pred"], f"Expected qingshuruvipmima -> 请输入VIP密码, got {r_vip}"

        r_pyd = eng.predict("xiegepythondaima", context="", beam_size=5, use_cache=False, rerank=True)
        assert "写个" in r_pyd["pred"] and "Python" in r_pyd["pred"], f"Expected xiegepythondaima -> 写个Python代码, got {r_pyd}"

        r_bug = eng.predict("xiufubug", context="", beam_size=5, use_cache=False, rerank=False)
        assert "修复" in r_bug["pred"] and "bug" in r_bug["pred"].lower(), f"Expected xiufubug -> 修复bug, got {r_bug}"

        # English word prediction checks (glued + spaced + standalone — MUST NEVER REGRESS!)
        r_sb = eng.predict("woxianghestarb", context="", beam_size=5, use_cache=False, rerank=False)
        assert any("Starbucks" in c and "想喝" in c for c in r_sb["candidates"][:3]), f"Expected woxianghestarb -> 我想喝Starbucks, got {r_sb}"

        r_wp = eng.predict("woyongpyth", context="", beam_size=5, use_cache=False, rerank=False)
        assert any("Python" in c and "我用" in c for c in r_wp["candidates"][:3]), f"Expected woyongpyth -> 我用Python, got {r_wp}"

        r_py = eng.predict("pyth", context="", beam_size=5, use_cache=False, rerank=False)
        assert r_py["route"] == "L0_EN_PREFIX" and "Python" in r_py["candidates"][:3], f"Expected pyth -> Python, got {r_py}"

        r_st = eng.predict("starb", context="", beam_size=5, use_cache=False, rerank=False)
        assert r_st["route"] == "L0_EN_PREFIX" and "Starbucks" in r_st["candidates"][:3], f"Expected starb -> Starbucks, got {r_st}"

        r_hl = eng.predict("hel", context="", beam_size=5, use_cache=False, rerank=False)
        assert r_hl["route"] == "L0_EN_PREFIX" and "hello" in r_hl["candidates"][:4] and "help" in r_hl["candidates"][:4], f"Expected hel -> hello/help, got {r_hl}"

        r_jt = eng.predict("jintain", context="", beam_size=5, use_cache=False, rerank=True)
        assert r_jt["pred"] == "今天", f"Expected jintain -> 今天 (not stolen by EN prefix!), got {r_jt}"

        r_apos = eng.predict("xi'an fang'an", context="", beam_size=5, use_cache=False, rerank=True)
        assert r_apos["route"] != "L0_EN_LOCK" and "西安" in r_apos["pred"], f"Expected xi'an fang'an -> 西安方案, got {r_apos}"

        r_xa = eng.predict("womingtianzaoshangfeixianchuchai", context="", beam_size=5, use_cache=False, rerank=True)
        assert "西安" in r_xa["pred"], f"Expected Tri-Engine to nail 西安, got {r_xa}"

        r5 = run_with_span_shield(eng, "// TODO: xiu fu zhe ge bug", context="", beam_size=4, use_cache=False)
        assert r5["pred"].startswith("// TODO: "), f"Expected SpanShield comment prefix preserved, got {r5}"

        r6 = eng.predict("womingtianzaoshangfeixianchuchai", context="", beam_size=4, use_cache=False, cancel_fn=lambda: True)
        assert r6.get("cancelled") is True, f"Expected cooperative BeamCancel preemption, got {r6}"

        # 2-4 syllable high-frequency dictionary priority checks (Wanxiang CC-BY-4.0 + THUOCL):
        wr = getattr(eng, "word_ranker", None)
        assert wr is not None and wr.available, "Expected assets/word_freq_zh.sqlite loaded!"
        assert wr.lookup(["gou", "hao"], limit=3)[0][0] == "够好", wr.lookup(["gou", "hao"], limit=3)
        assert wr.lookup(["hou", "xuan"], limit=3)[0][0] == "候选", wr.lookup(["hou", "xuan"], limit=3)
        assert wr.lookup(["hou", "xuan", "ci"], limit=3)[0][0] == "候选词", wr.lookup(["hou", "xuan", "ci"], limit=3)
        assert wr.lookup(["you", "xian", "ji"], limit=3)[0][0] == "优先级", wr.lookup(["you", "xian", "ji"], limit=3)
        assert wr.lookup(["mei", "shi"], limit=3)[0][0] == "没事", wr.lookup(["mei", "shi"], limit=3)
        assert wr.lookup(["you", "hua"], limit=3)[0][0] == "优化", wr.lookup(["you", "hua"], limit=3)
        assert wr.lookup(["gong", "lue"], limit=3)[0][0] == "攻略", wr.lookup(["gong", "lue"], limit=3)

        # Verify end-to-end ImeBridgeServer 2-4 syllable ranking + v13 Single-Brain mixed/bilingual checks!
        _br = ImeBridgeServer(eng, en_pred=ep)
        for _py_q, _exp_top1 in (
            ("gouhao", "够好"),
            ("houxuan", "候选"),
            ("houxuanci", "候选词"),
            ("youxianji", "优先级"),
            ("meishi", "没事"),
            ("youhua", "优化"),
            ("gonglue", "攻略"),
            ("diannao", "电脑"),
            ("shurufaguajian", "输入法挂件"),
            ("shurufapifu", "输入法皮肤"),
            ("diannaopingmujietu", "电脑屏幕截图"),
            ("sange", ("三个",)),
            ("jintianjiabanma", ("今天加班吗", "今天加班嘛")),
            ("diaoyongapijiekou", ("调用API接口",)),
            ("daochuexcelbiaoge", ("导出Excel表格",)),
            ("woyongcursorxiepythondaima", ("我用Cursor写Python代码",)),
            ("wohenaikan  ai  duanju", ("我很爱看AI短剧",)),
            ("wohenaikan`ai`duanju", ("我很爱看AI短剧",)),
            ("recive", ("receive",)),
            ("seperate", ("separate",)),
            ("wozai ditie e chukou", ("我在地铁E出口",)),
            ("wo zai b zhan", ("我在B站",)),
            ("ditiecchukou", ("地铁C出口",)),
        ):
            _, _bcands, _ = _br.predict_candidates(_py_q)
            _exp_set = (_exp_top1,) if isinstance(_exp_top1, str) else tuple(_exp_top1)
            assert _bcands and _bcands[0] in _exp_set, f"Expected {_py_q} -> #1 in {_exp_set}, got {_bcands[:5]}"
        _, _zuka_cands, _ = _br.predict_candidates("zuka")
        assert _zuka_cands and len(_zuka_cands[0]) == 2 and _zuka_cands[0].endswith("卡"), f"Expected valid zu+ka 2-char word, got {_zuka_cands[:5]}"
        _, _ai_slot2, _ = _br.predict_candidates("wohenaikanaiduanju")
        assert any("AI短剧" in c for c in _ai_slot2[:2]), f"Expected Guaranteed Bilingual Slot #2 AI短剧, got {_ai_slot2[:4]}"
        eng.close()
        if rime is not None:
            rime.close()

        def _dummy_cb(nCode, wParam, lParam):
            return user32.CallNextHookEx(None, nCode, wParam, lParam)
        p_cb = HOOKPROC(_dummy_cb)
        hh = user32.SetWindowsHookExW(WH_KEYBOARD_LL, p_cb, kernel32.GetModuleHandleW(None), 0)
        assert hh, "SetWindowsHookExW failed!"
        user32.UnhookWindowsHookEx(hh)

        out = {
            "status": "OK",
            "mode": "SINGLE_BRAIN_V13_0_UER102M_BI_GGUF" if getattr(eng, "is_v13_gguf", False) else "BILINGUAL_TRI_ENGINE_V12_3_V12_UER102M_V9",
            "onnx_dir": str(onnx_dir),
            "app_dir": str(APP_DIR),
            "v13_single_brain_loaded": getattr(eng, "is_v13_gguf", False),
            "onnxruntime_imported": "onnxruntime" in sys.modules,
            "v12_unified_loaded": getattr(eng, "v12_decoder", None) is not None,
            "uer_reranker_loaded": getattr(eng, "uer_reranker", None) is not None,
            "bupian_top": r1["pred"],
            "bupian_ms": round(float(r1["latency_ms"]), 1),
            "gonglue": r_gl["pred"],
            "ditieekou": r_ek["pred"],
            "ditieakou": r_ak["pred"],
            "ditiebkou": r_bk["candidates"][:2],
            "ditiedkou": r_dk["candidates"][:2],
            "bzhan": r_bz["pred"],
            "hen_ai_yong_ai": r_ai["pred"],
            "vipmima": r_vip["pred"],
            "xiegepythondaima": r_pyd["pred"],
            "xiufubug": r_bug["pred"],
            "woxianghestarb": r_sb["candidates"][:3],
            "woyongpyth": r_wp["candidates"][:3],
            "pyth": r_py["candidates"][:3],
            "hel": r_hl["candidates"][:4],
            "jintain": r_jt["pred"],
            "xian_fangan": r_apos["pred"],
            "feixian_chuchai": r_xa["pred"],
            "feixian_route": r_xa["route"],
            "e_route": r2["route"],
            "en_sug": full_en[:2],
            "span_shield_sample": r5["pred"],
            "beam_cancel_ok": bool(r6.get("cancelled")),
            "clipboard_checked": clip_ok,
            "input_struct_bytes": ctypes.sizeof(INPUT),
        }
        (APP_DIR / "_selftest_ok.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    if "--self-test" not in sys.argv:
        if not _acquire_single_instance_mutex(is_bridge_only=("--bridge-only" in sys.argv)):
            return

    if "--bridge-only" in sys.argv:
        # Pure silent headless TSF bridge daemon: ZERO Tk window, ZERO duplicate tray icon!
        import signal
        ud = UserLexicon(APP_DIR / "user_dict.json")
        uf = UserFreqStore(APP_DIR / "user_freq.json")
        ep = EnglishWordPredictor(top_n=20000)
        rime = _locate_rime_engine()
        eng = EngineV3(onnx_dir, num_threads=4, beam_size=5, rime_engine=rime, rime_pure_zh_bonus=3.5, en_pred=ep)
        srv = ImeBridgeServer(eng, user_dict=ud, user_freq=uf, en_pred=ep)
        srv.start()
        stop_ev = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, lambda *_: stop_ev.set())
            except Exception:
                pass
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k32.WaitForSingleObject.restype = wintypes.DWORD
            while not stop_ev.is_set():
                if _STOP_BRIDGE_EVENT:
                    # Wait 250ms on takeover event; exit cleanly when GUI/Portable Assistant requests takeover!
                    if k32.WaitForSingleObject(_STOP_BRIDGE_EVENT, 250) == 0:
                        break
                else:
                    stop_ev.wait(0.5)
        finally:
            try:
                srv.stop()
            except Exception:
                pass
            if rime is not None:
                try:
                    rime.close()
                except Exception:
                    pass
            if _BRIDGE_MUTEX:
                try:
                    ctypes.windll.kernel32.CloseHandle(_BRIDGE_MUTEX)
                except Exception:
                    pass
        return

    root = tk.Tk()
    LiveOverlayIME(root, onnx_dir)
    root.mainloop()


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        import traceback
        try:
            main()
        except BaseException:
            try:
                (APP_DIR / "_selftest_err.txt").write_text(traceback.format_exc(), encoding="utf-8")
            except Exception:
                pass
            sys.exit(1)
    else:
        main()
