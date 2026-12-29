# -*- coding: utf-8 -*-
"""Zero-dependency Native Windows System Tray Icon (Win32 Shell_NotifyIconW).

Lives natively in the Windows taskbar bottom-right notification area (系统托盘 / 隐藏图标区),
supporting:
  - Custom multi-resolution .ico icons (normal / game-mode / paused)
  - Left-click or double-click to restore the main control window
  - Native Win32 right-click popup menu (Show / Game Mode / Pause / User Dict / Exit)
  - Optional gentle first-minimize balloon tip (silent, no sound)
  - Automatic icon recovery if Explorer.exe restarts (TaskbarCreated)
  - Clean NIM_DELETE on exit (no ghost icons left in the tray)
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path
import threading
import time
from typing import Callable, Optional


user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
shell32 = ctypes.windll.shell32

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

WM_NULL = 0x0000
WM_DESTROY = 0x0002
WM_CLOSE = 0x0010
WM_USER = 0x0400
WM_TRAYICON = WM_USER + 20
WM_TRAY_UPDATE = WM_USER + 21
WM_TRAY_BALLOON = WM_USER + 22

WM_LBUTTONUP = 0x0202
WM_LBUTTONDBLCLK = 0x0203
WM_RBUTTONUP = 0x0205
WM_CONTEXTMENU = 0x007B

NIM_ADD = 0x00000000
NIM_MODIFY = 0x00000001
NIM_DELETE = 0x00000002

NIF_MESSAGE = 0x00000001
NIF_ICON = 0x00000002
NIF_TIP = 0x00000004
NIF_INFO = 0x00000010

NIIF_INFO = 0x00000001
NIIF_NOSOUND = 0x00000010

IMAGE_ICON = 1
LR_LOADFROMFILE = 0x00000010
LR_DEFAULTSIZE = 0x00000040
IDI_APPLICATION = 32512

MF_STRING = 0x00000000
MF_SEPARATOR = 0x00000800
MF_CHECKED = 0x00000008
MF_UNCHECKED = 0x00000000

TPM_LEFTALIGN = 0x0000
TPM_BOTTOMALIGN = 0x0020
TPM_RIGHTBUTTON = 0x0002
TPM_RETURNCMD = 0x0100

CMD_RESTORE = 1001
CMD_GAME_MODE = 1002
CMD_TOGGLE_ENABLED = 1003
CMD_OPEN_DICT = 1004
CMD_QUIT = 1099


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("hWnd", wintypes.HWND),
        ("uID", wintypes.UINT),
        ("uFlags", wintypes.UINT),
        ("uCallbackMessage", wintypes.UINT),
        ("hIcon", wintypes.HICON),
        ("szTip", wintypes.WCHAR * 128),
        ("dwState", wintypes.DWORD),
        ("dwStateMask", wintypes.DWORD),
        ("szInfo", wintypes.WCHAR * 256),
        ("uTimeoutOrVersion", wintypes.UINT),
        ("szInfoTitle", wintypes.WCHAR * 64),
        ("dwInfoFlags", wintypes.DWORD),
        ("guidItem", GUID),
        ("hBalloonIcon", wintypes.HICON),
    ]


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
        ("hIconSm", wintypes.HICON),
    ]


user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.DefWindowProcW.restype = LRESULT
user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.RegisterClassExW.restype = wintypes.ATOM
user32.CreateWindowExW.argtypes = [
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
]
user32.CreateWindowExW.restype = wintypes.HWND
user32.DestroyWindow.argtypes = [wintypes.HWND]
user32.DestroyWindow.restype = wintypes.BOOL
user32.PostQuitMessage.argtypes = [ctypes.c_int]
user32.PostQuitMessage.restype = None
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.PostMessageW.restype = wintypes.BOOL
user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
user32.GetMessageW.restype = wintypes.BOOL
user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.TranslateMessage.restype = wintypes.BOOL
user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.DispatchMessageW.restype = LRESULT
user32.RegisterWindowMessageW.argtypes = [wintypes.LPCWSTR]
user32.RegisterWindowMessageW.restype = wintypes.UINT
user32.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT, ctypes.c_int, ctypes.c_int, wintypes.UINT]
user32.LoadImageW.restype = wintypes.HANDLE
user32.LoadIconW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
user32.LoadIconW.restype = wintypes.HICON
user32.DestroyIcon.argtypes = [wintypes.HICON]
user32.DestroyIcon.restype = wintypes.BOOL
user32.CreatePopupMenu.argtypes = []
user32.CreatePopupMenu.restype = wintypes.HMENU
user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
user32.AppendMenuW.restype = wintypes.BOOL
user32.SetMenuDefaultItem.argtypes = [wintypes.HMENU, wintypes.UINT, wintypes.UINT]
user32.SetMenuDefaultItem.restype = wintypes.BOOL
user32.TrackPopupMenu.argtypes = [
    wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, wintypes.HWND, ctypes.c_void_p,
]
user32.TrackPopupMenu.restype = wintypes.BOOL
user32.DestroyMenu.argtypes = [wintypes.HMENU]
user32.DestroyMenu.restype = wintypes.BOOL
user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
user32.GetCursorPos.restype = wintypes.BOOL
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.SetForegroundWindow.restype = wintypes.BOOL
kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE
shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
shell32.Shell_NotifyIconW.restype = wintypes.BOOL


def _load_hicon(icon_path: Optional[Path]) -> tuple[int, bool]:
    """Load an HICON from an .ico file; return (hicon, should_destroy)."""
    if icon_path is not None and icon_path.exists():
        h = user32.LoadImageW(
            None,
            str(icon_path),
            IMAGE_ICON,
            0,
            0,
            LR_LOADFROMFILE | LR_DEFAULTSIZE,
        )
        if h:
            return int(h), True
    return int(user32.LoadIconW(None, ctypes.c_void_p(IDI_APPLICATION))), False


class WindowsTrayIcon:
    """Native Windows bottom-right system tray icon with popup menu."""

    def __init__(
        self,
        tooltip: str,
        icon_path: Optional[Path],
        on_restore: Callable[[], None],
        on_toggle_game: Callable[[], None],
        on_toggle_enabled: Callable[[], None],
        on_open_dict: Callable[[], None],
        on_quit: Callable[[], None],
        icon_game_path: Optional[Path] = None,
        icon_paused_path: Optional[Path] = None,
    ):
        self._tooltip = tooltip[:120]
        self._icon_normal_path = icon_path
        self._icon_game_path = icon_game_path
        self._icon_paused_path = icon_paused_path
        self._on_restore = on_restore
        self._on_toggle_game = on_toggle_game
        self._on_toggle_enabled = on_toggle_enabled
        self._on_open_dict = on_open_dict
        self._on_quit = on_quit

        self._lock = threading.Lock()
        self._enabled = True
        self._game_mode = False
        self._pending_balloon: Optional[tuple[str, str]] = None
        self._last_lclick_ts = 0.0

        self._hwnd: int = 0
        self._hicon_cur: int = 0
        self._hicon_owned: bool = False
        self._wm_taskbar_created = int(user32.RegisterWindowMessageW("TaskbarCreated"))
        self._ready = threading.Event()
        self._stopped = False
        self._added = False
        self._wndproc_ref = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        if self._thread is not None:
            return self._added
        self._thread = threading.Thread(target=self._run_loop, name="FluxIME-WinTray", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3.0)
        return self._added

    def update_state(
        self,
        *,
        tooltip: Optional[str] = None,
        enabled: Optional[bool] = None,
        game_mode: Optional[bool] = None,
    ):
        with self._lock:
            if tooltip is not None:
                self._tooltip = tooltip[:120]
            if enabled is not None:
                self._enabled = bool(enabled)
            if game_mode is not None:
                self._game_mode = bool(game_mode)
            hwnd = self._hwnd
        if hwnd and not self._stopped:
            try:
                user32.PostMessageW(hwnd, WM_TRAY_UPDATE, 0, 0)
            except Exception:
                pass

    def show_balloon(self, title: str, msg: str):
        with self._lock:
            self._pending_balloon = (title[:60], msg[:240])
            hwnd = self._hwnd
        if hwnd and not self._stopped:
            try:
                user32.PostMessageW(hwnd, WM_TRAY_BALLOON, 0, 0)
            except Exception:
                pass

    def stop(self):
        with self._lock:
            self._stopped = True
            hwnd = self._hwnd
        if hwnd:
            try:
                # Close any open TrackPopupMenu before WM_CLOSE so the tray thread exits cleanly (no ghost icon!)
                user32.PostMessageW(hwnd, 0x001F, 0, 0)  # WM_CANCELMODE
                user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self._added and hwnd:
            # Fallback icon cleanup if thread timed out
            try:
                nid = NOTIFYICONDATAW()
                nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
                nid.hWnd = hwnd
                nid.uID = 1
                shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid))
                self._added = False
            except Exception:
                pass

    def _pick_icon_path(self) -> Optional[Path]:
        with self._lock:
            gm = self._game_mode
            en = self._enabled
        if gm and self._icon_game_path and self._icon_game_path.exists():
            return self._icon_game_path
        if (not en) and self._icon_paused_path and self._icon_paused_path.exists():
            return self._icon_paused_path
        return self._icon_normal_path

    def _reload_hicon(self) -> Tuple[int, int, bool]:
        """Load new HICON (skipping disk reload if path unchanged). Returns (new_h, old_h_to_destroy, old_owned)."""
        want_path = self._pick_icon_path()
        if self._hicon_cur and getattr(self, "_hicon_path_cur", None) == want_path:
            return (self._hicon_cur, 0, False)
        old_h, old_owned = self._hicon_cur, self._hicon_owned
        h, owned = _load_hicon(want_path)
        self._hicon_cur = h
        self._hicon_owned = owned
        self._hicon_path_cur = want_path
        return (h, old_h, old_owned)

    def _make_nid(self, flags: int) -> NOTIFYICONDATAW:
        with self._lock:
            tip = self._tooltip
            hwnd = self._hwnd
        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = hwnd
        nid.uID = 1
        nid.uFlags = flags
        nid.uCallbackMessage = WM_TRAYICON
        nid.hIcon = self._hicon_cur
        nid.szTip = tip
        return nid

    def _add_icon(self) -> bool:
        _, old_h, old_owned = self._reload_hicon()
        nid = self._make_nid(NIF_MESSAGE | NIF_ICON | NIF_TIP)
        ok = bool(shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(nid)))
        self._added = ok
        if old_h and old_owned:
            try:
                user32.DestroyIcon(old_h)
            except Exception:
                pass
        return ok

    def _modify_icon(self):
        with self._lock:
            tip = self._tooltip
        _, old_h, old_owned = self._reload_hicon()
        nid = self._make_nid(NIF_ICON | NIF_TIP)
        nid.szTip = tip
        shell32.Shell_NotifyIconW(NIM_MODIFY, ctypes.byref(nid))
        # Destroy old HICON strictly AFTER Shell_NotifyIconW(NIM_MODIFY) swaps to the new handle!
        if old_h and old_owned:
            try:
                user32.DestroyIcon(old_h)
            except Exception:
                pass

    def _show_balloon_now(self):
        with self._lock:
            item = self._pending_balloon
            self._pending_balloon = None
        if not item:
            return
        title, msg = item
        nid = self._make_nid(NIF_INFO)
        nid.szInfoTitle = title
        nid.szInfo = msg
        nid.dwInfoFlags = NIIF_INFO | NIIF_NOSOUND
        nid.uTimeoutOrVersion = 4000
        shell32.Shell_NotifyIconW(NIM_MODIFY, ctypes.byref(nid))

    def _delete_icon(self):
        if self._hwnd:
            nid = self._make_nid(0)
            try:
                shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid))
            except Exception:
                pass
        self._added = False
        if self._hicon_cur and self._hicon_owned:
            try:
                user32.DestroyIcon(self._hicon_cur)
            except Exception:
                pass
            self._hicon_cur = 0
            self._hicon_owned = False

    def _show_context_menu(self):
        with self._lock:
            is_game = self._game_mode
            is_en = self._enabled
        hmenu = user32.CreatePopupMenu()
        if not hmenu:
            return
        try:
            user32.AppendMenuW(hmenu, MF_STRING, CMD_RESTORE, "显示 流韵 FluxIME 主窗口")
            user32.SetMenuDefaultItem(hmenu, CMD_RESTORE, 0)
            user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
            user32.AppendMenuW(
                hmenu,
                MF_STRING | (MF_CHECKED if is_game else MF_UNCHECKED),
                CMD_GAME_MODE,
                "游戏无注入模式 (Ctrl+Alt+G)",
            )
            user32.AppendMenuW(
                hmenu,
                MF_STRING | (MF_CHECKED if is_en else MF_UNCHECKED),
                CMD_TOGGLE_ENABLED,
                "启用流韵混输引擎",
            )
            user32.AppendMenuW(hmenu, MF_STRING, CMD_OPEN_DICT, "打开个人热词本")
            user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
            user32.AppendMenuW(hmenu, MF_STRING, CMD_QUIT, "彻底退出 流韵输入法")

            pt = wintypes.POINT()
            user32.GetCursorPos(ctypes.byref(pt))
            user32.SetForegroundWindow(self._hwnd)
            cmd = int(
                user32.TrackPopupMenu(
                    hmenu,
                    TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON | TPM_RETURNCMD,
                    pt.x,
                    pt.y,
                    0,
                    self._hwnd,
                    None,
                )
            )
            user32.PostMessageW(self._hwnd, WM_NULL, 0, 0)
        finally:
            user32.DestroyMenu(hmenu)

        if cmd == CMD_RESTORE:
            self._on_restore()
        elif cmd == CMD_GAME_MODE:
            self._on_toggle_game()
        elif cmd == CMD_TOGGLE_ENABLED:
            self._on_toggle_enabled()
        elif cmd == CMD_OPEN_DICT:
            self._on_open_dict()
        elif cmd == CMD_QUIT:
            self._on_quit()

    def _run_loop(self):
        hinst = kernel32.GetModuleHandleW(None)
        cls_name = f"FluxIMETrayWnd_{id(self)}"

        def _wnd_proc(hwnd, msg, wparam, lparam):
            try:
                if msg == WM_TRAYICON:
                    ev = lparam & 0xFFFF
                    if ev in (WM_LBUTTONUP, WM_LBUTTONDBLCLK):
                        now = time.perf_counter()
                        if now - self._last_lclick_ts > 0.25:
                            self._last_lclick_ts = now
                            self._on_restore()
                    elif ev in (WM_RBUTTONUP, WM_CONTEXTMENU):
                        self._show_context_menu()
                    return 0
                if msg == WM_TRAY_UPDATE:
                    self._modify_icon()
                    return 0
                if msg == WM_TRAY_BALLOON:
                    self._show_balloon_now()
                    return 0
                if self._wm_taskbar_created and msg == self._wm_taskbar_created:
                    self._add_icon()
                    return 0
                if msg == WM_CLOSE:
                    self._delete_icon()
                    user32.DestroyWindow(hwnd)
                    return 0
                if msg == WM_DESTROY:
                    user32.PostQuitMessage(0)
                    return 0
            except Exception:
                pass
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._wndproc_ref = WNDPROC(_wnd_proc)
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = hinst
        wc.lpszClassName = cls_name
        user32.RegisterClassExW(ctypes.byref(wc))

        hwnd = user32.CreateWindowExW(
            0, cls_name, "FluxIME Tray", 0,
            0, 0, 0, 0,
            None, None, hinst, None,
        )
        with self._lock:
            self._hwnd = int(hwnd) if hwnd else 0
            already_stopped = self._stopped
        if self._hwnd and not already_stopped:
            self._add_icon()
        self._ready.set()

        if not self._hwnd or already_stopped:
            if self._hwnd:
                try:
                    user32.DestroyWindow(self._hwnd)
                except Exception:
                    pass
            try:
                user32.UnregisterClassW(cls_name, hinst)
            except Exception:
                pass
            return

        msg = wintypes.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            self._delete_icon()
            try:
                user32.UnregisterClassW(cls_name, hinst)
            except Exception:
                pass
        self._delete_icon()
        self._hwnd = 0
