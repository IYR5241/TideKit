"""Windows Child Session detection and focus helpers for Desktop Clone mode."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import os


def is_child_session() -> bool:
    """Return True when running inside a Windows Child Session (Desktop Clone)."""
    if os.environ.get("STARRY_CHILD_SESSION", "").strip() == "1":
        return True
    if os.name != "nt":
        return False
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if not user32.GetSystemMetrics(0x1000):  # SM_REMOTESESSION
            return False
        cur_sid = wintypes.DWORD(0)
        if not kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(cur_sid)):
            return False
        console_sid = int(kernel32.WTSGetActiveConsoleSessionId())
        return console_sid != 0xFFFFFFFF and int(cur_sid.value) != console_sid
    except Exception:
        return False


def is_maa_foreground() -> bool:
    """Return True when the foreground window in the current session belongs to StarryCoastSuite."""
    if os.name != "nt":
        return False
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.GetForegroundWindow.restype = wintypes.HWND
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return False
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return False
        handle = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            buf = ctypes.create_unicode_buffer(1024)
            size = wintypes.DWORD(len(buf))
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                name = os.path.basename(buf.value).lower()
                return name == "starrycoastsuite.exe"
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return False
    return False
