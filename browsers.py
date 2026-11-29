"""Open, close and force-kill web browsers (Windows)."""

from __future__ import annotations

import ctypes
import sys
import webbrowser

import psutil


BROWSER_PROCESS_NAMES = frozenset(
    {
        "arc.exe",
        "brave.exe",
        "chrome.exe",
        "chromium.exe",
        "firefox.exe",
        "floorp.exe",
        "iexplore.exe",
        "librewolf.exe",
        "microsoftedge.exe",
        "msedge.exe",
        "opera.exe",
        "opera_gx.exe",
        "vivaldi.exe",
        "waterfox.exe",
        "zen.exe",
    }
)
# Not in the list on purpose: msedgewebview2.exe, which hosts the Eye Catcher
# window itself.

WM_CLOSE = 0x0010
GW_OWNER = 4


def open_blank_tab() -> str:
    if webbrowser.open("about:blank", new=2, autoraise=True):
        return "Opened a blank browser tab."
    raise RuntimeError("No default browser could be opened.")


def _browser_processes() -> list[psutil.Process]:
    found = []
    for process in psutil.process_iter(["name"]):
        name = (process.info.get("name") or "").lower()
        if name in BROWSER_PROCESS_NAMES:
            found.append(process)
    return found


def _top_level_windows(pids: set[int]) -> list[int]:
    """Visible, unowned top-level windows that belong to ``pids``."""
    if sys.platform != "win32" or not pids:
        return []
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [enum_proc, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetWindow.restype = wintypes.HWND

    windows: list[int] = []

    @enum_proc
    def callback(hwnd, _lparam):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if (
            pid.value in pids
            and user32.IsWindowVisible(hwnd)
            and not user32.GetWindow(hwnd, GW_OWNER)
        ):
            windows.append(hwnd)
        return True

    user32.EnumWindows(callback, 0)
    return windows


def _post_close(hwnd: int) -> bool:
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.PostMessageW.argtypes = [
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    user32.PostMessageW.restype = wintypes.BOOL
    return bool(user32.PostMessageW(hwnd, WM_CLOSE, 0, 0))


def close_browsers() -> str:
    """Ask every browser window to close, as if its X button was clicked.

    Browsers can still show their own "leave site?" or "close all tabs?"
    prompts, so unsaved work gets a chance to be kept.
    """
    pids = {process.pid for process in _browser_processes()}
    if not pids:
        return "No browsers are running."
    windows = _top_level_windows(pids)
    if not windows:
        return "Browsers are running, but none has an open window to close."
    sent = sum(1 for hwnd in windows if _post_close(hwnd))
    if sent < len(windows):
        return f"Asked {sent} of {len(windows)} browser window(s) to close."
    return f"Asked {sent} browser window(s) to close."


def kill_browsers() -> str:
    """Force-kill every browser process. Unsaved work in them is lost."""
    processes = _browser_processes()
    if not processes:
        return "No browsers are running."
    killed = 0
    failed: list[str] = []
    for process in processes:
        try:
            process.kill()
            killed += 1
        except psutil.NoSuchProcess:
            killed += 1  # Already exited, usually because its parent was killed.
        except psutil.AccessDenied:
            failed.append(f"{process.pid}: access denied")
    message = f"Force-killed {killed} of {len(processes)} browser process(es)."
    if failed:
        message += f" Could not kill: {'; '.join(failed)}."
    return message
