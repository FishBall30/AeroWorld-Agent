"""Signal a mapped Tk root to the native launcher, without starting a server."""
import ctypes
from ctypes import wintypes as win
import os


def enable_dpi():
    if os.name == "nt":
        user = ctypes.WinDLL("user32")
        setter = getattr(user, "SetProcessDpiAwarenessContext", None)
        if not setter or not setter(ctypes.c_void_p(-4)):
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AeroWorld.Agent.Studio")


def announce_ready(root):
    """Identify the outer Tk HWND, even when pythonw.exe is a venv redirector."""
    name = os.environ.get("AW_STUDIO_READY")
    if os.name != "nt" or not name:
        return
    if not root.winfo_viewable():
        root.after(50, announce_ready, root)
        return
    user = ctypes.WinDLL("user32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    user.GetAncestor.argtypes = win.HWND, win.UINT
    user.GetAncestor.restype = win.HWND
    user.SetPropW.argtypes = win.HWND, win.LPCWSTR, win.HANDLE
    kernel.OpenEventW.argtypes = win.DWORD, win.BOOL, win.LPCWSTR
    kernel.OpenEventW.restype = win.HANDLE
    kernel.SetEvent.argtypes = kernel.CloseHandle.argtypes = (win.HANDLE,)
    hwnd = user.GetAncestor(root.winfo_id(), 2)  # GA_ROOT
    if not hwnd or not user.SetPropW(hwnd, name, 1):
        raise ctypes.WinError(ctypes.get_last_error())
    handle = kernel.OpenEventW(2, False, name)  # EVENT_MODIFY_STATE
    if handle:
        try:
            if not kernel.SetEvent(handle):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            kernel.CloseHandle(handle)
    os.environ.pop("AW_STUDIO_READY", None)
