"""Windows-only playback. The presenter owns its HWND, bitmap, DC and clock."""
from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as w
from threading import Event, Thread
from time import perf_counter, sleep

from PIL import Image, ImageWin

from .replay_surface import ReplaySurface

user = ct.WinDLL("user32", use_last_error=True)
kernel = ct.WinDLL("kernel32", use_last_error=True)


def _api(dll, name, result, *args):
    fn = getattr(dll, name)
    fn.restype, fn.argtypes = result, args
    return fn


create = _api(user, "CreateWindowExW", w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD,
              ct.c_int, ct.c_int, ct.c_int, ct.c_int, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID)
destroy = _api(user, "DestroyWindow", w.BOOL, w.HWND)
resize = _api(user, "SetWindowPos", w.BOOL, w.HWND, w.HWND, ct.c_int, ct.c_int, ct.c_int, ct.c_int, w.UINT)
peek = _api(user, "PeekMessageW", w.BOOL, ct.POINTER(w.MSG), w.HWND, w.UINT, w.UINT, w.UINT)
dispatch = _api(user, "DispatchMessageW", ct.c_ssize_t, ct.POINTER(w.MSG))
current = _api(kernel, "GetCurrentThread", w.HANDLE)
priority = _api(kernel, "SetThreadPriority", w.BOOL, w.HANDLE, ct.c_int)
module = _api(kernel, "GetModuleHandleW", w.HMODULE, w.LPCWSTR)


create_timer = _api(kernel, "CreateWaitableTimerExW", w.HANDLE, w.LPVOID, w.LPCWSTR, w.DWORD, w.DWORD)
set_timer = _api(kernel, "SetWaitableTimer", w.BOOL, w.HANDLE, ct.POINTER(ct.c_longlong),
                 w.LONG, w.LPVOID, w.LPVOID, w.BOOL)
wait_timer = _api(kernel, "WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD)
close_handle = _api(kernel, "CloseHandle", w.BOOL, w.HANDLE)


def _wait_until(timer, deadline):
    # Relative due times are negative, in 100 ns units. Bound the final spin
    # and recompute the remainder after a failed wait or delayed wakeup.
    delay = deadline - perf_counter()
    if delay <= 0:
        return
    if timer is None:
        sleep(delay)
        return
    if delay > .00045:
        due = ct.c_longlong(-max(1, int((delay - .00045) * 10_000_000)))
        if (not set_timer(timer, ct.byref(due), 0, None, None, False)
                or wait_timer(timer, max(1, int(delay * 1000) + 1)) != 0):
            remaining = deadline - perf_counter()
            if remaining > 0:
                sleep(remaining)
            return
    while perf_counter() < deadline:
        pass


class Presenter:
    """Present a fully composed frame even when Tk is busy repainting controls.

    The disabled child never takes input or focus. It has its own Win32 queue.
    The parent is used only for geometry and clipping, never as a drawing target.
    No Tk objects, callbacks or writable bitmap storage cross threads.
    """
    def __init__(self, parent, clock, frames, completed):
        self.clock = clock
        self.frames = frames
        self.completed = completed
        self.stop = Event()
        self.error = None
        self.thread = Thread(target=self._run, args=(parent,), daemon=True, name="Studio playback")
        self.thread.start()

    def close(self, timeout=1.):
        self.stop.set()
        # Child creation and destruction can send synchronous nonqueued
        # messages to the parent. Let Windows deliver those while joining,
        # without dispatching queued input or recursively calling Tk.update.
        msg = w.MSG()
        deadline = perf_counter() + timeout
        while self.thread.is_alive():
            peek(ct.byref(msg), None, 0, 0, 0)
            if perf_counter() >= deadline:
                raise TimeoutError("播放窗口未及时释放，请重试。")
            self.thread.join(.001)

    def _run(self, parent):
        window = surface = timer = None
        try:
            priority(current(), 1)
            # High-resolution, auto-reset and private to this presenter.
            timer = create_timer(None, None, 0x00000002, 0x1F0003)
            clock = self.clock
            terrain, _, _ = clock.snapshot
            # WS_EX_NOPARENTNOTIFY | WS_EX_NOACTIVATE, WS_CHILD | WS_VISIBLE | WS_DISABLED.
            window = create(0x08000004, "STATIC", "", 0x58000000, 0, 0, *terrain.size,
                            parent, None, module(None), None)
            if not window:
                raise ct.WinError(ct.get_last_error())
            surface = ReplaySurface(None)
            last = None
            msg = w.MSG()
            # Every requested sample is presented. A late blit consumes slack
            # from the next period, never a skipped phase or a synthetic time.
            index = 1 if self.completed else 0
            deadline = perf_counter()
            while not self.stop.is_set():
                while peek(ct.byref(msg), None, 0, 0, 1):
                    dispatch(ct.byref(msg))
                terrain, projection, selected = clock.snapshot
                if terrain is not last:
                    surface.settled = None
                    if surface.image is None or surface.image.size != terrain.size:
                        resized = surface.image is not None
                        surface.image = Image.new("RGB", terrain.size)
                        surface.dib = ImageWin.Dib("RGB", terrain.size)
                    else:
                        resized = False
                    last = terrain
                visual = min(50., clock.origin + index * clock.period * clock.speed)
                t = int(visual)
                fraction = visual - t
                xy = projection[t-1] * (1-fraction) + projection[min(t, 49)] * fraction
                surface.draw(terrain, self.frames[t-1], xy, projection, selected, t, fraction)
                if resized:
                    # Move only after the new frame is ready. NOREDRAW avoids
                    # painting a blank background between resize and blit.
                    if not resize(window, None, 0, 0, *terrain.size, 0x001C):
                        raise ct.WinError(ct.get_last_error())
                    resized = False
                surface.present(window)
                done = perf_counter()
                self.completed.append((done, visual))
                if visual >= 50.:
                    # Retain the child until Tk has committed its static frame.
                    while not self.stop.wait(.002):
                        while peek(ct.byref(msg), None, 0, 0, 1):
                            dispatch(ct.byref(msg))
                    break
                index += 1
                deadline += clock.period
                _wait_until(timer, deadline)
        except Exception as error:
            self.error = error
        finally:
            if timer:
                close_handle(timer)
            if surface is not None:
                surface.clear()
            if window:
                destroy(window)
