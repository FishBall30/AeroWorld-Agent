"""One trusted SMT entry point per isolated process, with a single wall-time budget.

The DSL travels as data. This transport never loads a module named by the caller.
Python 3.12 supports nonblocking anonymous pipes on both Windows and POSIX.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


_SCRIPT = Path(__file__).resolve()
_LIMIT = 1 << 20
_EXPIRED = 124


def _remaining(deadline: int) -> float:
    ns = deadline - time.perf_counter_ns()
    if ns <= 0:
        raise TimeoutError("SMT verification deadline expired")
    return ns / 1_000_000_000


def _check(data, deadline):
    """Apply cheap size and depth bounds before serialization, without conversion hooks."""
    if type(data) is not dict:
        raise ValueError("Expected a JSON object")
    budget = _LIMIT

    def visit(value, depth):
        nonlocal budget
        kind = type(value)
        if depth > 64 or budget < 1 or (kind is str and len(value) >= budget):
            raise ValueError("SMT message too large or deeply nested")
        before = budget
        budget -= 1 + (len(value.encode("utf-8")) if kind is str else 0)
        if budget < 0:
            raise ValueError("SMT message exceeds 1 MiB")
        if before // 1024 != budget // 1024:
            _remaining(deadline)
        if kind is dict:
            for key, item in value.items():
                if type(key) is not str:
                    raise ValueError("Expected string keys")
                visit(key, depth + 1)
                visit(item, depth + 1)
        elif kind is list:
            for item in value:
                visit(item, depth + 1)
        elif kind is float and not math.isfinite(value):
            raise ValueError("Nonfinite number")
        elif value is not None and kind is not str and kind is not int and kind is not float and kind is not bool:
            raise ValueError("Only plain JSON values are supported")

    visit(data, 0)


def _encode(data, deadline):
    _check(data, deadline)
    raw = bytearray()
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for i, chunk in enumerate(encoder.iterencode(data)):
        if i % 1024 == 0:
            _remaining(deadline)
        raw.extend(chunk.encode("utf-8"))
        if len(raw) > _LIMIT:
            raise ValueError("SMT message exceeds 1 MiB")
    return raw


def _decode(raw, deadline):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON field")
        return obj

    if not 0 < len(raw) <= _LIMIT:
        raise ValueError("Missing or oversized SMT message")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    _check(data, deadline)
    return data


def _worker(deadline):
    try:
        payload = _decode(sys.stdin.buffer.read(_LIMIT + 1), deadline)
        sys.path.insert(0, str(_SCRIPT.parents[1]))
        from agents.z3_verifier import _verify_payload

        # Charge startup and imports to the same deadline as the solver.
        budget = (deadline - time.perf_counter_ns()) // 1_000_000
        if budget < 1:
            return _EXPIRED
        payload["_remaining_ms"] = budget
        result = _verify_payload(payload)
        sys.stdout.buffer.write(_encode(result, deadline))
        sys.stdout.buffer.flush()
        return 0
    except TimeoutError:
        return _EXPIRED
    except Exception:
        # Never send solver traces, source snippets or local paths to the caller.
        return 1


def _windows_job(proc):
    """Keep one process and terminate it if the parent unexpectedly closes its job."""
    import ctypes as c
    from ctypes import wintypes as w

    class Basic(c.Structure):
        _fields_ = [("process_time", c.c_longlong), ("job_time", c.c_longlong), ("flags", w.DWORD),
                    ("min_ws", c.c_size_t), ("max_ws", c.c_size_t), ("active", w.DWORD),
                    ("affinity", c.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD)]

    class Extended(c.Structure):
        _fields_ = [("basic", Basic), ("io", c.c_ulonglong * 6), ("memory", c.c_size_t * 4)]

    api = c.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.argtypes = [w.LPVOID, w.LPCWSTR]
    api.CreateJobObjectW.restype = w.HANDLE
    api.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, w.LPVOID, w.DWORD]
    api.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    api.CloseHandle.argtypes = [w.HANDLE]
    job = api.CreateJobObjectW(None, None)
    if not job:
        raise c.WinError(c.get_last_error())
    limits = Extended()
    limits.basic.flags = 0x8 | 0x2000  # ACTIVE_PROCESS | KILL_ON_JOB_CLOSE
    limits.basic.active = 1
    if (not api.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits))
            or not api.AssignProcessToJobObject(job, int(proc._handle))):
        error = c.get_last_error()
        api.CloseHandle(job)
        raise c.WinError(error)
    return lambda: api.CloseHandle(job)


def _pipes(proc, data, deadline):
    # communicate(input=...) may block writing on Windows. Never wait for a
    # read, write, or pipe-reader thread outside the parent's monotonic deadline.
    rx, tx = proc.stdout.fileno(), proc.stdin.fileno()
    os.set_blocking(rx, False)
    os.set_blocking(tx, False)
    pending = memoryview(data)
    reply = bytearray()
    while True:
        _remaining(deadline)
        sent = 0
        if pending:
            try:
                sent = os.write(tx, pending[:4096])
                pending = pending[sent:]
                if not pending:
                    proc.stdin.close()
            except BlockingIOError:
                pass
        try:
            chunk = os.read(rx, min(65536, _LIMIT + 1 - len(reply)))
        except BlockingIOError:
            if not sent:
                time.sleep(min(.001, _remaining(deadline)))
            continue
        if not chunk:
            break
        reply.extend(chunk)
        if len(reply) > _LIMIT:
            raise RuntimeError("Oversized SMT worker reply")
    code = proc.wait(timeout=_remaining(deadline))
    if code == _EXPIRED:
        raise TimeoutError("SMT worker timed out")
    if code or pending:
        raise RuntimeError(f"SMT worker failed (exit {code})")
    return _decode(reply, deadline)


def _exchange(data, deadline, cwd):
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
    env.update(TEMP=cwd, TMP=cwd, TMPDIR=cwd, OPENBLAS_NUM_THREADS="1", OMP_THREAD_LIMIT="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", BLIS_NUM_THREADS="1")
    windows = sys.platform == "win32"
    executable = sys.executable
    if windows and sys.prefix != sys.base_prefix:
        # CPython's Windows venv launcher otherwise starts a second process.
        # Keep this venv's package resolution and supervise the interpreter itself.
        executable = sys._base_executable
        env["__PYVENV_LAUNCHER__"] = sys.executable
    _remaining(deadline)
    proc = subprocess.Popen(
        [executable, "-I", "-B", str(_SCRIPT), "--worker", str(deadline)],
        cwd=cwd, env=env, close_fds=True, shell=False, start_new_session=not windows,
        creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
    )
    close_job = None
    try:
        if windows:
            close_job = _windows_job(proc)
        return _pipes(proc, data, deadline)
    finally:
        proc.stdin.close()
        proc.stdout.close()
        try:
            if proc.poll() is None:
                if windows:
                    proc.kill()
                else:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                proc.wait(timeout=.25)
        finally:
            if close_job:
                close_job()


def run_worker(payload: dict, timeout_ms: int = 2000) -> dict:
    """Check a bounded JSON request. Only the worker receives the reserved _remaining_ms.

    Raise ValueError for invalid inputs, TimeoutError on expiration and RuntimeError
    on transport or worker failure. A late response is never a successful verdict.
    """
    if type(timeout_ms) is not int or not 1 <= timeout_ms <= 2000:
        raise ValueError("Expected an integer timeout of 1 to 2000 ms")
    deadline = time.perf_counter_ns() + timeout_ms * 1_000_000
    data = _encode(payload, deadline)
    if "_remaining_ms" in payload:
        raise ValueError("Reserved SMT worker budget field")
    try:
        with tempfile.TemporaryDirectory(prefix="aerosmt-") as cwd:
            result = _exchange(data, deadline, cwd)
        _remaining(deadline)
        return result
    except TimeoutError:
        raise
    except subprocess.TimeoutExpired:
        raise TimeoutError("SMT worker exceeded its deadline") from None
    except (OSError, ValueError, RecursionError) as exc:
        raise RuntimeError(f"SMT worker transport failed ({type(exc).__name__})") from None


if (__name__ == "__main__" and sys.flags.isolated and sys.dont_write_bytecode
        and len(sys.argv) == 3 and sys.argv[1] == "--worker"):
    raise SystemExit(_worker(int(sys.argv[2])))
