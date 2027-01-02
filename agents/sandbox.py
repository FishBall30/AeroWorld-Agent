"""Run the restricted AeroRule interpreter in one short-lived, isolated Python worker.

Source and values cross the process boundary only as bounded UTF-8 JSON. The trusted
interpreter validates the DSL before evaluation. Process limits are defense in depth,
not an operating-system security boundary for arbitrary Python or native code.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any

_SCRIPT = Path(__file__).resolve()
_ARITY = {"step_physics": 3, "step_comm": 4, "step_mission": 3, "filter_observation": 4}
_MAX_SOURCE = 64 * 1024
_MAX_BYTES = 8 * 1024 * 1024
_MAX_SECONDS = 3.0


@dataclass(frozen=True)
class RuntimeErrorReport:
    function: str
    error_type: str
    message: str
    rule_line: int | None
    stack: tuple[str, ...]


@dataclass(frozen=True)
class RuleResult:
    ok: bool
    value: Any = None
    error: RuntimeErrorReport | None = None


@dataclass(frozen=True)
class SandboxLoadResult:
    ok: bool
    namespace: dict[str, Any]
    errors: tuple[str, ...]
    compile_ms: float


def _report(function, exc):
    line = getattr(exc, "rule_line", None) or getattr(exc, "lineno", None)
    current, seen, frames = exc, set(), []
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        frames.extend(f"{Path(f.f_code.co_filename).name}:{n} in {f.f_code.co_name}"
                      for f, n in traceback.walk_tb(current.__traceback__))
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    kind = type(exc).__name__
    message = str(exc)[:2048].replace(str(_SCRIPT.parents[1]), "<project>") or kind
    return RuntimeErrorReport(function, kind, message, line, tuple(frames))


def _check_tree(data):
    """Reject custom conversion hooks, cycles and oversized structures before encoding."""
    remaining = _MAX_BYTES

    def visit(value, depth):
        nonlocal remaining
        kind = type(value)
        remaining -= 1 + (len(value) if kind is str else 0)
        if remaining < 0 or depth > 64:
            raise ValueError("JSON payload too large or deeply nested")
        if kind is dict:
            for key, item in value.items():
                if type(key) is not str:
                    raise ValueError("Expected string JSON keys")
                visit(key, depth + 1)
                visit(item, depth + 1)
        elif kind is list:
            for item in value:
                visit(item, depth + 1)
        elif kind is float:
            if not math.isfinite(value):
                raise ValueError("Non-finite numeric value")
        elif value is not None and kind is not int and kind is not bool and kind is not str:
            raise TypeError("Only plain JSON data are supported")

    visit(data, 0)


def _pack(data):
    _check_tree(data)
    raw = bytearray()
    encoder = json.JSONEncoder(allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    for chunk in encoder.iterencode(data):
        raw.extend(chunk.encode("utf-8"))
        if len(raw) > _MAX_BYTES:
            raise ValueError("JSON payload exceeds 8 MiB")
    return raw


def _unpack(raw):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON field")
        return obj

    if not 0 < len(raw) <= _MAX_BYTES:
        raise ValueError("Missing or oversized worker data")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    _check_tree(data)
    if type(data) is not dict:
        raise ValueError("Expected JSON object")
    return data


def _check_source(source):
    if type(source) is not str or not source or len(source) > _MAX_SOURCE or len(source.encode()) > _MAX_SOURCE:
        raise ValueError("Expected 1 to 65536 bytes of UTF-8 rule source")


def _check_request(source, function, args, validate):
    _check_source(source)
    if type(function) is not str or type(args) is not list or type(validate) is not bool:
        raise ValueError("Invalid rule request")
    if validate:
        if function != "<module>" or args:
            raise ValueError("Invalid validation request")
    elif function not in _ARITY or len(args) != _ARITY[function]:
        raise ValueError("Expected a §4.2 function and its positional arguments")


def _check_rollout_request(modules, initial):
    from agents.rollout import STEPS, check_initial

    if type(modules) is not dict or modules.keys() != _ARITY.keys():
        raise ValueError("Expected exactly four rule modules")
    for source in modules.values():
        _check_source(source)
    width = check_initial(initial)
    # Even one-digit numbers require at least two bytes per element with delimiters.
    if 2 * width * STEPS * len(_ARITY) > _MAX_BYTES:
        raise ValueError("Rollout would exceed the worker reply limit")
    return width


def _windows_job():
    """Apply a system-enforced Windows commit limit to this worker before accepting input."""
    import ctypes as c
    from ctypes import wintypes as w

    class BasicLimits(c.Structure):
        _fields_ = [("process_time", c.c_longlong), ("job_time", c.c_longlong), ("flags", w.DWORD),
                    ("min_ws", c.c_size_t), ("max_ws", c.c_size_t), ("active", w.DWORD),
                    ("affinity", c.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD)]

    class ExtendedLimits(c.Structure):
        _fields_ = [("basic", BasicLimits), ("io_counters", c.c_ulonglong * 6),
                    ("process_memory", c.c_size_t), ("job_memory", c.c_size_t),
                    ("peak_process", c.c_size_t), ("peak_job", c.c_size_t)]

    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [w.LPVOID, w.LPCWSTR]
    kernel.CreateJobObjectW.restype = w.HANDLE
    kernel.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, w.LPVOID, w.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    kernel.GetCurrentProcess.restype = w.HANDLE
    limits = ExtendedLimits()
    limits.basic.flags = 0x8 | 0x100  # ACTIVE_PROCESS and PROCESS_MEMORY
    limits.basic.active = 1
    limits.process_memory = 512 * 1024 * 1024
    # The worker owns its job handle until process exit. No parent handles are inherited.
    job = kernel.CreateJobObjectW(None, None)
    if (not job or not kernel.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits))
            or not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
        raise c.WinError(c.get_last_error())


def _restrict_worker():
    if sys.platform == "win32":
        _windows_job()
    else:
        import resource

        for limit, cap in ((resource.RLIMIT_CORE, 0), (resource.RLIMIT_CPU, 3),
                           (resource.RLIMIT_AS, 1024 * 1024 * 1024)):
            _, hard = resource.getrlimit(limit)
            bound = cap if hard == resource.RLIM_INFINITY else min(cap, hard)
            resource.setrlimit(limit, (bound, bound))


def _worker():
    function = "<worker>"
    try:
        _restrict_worker()
        request = _unpack(sys.stdin.buffer.read(_MAX_BYTES + 1))
        sys.path.insert(0, str(_SCRIPT.parents[1]))
        if set(request) == {"modules", "initial"}:
            from agents.rollout import _evaluate_rollout

            function = "<rollout>"
            width = _check_rollout_request(**request)
            value = _evaluate_rollout(**request, width=width)
        else:
            _check_request(**request)
            function, source = request["function"], request["source"]
            if request["validate"]:
                from agents.dsl_spec import validate_dsl_source

                result = validate_dsl_source(source, strict=True)
                value = dict(valid=result.valid, names=list(result.defined_functions), errors=list(result.errors))
            else:
                from agents.interpreter import evaluate_rule

                value = evaluate_rule(source, function, request["args"])
        raw = _pack(dict(ok=True, value=value))
    except Exception as exc:
        if function == "<rollout>":
            function = getattr(exc, "rule_function", function)
        error = asdict(_report(function, exc))
        error["stack"] = list(error["stack"])
        raw = _pack(dict(ok=False, error=error))
    sys.stdout.buffer.write(raw)


def _pipes(proc, payload):
    with proc.stdin:
        proc.stdin.write(payload)
    return proc.stdout.read(_MAX_BYTES + 1)


def _exchange(payload, timeout_s):
    # A blocking stdin write can exceed communicate(timeout=...) on Windows.
    # Supervise both directions and worker exit under one wall-clock deadline.
    deadline = time.monotonic() + timeout_s
    command = [sys.executable, "-I", "-B", str(_SCRIPT), "--worker"]
    base = Path(tempfile.gettempdir()).resolve()
    if base.is_relative_to(_SCRIPT.parents[1]):
        raise RuntimeError("Worker temporary directory must be outside the project")
    with tempfile.TemporaryDirectory(dir=base, prefix="aerorule-") as cwd:
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
        env.update(TEMP=cwd, TMP=cwd, TMPDIR=cwd, OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        with subprocess.Popen(command, cwd=cwd, env=env, close_fds=True, creationflags=flags,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as proc, ThreadPoolExecutor(1) as pool:
            try:
                task = pool.submit(_pipes, proc, payload)
                raw = task.result(timeout=max(0., deadline - time.monotonic()))
                if len(raw) > _MAX_BYTES:
                    raise ValueError("Oversized worker reply")
                status = proc.wait(timeout=max(0., deadline - time.monotonic()))
                if status:
                    raise RuntimeError(f"Rule worker exited with status {status}")
            except (TimeoutError, subprocess.TimeoutExpired):
                raise TimeoutError(f"Rule worker exceeded {timeout_s:g} s") from None
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    return _unpack(raw)


def _request(request, timeout_s):
    rollout = "modules" in request
    function = "<rollout>" if rollout else request["function"]
    try:
        if type(timeout_s) not in (int, float) or not 0 < timeout_s <= _MAX_SECONDS:
            raise ValueError("Expected 0 < timeout_s <= 3")
        if not rollout:
            _check_request(**request)
        payload = _pack(request)
        if rollout:
            width = _check_rollout_request(**request)
        response = _exchange(payload, timeout_s)
        if response.get("ok") is True and set(response) == {"ok", "value"}:
            if rollout:
                from agents.rollout import check_result

                check_result(response["value"], width)
            return RuleResult(True, response["value"])
        if response.get("ok") is not False or set(response) != {"ok", "error"}:
            raise ValueError("Invalid worker response")
        error = response["error"]
        allowed = (*_ARITY, "<rollout>", "<worker>") if rollout else (function, "<worker>")
        if (type(error) is not dict or error.get("function") not in allowed
                or not all(type(error.get(k)) is str and error[k] for k in ("message", "error_type"))
                or type(error.get("stack")) is not list or not all(type(s) is str for s in error["stack"])
                or (error["rule_line"] is not None and
                    (type(error["rule_line"]) is not int or error["rule_line"] <= 0))):
            raise ValueError("Invalid worker error report")
        error["stack"] = tuple(error["stack"])
        return RuleResult(False, error=RuntimeErrorReport(**error))
    except (OSError, ValueError, TypeError, OverflowError, KeyError, RuntimeError) as exc:
        name = function if rollout or (type(function) is str and function in _ARITY) else "<module>"
        return RuleResult(False, error=_report(name, exc))


def run_rule(source: str, function: str, args: list, *, timeout_s=3.0) -> RuleResult:
    """Evaluate one §4.2 entry point. Inputs and outputs are plain finite JSON data."""
    return _request(dict(source=source, function=function, args=args, validate=False), timeout_s)


def run_rollout(modules: dict[str, str], initial: dict, *, timeout_s=3.0) -> RuleResult:
    """Run a 50-step feedback trajectory under a single isolated worker deadline."""
    return _request(dict(modules=modules, initial=initial), timeout_s)


def _proxy(source, function, *args):
    result = run_rule(source, function, list(args))
    if not result.ok:
        raise RuntimeError(result.error)
    return result.value


def compile_dsl_module(source: str) -> SandboxLoadResult:
    """Compatibility facade. Validate in a worker and expose isolated call proxies only."""
    start = time.perf_counter()
    result = _request(dict(source=source, function="<module>", args=[], validate=True), _MAX_SECONDS)
    elapsed = (time.perf_counter() - start) * 1000.
    if not result.ok:
        return SandboxLoadResult(False, {}, (result.error.message,), elapsed)
    info = result.value
    if not info["valid"]:
        return SandboxLoadResult(False, {}, tuple(info["errors"]), elapsed)
    namespace = {name: partial(_proxy, source, name) for name in info["names"] if name in _ARITY}
    return SandboxLoadResult(True, namespace, (), elapsed)


if __name__ == "__main__" and sys.argv[1:] == ["--worker"] and sys.flags.isolated:
    _worker()
