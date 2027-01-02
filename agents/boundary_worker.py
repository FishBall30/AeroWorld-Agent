"""Isolated rollout for the reduced Gate 2 interface.

Only the seven reset fields and optional public arrival schedule cross the
boundary with the four DSL rules. Each rule sees the current slot's inputs.
The parent scores the returned traces and checks any physical constraints.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


_SCRIPT = Path(__file__).resolve()
if __name__ == "__main__":
    if not (sys.flags.isolated and sys.dont_write_bytecode and
            len(sys.argv) == 3 and sys.argv[1] == "--worker"):
        raise SystemExit(1)
    sys.path.insert(0, str(_SCRIPT.parents[1]))

from agents import rollout, sandbox, smt_process as transport


_STEPS = 20
_FIELDS = ("z", "r", "p", "o")


def _matrix(rows, width):
    return (type(rows) is list and len(rows) == _STEPS
            and all(rollout._vector(row, width) for row in rows))


def _request(modules, initial, demand):
    width = sandbox._check_rollout_request(modules, initial)
    if width > 160:
        raise ValueError("At most 160 flows")
    if demand is not None and (not _matrix(demand, width) or
                               any(not 0 <= d <= 7.5 for row in demand for d in row)):
        raise ValueError("Expected 20 bounded arrival vectors")
    return width


def _evaluate(modules, initial, demand):
    """Worker only. Run all four functions exactly once per slot."""
    from agents.dsl_spec import validate_dsl_source
    from agents.interpreter import evaluate_rule

    width = _request(modules, initial, demand)
    for name, source in modules.items():
        check = validate_dsl_source(source, strict=True)
        if not check.valid or check.defined_functions != (name,):
            raise ValueError("A module requires one matching entry point")

    def apply(name, *args):
        value = evaluate_rule(modules[name], name, list(args))
        if rollout._number(value):
            return [value] * width
        if not rollout._vector(value, width):
            raise ValueError("Expected a scalar or one finite value per flow")
        return value

    z, r, p = initial["z"], initial["r"], initial["p"]
    traces = {key: [] for key in _FIELDS}
    for t in range(_STEPS):
        arrivals = initial["d"] if demand is None else demand[t]
        z = apply("step_physics", {"z": z}, {"dz": initial["dz"]}, {})
        r = apply("step_comm", {"z": z}, {"r": r}, {"d": arrivals}, {})
        p = apply("step_mission", {"r": r}, {"p": p}, {"threshold": initial["threshold"]})
        o = apply("filter_observation", {"r": r}, 0, initial["mask"], {})
        for key, values in zip(_FIELDS, (z, r, p, o), strict=True):
            traces[key].append(values)
    return traces


def _worker(deadline):
    try:
        sandbox._restrict_worker()
        payload = transport._decode(sys.stdin.buffer.read(transport._LIMIT + 1), deadline)
        traces = _evaluate(**payload)
        sys.stdout.buffer.write(transport._encode(traces, deadline))
        sys.stdout.buffer.flush()
        return 0
    except TimeoutError:
        return transport._EXPIRED
    except Exception:
        # Candidate text, evaluation data and local tracebacks stay in the child.
        return 1


def _exchange(data, deadline, cwd):
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
    env.update(TEMP=cwd, TMP=cwd, TMPDIR=cwd, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", OMP_THREAD_LIMIT="1")
    windows = sys.platform == "win32"
    executable = sys.executable
    if windows and sys.prefix != sys.base_prefix:
        # Supervise the interpreter directly, avoiding a second venv launcher process.
        executable = sys._base_executable
        env["__PYVENV_LAUNCHER__"] = sys.executable
    transport._remaining(deadline)
    proc = subprocess.Popen(
        [executable, "-I", "-B", str(_SCRIPT), "--worker", str(deadline)],
        shell=False, cwd=cwd, env=env, close_fds=True, start_new_session=not windows,
        creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
    )
    close_job = None
    try:
        if windows:
            close_job = transport._windows_job(proc)
        return transport._pipes(proc, data, deadline)
    finally:
        proc.stdin.close()
        proc.stdout.close()
        try:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=.25)
        finally:
            if close_job:
                close_job()


def run_twenty(modules: dict[str, str], initial: dict, *, timeout_s=3.0, demand=None) -> dict:
    """Return finite z, r, p, o traces of shape [20, width] without extra projection.

    With no profile, d stays at its reset value. A supplied [20, width] list
    replaces d slot by slot with known arrivals in [0, 7.5] Mb/s. Failures raise
    ValueError for invalid requests, TimeoutError for lateness, or RuntimeError
    for rejected rules, transport failure or invalid output.
    """
    if type(timeout_s) not in (int, float) or not 0 < timeout_s <= 3:
        raise ValueError("Expected 0 < timeout_s <= 3")
    deadline = time.perf_counter_ns() + int(timeout_s * 1e9)
    try:
        data = transport._encode(dict(modules=modules, initial=initial, demand=demand), deadline)
        width = _request(modules, initial, demand)
    except TimeoutError:
        raise TimeoutError("Boundary rollout deadline expired") from None
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise ValueError("Invalid boundary rollout input") from None

    try:
        base = Path(tempfile.gettempdir()).resolve()
        if base.is_relative_to(_SCRIPT.parents[1]):
            raise RuntimeError("Worker directory must be outside project")
        with tempfile.TemporaryDirectory(dir=base, prefix="aero20-") as cwd:
            traces = _exchange(data, deadline, cwd)
        if (type(traces) is not dict or traces.keys() != set(_FIELDS)
                or not all(_matrix(rows, width) for rows in traces.values())):
            raise RuntimeError("Invalid boundary trace")
        transport._remaining(deadline)
        return traces
    except (TimeoutError, subprocess.TimeoutExpired):
        raise TimeoutError("Boundary rollout deadline expired") from None
    except (OSError, RuntimeError, ValueError, TypeError, RecursionError):
        raise RuntimeError("Isolated boundary rollout failed") from None


if __name__ == "__main__":
    raise SystemExit(_worker(int(sys.argv[2])))
