"""Cell-scoped AeroRule interpreter with bounded messages and deadlines."""
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite
from pathlib import Path

if __name__ == "__main__":
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode or sys.argv[1:] != ["--worker"]:
        raise SystemExit(2)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agents import sandbox

_availability = ContextVar("c2_endpoints", default=None)


def motion_bounds():
    """Public per-axis limits shared by the runtime and exact-real projection."""
    return dict(vel_lo=[-60., -60., -18.], vel_hi=[60., 60., 18.],
                pos_lo=[0., 0., 150.], pos_hi=[40000., 40000., 6500.])


def turn_velocity(vel, accel):
    """One-second candidate velocity with a 0.2 rad horizontal turn limit."""
    import numpy as np

    previous, delta = np.asarray(vel), np.asarray(accel)
    if (previous.ndim != 2 or previous.shape[1] != 3 or previous.size == 0
            or delta.shape != previous.shape
            or any(x.dtype.kind not in "iuf" or not np.isfinite(x).all() for x in (previous, delta))):
        raise ValueError("Expected finite [N,3] motion arrays")
    bounds = motion_bounds()
    previous = previous.astype(np.float64, copy=False)
    with np.errstate(over="raise", invalid="raise"):
        proposed = np.clip(previous + delta, bounds["vel_lo"], bounds["vel_hi"])
        x, y = previous[:, :2].T
        u, v = proposed[:, :2].T
        angle = np.arctan2(x * v - y * u, x * u + y * v)
    # A start from rest has no previous heading. A negative projection
    # places the closest point on the admissible ray at the origin.
    turns = ((x != 0.) | (y != 0.)) & (np.abs(angle) > .2)
    if turns.any():
        heading = np.arctan2(y[turns], x[turns]) + np.copysign(.2, angle[turns])
        ray = np.column_stack((np.cos(heading), np.sin(heading)))
        speed = np.maximum(0., np.sum(proposed[turns, :2] * ray, axis=1))
        projected = speed[:, None] * ray
        # Preserve the projected direction when a component crosses its cap.
        peak = np.max(np.abs(projected), axis=1)
        cap = bounds["vel_hi"][0]
        excess = peak > cap
        projected[excess] = projected[excess] / peak[excess, None] * cap
        proposed[turns, :2] = projected
    return proposed


def free_radio(pos, alive, los_mat, tx_power_scale, src, dst, band):
    """Nominal RF views of the candidate's own geometry at unit bandwidth.

    The association arrays only gather per-flow budgets. The helper receives
    no simulator, previous capacities, terrain, interference or future state.
    """
    import numpy as np
    from scipy.spatial.distance import cdist
    from truth_bench.env import DEFAULT_LINK_SPECS

    pos = np.asarray(pos, dtype=np.float64)
    live, los = np.asarray(alive), np.asarray(los_mat)
    tx = np.asarray(tx_power_scale, dtype=np.float64)
    n = live.size
    if (not n or pos.shape != (n, 3) or live.shape != (n,) or los.shape != (n, n)
            or live.dtype != bool or los.dtype != bool or tx.shape != (n,)
            or not np.isfinite(pos).all() or not np.isfinite(tx).all()):
        raise ValueError("Invalid nominal channel inputs")
    indices = tuple(np.asarray(v) for v in (src, dst, band))
    if any(v.ndim != 1 or v.shape != indices[0].shape or v.dtype.kind not in "iu"
           or (v < 0).any() or (v >= limit).any()
           for v, limit in zip(indices, (n, n, 3), strict=True)):
        raise ValueError("Invalid public flow associations")

    power = np.clip(tx, .1, 2.)
    dist = cdist(pos, pos)
    np.maximum(dist, 10., out=dist)
    inv_d2 = np.reciprocal(np.square(dist))
    np.fill_diagonal(inv_d2, 0.)
    inv_d2[~live, :] = 0.
    inv_d2[:, ~live] = 0.
    sinr = np.empty((3, n, n), dtype=np.float64).transpose(1, 2, 0)
    cap = np.empty_like(sinr)
    for k, spec in enumerate(DEFAULT_LINK_SPECS):
        gain = (299_792_458. / (4. * np.pi * spec.freq_hz)) ** 2
        gain *= 10. ** (-spec.sys_loss_db / 10.) * spec.tx_power_w
        gamma = sinr[..., k]
        np.multiply(inv_d2, (gain * power)[:, None], out=gamma)
        gamma *= np.where(los, 1., spec.rho_nlos)
        gamma *= dist <= spec.max_range_m
        gamma /= 4.e-21 * spec.bw_nom_hz
        # All three MCS ceilings are reached before the DSL's SINR limit.
        np.minimum(gamma, 1023., out=gamma)
        budget = cap[..., k]
        np.add(1., gamma, out=budget)
        np.log2(budget, out=budget)
        np.minimum(budget, spec.mcs_max_bps_hz, out=budget)
        budget *= spec.bw_nom_hz * 1.e-6
        budget *= gamma >= 10. ** (spec.min_sinr_db / 10.)
    return dict(free_cap=cap, free_sinr=sinr, free_flow_cap=cap[indices])


@contextmanager
def allocation_receipt(previous):
    """Only the prior settlement's support bits can reach the interpreter."""
    value = None
    if previous is not None:
        t, y = previous
        if (type(t) is not int or t < 1 or not y or
                any(type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 1 for v in y)):
            raise ValueError("Invalid C2 settlement")
        value = (t, tuple(v > 0 for v in y))
    token = _availability.set(value)
    try:
        yield
    finally:
        _availability.reset(token)


def _endpoint_mask(cfg):
    last = _availability.get()
    if last is None:  # no evidence at start, or independent development check
        return [True] * cfg["n_flows"]
    t, bits = last
    if t + 1 != cfg["step_t"] or len(bits) != cfg["n_nodes"]:
        raise ValueError("Stale or misaligned C2 settlement")
    return [bits[i] and bits[j] for i, j in zip(cfg["src_node"], cfg["dst_node"], strict=True)]


def _permissions(physics, cfg):
    """Fresh Boolean projections of the candidate's state, never a channel oracle."""
    import numpy as np
    alive = np.asarray(physics["alive"], dtype=bool)
    los = np.asarray(physics["los_mat"], dtype=bool)
    live = alive[:, None] & alive[None, :]
    bands = np.stack((live, live, live & los), axis=-1)
    flows = bands[cfg["src_node"], cfg["dst_node"], cfg["link_type"]]
    bands.setflags(write=False)
    flows.setflags(write=False)
    return dict(band_permitted=bands.tolist(), flow_permitted=flows.tolist())


def _serve():
    sandbox._restrict_worker()
    from agents.interpreter import evaluate_rule
    for _ in range(4096):
        line = sys.stdin.buffer.readline(sandbox._MAX_BYTES + 1)
        if not line:
            return
        if not line.endswith(b"\n"):
            raise ValueError("Truncated request")
        request = sandbox._unpack(line[:-1])
        sandbox._check_request(**request)
        try:
            result = evaluate_rule(request["source"], request["function"], request["args"])
            reply = sandbox._pack(dict(value=result))
        except Exception as exc:
            reply = sandbox._pack(dict(error=type(exc).__name__))
        sys.stdout.buffer.write(reply + b"\n")
        sys.stdout.buffer.flush()


@contextmanager
def isolated():
    """Use the legacy byte limits, interpreter and Windows Job for one cell only."""
    from eval_suite import candidates
    from eval_suite.bindings import public_closure

    if threading.current_thread() is not threading.main_thread() or candidates.run_rule != sandbox.run_rule:
        raise RuntimeError("Requires a dedicated main-thread evaluator")
    with tempfile.TemporaryDirectory(prefix="aero-v3-") as cwd, public_closure():
        env = {k: os.environ[k] for k in ("WINDIR", "SYSTEMROOT") if k in os.environ}
        env.update(TEMP=cwd, TMP=cwd, TMPDIR=cwd, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        args = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker"]
        with subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              close_fds=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            def exchange(payload):
                proc.stdin.write(payload + b"\n")
                proc.stdin.flush()
                raw = proc.stdout.readline(sandbox._MAX_BYTES + 1)
                if not raw.endswith(b"\n"):
                    raise RuntimeError("Rule worker failed")
                return sandbox._unpack(raw[:-1])

            def run_rule(source, function, args):
                if function == "step_physics":
                    cfg = dict(args[-1], **motion_bounds())
                    if "turn_vel" in source:
                        cfg["turn_vel"] = turn_velocity(args[0]["vel"], args[1]["accel"]).tolist()
                    args = [*args[:-1], cfg]
                elif function == "step_comm":
                    cfg = dict(args[-1])
                    if any(key in source for key in ("free_cap", "free_sinr", "free_flow_cap")):
                        physics, _, action, _ = args
                        radio = free_radio(physics["pos"], physics["alive"], physics["los_mat"],
                                           action["tx_power_scale"], cfg["src_node"],
                                           cfg["dst_node"], cfg["link_type"])
                        cfg.update({k: v.tolist() for k, v in radio.items()})
                    if "c2_endpoints" in source:
                        cfg["c2_endpoints"] = _endpoint_mask(cfg)
                    if "band_permitted" in source or "flow_permitted" in source:
                        cfg.update(_permissions(args[0], cfg))
                    args = [*args[:-1], cfg]
                payload = dict(source=source, function=function, args=args, validate=False)
                sandbox._check_request(**payload)
                try:
                    reply = pool.submit(exchange, sandbox._pack(payload)).result(timeout=3.)
                except TimeoutError:
                    proc.kill()
                    raise
                if set(reply) == {"error"}:
                    return sandbox.RuleResult(False, error=sandbox.RuntimeErrorReport(
                        function, reply["error"], "Rejected", None, ()))
                if set(reply) != {"value"}:
                    raise RuntimeError("Unexpected reply")
                return sandbox.RuleResult(True, reply["value"])

            with ThreadPoolExecutor(1) as pool:
                try:
                    candidates.run_rule = run_rule
                    yield
                finally:
                    candidates.run_rule = sandbox.run_rule
                    if proc.poll() is None:
                        proc.stdin.close()
                        try:
                            proc.wait(timeout=3.)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()


if __name__ == "__main__":
    _serve()
