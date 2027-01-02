"""Two-step local counterexample search, separate from the one-slot audit.

The pair reuses the first supply transition instead of giving slot 2 a fresh
independent queue. The source sees a single flow, constant arrival, six equal
requests, and a fixed destination. All arithmetic is real in this abstraction.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

if __name__ == "__main__":
    if not (sys.flags.isolated and sys.dont_write_bytecode and len(sys.argv) == 3
            and sys.argv[1] == "--worker"):
        raise SystemExit(1)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import z3

from agents import smt_process as transport
from agents.smt_lift import UnboundField
from eval_suite import candidates, panel, panel_checks as single, views

GROUPS = ("composed", "viewer_0", "viewer_31")


def _two_slots(modules, deadline):
    domain = single._Domain()
    (old, action, ph_cfg), (_, comm, _, comm_cfg), _ = single._inputs(domain)
    dst_live = z3.Bool("destination_alive")
    src = modules["step_physics"]
    radio = modules["step_comm"]
    claims, inputs, outputs, conditions = {}, [], [], []
    for t in (1, 2):
        if t == 2:
            action = dict(action, accel=domain.row("next_acc", [(-.6, .6)]*3),
                          tx_power_scale=domain.real("next_power", .7, 1.3),
                          flow_rate_req=domain.real("next_request", 0, 8))
        physical = (old, action, dict(ph_cfg, step_t=single._number(t), alive_xyz=(old["alive"],)))
        motion = single._translate(src, "step_physics", physical, old)
        conditions.extend(motion.conditions)
        updated = motion.value
        active = z3.And(updated["alive"], dst_live)
        amount = comm["queue_mb"] + comm_cfg["arrival_rate_mbps"]
        request = action["flow_rate_req"]
        info = dict(comm_cfg, step_t=single._number(t), live_pair=(active,),
                    live_row=(updated["alive"],), connected=z3.And(active, updated["los_mat"]),
                    last_cap=comm["cap_mbps"][2], same_link_demand=z3.If(amount < request, amount, request))
        layers = (updated, comm, action, info)
        network = single._translate(radio, "step_comm", layers, comm)
        conditions.extend(network.conditions)
        out = network.value
        # Match the original projection, but compose the actual layer outputs.
        stage = single._properties("C1", physical, updated)
        stage.update(single._properties("C2", layers, out))
        rate = out["flow_rate_mbps"]
        stage.update(
            zero_velocity=z3.Implies(z3.Not(updated["alive"]), z3.And(*[v == 0 for v in updated["vel"]])),
            positive_energy=z3.Implies(updated["alive"], updated["energy"] > 0),
            dead_link=z3.Implies(z3.Not(active), z3.And(rate == 0, *[c == 0 for c in out["cap_mbps"]])),
            balance=amount == out["queue_mb"] + out["drop_mb"] + rate,
            service=z3.And(rate >= 0, rate <= request, rate <= out["cap_mbps"][2],
                           out["flow_band"] == 2, out["drop_mb"] >= 0,
                           z3.Implies(out["flow_delivered"], rate > 0)))
        claims.update({f"t{t}_{key}": value for key, value in stage.items()})
        inputs.append((physical, layers))
        outputs.append((updated, out))
        old, comm = updated, out
    claims["eager_domains"] = z3.And(*conditions)
    return single._query(domain, claims, inputs, outputs, deadline)


def _viewer(modules, deadline, viewer):
    domain = single._Domain()
    masks = {k: z3.Bool("visible_" + k) for k in views.FIELDS}
    cfg = {k: single._number(v) for k, v in single._PUBLIC.items()}
    inputs, outputs, conditions = [], [], []
    for suffix in ("a", "b"):
        fields = {k: domain.real(k+"_"+suffix, *single._OBS_DOMAIN[k]) for k in views.FIELDS}
        args = (fields, single._number(viewer), masks, cfg)
        result = single._translate(modules["filter_observation"], "filter_observation", args, fields)
        inputs.append(args)
        outputs.append(result.value)
        conditions.extend(result.conditions)
    claims = {"eager_domains": z3.And(*conditions)}
    for k in views.FIELDS:
        domain.constraints.append(z3.Implies(masks[k], inputs[0][0][k] == inputs[1][0][k]))
        claims["pair_"+k] = outputs[0][k] == outputs[1][k]
        claims["payload_"+k] = outputs[0][k] == z3.If(masks[k], inputs[0][0][k], 0)
    return single._query(domain, claims, inputs, outputs, deadline)


def _worker(modules, deadline):
    candidates.Candidate(modules)
    groups = {}
    for key in GROUPS:
        try:
            groups[key] = (_two_slots(modules, deadline) if key == "composed" else
                           _viewer(modules, deadline, int(key.split("_")[1])))
        except UnboundField as exc:
            groups[key] = dict(status="unsupported", reason="unbound_field", line=exc.line)
        except (TypeError, ValueError, KeyError, IndexError, RecursionError):
            groups[key] = dict(status="unsupported", reason="translation_or_projection")
        except (z3.Z3Exception, ArithmeticError):
            groups[key] = dict(status="unknown", reason="solver_or_numeric")
    return groups


def _isolate(modules, deadline):
    with tempfile.TemporaryDirectory() as folder:
        env = {k: os.environ[k] for k in ("WINDIR", "SYSTEMROOT") if k in os.environ}
        env.update(TMP=folder, TEMP=folder, TMPDIR=folder, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        windows = sys.platform == "win32"
        executable = sys.executable
        if windows and sys.prefix != sys.base_prefix:
            executable, env["__PYVENV_LAUNCHER__"] = sys._base_executable, sys.executable
        data = transport._encode(dict(modules=modules), deadline)
        with subprocess.Popen(
            [executable, "-I", "-B", str(Path(__file__).resolve()), "--worker", str(deadline)],
            env=env, cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, bufsize=0, close_fds=True,
            creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
        ) as proc:
            close = None
            try:
                if windows:
                    close = transport._windows_job(proc)
                return transport._pipes(proc, data, deadline)
            finally:
                if proc.poll() is None:
                    proc.kill()
                if close:
                    close()


def formal(modules):
    """One deadline including process startup, validation, solver and wire I/O."""
    start = time.perf_counter_ns()
    ident = single._identity(modules)
    deadline = start + 2_000_000_000
    try:
        if not ident:
            raise ValueError("Invalid input")
        candidates.Candidate(modules)
        checks = _isolate(modules, deadline)
        if set(checks) != set(GROUPS):
            raise RuntimeError("Incomplete check set")
        transport._remaining(deadline)
    except (TimeoutError, subprocess.TimeoutExpired):
        checks = {k:dict(status="timeout") for k in GROUPS}
    except (OSError, RuntimeError):
        checks = {k:dict(status="unknown") for k in GROUPS}
    except (ValueError, RecursionError, panel.ContractError):
        checks = {k:dict(status="invalid") for k in GROUPS}
    return dict(scope="2 ordered physics/radio steps with one Sens flow, 2 scalar viewer projections",
                public=single._PUBLIC.copy(), checks=checks, compiler="QF_LRA",
                solver=z3.get_version_string(), elapsed_ms=(time.perf_counter_ns()-start)/1.e6,
                source_sha256=ident, ok=all(checks[k]["status"] == "proved" for k in GROUPS))


if __name__ == "__main__":
    limit = int(sys.argv[2])
    try:
        payload = transport._decode(sys.stdin.buffer.read(transport._LIMIT + 1), limit)
        answer = _worker(payload["modules"], limit)
        sys.stdout.buffer.write(transport._encode(answer, limit))
    except TimeoutError:
        raise SystemExit(transport._EXPIRED)
