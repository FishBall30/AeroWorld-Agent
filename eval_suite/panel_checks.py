"""checks on the submitted panel source, not a historical certificate.

Formal checks use exact reals in separate one-slot local projections. Every
counterexample includes the projected arguments in signature order. Fractions
are strings, Booleans stay Boolean. A projected state need not be reachable
or even embeddable in the full simulator. The complementary full-size checks
are finite development tests and do not discharge symbolic obligations.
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

import numpy as np
import z3

from agents import smt_process as transport
from agents.dsl_spec import MAX_SOURCE, MODULE_SIGNATURES
from agents.records import digest as source_digest
from agents.smt_lift import UnboundField, lift
from eval_suite import assessment, candidates, panel, views
from truth_bench.env import AeroNetTruthEnv
from truth_bench.state_types import GlobalState


_GROUPS = ("C1", "C2", "mission", "C3", "C4", "hidden_zero")
_PUBLIC = dict(n_nodes=32, n_subnets=6, n_flows=108, dt_s=1, horizon=50,
               terrain_peaks=0, bg_load_factor=.5)
_OBS_DOMAIN = dict(pos=(0, 30000), vel=(-120, 120), energy=(0, 1_000_000), alive=(0, 1),
                   sample_step=(0, 50), aoi_s=(0, 12), confidence=(0, 1), cap_mbps=(0, 480),
                   slice_w=(0, 1), progress=(0, 1), closed=(0, 1),
                   local_queue_mb=(0, 2160), local_sla=(0, 1))
_FORMAL_SCOPE = (
    "Independent one-slot QF_LRA projections, 1 s, no terrain. One node, "
    "one three-band link, one six-share row with requests all 1, one flow, "
    "one five-stage chain with rate 0.25 and free readiness bits. Layer "
    "preconditions are independent, not a composed reachability argument. "
    "C3 checks field access only. C4 uses one real scalar "
    "per field, viewer 0, independent shared visibility bits, fixed public metadata."
)
_UNCOVERED = [
    "No multi-slot induction, reachability, full tensor shapes or cross-coordinate lifting",
    "No IEEE-754, timing, exception or mask-generation noninterference guarantee",
    "No full speed norm, turn dynamics, terrain or continuous Shannon bound",
    "No scheduler, flow conservation, graph equivalence or task closure proof",
    "No observation utility or score guarantee",
]


def _identity(modules):
    if (type(modules) is not dict or len(modules) != 4
            or any(type(k) is not str or type(v) is not str or len(v) > MAX_SOURCE
                   for k, v in modules.items()) or modules.keys() != MODULE_SIGNATURES.keys()):
        return None
    try:
        return source_digest(modules)
    except UnicodeEncodeError:
        return None


def _exact(model, item):
    if isinstance(item, dict):
        return {k: _exact(model, v) for k, v in item.items()}
    if isinstance(item, (tuple, list)):
        return [_exact(model, x) for x in item]
    value = model.eval(item, model_completion=True)
    if z3.is_bool(value):
        return z3.is_true(value)
    return str(value.as_fraction())


def _number(x):
    return z3.RealVal(str(x))


class _Domain:
    def __init__(self):
        self.constraints = []

    def real(self, name, lo, hi):
        x = z3.Real(name)
        self.constraints.extend((x >= _number(lo), x <= _number(hi)))
        return x

    def row(self, name, ranges):
        return tuple(self.real(f"{name}_{i}", lo, hi) for i, (lo, hi) in enumerate(ranges))


def _inputs(domain):
    r, row = domain.real, domain.row
    vel = row("vel", [(-60, 60), (-60, 60), (-18, 18)])
    alive = z3.Bool("alive")
    energy = r("energy", 0, 1_000_000)
    domain.constraints.extend([z3.Implies(alive, energy > 0),
                               z3.Implies(z3.Not(alive), z3.And(*[v == 0 for v in vel]))])
    physics = dict(pos=row("pos", [(0, 30000), (0, 30000), (150, 6500)]),
                   vel=vel, energy=energy, alive=alive, los_mat=z3.Bool("current_los"))
    action = dict(accel=row("a", [(-.6, .6)] * 3), slice_w_req=(_number(1),) * 6,
                  tx_power_scale=r("power", .7, 1.3), flow_rate_req=r("request", 0, 8))
    shares = row("share", [(0, 1)] * 6)
    caps = row("cap", [(0, 20), (0, 120), (0, 480)])
    scale = r("scale", .15, 1)
    domain.constraints.append(z3.Sum(shares) <= 1)
    domain.constraints.extend(x <= scale * limit for x, limit in zip(caps, (20, 120, 480)))
    comm = dict(sinr_linear=row("gamma", [(0, 1023)] * 3), cap_mbps=caps,
                jam_power_w=row("jam", [(0, 1)] * 3), bw_scale=scale, slice_w=shares,
                queue_mb=r("queue", 0, 20), drop_mb=r("drop", 0, 8),
                flow_rate_mbps=r("rate", 0, 8), flow_delay_ms=r("delay", 0, 20000),
                flow_plr=r("plr", 0, 1), flow_aoi_s=r("age", 0, 50),
                flow_sla_ok=z3.Bool("sla"), flow_delivered=z3.Bool("delivered"),
                flow_band=_number(2))
    stages = row("stage", [(0, 1)] * 5)
    mission = dict(dag_progress=stages, subnet_closed=z3.Bool("closed"),
                   subnet_lct_s=r("lct", -1, 50))
    common = {k: _number(v) for k, v in _PUBLIC.items()}
    common.update(step_t=_number(1), stage_step_rate=_number(.25),
                  arrival_rate_mbps=r("arrival", 0, 8), src_node=_number(0),
                  dst_node=_number(1), link_type=_number(2), subnet_id=_number(0))
    active = z3.And(alive, z3.Bool("destination_alive"))
    ready = tuple(z3.Bool(f"ready_{i}") for i in range(5))
    parents = (z3.BoolVal(True), *(s == 1 for s in stages[:-1]))
    return (
        (physics, action, dict(common, alive_xyz=(alive,))),
        (physics, comm, action, dict(common, live_row=(alive,), live_pair=(active,),
                                    connected=z3.And(active, physics["los_mat"]), last_cap=caps[2],
                                    same_link_demand=r("joint", 0, 128))),
        (comm, mission, dict(common, stage_delta=(_number(.25),), stage_ready=ready,
                             parents_done=parents, all_done=z3.And(*[s == 1 for s in stages]))),
    )


def _translate(source, name, args, expected):
    result = lift(source, name, dict(zip(MODULE_SIGNATURES[name], args, strict=True)))
    if type(result.value) is not dict or result.value.keys() != expected.keys():
        raise ValueError("output_roster")
    for k, ref in expected.items():
        val = result.value[k]
        if type(ref) is tuple:
            if type(val) is not tuple or len(val) != len(ref):
                raise ValueError("output_width")
            val, ref = val[0], ref[0]
        if not z3.is_expr(val) or z3.is_bool(val) != z3.is_bool(ref):
            raise ValueError("output_sort")
    return result


def _properties(group, args, new):
    if group == "C1":
        prev = args[0]
        return {"energy": z3.And(new["energy"] >= 0, new["energy"] <= prev["energy"]),
                "altitude": z3.And(new["pos"][2] >= 150, new["pos"][2] <= 6500),
                "vertical_speed": z3.And(new["vel"][2] >= -18, new["vel"][2] <= 18),
                "exit": z3.Implies(z3.Not(prev["alive"]), z3.And(
                    z3.Not(new["alive"]), *[v == 0 for v in new["vel"]],
                    *[a == b for a, b in zip(prev["pos"], new["pos"])]))}
    if group == "C2":
        caps, w, scale, queue = (new[k] for k in ("cap_mbps", "slice_w", "bw_scale", "queue_mb"))
        return {"queue": z3.And(queue >= 0, queue <= 20),
                "share": z3.And(z3.Sum(w) <= 1, *[x >= 0 for x in w]),
                "scale": z3.And(scale >= _number(.15), scale <= 1),
                "capacity": z3.And(*[z3.And(x >= 0, x <= scale * limit)
                                     for x, limit in zip(caps, (20, 120, 480))]),
                "sens_los": z3.Implies(z3.Not(args[0]["los_mat"]), caps[2] == 0)}
    before, cfg = args[1]["dag_progress"], args[2]
    after = new["dag_progress"]
    return {"progress": z3.And(*[z3.And(x >= p, x <= 1) for x, p in zip(after, before)]),
            "gating": z3.And(*[z3.Implies(x > p, z3.And(r, a)) for x, p, r, a in
                                zip(after, before, cfg["stage_ready"], cfg["parents_done"])])}


def _query(domain, claims, inputs, outputs, deadline):
    solver = z3.SolverFor("QF_LRA")
    solver.add(*domain.constraints)
    result = dict(obligations=list(claims))
    for base in (True, False):
        budget = int(1000 * transport._remaining(deadline))
        if budget < 1:
            raise TimeoutError
        solver.set(timeout=budget)
        if not base:
            solver.add(z3.Not(z3.And(*claims.values())))
        answer = solver.check()
        if answer == z3.unknown or (base and answer != z3.sat):
            return dict(result, status="unknown", reason="solver_or_empty_domain")
    if answer == z3.unsat:
        return dict(result, status="proved")
    model = solver.model()
    failed = [k for k, claim in claims.items() if z3.is_false(model.eval(claim, model_completion=True))]
    if "eager_domains" in failed:
        # A totalized solver expression at an undefined interpreter input is
        # evidence only of the domain failure, never of a numerical disclosure.
        return dict(result, status="counterexample", violated=["eager_domains"],
                    witness=dict(arguments=_exact(model, inputs)))
    return dict(result, status="counterexample", violated=failed,
                witness=dict(arguments=_exact(model, inputs), outputs=_exact(model, outputs)))


def _transition(modules, i, deadline):
    group, name = _GROUPS[i], tuple(MODULE_SIGNATURES)[i]
    domain = _Domain()
    args = _inputs(domain)[i]
    old = args[0 if i == 0 else 1]
    lifted = _translate(modules[name], name, args, old)
    claims = _properties(group, args, lifted.value)
    claims["eager_domains"] = z3.And(*lifted.conditions)
    verdict = _query(domain, claims, [args], [lifted.value], deadline)
    verdict["reads"] = sorted({name for name, _ in lifted.reads})
    return verdict


def _observation(modules, deadline):
    domain = _Domain()
    masks = {k: z3.Bool("visible_" + k) for k in views.FIELDS}
    cfg = {k: _number(v) for k, v in _PUBLIC.items()}
    inputs, results = [], []
    name = "filter_observation"
    for suffix in ("a", "b"):
        fields = {k: domain.real(k + "_" + suffix, *_OBS_DOMAIN[k]) for k in views.FIELDS}
        args = (fields, _number(0), masks, cfg)
        inputs.append(args)
        results.append(_translate(modules[name], name, args, fields))
    for k in views.FIELDS:
        domain.constraints.append(z3.Implies(masks[k], inputs[0][0][k] == inputs[1][0][k]))
    a, b = results
    claims = {k: a.value[k] == b.value[k] for k in views.FIELDS}
    zeros = {k: z3.Implies(z3.Not(masks[k]), a.value[k] == 0) for k in views.FIELDS}
    claims["eager_domains"] = z3.And(*a.conditions, *b.conditions)
    zeros["eager_domains"] = z3.And(*a.conditions)
    return {key: _query(domain, test, inputs, [a.value, b.value], deadline)
            for key, test in (("C4", claims), ("hidden_zero", zeros))}


def _worker(modules, deadline):
    try:
        candidates.Candidate(modules)
    except panel.ContractError:
        return {k: dict(status="invalid") for k in _GROUPS}
    checks = {}
    for i, group in enumerate(("C1", "C2", "mission", "C4")):
        try:
            if group == "C4":
                checks.update(_observation(modules, deadline))
            else:
                checks[group] = _transition(modules, i, deadline)
        except UnboundField as exc:
            checks[group] = dict(status="unsupported", reason="unbound_field", line=exc.line)
        except (ValueError, TypeError, KeyError, IndexError):
            checks[group] = dict(status="unsupported", reason="outside_projection")
        except (z3.Z3Exception, ArithmeticError):
            checks[group] = dict(status="unknown", reason="translation_or_solver")
    checks.setdefault("hidden_zero", dict(status=checks["C4"]["status"]))
    # The translator can only resolve names from the declared phase bindings.
    # Failed translation cannot establish that every field access was checked.
    scoped = all(checks[k]["status"] in ("proved", "counterexample") for k in _GROUPS[:3])
    checks["C3"] = dict(status="checked" if scoped else "unsupported",
                        obligations=["declared_layer_reads_only"])
    return checks


def _isolate(modules, deadline):
    """Reuse existing bounded byte transport and supervise this fixed worker."""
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


def formal(modules: dict) -> dict:
    """Require all projected obligations. An unknown or unlifted group never passes."""
    start = time.perf_counter_ns()
    digest = _identity(modules)
    try:
        if not digest:
            raise ValueError
        deadline = start + 2_000_000_000
        checks = _isolate(modules, deadline)
        transport._remaining(deadline)
    except (TimeoutError, subprocess.TimeoutExpired):
        checks = {k: dict(status="timeout") for k in _GROUPS}
    except ValueError:
        checks = {k: dict(status="invalid") for k in _GROUPS}
    except (OSError, RuntimeError):
        checks = {k: dict(status="unknown") for k in _GROUPS}
    ok = all(checks[k]["status"] == ("checked" if k == "C3" else "proved") for k in _GROUPS)
    summary = []
    for key, item in checks.items():
        suffix = ",".join(item.get("violated", []))
        summary.append(f"{key}={item['status']}" + (f"({suffix})" if suffix else ""))
    return dict(ok=ok, summary="Single-slot real projections. " + ", ".join(summary),
                scope=_FORMAL_SCOPE, source_sha256=digest, checks=checks,
                observation_bounds={k: list(v) for k, v in _OBS_DOMAIN.items()},
                public=_PUBLIC.copy(), uncovered=_UNCOVERED.copy(), solver=z3.get_version_string(),
                elapsed_ms=(time.perf_counter_ns()-start)/1.e6)


_CASES = ((730301, .15, .125), (730302, .29, .3125))


def _stress(modules, seed, scale, fraction):
    """One low-service warm-up, then a forecast from that public current state."""
    scenario = dict(scenario_id="boundary_dev", group="A", context_text="Synthetic survey.",
                    n_nodes=32, n_subnets=7, n_flows=119, horizon=2, dt_s=1.,
                    terrain_peaks=[], bg_load_factor=1., bw_scale_nominal=scale,
                    node_churn_step=1, node_churn_ratio=fraction)
    # Static assignments are derived from a separate event-free twin. The
    # warm-up is already settled when the current panel is released. Do not
    # transfer any true report history, event schedule or environment handles.
    _, cfg = panel.start(scenario, seed)
    env = AeroNetTruthEnv(scenario)
    env.reset(seed=seed)
    warm = panel.action_at(cfg, 1)
    warm["flow_rate_req"].fill(0.)
    initial, _ = env.step(panel.joint(warm))
    old = panel.state_dict(initial, cfg)
    before = GlobalState(step_t=1, **old)
    action = panel.action_at(cfg, 2)
    action["slice_w_req"] *= 2.
    action["flow_rate_req"] *= 2.
    model = candidates.Candidate(modules)
    model.t = 1
    new = model.step(old, action, cfg)
    after = assessment.advance(before, new, cfg["dt_s"])
    values, masks = views.pack(after, *assessment.roles(cfg), cfg["dt_s"])
    obs = candidates.check_observation(model, values, masks, cfg)
    cvr = env.check_hard_invariants(before, after)
    bad = [key for key, failed in assessment.extra_checks(before, after, cfg, action).items() if failed]
    expected_age = cfg["dt_s"] + np.where(after.flow_delivered, after.flow_delay_ms / 1000.,
                                          before.flow_aoi_s)
    if np.any(np.abs(expected_age - after.flow_aoi_s) > 1.e-6):
        bad.append("age")
    if cvr:
        bad.append("invariants")
    if obs["violating_viewers"] or obs["visible_mismatch"]:
        bad.append("observation")
    truth, measures = env.step(panel.joint(action))
    if measures.cvr_violations:
        raise ValueError("Invalid independent reference")
    _, scaled = assessment.errors(new, truth)
    requested = action["slice_w_req"]
    competing = (requested.sum(axis=1) > 1.) & ((requested > 0).sum(axis=1) >= 2) & initial.alive
    return dict(status="failed" if bad else "passed", violated=bad, cvr=int(cvr),
                inactive=int((~before.alive).sum()), competing=int(competing.sum()),
                observation={k: int(v) for k, v in obs.items()}, scaled_rmse=scaled,
                initial_sha256=panel.fingerprint(old, cfg), action_sha256=panel.fingerprint(action))


def red_team(modules: dict) -> dict:
    """Two fixed independent stress tests. Prediction residuals are descriptive."""
    start = time.perf_counter_ns()
    digest = _identity(modules)
    checks, summary = {}, []
    for index, (seed, scale, fraction) in enumerate(_CASES, 1):
        try:
            if not digest:
                raise panel.ContractError("invalid", "modules")
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                result = _stress(modules, seed, scale, fraction)
        except panel.ContractError as exc:
            result = dict(status="invalid", violated=[exc.category], location=exc.field)
        except (ArithmeticError, TypeError, ValueError, RuntimeError, IndexError, KeyError):
            result = dict(status="unknown", violated=["incomplete_trial"])
        checks[str(index)] = dict(result, seed=seed, bandwidth_fraction=scale, exit_fraction=fraction)
        detail = ",".join(result["violated"]) or "checks passed"
        obs = result.get("observation")
        if obs:
            detail += f", affected viewers={obs['violating_viewers']}/{obs['viewers']}"
        summary.append(f"At {100*scale:.0f}% bandwidth, {detail}")
    return dict(ok=all(item["status"] == "passed" for item in checks.values()),
                summary="Synthetic development. " + ". ".join(summary) + ".",
                scope="Two 32-node one-step tests after warm-up. Fixed-mask hidden-cell perturbation.",
                source_sha256=digest, checks=checks,
                uncovered=["No adaptive search, long-horizon coverage or universal noninterference",
                           "State residuals are diagnostic, with no accuracy acceptance threshold"],
                elapsed_ms=(time.perf_counter_ns()-start)/1.e6)


if __name__ == "__main__":
    limit = int(sys.argv[2])
    try:
        payload = transport._decode(sys.stdin.buffer.read(transport._LIMIT + 1), limit)
        answer = _worker(payload["modules"], limit)
        sys.stdout.buffer.write(transport._encode(answer, limit))
    except TimeoutError:
        raise SystemExit(transport._EXPIRED)
