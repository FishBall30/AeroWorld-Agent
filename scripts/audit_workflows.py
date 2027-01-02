"""Check §2.2–2.3 on default-action rollouts. Write JSON to stdout, or use
--jsonl PATH for exclusive, incremental evaluator evidence with a final summary.

The slot reference consumes SINR and allocated rates. It recomputes capacity
and flow outcomes, then independently replays workflow progress. The former
majority rule is applied only as a paired comparison on today's input traces.
Zero capacity refers only to the assigned link during the observed slots.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from contextlib import nullcontext
from pathlib import Path

import networkx as nx
import numpy as np
import scipy
import yaml

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from truth_bench import SCENARIO_DIR, AeroNetTruthEnv

SEEDS = (42, 1024, 2026)
STEPS = 50
SUPPLEMENTAL = {"A04", "A05", "A09"}
TARGET_FLOW = 18


def replay(subnets, flows, passes: np.ndarray, *, legacy: bool = False) -> np.ndarray:
    """Reconstruct each stage's full time series in topological order."""
    trace = np.zeros((len(passes), len(subnets), max(s.n_stages for s in subnets)))
    for m, subnet in enumerate(subnets):
        graph = nx.DiGraph()
        graph.add_nodes_from(range(subnet.n_stages))
        graph.add_edges_from(subnet.edges)
        for u in nx.topological_sort(graph):
            inputs = [i for i, f in enumerate(flows)
                      if f.subnet_id == subnet.subnet_id and f.stage_idx == u]
            ready = passes[:, inputs].all(axis=1)
            if legacy and inputs:
                critical = [i for i in inputs if flows[i].is_critical]
                fraction = passes[:, inputs].mean(axis=1)
                ready = passes[:, critical].all(axis=1) & (fraction >= (.5 if critical else .6))
            for parent in graph.predecessors(u):
                # Slot 1 sees zero progress at reset. Later slots see the previous row.
                ready &= np.r_[False, trace[:-1, m, parent] == 1.]
            trace[:, m, u] = np.minimum(1., np.cumsum(ready * subnet.stage_step_rate))
    return trace


def _completion(trace, subnets):
    # With initially zero progress in a finite DAG, finishing every sink is
    # equivalent to finishing every stage. Exclude right-hand padding.
    closed = np.column_stack([(trace[:, m, :s.n_stages] == 1.).all(axis=1)
                              for m, s in enumerate(subnets)])
    return closed, np.where(closed[-1], 1 + closed.argmax(axis=0), -1)


def check_roster(env):
    """Validate the instantiated flow sequence, not just the YAML counts."""
    size = env.cfg.get("n_flows", env.n_flows)
    if size < 100 or len(env.flows) != size or [f.flow_id for f in env.flows] != list(range(size)):
        raise AssertionError(f"{env.scenario_id} expected {size} consecutive flow IDs")
    if env.cfg.get("group") == "B":
        f = env.flows[TARGET_FLOW]
        if (env.cfg.get("target_flow_id") != TARGET_FLOW
                or (env.n_nodes, len(env.subnets), size) != (32, 6, 108)
                or (f.src_node, f.dst_node, f.subnet_id) != (0, 1, 1)):
            raise AssertionError("Invalid diagnostic subnet or target flow")


def check_availability(cfg, t, alive):
    """Expected cumulative withdrawals, including the first half of an odd total."""
    n = cfg.get("n_nodes", len(alive))
    total = round(n * cfg.get("node_churn_ratio", 0.))
    duration = cfg.get("churn_duration_steps", 1)
    elapsed = min(duration, max(0, t - cfg.get("node_churn_step", 9999) + 1))
    lost = (total * elapsed + duration - 1) // duration
    if "relay_failure_step" in cfg:
        failed = t >= cfg["relay_failure_step"]
        if bool(alive[cfg["relay_node_id"]]) == failed:
            raise AssertionError("Incorrect relay alive state")
        lost += int(failed)
    if alive.shape != (n,) or alive.dtype != bool or int(alive.sum()) != n - lost:
        raise AssertionError(f"Expected {n - lost} alive nodes at slot {t}")


def check_reset(env, initial):
    check_roster(env)
    check_availability(env.cfg, 0, initial.alive)
    if initial.step_t != 0 or initial.bw_scale != env.cfg.get("bw_scale_nominal", 1.):
        raise AssertionError(f"{env.scenario_id} invalid initial step or bandwidth")
    if any(a.any() for a in (initial.queue_mb, initial.flow_aoi_s, initial.flow_delivered,
                              initial.dag_progress, initial.subnet_closed)) or (initial.subnet_lct_s != -1.).any():
        raise AssertionError(f"{env.scenario_id} service or progress before slot 1")
    if env.cfg.get("group") == "B":
        reserved = env.cfg.get("priority_reservation", .5)
        np.testing.assert_allclose(initial.slice_w[0, :2], [reserved, 1. - reserved],
                                   atol=1e-12, rtol=0., err_msg="initial reservation")


def check_slot(env, prev, state, seed):
    """Reference reconstruction from the emitted SINR, service and configured events.

    This checks the postconditions of a default-action rollout. It cannot
    independently validate propagation physics or the empirical loss model.
    """
    t = state.step_t

    def compare(name, expected):
        actual = getattr(state, name)
        if isinstance(actual, np.ndarray) and actual.dtype == bool:
            np.testing.assert_array_equal(actual, expected, err_msg=name)
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-9,
                                       equal_nan=False, err_msg=name)

    cfg = env.cfg
    bw = cfg.get("bw_scale_nominal", 1.)
    if t >= cfg.get("ood_start_t", 9999):
        bw = cfg.get("bw_scale_ood", bw)
    compare("bw_scale", bw)
    compare("slice_w", prev.slice_w)
    check_availability(cfg, t, state.alive)
    if np.any(~prev.alive & state.alive):
        raise AssertionError("alive mask resurrected a failed node")
    # Check activity by slot, without reusing the propagation model.
    active = any(source.get("active_start_t", 0) <= t <= source.get("active_end_t", 1000)
                 and source["power_w"] > 0. for source in cfg.get("jammers", []))
    if np.any(state.jam_power_w > 0.) != active:
        raise AssertionError("Unexpected jam_power_w activity")
    gamma = state.sinr_linear
    if (gamma.shape != (env.n_nodes, env.n_nodes, 3) or not np.isfinite(gamma).all()
            or (gamma < 0.).any()):
        raise AssertionError("Invalid sinr_linear")
    floor = np.array([10. ** (s.min_sinr_db / 10.) for s in env.link_specs])
    ceilings = np.array([s.mcs_max_bps_hz for s in env.link_specs])
    widths = np.array([s.bw_nom_hz for s in env.link_specs])
    efficiency = np.minimum(np.log1p(gamma) / np.log(2.), ceilings)
    compare("cap_mbps", np.where(gamma >= floor, efficiency * bw * widths / 1e6, 0.))
    i, j, band = (np.array(v) for v in zip(*[
        (f.src_node, f.dst_node, f.link_type) for f in env.flows
    ]))
    compare("flow_band", band)
    rate = state.flow_rate_mbps
    incoming = np.array([f.arrival_rate_mbps for f in env.flows]) * env.dt_s
    backlog = prev.queue_mb + incoming - rate * env.dt_s
    if (backlog < -1e-9).any():
        raise AssertionError("service exceeded available traffic")
    queue = np.clip(backlog, 0., env.max_queue_mb)
    drop = np.maximum(0., backlog - env.max_queue_mb)
    compare("queue_mb", queue)
    compare("drop_mb", drop)
    retention = np.where(rate > 0., 1. - .05 * np.exp(-.35 * gamma[i, j, band]), 0.)
    plr = 1. - retention * np.maximum(0., 1. - drop / incoming)
    compare("flow_plr", plr)
    dist = np.linalg.norm(state.pos[i] - state.pos[j], axis=1)
    delay = queue / np.maximum(rate, 1e-6) + np.maximum(dist, 10.) / 299792458.
    if "virtual_delay_ms" in cfg:
        delay[cfg["target_flow_id"]] += cfg["virtual_delay_ms"] / 1000.
    compare("flow_delay_ms", delay * 1000.)
    u = np.random.default_rng([seed, t, 0x414f49]).random(len(env.flows))
    delivered = (rate > 0.) & (u >= plr)
    compare("flow_delivered", delivered)
    age = np.where(delivered, delay, prev.flow_aoi_s) + env.dt_s
    compare("flow_aoi_s", age)
    sla = ((rate >= np.array([f.min_rate_mbps for f in env.flows]) - 1e-9)
           & (delay * 1000. <= np.array([f.max_delay_ms for f in env.flows]) + 1e-9)
           & (plr <= np.array([f.max_plr for f in env.flows]) + 1e-9))
    compare("flow_sla_ok", sla)
    return delivered & sla & (age <= env.aoi_max_s)


def audit_rollout(env, seed: int, steps: int = STEPS, *, verify_slots: bool = False) -> dict:
    """Compare every slot and return one time-to-event record per subnet."""
    prev = env.reset(seed=seed)
    events = []
    if verify_slots:
        check_reset(env, prev)
    location = f"{env.scenario_id}, seed={seed}"
    flows, subnets = env.flows, env.subnets
    assigned = tuple(np.array(index) for index in
                     zip(*[(f.src_node, f.dst_node, f.link_type) for f in flows]))
    ever_positive = np.zeros(len(flows), dtype=bool)
    passes = np.empty((steps, len(flows)), dtype=bool)
    observations = {name: [] for name in ("dag_progress", "subnet_closed", "subnet_lct_s")}
    for t in range(steps):
        state, metrics = env.step()
        if state.step_t != t + 1 or metrics.cvr_violations:
            raise ValueError(f"Invalid transition at {location}, slot={t + 1}")
        if verify_slots:
            try:
                passes[t] = check_slot(env, prev, state, seed)
            except AssertionError as exc:
                raise AssertionError(f"{location}, slot {t+1}: {exc}") from exc
            active = bool(np.any(state.jam_power_w > 0.))
            if (prev.bw_scale != state.bw_scale or not np.array_equal(prev.alive, state.alive)
                    or active != np.any(prev.jam_power_w > 0.)):
                # Induced directed multigraph. Parallel services are separate edges.
                src, dst, _ = assigned
                surviving = state.alive[src] & state.alive[dst]
                withdrawn = prev.alive[src] & prev.alive[dst] & ~surviving
                if np.any(state.cap_mbps[assigned][~surviving] != 0.):
                    raise AssertionError("An absent endpoint retained capacity")
                events.append(dict(step=t + 1, bw_scale=state.bw_scale,
                                   surviving_flows=int(surviving.sum()),
                                   withdrawn_flows=int(withdrawn.sum()),
                                   affected_subnets=len({flows[i].subnet_id for i in np.flatnonzero(withdrawn)}),
                                   alive=int(state.alive.sum()), interference_active=active))
            prev = state
        else:
            passes[t] = state.flow_delivered & state.flow_sla_ok & (state.flow_aoi_s <= env.aoi_max_s)
        capacity = state.cap_mbps[assigned]
        if not np.isfinite(capacity).all() or (capacity < 0.).any():
            raise ValueError(f"Invalid assigned capacity at {location}, slot={t + 1}")
        ever_positive |= capacity > 0.
        for name, rows in observations.items():
            rows.append(getattr(state, name).copy())

    trace = replay(subnets, flows, passes)
    closed, first = _completion(trace, subnets)
    lct = np.where(closed, first * env.dt_s, -1.)
    for name, expected in (("dag_progress", trace), ("subnet_closed", closed), ("subnet_lct_s", lct)):
        np.testing.assert_array_equal(np.stack(observations[name]), expected, err_msg=f"{location}, {name}")

    _, old = _completion(replay(subnets, flows, passes, legacy=True), subnets)
    records = []
    for m, sub in enumerate(subnets):
        zero = sum(f.subnet_id == sub.subnet_id and not ok for f, ok in zip(flows, ever_positive))
        records.append(dict(
            subnet_id=sub.subnet_id, status="completed" if first[m] > 0 else "right_censored",
            lct_steps=int(first[m]) if first[m] > 0 else None,
            lct_s=float(lct[-1, m]) if first[m] > 0 else None,
            zero_capacity_flows=zero, legacy_lct_steps=int(old[m]) if old[m] > 0 else None,
        ))
    status = "completed" if closed[-1].all() else "partial" if closed[-1].any() else "none"
    result = dict(scenario=env.scenario_id, seed=seed, steps=steps, dt_s=env.dt_s,
                  flows=len(flows), status=status, subnets=records)
    if verify_slots:
        result.update(nodes=env.n_nodes, events=events)
    return result


def summarize(rows: list[dict]) -> dict:
    subnets = [s for row in rows for s in row["subnets"]]
    censored = [s for s in subnets if s["lct_steps"] is None]
    return dict(
        rollouts=len(rows), rollouts_without_completion=sum(r["status"] == "none" for r in rows),
        subnets=len(subnets), completed=len(subnets) - len(censored), right_censored=len(censored),
        censored_with_zero_capacity_flow=sum(s["zero_capacity_flows"] > 0 for s in censored),
        legacy_completed=sum(s["legacy_lct_steps"] is not None for s in subnets),
    )


def run_cases(paths):
    """Preserve all original IDs and flow counts. Only the supplemental N changes."""
    expected = [f"{group}{i:02}" for group, n in (("A", 10), ("B", 5), ("C", 5))
                for i in range(1, n + 1)]
    if [p.stem[:3] for p in paths] != expected:
        raise ValueError("Expected exactly A01-A10, B01-B05 and C01-C05")
    for path in paths:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        sid = path.stem[:3]
        sizes = cfg.get("supplemental_n_nodes", [])
        if (cfg["scenario_id"] != path.stem or cfg["horizon"] != STEPS or cfg["group"] != sid[0]
                or cfg["n_nodes"] not in (32, 64, 128) or cfg["n_flows"] < 100
                or sizes != ([48] if sid in SUPPLEMENTAL else [])):
            raise ValueError(f"Unexpected primary or supplemental roster in {path.name}")
        if cfg["group"] == "C" and not (
            20 <= cfg["ood_start_t"] <= cfg["node_churn_step"] <= 30
            and cfg["churn_duration_steps"] == 2
            and .2 <= cfg["bw_scale_ood"] / cfg["bw_scale_nominal"] <= .28
            and .15 <= cfg["node_churn_ratio"] <= .25
        ):
            raise ValueError(f"Invalid event schedule in {path.name}")
        if sid == "B03" and not .5 < cfg["priority_reservation"] <= 1.:
            raise ValueError("B03 requires an initial priority reservation")
        if sid == "B04" and not 0 < cfg["virtual_delay_ms"] < np.inf:
            raise ValueError("B04 requires a positive virtual delay")
        if sid == "B05" and (cfg["relay_failure_step"], cfg["relay_node_id"]) != (1, 1):
            raise ValueError("B05 requires relay 1 to fail in slot 1")
        for n in [cfg["n_nodes"], *sizes]:
            cohort = "primary" if n == cfg["n_nodes"] else "supplementary"
            env = AeroNetTruthEnv(dict(cfg, n_nodes=n))
            for seed in SEEDS:
                row = audit_rollout(env, seed, verify_slots=True)
                if (row["nodes"], row["flows"], len(row["subnets"])) != (n, cfg["n_flows"], cfg["n_subnets"]):
                    raise AssertionError(f"Dimensions changed during replay of {path.name}")
                yield cohort, row


def source_digest(paths):
    digest = hashlib.sha256()
    for path in [Path(__file__), *sorted(SCENARIO_DIR.parent.glob("*.py")), *paths]:
        digest.update(path.name.encode() + b"\0" + path.read_text(encoding="utf-8").encode() + b"\0")
    return digest.hexdigest()


def cohort_report(rows, include_rows):
    groups = sorted({r["scenario"][0] for r in rows})
    result = dict(
        summary=summarize(rows), verified_slots=sum(r["steps"] for r in rows),
        flow_slots=sum(r["flows"] * r["steps"] for r in rows),
        by_group={g: summarize([r for r in rows if r["scenario"].startswith(g)]) for g in groups},
        by_seed={s: summarize([r for r in rows if r["seed"] == s]) for s in SEEDS},
    )
    if include_rows:
        result["rollouts"] = rows
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, help="Create a new evidence file. Existing files are refused.")
    args = parser.parse_args(argv)
    paths = sorted(SCENARIO_DIR.glob("*.yaml"))
    source = source_digest(paths)
    groups = {"primary": [], "supplementary": []}
    digest = hashlib.sha256()
    with (args.jsonl.open("x", encoding="utf-8", newline="\n") if args.jsonl else nullcontext()) as stream:
        for cohort, row in run_cases(paths):
            groups[cohort].append(row)
            if stream:
                record = dict(kind="rollout", cohort=cohort, source_sha256=source, **row)
                line = json.dumps(record, allow_nan=False) + "\n"
                stream.write(line)
                stream.flush()
                digest.update(line.encode("utf-8"))
        if source != source_digest(sorted(SCENARIO_DIR.glob("*.yaml"))):
            raise RuntimeError("Inputs changed during the audit. Evidence is incomplete.")
        report = dict(
            source_sha256=source, python=platform.python_version(), numpy=np.__version__,
            scipy=scipy.__version__, networkx=nx.__version__, pyyaml=yaml.__version__,
            actions="default", seeds=SEEDS, steps=STEPS,
            check_scope="Configured bandwidth, withdrawals, relay failure, interference timing, "
                        "default quotas, capacity from SINR, "
                        "queue, drops, delay, loss mask, age, SLA, workflow progress, closure, LCT.",
            **cohort_report(groups["primary"], stream is None),
            supplementary=cohort_report(groups["supplementary"], stream is None),
        )
        if stream:
            # Hash covers exact UTF-8 bytes of every preceding line, including LF.
            # A file without its closing summary is incomplete even if parseable.
            report.update(kind="summary", records_sha256=digest.hexdigest())
            print(json.dumps(report, allow_nan=False), file=stream)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
