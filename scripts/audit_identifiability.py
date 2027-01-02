"""Evaluator-only finite identifiability audit. No label or configuration enters the receipt."""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
from itertools import combinations
import json
from math import log2
from pathlib import Path

import numpy as np
import yaml

from truth_bench import AeroNetTruthEnv, InterventionSpec, SCENARIO_DIR

# Fixed before measuring. The 12 extra seeds vary draws and background nodes,
# not the location of the monitored service or the family of mechanisms.
PRIMARY = (42, 1024, 2026)
CHECK = tuple(range(1701, 1713))
TARGET = 18
PANEL = (
    InterventionSpec("control", "noop"),
    InterventionSpec("geometry", "alt_delta_m", target_node_id=0, value=900.),
    InterventionSpec("band", "freq_hop_band", target_flow_id=TARGET, value=1.),
    InterventionSpec("quota", "slice_quota_boost", target_subnet_id=1, target_node_id=0, value=.3),
    InterventionSpec("path", "direct_path", target_flow_id=TARGET),
)


def receipt(env, state, node_id=0) -> bool:
    """The sole observation allowed for this diagnostic experiment."""
    f = env.flows[TARGET]
    if node_id != f.src_node or node_id not in env.subnets[f.subnet_id].member_nodes:
        raise PermissionError("Only the authorized source may request the service outcome")
    return bool(state.flow_delivered[TARGET] and state.flow_sla_ok[TARGET]
                and state.flow_aoi_s[TARGET] <= env.aoi_max_s)


def js_bits(p: float, q: float) -> float:
    """Equal-weight Jensen-Shannon divergence of two Bernoulli distributions."""
    def h(v):
        return -sum(x * log2(x) for x in (v, 1. - v) if x > 0.)
    if not 0. <= p <= 1. or not 0. <= q <= 1.:
        raise ValueError("Probabilities must be in [0, 1]")
    return h((p + q) / 2.) - (h(p) + h(q)) / 2.


def _same(a, b):
    return all(np.array_equal(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))


def _witness(env, s, control):
    # Private evaluation, after all probe responses have been collected.
    if s.step_t != control.step_t:
        raise ValueError("Mechanism and matched control must be contemporaneous")
    cap = s.cap_mbps[0, 1, 2]
    f = env.flows[TARGET]
    evidence = {
        "terrain_los_occlusion": not s.los_mat[0, 1] and cap == 0.,
        "multichannel_noise": s.los_mat[0, 1] and cap == 0. and s.jam_power_w[0, 1, 2] > 0.
            and np.count_nonzero(s.jam_power_w[0, 1] > 0.) >= 2,
        "slice_quota_congestion": cap > 0. and s.drop_mb[TARGET] > 0. and s.slice_w[0, 0] > s.slice_w[0, 1],
        "delay_stall": s.flow_delivered[TARGET] and s.flow_delay_ms[TARGET] > f.max_delay_ms
            and s.flow_rate_mbps[TARGET] >= f.min_rate_mbps and s.flow_plr[TARGET] <= f.max_plr
            and s.queue_mb[TARGET] == 0. and not s.dag_progress[1, 0],
        "relay_cascade": not s.alive[1] and s.alive[0] and s.alive[7]
            and not s.flow_delivered[[18, 19]].any() and not s.dag_progress[1].any()
            and control.flow_delivered[19] and control.dag_progress[1, 1] > 0.,
    }
    return bool(evidence.get(env.ground_truth_cause, False) and sum(map(bool, evidence.values())) == 1)


def _step(env):
    s, met = env.step()
    if met.cvr_violations:
        raise ValueError("Invalid state in matched audit")
    return s


def trial(cfg, seed):
    env = AeroNetTruthEnv(cfg)
    env.reset(seed=seed)
    passive = "".join(str(int(receipt(env, _step(env)))) for _ in range(4))
    snapshot = env.get_global_state()
    rng = env.rng.bit_generator.state
    responses = {}
    isolated = True
    for spec in PANEL:
        probe = env.intervene(spec, horizon=3)
        if any(m.cvr_violations for m in probe.metrics):
            raise ValueError("Invalid counterfactual state")
        responses[spec.probe_id] = "".join(str(int(receipt(env, s))) for s in probe.trajectory)
        if spec.probe_id == "control":
            neutral = probe.trajectory
        isolated &= _same(snapshot, env.get_global_state()) and env.rng.bit_generator.state == rng
    paired = all(_same(s, _step(env)) for s in neutral)

    # Remove all incident inputs irrespective of the label. The five cleaned
    # configurations must agree, and use the same draws and assigned endpoints.
    clean = dict(cfg, terrain_peaks=[], jammers=[])
    for key in ("relay_failure_step", "virtual_delay_ms", "priority_reservation", "ground_truth_cause"):
        clean.pop(key, None)
    clean["scenario_id"] = "matched_control"
    fingerprint = hashlib.sha256(json.dumps(clean, sort_keys=True, allow_nan=False).encode()).hexdigest()
    baseline = AeroNetTruthEnv(clean)
    baseline.reset(seed=seed)
    controls = []
    for _ in range(7):
        s = _step(baseline)
        controls.append(receipt(baseline, s))
    ok = all(controls) and baseline.flows == env.flows
    return dict(case=env.scenario_id[:3], seed=seed, passive=passive, responses=responses,
                clean=ok, clean_receipts="".join(str(int(x)) for x in controls),
                clean_config_sha256=fingerprint, witness_step=s.step_t,
                isolated=isolated, noop_paired=paired, witness=_witness(env, neutral[-1], s))


def compare(rows):
    """Require disjoint empirical response sets and positive marginal separation."""
    cases = [f"B0{i}" for i in range(1, 6)]
    actions = [s.probe_id for s in PANEL[1:]]
    seeds = sorted({row["seed"] for row in rows})
    if not rows or len(rows) != len(seeds) * 5 or {(r["case"], r["seed"]) for r in rows} != {
        (case, seed) for case in cases for seed in seeds
    }:
        raise ValueError("Expected every case exactly once per seed")
    by_case = {case: [r for r in rows if r["case"] == case] for case in cases}
    ok = len({r["clean_config_sha256"] for r in rows}) == 1
    ok &= all(r["passive"] == "0000" and r["responses"]["control"] == "000"
             and r["witness_step"] == 7 and r["clean_receipts"] == "1111111"
             and r["witness"] and r["clean"] and r["isolated"] and r["noop_paired"]
             and all(len(r["responses"][a]) == 3 and set(r["responses"][a]) <= {"0", "1"}
                     for a in actions) for r in rows)
    patterns = {case: ["".join("1" if r["responses"][a].count("1") >= 2 else "0"
                              for a in actions) for r in group] for case, group in by_case.items()}
    pairs = []
    for c1, c2 in combinations(cases, 2):
        def fraction(case, k):
            return sum(bits[k] == "1" for bits in patterns[case]) / len(patterns[case])
        div = {a: js_bits(fraction(c1, k), fraction(c2, k)) for k, a in enumerate(actions)}
        overlap = sorted(set(patterns[c1]) & set(patterns[c2]))
        ok &= not overlap and max(div.values()) > 0.
        pairs.append(dict(cases=[c1, c2], js_bits=div, max_js_bits=max(div.values()), overlap=overlap))
    collisions = {}
    for k, action in enumerate(actions):
        reduced = {c: {v[:k] + v[k+1:] for v in patterns[c]} for c in cases}
        collisions[action] = [[u, v] for u, v in combinations(cases, 2) if reduced[u] & reduced[v]]
    return dict(passed=ok, seeds=seeds, actions=actions, pairs=pairs, collisions_without=collisions,
                observed_codes={k: sorted(set(v)) for k, v in patterns.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(SCENARIO_DIR.glob("B*.yaml"))
    def digest():
        h = hashlib.sha256()
        for path in [Path(__file__), *sorted(SCENARIO_DIR.parent.glob("*.py")), *paths]:
            h.update(path.name.encode() + b"\0" + path.read_text(encoding="utf-8").encode() + b"\0")
        return h.hexdigest()
    source = digest()
    cases = [yaml.safe_load(p.read_text(encoding="utf-8")) for p in paths]
    rows = []
    output = hashlib.sha256()
    with args.jsonl.open("x", encoding="utf-8", newline="\n") as stream:
        for seed in PRIMARY + CHECK:
            for cfg in cases:
                row = trial(cfg, seed)
                rows.append(row)
                line = json.dumps(dict(kind="trial", source_sha256=source, **row), allow_nan=False) + "\n"
                stream.write(line)
                stream.flush()
                output.update(line.encode())
        if source != digest():
            raise RuntimeError("Audit inputs changed")
        primary = compare([r for r in rows if r["seed"] in PRIMARY])
        extra = compare([r for r in rows if r["seed"] in CHECK])
        pooled = compare(rows)
        stable = primary["observed_codes"] == extra["observed_codes"]
        ok = stable and all(x["passed"] for x in (primary, extra, pooled))
        report = dict(kind="summary", passed=ok, source_sha256=source, records_sha256=output.hexdigest(),
                      observation="One source receipt bit. Full observations are not matched.",
                      unit="Fixed panel with a shared state at t=4, response is >=2 of 3 successful slots",
                      primary=primary, supplementary=extra, pooled=pooled, same_support=stable)
        print(json.dumps(report, allow_nan=False), file=stream)
    print(json.dumps(dict(passed=ok, trials=len(rows), codes=pooled["observed_codes"], stable=stable)))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
