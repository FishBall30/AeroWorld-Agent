"""evaluator inventory. Read YAML and inspect B-group reset snapshots only."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from truth_bench import AeroNetTruthEnv, LinkType, SCENARIO_DIR, build_all_scenarios

SEEDS = (42, 1024, 2026)
LOADS = [.3, .6, .8]
SUPPLEMENT = {"A04", "A05", "A09"}
DIAGNOSTICS = {
    "B01_causal_terrain_los_occlusion": ("terrain_los_occlusion", "terrain"),
    "B02_causal_multichannel_noise": ("multichannel_noise", "interference"),
    "B03_causal_slice_congestion": ("slice_quota_congestion", "congestion"),
    "B04_causal_delay_stall": ("delay_stall", "delay_stall"),
    "B05_causal_relay_cascade": ("relay_cascade", "relay_cascade"),
}
CAUSES = dict(DIAGNOSTICS.values())
PLAINTEXT = re.compile(r"ground_truth_cause|scenario_id|\bB0[1-5](?:\b|_)|occlusion|jamm|congestion|"
                       r"delay[ _-]stall|relay[ _-]cascade|priority_reservation|virtual_delay_ms|"
                       r"relay_failure_step|quota|" + "|".join(CAUSES), re.I)


def describe(cfg: dict) -> dict:
    """Check scenario fields against the schema."""
    n, m, f = cfg["n_nodes"], cfg["n_subnets"], cfg["n_flows"]
    sid, text = cfg["scenario_id"], cfg.get("context_text", "")
    extra = cfg.get("supplemental_n_nodes", [])
    checks = dict(math_nodes=type(n) is int and n in (32, 64, 128),
                  math_subnets=type(m) is int and 6 <= m <= 10, math_flows=type(f) is int and f >= 100,
                  context=isinstance(text, str) and bool(text.strip()),
                  supplemental_nodes=extra == ([48] if sid[:3] in SUPPLEMENT else [])
                                     and all(type(x) is int for x in extra))
    row = dict(case=sid[:3], n_nodes=n, n_subnets=m, n_flows=f)
    if cfg["group"] == "A":
        load = cfg["bg_load_factor"]
        row.update(load=load, supplemental_n_nodes=extra)
        checks.update(A_nodes=n in (32, 64), A_subnets=6 <= m <= 8, A_extra_load=load in LOADS)
    elif cfg["group"] == "B":
        label = cfg.get("ground_truth_cause")
        row.update(label=label, primary=CAUSES.get(label), context_terms=PLAINTEXT.findall(text))
        target, relay = cfg.get("target_flow_id"), cfg.get("relay_node_id")
        checks.update(B_shape=(n, m, f) == (32, 6, 108),
                      B_label=sid in DIAGNOSTICS and label == DIAGNOSTICS[sid][0],
                      B_target=cfg.get("matched_workload") is True and type(target) is type(relay) is int
                               and (target, relay) == (18, 1),
                      B_context=not row["context_terms"])
    elif cfg["group"] == "C":
        t, bw = cfg["ood_start_t"], cfg["bw_scale_ood"]
        churn, ratio = cfg["node_churn_step"], cfg["node_churn_ratio"]
        modes = [j["mode"] for j in cfg.get("jammers", [])
                 if j["active_start_t"] <= t <= j["active_end_t"]]
        duration = cfg.get("churn_duration_steps")
        count = round(n * ratio)
        scale = cfg["bw_scale_nominal"]
        noise = cfg.get("evaluator_noise")
        row.update(onset=t, bandwidth=bw, nominal=scale, churn_step=churn, churn_ratio=ratio,
                   churn_duration_steps=duration, rounded_churn_count=count, rounded_churn_ratio=count / n,
                   modes_at_onset=modes, evaluator_noise_present=bool(noise))
        checks.update(
            C_onset=type(t) is int and 20 <= t <= 30 and t < cfg["horizon"],
            C_bandwidth=0 < scale <= 1 and .2 <= bw / scale <= .28,
            C_churn=.15 <= ratio <= .25, C_churn_rounded=.15 <= count / n <= .25,
            C_churn_window=type(duration) is int and duration == 2 and type(churn) is int
                           and t <= churn and churn + 1 <= min(30, cfg["horizon"]),
            C_no_overlap=bool(modes),
            C_noise=isinstance(noise, dict) and noise.get("kind") == "drift_v1"
                    and type(noise.get("seed")) is int and noise["seed"] >= 0
                    and "drift_v1" not in text and "evaluator_noise" not in text,
        )
    return dict(row, differences=[key for key, ok in checks.items() if not ok])


def _inspect_reset(env, seed, errors, pairs, targets):
    env.reset(seed=seed)
    matched = [(i, f.src_node, f.dst_node, f.subnet_id) for i, f in enumerate(env.flows) if f.flow_id == 18]
    if matched != [(18, 0, 1, 1)] or (env.n_nodes, len(env.subnets), len(env.flows)) != (32, 6, 108):
        targets.append(dict(case=env.scenario_id[:3], seed=seed, matches=matched,
                            shape=[env.n_nodes, len(env.subnets), len(env.flows)]))
    if env.scenario_id.startswith("B01_"):
        hits = [f for f in env.flows if {f.src_node, f.dst_node} == {0, 1}]
        pairs.append(dict(seed=seed, all=len(hits), sens=sum(f.link_type == LinkType.SENS for f in hits)))
    for node in range(env.n_nodes):
        allowed = {m for s in env.subnets if node in s.member_nodes
                   for m in (s.subnet_id, *s.authorized_peer_subnets)}
        obs = env.get_local_obs(node)
        extra = (set(obs.authorized_subnets) | obs.subnet_summaries.keys()) - allowed
        text = json.dumps(vars(obs), allow_nan=False)
        label = bool(PLAINTEXT.search(text)) or env.scenario_id in text or json.dumps(env.ground_truth_cause) in text
        if extra or label or set(obs.authorized_subnets) != allowed:
            errors.append(dict(case=env.scenario_id[:3], seed=seed, node=node, direct_label=label,
                               extra_subnets=sorted(extra), missing_roles=sorted(allowed - set(obs.authorized_subnets))))


def audit(folder: Path = SCENARIO_DIR) -> dict:
    paths = sorted(folder.glob("*.yaml"))
    digest = hashlib.sha256()
    for path in [Path(__file__), *sorted(SCENARIO_DIR.parent.glob("*.py")), *paths]:
        digest.update(path.name.encode() + b"\0" + path.read_text(encoding="utf-8").encode() + b"\0")
    cases, matrix = {}, []
    for path in paths:
        try:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            matrix.append(describe(cfg))
            cases[path.name] = cfg
        except (yaml.YAMLError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    generated = build_all_scenarios()
    expected = {c["scenario_id"] + ".yaml": c for c in generated}
    if len(expected) != len(generated):
        raise ValueError("Duplicate generated scenario ID")
    # Preserve scalar types when comparing YAML. Python equality alone accepts True == 1.
    differences = sorted(k for k in cases.keys() | expected.keys()
                         if json.dumps(cases.get(k), sort_keys=True) != json.dumps(expected.get(k), sort_keys=True))
    roster = [f"{g}{i:02}" for g, n in (("A", 10), ("B", 5), ("C", 5)) for i in range(1, n + 1)]
    roster_ok = [r["case"] for r in matrix] == roster and all(
        name == c["scenario_id"] + ".yaml" and c["group"] == name[0] for name, c in cases.items())
    nominal = [r for r in matrix if "load" in r]
    main_loads = {str(n): sorted({r["load"] for r in nominal if r["n_nodes"] == n}) for n in (32, 64)}
    supplemental = sorted({r["load"] for r in nominal if r["supplemental_n_nodes"] == [48]})
    errors, pairs, targets, views, inspected = [], [], [], 0, 0
    contexts = []
    for cfg in cases.values():
        if cfg["group"] == "B":
            contexts.append(cfg.get("context_text", ""))
            if (cfg["n_nodes"], cfg["n_subnets"], cfg["n_flows"]) != (32, 6, 108):
                continue  # The matrix reports B_shape. Do not allocate invalid workloads.
            try:
                env = AeroNetTruthEnv(cfg)
                for seed in SEEDS:
                    _inspect_reset(env, seed, errors, pairs, targets)
                    views += env.n_nodes
                    inspected += 1
            except (KeyError, ValueError, TypeError, ArithmeticError, IndexError) as exc:
                targets.append(dict(case=cfg["scenario_id"][:3], error=str(exc)))
    report = dict(
        audience="evaluator_only", source_sha256=digest.hexdigest(),
        scope="Configuration and B reset snapshots. No step, intervention or agent calls.",
        group_counts=Counter(c["group"] for c in cases.values()), roster_matches=roster_ok,
        generator_differences=differences, matrix=matrix,
        primary_nodes=sorted({r["n_nodes"] for r in matrix}),
        missing_load_levels=sorted(set(LOADS) - {r["load"] for r in nominal}),
        A_main_loads=main_loads, A_supplemental_loads={"48": supplemental},
        B_shared_context=len(contexts) == 5 and len(set(contexts)) == 1,
        B_target_checks=inspected, B_target_errors=targets,
        no_mapped_primary_label=sorted(set(CAUSES.values()) - {r.get("primary") for r in matrix}),
        diagnostic_risk="Only the shared context and authorized observations are candidates for agent inputs. "
                        "Keep this report, filenames, labels and private configuration evaluator-only.",
        seeds=SEEDS, role_views=views, role_errors=errors, B01_pair=pairs,
        unverified=["agent_blinding", "causal_identifiability", "unknown_interference",
                    "runtime_event_realization", "traffic_utilization", "general_non_interference"],
    )
    checks = dict(roster_matches=roster_ok, generator_differences=not differences,
                  primary_nodes=report["primary_nodes"] == [32, 64, 128],
                  A_main_loads=all(levels == LOADS for levels in main_loads.values()),
                  A_supplemental_loads=supplemental == LOADS,
                  B_shared_context=report["B_shared_context"],
                  no_mapped_primary_label=not report["no_mapped_primary_label"],
                  B_target_errors=not targets, B_target_checks=inspected == 5 * len(SEEDS),
                  B01_pair=len(pairs) == len(SEEDS) and all(r["sens"] for r in pairs),
                  role_errors=not errors, role_views=views == 5 * 32 * len(SEEDS))
    failures = [key for key, ok in checks.items() if not ok]
    failures.extend(f"{r['case']}.{diff}" for r in matrix for diff in r["differences"])
    return dict(report, passed=not failures, failures=failures)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Return 1 if the inventory fails checks")
    parser.add_argument("--folder", type=Path, default=SCENARIO_DIR)
    args = parser.parse_args(argv)
    try:
        report = audit(args.folder)
        print(json.dumps(report, allow_nan=False, indent=2))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
        print(json.dumps(dict(audience="evaluator_only", passed=False, failures=[str(exc)])))
        return 1
    return int(args.strict and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
