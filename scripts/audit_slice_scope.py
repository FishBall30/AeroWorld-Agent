"""Read-only comparison of §2.2 on fixed, overloaded link inputs. No policy changes."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict

import numpy as np

from truth_bench import SCENARIO_DIR, AeroNetTruthEnv


def compare_overload(
    request: np.ndarray, weights: np.ndarray, subnet: np.ndarray, shares: np.ndarray, capacity: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compare line 56 with the prototype's per-slice rule at one congested link."""
    if not 0 < capacity < request.sum():
        raise ValueError("Expected positive capacity and excess demand")
    weighted = request * weights
    link = np.minimum(request, weighted / max(1e-12, weighted.sum()) * shares[subnet] * capacity)
    sliced = request.copy()
    for m in np.unique(subnet):
        group = subnet == m
        quota = shares[m] * capacity
        if request[group].sum() > quota + 1e-12:
            share = weighted[group] / max(1e-12, weighted[group].sum())
            sliced[group] = np.minimum(request[group], share * quota)
    return link, sliced


def main() -> None:
    seed, steps = 42, 50
    digest = hashlib.sha256()
    cases = sorted(SCENARIO_DIR.glob("*.yaml"))
    if len(cases) != 20:
        raise ValueError("Expected the 20 original scenarios")
    report = {}
    for path in cases:
        env = AeroNetTruthEnv.from_yaml(path)
        prev = env.reset(seed)
        groups = defaultdict(list)
        for i, f in enumerate(env.flows):
            groups[f.src_node, f.dst_node, f.link_type].append(i)
        sub = np.array([f.subnet_id for f in env.flows])
        weight = np.array([f.priority_weight for f in env.flows])
        arrival = np.array([f.arrival_rate_mbps for f in env.flows])
        shared = {k: idx for k, idx in groups.items() if len(set(sub[idx])) > 1}
        congested = different = 0
        max_gap = 0.
        for _ in range(steps):
            state, metrics = env.step()
            if metrics.cvr_violations:
                raise ValueError(f"Runtime constraint check failed in {path.stem} at {state.step_t}")
            for arr in (state.flow_rate_mbps, state.queue_mb, state.flow_delay_ms, state.flow_sla_ok):
                digest.update(arr.tobytes())
            request = prev.queue_mb / env.dt_s + arrival
            for key, idx in shared.items():
                capacity = state.cap_mbps[key]
                if not 0 < capacity < request[idx].sum():
                    continue
                congested += 1
                link, sliced = compare_overload(request[idx], weight[idx], sub[idx],
                                                state.slice_w[key[0]], capacity)
                np.testing.assert_allclose(link, state.flow_rate_mbps[idx], rtol=0, atol=1e-9)
                gap = float(np.max(np.abs(link - sliced)))
                max_gap = max(max_gap, gap)
                different += int(gap > 1e-9)
            prev = state
        report[path.stem] = dict(shared_links=len(shared), overloaded_link_slots=congested,
                                 changed_link_slots=different, max_flow_gap_mbps=max_gap)
    print(json.dumps(dict(seed=seed, steps=steps, rollout_sha256=digest.hexdigest(), cases=report),
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
