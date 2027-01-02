"""Generate independent B5 supervision. No YAML, formal trace or prediction file is read."""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from truth_bench import AeroNetTruthEnv, GlobalState, JointAction

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/"results/checkpoints/b5_data"
FLOW = ("src_node", "dst_node", "subnet_id", "link_type", "arrival_rate_mbps", "min_rate_mbps",
        "max_delay_ms", "max_plr", "priority_weight", "stage_idx", "is_critical")
STATE = tuple(f.name for f in fields(GlobalState) if f.name not in ("step_t", "report_history"))
ACTION = ("accel", "slice_w_req", "tx_power_scale", "flow_rate_req")
SPLITS = {"train": (410000, 200), "validation": (520000, 20)}


def design(split, index, nodes=32):
    """Balanced training buckets. Larger sizes are reserved for interface tests."""
    start, count = SPLITS[split]
    if type(index) is not int or not 0 <= index < count or nodes not in (32, 64, 128):
        raise ValueError("Invalid synthetic index or size")
    seed = start+index
    rng = np.random.default_rng([seed, 11])
    m = 6+index % 5
    # Small connected layouts ensure positive examples of task closure.
    compact = (index//5) % 4 == 0
    side = float(rng.uniform(7500,11000) if compact else rng.uniform(24000,36500))
    bw = float(rng.choice([1., 1., .9, .75]))
    peaks = [dict(x=rng.uniform(.2,.8)*side, y=rng.uniform(.2,.8)*side,
                  height_m=rng.uniform(900,1550)*(.24 if compact else .7), sigma_x=rng.uniform(2300,4200),
                  sigma_y=rng.uniform(2300,4200)) for _ in range(int(rng.integers(1,6)))]
    jammers = []
    if rng.random() < .45:
        jammers.append(dict(jammer_id="synthetic", pos=[.43*side,.62*side,1900.],
                            target_bands=[int(rng.integers(3))], power_w=rng.uniform(.1, 2.5),
                            active_start_t=int(rng.integers(0,22)),
                            active_end_t=int(rng.integers(29,55)),
                            mode=str(rng.choice(["broadband", "pulsed"]))))
    cfg = dict(scenario_id=f"offline-{split}-{index}", group="development", n_nodes=nodes,
               n_subnets=m, n_flows=103+11*(m-6), dt_s=1., horizon=50, area_m=side,
               bg_load_factor=rng.uniform(.08,.99), init_alt_m=rng.uniform(1370,2300),
               terrain_peaks=peaks, jammers=jammers, bw_scale_nominal=bw,
               bw_scale_ood=rng.uniform(.35,.75) if rng.random() < .35 else bw,
               ood_start_t=int(rng.integers(10,42)), node_churn_step=int(rng.integers(15,44)),
               node_churn_ratio=.08 if rng.random() < .3 else 0.)
    return seed, cfg


def topology(env):
    cfg = {k: np.asarray(getattr(env,k)) for k in ("n_nodes","n_subnets","n_flows","dt_s","horizon")}
    for name in FLOW:
        cfg[name] = np.asarray([getattr(f,name) for f in env.flows])
    parents = np.zeros((env.n_subnets,5,5), bool)
    member = np.zeros((env.n_subnets,env.n_nodes), bool)
    for m, subnet in enumerate(env.subnets):
        member[m, list(subnet.member_nodes)] = True
        for before, after in subnet.edges:
            parents[m, after, before] = True
    return dict(cfg, membership=member, parents=parents,
                stage_step_rate=np.array([s.stage_step_rate for s in env.subnets]))


def episode(split, index, nodes=32, slots=50):
    """Publish only static topology, the decision and the numeric states."""
    seed, hidden = design(split,index,nodes)
    env = AeroNetTruthEnv(hidden)
    state = env.reset(seed=seed)
    cfg = topology(env)
    rng = np.random.default_rng([seed, 17])
    states = {k: [getattr(state,k)] for k in STATE}
    actions = {k: [] for k in ACTION}
    for _ in range(slots):
        active = state.alive[:,None]*cfg["membership"].T
        a = JointAction(accel=rng.normal(0., rng.choice([0.,.35,1.3]), (nodes,3)),
                        slice_w_req=active*rng.uniform(.35,1.4,active.shape),
                        tx_power_scale=rng.uniform(.65,1.35,nodes),
                        flow_rate_req=cfg["arrival_rate_mbps"]*rng.uniform(
                            1.25 if hidden["area_m"] < 12000 else .5, 2., env.n_flows))
        state, scores = env.step(a)
        if scores.cvr_violations:
            raise ValueError(f"Invalid offline transition: {split}/{index}/{state.step_t}")
        for k in STATE:
            states[k].append(getattr(state,k))
        for k in ACTION:
            actions[k].append(getattr(a,k))
    return ({k: np.stack(v) for k,v in states.items()},
            {k: np.stack(v) for k,v in actions.items()}, cfg)


def generate(cache):
    cache.mkdir(parents=True, exist_ok=False)
    rows = []
    for split, (_,size) in SPLITS.items():
        for i in range(size):
            seed, cfg = design(split,i)
            s,a,g = episode(split,i)
            file = cache/f"{split}-{i:03d}.npz"
            with file.open("xb") as f:
                np.savez(f, **{k: np.asarray(v, dtype=np.float32)
                               for block in (s,a,g) for k,v in block.items()})
            rows.append(dict(split=split, index=i, seed=seed, slots=50, file=file.name,
                             sha256=sha256(file.read_bytes()).hexdigest(), design=cfg))
            if (i+1)%20 == 0:
                print(split, i+1, flush=True)
    with (cache/"manifest.json").open("x", encoding="utf-8") as out:
        json.dump(rows,out,sort_keys=True,allow_nan=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--cache", type=Path, default=CACHE)
    generate(parser.parse_args().cache)
