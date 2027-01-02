"""Independent civil service fixtures for , generated entirely on demand.

Indices 0–359 and 360–399 use disjoint node counts, flow counts, workflow
depths and receiver-loss ranges. Within each partition the workflow chains
repeat. No formal scenario, saved transition or language-model output is read.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from random import Random

import numpy as np

from truth_bench import AeroNetTruthEnv, LinkType


SHARE = .05


@dataclass(frozen=True, slots=True)
class Slot:
    """One evaluator-only measurement at the end of a one-second slot."""
    t: int
    d: float           # Source flow arrival and request, Mb/s
    z: float           # Source altitude, m
    energy: float      # Source residual energy, J
    rate: float        # Scheduled service, Mb/s, distinct from successful receipt
    queue: float       # Post-service backlog, Mb
    capacity: float    # Unsliced Sens link capacity, Mb/s
    gamma: float       # Linear SINR before the symbol lifter's domain clipping
    los: bool
    progress: float    # Subnet 0 first stage, including its other input flows
    delivered: bool
    sla_ok: bool
    share: float


def make_config(index: int, eta: float, *, burst: bool = False) -> dict:
    """Return a fresh parameterized workload. A paired load shift changes only arrivals."""
    if (type(index) is not int or not 0 <= index < 400 or type(burst) is not bool
            or type(eta) not in (int, float) or not .15 <= eta <= 1.):
        raise ValueError("Expected fixture index 0..399, finite scale [.15,1] and Boolean load flag")
    train = index < 360
    terrain_seed = 25_100_000 + index
    rng = Random(terrain_seed)
    area = rng.uniform(5200., 7400.)
    peak = dict(x=rng.uniform(.25,.75)*area, y=rng.uniform(.25,.75)*area,
                height_m=rng.uniform(150.,380.), sigma_x=rng.uniform(400.,800.),
                sigma_y=rng.uniform(400.,800.))
    # In the native simulator three destination choices rotate at each
    # source. Subnet 0 has seven or eight sources and at most 18 flows,
    # so flow 0 has no second flow on its directed link in its own slice.
    nodes = rng.randint(37,42) if train else rng.randint(43,48)
    flows = rng.randint(100,103) if train else rng.randint(104,107)
    loss = rng.uniform(9.,12.) if train else rng.uniform(12.5,14.)
    load = rng.uniform(.25,.8) + (.2 if burst else 0.)
    return dict(scenario_id=f"civil-survey-{index:03d}", group="civil-survey",
                seed=25_200_000+index, terrain_seed=terrain_seed, area_m=area,
                terrain_peaks=[peak], n_nodes=nodes, n_subnets=6, n_flows=flows,
                stages_per_subnet=4 if train else 6, horizon=20, dt_s=1.,
                jammers=[], links={"Sens":{"sys_loss_db":loss}},
                bg_load_factor=load, bw_scale_nominal=float(eta))


def trace(index: int, eta: float, *, burst: bool = False) -> tuple[Slot, ...]:
    """Simulate the reference using fixed offered-service limits, without interventions.

    Requests are bounded by arrivals so a drained queue cannot drive the target
    above the DSL's public demand range. Other subnets sharing the monitored
    directed Sens link make no service request there. The native environment
    computes all measurements, including the capped backlog and workflow state.
    """
    cfg = make_config(index, eta, burst=burst)
    env = AeroNetTruthEnv(cfg)
    env.reset(seed=cfg["seed"])
    flow = env.flows[0]
    i, j, k = link = (flow.src_node, flow.dst_node, flow.link_type)
    if i != 0 or k != LinkType.SENS or flow.subnet_id != 0 or flow.stage_idx != 0:
        raise ValueError("Unexpected synthetic flow assignment")
    request = np.array([f.arrival_rate_mbps for f in env.flows])
    for f in env.flows[1:]:
        if (f.src_node, f.dst_node, f.link_type) == link:
            if f.subnet_id == 0:
                raise ValueError("Unexpected within-slice collision")
            request[f.flow_id] = 0.
    action = env.default_action()
    action.flow_rate_req = request
    action.slice_w_req[i,0] = SHARE
    rows = []
    for _ in range(cfg["horizon"]):
        state, metrics = env.step(action)
        rate, cap = float(state.flow_rate_mbps[0]), float(state.cap_mbps[link])
        gamma = float(state.sinr_linear[link])
        if (metrics.cvr_violations or not math.isfinite(gamma)
                or not math.isclose(rate, min(flow.arrival_rate_mbps, SHARE*cap), abs_tol=1e-10)):
            raise ValueError("Invalid reference or unexpected cross-flow contention")
        rows.append(Slot(state.step_t, flow.arrival_rate_mbps, float(state.pos[i,2]),
                         float(state.energy[i]), rate, float(state.queue_mb[0]), cap,
                         gamma, bool(state.los_mat[i,j]), float(state.dag_progress[0,0]),
                         bool(state.flow_delivered[0]), bool(state.flow_sla_ok[0]),
                         float(state.slice_w[i,0])))
    return tuple(rows)
