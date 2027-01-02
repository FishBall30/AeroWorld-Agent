"""Directed, field-scoped local observations for a synthetic slotted network."""
from __future__ import annotations

import json
import math
from typing import Sequence

import numpy as np

from truth_bench.state_types import (
    FlowSpec, GlobalState, LinkParams, LocalObservation, ReportBatch, SubnetSpec,
)


def record_reports(
    state: GlobalState, dt_s: float, band: np.ndarray, delay_ms: np.ndarray, delivered: np.ndarray,
) -> ReportBatch:
    """Freeze slot-start samples. No reference to a mutable global state survives."""
    delays = np.where(delivered, delay_ms, -1.).astype(np.float64, copy=False)
    return ReportBatch(state.step_t, dt_s, state.pos.tobytes(), state.vel.tobytes(),
                       state.energy.tobytes(), band.astype(np.uint8, copy=False).tobytes(),
                       delays.tobytes())


def _qualified_bands(state: GlobalState, i: int, specs: Sequence[LinkParams]) -> np.ndarray:
    threshold = np.array([10. ** (s.min_sinr_db / 10.) for s in specs])
    bands = (state.sinr_linear[i] >= threshold) & state.alive[:, None]
    bands[i] = False
    return bands


def compute_visibility_sets(
    state: GlobalState,
    node_id: int,
    subnets: Sequence[SubnetSpec],
    link_specs: Sequence[LinkParams],
    sensor_radius_m: float = 12000.0,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return physical neighbours, outgoing neighbours and directly authorized subnets."""
    if (isinstance(node_id, bool) or not isinstance(node_id, (int, np.integer))
            or not 0 <= node_id < len(state.pos) or not 0 <= sensor_radius_m < np.inf):
        raise ValueError("Invalid node or sensor radius")
    if not state.alive[node_id]:
        return ((node_id,), (), ())
    distances = np.linalg.norm(state.pos - state.pos[node_id], axis=1)
    physical = (distances <= sensor_radius_m) & state.los_mat[node_id] & state.alive
    physical[node_id] = True
    reachable = _qualified_bands(state, node_id, link_specs).any(axis=1)
    auth = set()
    for sub in subnets:
        if node_id in sub.member_nodes:
            auth.add(sub.subnet_id)
            auth.update(sub.authorized_peer_subnets)
    return (tuple(map(int, np.flatnonzero(physical))), tuple(map(int, np.flatnonzero(reachable))),
            tuple(sorted(auth)))


def _arrived(
    state: GlobalState, i: int, flows: Sequence[FlowSpec], roles: tuple[int, ...],
    bands: np.ndarray, max_age: float,
) -> dict[int, tuple[ReportBatch, float]]:
    """Latest available sample per sender. Never use current values as delayed data."""
    permitted = [(idx, f.src_node) for idx, f in enumerate(flows)
                 if f.dst_node == i and f.subnet_id in roles and bands[f.src_node].any()]
    reports = {}
    for batch in reversed(state.report_history):
        age = (state.step_t - batch.sample_step) * batch.dt_s
        if age > max_age or age < batch.dt_s:
            continue
        delay = np.frombuffer(batch.delay_ms, dtype=np.float64)
        for idx, j in permitted:
            if j in reports or not bands[j, batch.band[idx]]:
                continue
            # Service consumes one slot. Round additional transport time up
            # to the first observation boundary at or after arrival.
            if 0. <= delay[idx] <= 1000. * (age - batch.dt_s):
                reports[j] = batch, age
    return reports


def serialize_observation(obs: LocalObservation) -> bytes:
    """Encode every public field except the byte count itself."""
    payload = {
        "node_id": obs.node_id, "step_t": obs.step_t,
        "visible_phys_nodes": obs.visible_phys_nodes,
        "visible_link_neighbors": obs.visible_link_neighbors,
        "authorized_subnets": obs.authorized_subnets,
        "self": obs.self_state, "nbrs": obs.neighbor_states,
        "links": obs.link_summaries, "subnets": obs.subnet_summaries,
        "aoi": obs.aoi_map, "conf": obs.confidence_map,
    }
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")


def extract_local_observation(
    state: GlobalState,
    node_id: int,
    flows: Sequence[FlowSpec],
    subnets: Sequence[SubnetSpec],
    link_specs: Sequence[LinkParams],
    sensor_radius_m: float = 12000.0,
    aoi_max_s: float = 12.0,
    aoi_decay_kappa: float = 0.15,
    compression_level: int = 0,
) -> LocalObservation:
    """First filter information, then compress the authorized representation."""
    if (isinstance(compression_level, bool) or compression_level not in (0, 1, 2)
            or not 0 <= aoi_max_s < np.inf or not 0 <= aoi_decay_kappa < np.inf):
        raise ValueError("Invalid compression level or freshness parameters")
    phys, links, roles = compute_visibility_sets(state, node_id, subnets, link_specs, sensor_radius_m)
    i = int(node_id)
    bands = _qualified_bands(state, i, link_specs)
    reports = _arrived(state, i, flows, roles, bands, aoi_max_s)
    decimals = (None, 1, 0)[compression_level]

    def number(x: float) -> float:
        return float(x) if decimals is None else round(float(x), decimals)

    own = {
        "pos": [number(x) for x in state.pos[i]], "vel": [number(x) for x in state.vel[i]],
        "energy": number(state.energy[i]), "alive": bool(state.alive[i]),
        "slice_w": [number(state.slice_w[i, m]) for m in roles],
    }
    neighbors, ages, confidence = {}, {}, {}
    for j in sorted((set(phys) | reports.keys()) - {i}):
        if compression_level == 2 and j not in links:
            continue
        if j in phys:
            # Geometric observation conveys kinematics, never battery telemetry.
            age, sample = 0., state.step_t
            pos, vel = state.pos[j], state.vel[j]
        else:
            batch, age = reports[j]
            sample = batch.sample_step
            pos = np.frombuffer(batch.pos, dtype=np.float64).reshape(-1, 3)[j]
            vel = np.frombuffer(batch.vel, dtype=np.float64).reshape(-1, 3)[j]
        entry = {"sample_step": sample, "alive": True}
        if compression_level == 2:
            entry["pos_z"] = number(pos[2])
        else:
            entry["pos"] = [number(x) for x in pos]
        if compression_level == 0:
            entry["vel"] = [number(x) for x in vel]
            if j not in phys:
                entry["energy"] = number(np.frombuffer(batch.energy, dtype=np.float64)[j])
        neighbors[j] = entry
        ages[j] = age
        confidence[j] = number(math.exp(-aoi_decay_kappa * age)) if compression_level == 0 else round(
            math.exp(-aoi_decay_kappa * age), 3)

    summaries = {}
    for j in links:
        values = state.cap_mbps[i, j]
        if compression_level == 2:
            summaries[j] = {"cap_max": number(values[bands[j]].max())}
        else:
            summaries[j] = {key: number(values[k]) for k, key in enumerate(
                ("cap_c2", "cap_coop", "cap_sens")) if bands[j, k]}

    tasks = {}
    for m in roles:
        rel = [idx for idx, f in enumerate(flows)
               if f.subnet_id == m and i in (f.src_node, f.dst_node)]
        tasks[m] = {
            "progress": number(state.dag_progress[m, :subnets[m].n_stages].mean()),
            "closed": bool(state.subnet_closed[m]),
            "local_queue_mb": number(state.queue_mb[rel].sum()),
            "local_sla": number(state.flow_sla_ok[rel].mean()) if rel else None,
        }

    obs = LocalObservation(i, state.step_t, phys, links, roles, own, neighbors, summaries,
                           tasks, ages, confidence, 0)
    obs.serialized_bytes = len(serialize_observation(obs))
    return obs
