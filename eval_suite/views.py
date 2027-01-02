"""Viewer-first panel for a supplied simulator state, at compression level zero.

This adapter prepares inputs to the observation function, not to a transition.
Hidden cells deliberately retain finite values from the supplied state. Only
the masked payload and its public presence bits define a local observation.
"""
from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from truth_bench.env import DEFAULT_LINK_SPECS
from truth_bench.state_types import FlowSpec, GlobalState, SubnetSpec


FIELDS = ("pos", "vel", "energy", "alive", "sample_step", "aoi_s", "confidence",
          "cap_mbps", "slice_w", "progress", "closed", "local_queue_mb", "local_sla")

DESIGN = """Observation uses separate viewer-first dictionaries global_state and vis_mask.
V is the number of viewer rows in this call, N the node count and M the subnet count.
For filter_observation only, node_id[V] lists zero-based viewer indices in row
order and cfg provides just the public scenario scalars.
Each viewer sees its own node and a subset of the other nodes. The values are
float64, including binary flags. Each visibility mask is Boolean with the exact
shape of its value field. Return all the fields below with unchanged shapes.
A hidden cell must output zero and cannot influence a visible output. An observed
zero and an absent measurement have different presence bits.
pos[V,N,3] m and vel[V,N,3] m/s are current self or geometric measurements,
otherwise arrived reports. energy[V,N] J is self or reported, never geometric.
alive[V,N] is a 0/1 flag. sample_step[V,N] is an integer slot number, including
the current slot on each viewer's own node. Neighbor-only aoi_s[V,N] is sample
age in seconds and confidence[V,N] is a unitless reliability weight.
cap_mbps[V,N,3] Mbps is outgoing capacity by destination and band (C2, Coop, Sens).
slice_w[V,M] is the viewer's share. progress[V,M] averages all declared stages.
closed[V,M] is a 0/1 flag. local_queue_mb[V,M] Mb sums locally incident queues.
local_sla[V,M] is the local success fraction, absent when no incident flow exists.
All subnet fields require direct authorization. Use only the supplied masks."""

_THRESHOLDS = np.array([10. ** (spec.min_sinr_db / 10.) for spec in DEFAULT_LINK_SPECS])


def observation_source() -> str:
    """Fixed adapter for the transition-only baseline. No learned rules."""
    items = [f"        '{k}': np.where(vis_mask['{k}'], global_state['{k}'], 0.)" for k in FIELDS]
    return ("def filter_observation(global_state, node_id, vis_mask, cfg):\n"
            "    return {\n" + ",\n".join(items) + "\n    }\n")


def _indices(items, size):
    ids = tuple(items)
    if any(not isinstance(j, (int, np.integer)) or isinstance(j, bool) or not 0 <= j < size
           for j in ids):
        raise ValueError("Invalid panel index")
    return np.asarray(ids, dtype=np.intp)


def _tasks(state, flows, subnets):
    n, m = len(state.pos), len(subnets)
    access = np.zeros((n, m), dtype=bool)
    progress = np.empty(m)
    for k, sub in enumerate(subnets):
        if sub.subnet_id != k or not 1 <= sub.n_stages <= state.dag_progress.shape[1]:
            raise ValueError("Expected ordered subnets and valid stage counts")
        members = _indices(sub.member_nodes, n)
        direct = _indices((k, *sub.authorized_peer_subnets), m)
        access[np.ix_(members, direct)] = True
        progress[k] = state.dag_progress[k, :sub.n_stages].mean()
    access &= state.alive[:, None]
    src = _indices((f.src_node for f in flows), n)
    dst = _indices((f.dst_node for f in flows), n)
    subnet = _indices((f.subnet_id for f in flows), m)

    # Preserve the simulator's flow order in each reduction. A self-loop is
    # incident once. An empty group has a zero queue and no SLA measurement.
    incident = {}
    for j, (sender, receiver, k) in enumerate(zip(src, dst, subnet, strict=True)):
        incident.setdefault((sender, k), []).append(j)
        if receiver != sender:
            incident.setdefault((receiver, k), []).append(j)
    queue, sla = np.zeros((n, m)), np.zeros((n, m))
    present = np.zeros((n, m), dtype=bool)
    for cell, indices in incident.items():
        queue[cell] = state.queue_mb[indices].sum()
        sla[cell] = state.flow_sla_ok[indices].mean()
        present[cell] = True
    values = dict(slice_w=state.slice_w.astype(float), progress=np.broadcast_to(progress, (n, m)).copy(),
                  closed=np.broadcast_to(state.subnet_closed, (n, m)).astype(float),
                  local_queue_mb=queue, local_sla=sla)
    masks = {k: access.copy() for k in values}
    masks["local_sla"] &= present
    return values, masks, (src, dst, access[dst, subnet])


def pack(state: GlobalState, flows: Sequence[FlowSpec], subnets: Sequence[SubnetSpec],
         dt_s: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Project a single state for all viewers without evaluating candidate code.

    Uses 12 km sensing, a 12 s freshness window, decay 0.15 /s and default
    link thresholds. No state other than the argument and its history is read.
    """
    if type(dt_s) not in (float, int) or dt_s not in (.5, 1.):
        raise ValueError("Expected a half-second or one-second slot")
    n, m, f = len(state.pos), len(subnets), len(flows)
    shapes = dict(pos=(n, 3), vel=(n, 3), energy=(n,), alive=(n,), los_mat=(n, n),
                  sinr_linear=(n, n, 3), cap_mbps=(n, n, 3), slice_w=(n, m),
                  subnet_closed=(m,), queue_mb=(f,), flow_sla_ok=(f,))
    if (not n or not m or state.dag_progress.ndim != 2 or len(state.dag_progress) != m
            or any(getattr(state, k).shape != shape for k, shape in shapes.items())
            or any(getattr(state, k).dtype.kind != "b"
                   for k in ("alive", "los_mat", "subnet_closed", "flow_sla_ok"))):
        raise ValueError("Invalid observation dimensions or flag types")
    if (not isinstance(state.step_t, (int, np.integer)) or isinstance(state.step_t, bool)
            or not 0 <= state.step_t <= 2**53 or not np.isfinite(state.sinr_linear).all()):
        raise ValueError("Invalid observation slot or SINR")
    values, masks, (src, dst, allowed) = _tasks(state, flows, subnets)
    self_cell = np.eye(n, dtype=bool)
    live_pair = state.alive[:, None] & state.alive[None, :] & ~self_cell
    distances = np.linalg.norm(state.pos[None, :, :] - state.pos[:, None, :], axis=2)
    visible = self_cell | (live_pair & state.los_mat & (distances <= 12000.))
    bands = live_pair[:, :, None] & (state.sinr_linear >= _THRESHOLDS)

    for k in ("pos", "vel", "energy", "alive"):
        data = getattr(state, k)
        values[k] = np.broadcast_to(data, (n, *data.shape)).astype(float)
    values.update(sample_step=np.full((n, n), state.step_t, dtype=float),
                  aoi_s=np.zeros((n, n)), confidence=np.ones((n, n)),
                  cap_mbps=state.cap_mbps.astype(float))
    telemetry = self_cell.copy()
    # Geometry wins over telemetry, including the suppression of remote energy.
    # For the other pairs the most recent arrived *sample* wins, independently
    # of arrival order. The qualifying outgoing band must match the actual report.
    for batch in reversed(state.report_history):
        if batch.dt_s != dt_s:
            raise ValueError("Report slot length differs from the panel")
        age = (state.step_t - batch.sample_step) * dt_s
        if not dt_s <= age <= 12.:
            continue
        delays = np.frombuffer(batch.delay_ms, dtype=np.float64)
        used = np.frombuffer(batch.band, dtype=np.uint8)
        if (delays.size != f or used.size != f or np.any(used >= len(_THRESHOLDS))
                or not np.isfinite(delays).all()):
            raise ValueError("Malformed report dimensions or band")
        arrived = ((delays >= 0.) & (delays <= 1000. * (age - dt_s))
                   & allowed & bands[dst, src, used] & ~visible[dst, src])
        if not arrived.any():
            continue
        i, j = dst[arrived], src[arrived]
        visible[i, j] = telemetry[i, j] = True
        for k in ("pos", "vel", "energy"):
            samples = np.frombuffer(getattr(batch, k), dtype=np.float64)
            values[k][i, j] = samples.reshape(getattr(state, k).shape)[j]
        values["sample_step"][i, j] = batch.sample_step
        values["aoi_s"][i, j] = age
        values["confidence"][i, j] = math.exp(-.15 * age)

    xyz = np.broadcast_to(visible[:, :, None], (n, n, 3)).copy()
    neighbors = visible & ~self_cell
    masks.update(pos=xyz, vel=xyz.copy(), energy=telemetry, alive=visible,
                 sample_step=visible.copy(), aoi_s=neighbors, confidence=neighbors.copy(),
                 cap_mbps=bands)
    if any(not np.isfinite(x).all() for x in values.values()):
        raise ValueError("Nonfinite observation field")
    return {k: values[k] for k in FIELDS}, {k: masks[k] for k in FIELDS}
