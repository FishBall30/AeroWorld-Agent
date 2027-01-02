"""Layer 3. One synchronous transition of independent synthetic workflow DAGs."""
from __future__ import annotations

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from typing import Sequence

import numpy as np

from truth_bench.state_types import FlowSpec, SubnetSpec


@dataclass(frozen=True, slots=True, eq=False)
class MissionPlan:
    """Topology and flat indices into the row-major [subnet, stage] state."""

    subnets: tuple[SubnetSpec, ...]
    flows: tuple[FlowSpec, ...]
    rates: np.ndarray
    padding: np.ndarray
    parents: np.ndarray
    children: np.ndarray
    targets: np.ndarray


def _is_index(value: int) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0


def prepare_mission(subnets: Sequence[SubnetSpec], flows: Sequence[FlowSpec]) -> MissionPlan:
    """Validate static inputs once. State rows and flow inputs follow sequence order."""
    rows = {}
    for row, sub in enumerate(subnets):
        if not _is_index(sub.subnet_id) or sub.subnet_id in rows:
            raise ValueError("Subnet IDs must be unique nonnegative integers")
        if not _is_index(sub.n_stages) or sub.n_stages == 0 or not 0 < sub.stage_step_rate <= 1:
            raise ValueError("Expected a nonempty workflow and stage_step_rate in (0, 1]")
        rows[sub.subnet_id] = row
    if not rows:
        raise ValueError("At least one subnet is required")

    width = max(sub.n_stages for sub in subnets)
    rates = np.zeros((len(rows), width))
    parents, children = [], []
    for row, sub in enumerate(subnets):
        rates[row, :sub.n_stages] = sub.stage_step_rate
        graph = TopologicalSorter()
        seen = set()
        for u, v in sub.edges:
            if not (_is_index(u) and _is_index(v) and max(u, v) < sub.n_stages):
                raise ValueError(f"Invalid edge {(u, v)} in subnet {sub.subnet_id}")
            if (u, v) in seen:
                raise ValueError(f"Duplicate edge {(u, v)} in subnet {sub.subnet_id}")
            seen.add((u, v))
            graph.add(v, u)
            parents.append(row * width + u)
            children.append(row * width + v)
        try:
            graph.prepare()
        except CycleError as exc:
            raise ValueError(f"Cycle in subnet {sub.subnet_id}") from exc

    targets = []
    flow_ids = set()
    for flow in flows:
        if not _is_index(flow.flow_id) or flow.flow_id in flow_ids:
            raise ValueError("Flow IDs must be unique nonnegative integers")
        flow_ids.add(flow.flow_id)
        if not _is_index(flow.subnet_id) or flow.subnet_id not in rows:
            raise ValueError(f"Unknown subnet for flow {flow.flow_id}")
        row = rows[flow.subnet_id]
        if not _is_index(flow.stage_idx) or flow.stage_idx >= subnets[row].n_stages:
            raise ValueError(f"Invalid stage for flow {flow.flow_id}")
        targets.append(row * width + flow.stage_idx)

    arrays = (rates, rates == 0, *(np.asarray(x, dtype=np.intp) for x in (parents, children, targets)))
    for array in arrays:
        array.setflags(write=False)
    return MissionPlan(tuple(subnets), tuple(flows), *arrays)


def step_mission(
    prev_progress: np.ndarray,
    prev_closed: np.ndarray,
    prev_lct_s: np.ndarray,
    flow_sla_ok: np.ndarray,
    flow_aoi_s: np.ndarray,
    subnets: Sequence[SubnetSpec],
    flows: Sequence[FlowSpec],
    step_t: int,
    dt_s: float = 1.0,
    aoi_max_s: float = 12.0,
    plan: MissionPlan | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply §2.3 using the preceding progress and the new slot's flow measurements.

    The roots start at t=0, including time spent waiting for their inputs. step_t is
    the one-based end of this slot. LCT is in seconds, or -1 until all sinks finish.
    Shorter workflows use right-hand zero padding in the progress matrix.
    """
    if plan is None:
        plan = prepare_mission(subnets, flows)
    elif tuple(subnets) != plan.subnets or tuple(flows) != plan.flows:
        raise ValueError("Mission plan does not match the current subnets and flows")
    if not (_is_index(step_t) and step_t > 0 and 0 < dt_s < np.inf and 0 <= aoi_max_s < np.inf):
        raise ValueError("Invalid slot, step length or freshness limit")

    for data, shape, kinds in (
        (prev_progress, plan.rates.shape, "fiu"),
        (prev_closed, (len(subnets),), "b"),
        (prev_lct_s, (len(subnets),), "fiu"),
        (flow_sla_ok, (len(flows),), "b"),
        (flow_aoi_s, (len(flows),), "fiu"),
    ):
        if not isinstance(data, np.ndarray) or data.shape != shape or data.dtype.kind not in kinds:
            raise ValueError(f"Expected a {shape} array of kind {kinds}")
    if not ((0 <= prev_progress) & (prev_progress <= 1)).all() or prev_progress[plan.padding].any():
        raise ValueError("Progress must lie in [0, 1] with zero padding")
    if not ((flow_aoi_s >= 0) & np.isfinite(flow_aoi_s)).all():
        raise ValueError("Ages must be nonnegative and finite")
    complete = prev_progress == 1
    valid_lct = (prev_lct_s > 0) & (prev_lct_s <= (step_t - 1) * dt_s)
    if not (prev_closed == (complete | plan.padding).all(axis=1)).all() or not np.where(
        prev_closed, valid_lct, prev_lct_s == -1
    ).all():
        raise ValueError("Previous closure or LCT inconsistent with progress and slot")

    # Assign only False at blocked destinations. Repeated indices are idempotent:
    # one missing parent or input suffices, and an empty product stays true.
    ready = np.ones(prev_progress.size, dtype=bool)
    blocked = plan.children[~complete.ravel()[plan.parents]]
    if prev_progress.ravel()[blocked].any():
        raise ValueError("A child has progressed before all parents finished")
    ready[blocked] = False
    ready[plan.targets[~flow_sla_ok | (flow_aoi_s > aoi_max_s)]] = False
    progress = np.minimum(1.0, prev_progress + plan.rates * ready.reshape(prev_progress.shape))
    closed = ((progress == 1) | plan.padding).all(axis=1)
    lct = np.where(closed & ~prev_closed, step_t * dt_s, prev_lct_s)
    return progress, closed, lct
