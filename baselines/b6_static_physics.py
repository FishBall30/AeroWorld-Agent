"""B6. Deterministic nominal dynamics on 's public numeric panel.

Share the three synthetic kernels and fixed link constants only. The only
persistent variable is the elapsed slot count since the start of a rollout.
"""
from __future__ import annotations

import numpy as np

from truth_bench.env import DEFAULT_LINK_SPECS
from truth_bench.links import step_comm
from truth_bench.mission_dag import step_mission
from truth_bench.physics import step_physics
from truth_bench.state_types import FlowSpec, SubnetSpec


_SCALARS = {"n_nodes", "n_subnets", "n_flows", "dt_s", "horizon"}
_FLOW = ("src_node", "dst_node", "subnet_id", "link_type", "arrival_rate_mbps",
         "min_rate_mbps", "max_delay_ms", "max_plr", "priority_weight", "stage_idx", "is_critical")
_PUBLIC = _SCALARS | set(_FLOW) | {"membership", "parents", "stage_step_rate"}
_FLOW_STATE = ("queue_mb", "drop_mb", "flow_rate_mbps", "flow_delay_ms", "flow_plr",
               "flow_aoi_s", "flow_sla_ok", "flow_delivered", "flow_band")
_FLAGS = {"alive", "los_mat", "flow_sla_ok", "flow_delivered", "subnet_closed"}


def _array(value, shape, name):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in "biuf" or not np.isfinite(x).all():
        raise ValueError(f"Invalid public array {name}")
    return x


def _arrays(block, shapes):
    if set(block) != set(shapes):
        raise ValueError("Unexpected public field roster")
    return {k: _array(block[k], shape, k) for k, shape in shapes.items()}


def specs(cfg) -> tuple[tuple[FlowSpec, ...], tuple[SubnetSpec, ...]]:
    """Reconstruct static mission inputs from the public association arrays.

    No peer permissions or subnet priorities are inferred. The transition
    kernel uses the published per-flow weights, never the subnet placeholder.
    """
    if set(cfg) not in (_PUBLIC, _PUBLIC | {"terrain_peaks", "bg_load_factor"}):
        raise ValueError("Unexpected public configuration fields")
    dims = {k: _array(cfg[k], (), k).item() for k in _SCALARS | (set(cfg) - _PUBLIC)}
    n, m, f = (dims[k] for k in ("n_nodes", "n_subnets", "n_flows"))
    if (any(type(v) is not int for v in (n, m, f, dims["horizon"]))
            or n not in (32, 64, 128) or not 6 <= m <= 10 or f < 100 or dims["horizon"] < 1
            or isinstance(dims["dt_s"], bool) or dims["dt_s"] not in (.5, 1.)):
        raise ValueError("Invalid public dimensions")
    if "terrain_peaks" in dims:
        count, load = dims["terrain_peaks"], dims["bg_load_factor"]
        if type(count) is not int or count < 0 or isinstance(load, bool) or not 0 <= load <= 1:
            raise ValueError("Invalid terrain count or nominal load")
    flow = {k: _array(cfg[k], (f,), k) for k in _FLOW}
    if any(v.dtype.kind == "b" for k, v in flow.items() if k != "is_critical"):
        raise ValueError("Expected numeric flow parameters")
    for key, bound in (("src_node", n), ("dst_node", n), ("subnet_id", m),
                       ("link_type", 3), ("stage_idx", 5)):
        ids = flow[key]
        if ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= bound).any():
            raise ValueError(f"Invalid association {key}")
    members = _array(cfg["membership"], (m, n), "membership")
    parents = _array(cfg["parents"], (m, 5, 5), "parents")
    rates = _array(cfg["stage_step_rate"], (m,), "stage_step_rate")
    for flag in (members, parents, flow["is_critical"]):
        if flag.dtype.kind != "b":
            raise ValueError("Expected Boolean mission flags")
    if (rates.dtype.kind == "b" or (rates <= 0).any() or (rates > 1).any()
            or (flow["priority_weight"] <= 0).any()
            or (flow["max_plr"] > 1).any()
            or any((flow[k] < 0).any() for k in ("arrival_rate_mbps", "min_rate_mbps",
                                                "max_delay_ms", "max_plr"))):
        raise ValueError("Invalid public service parameters")
    flows = tuple(FlowSpec(flow_id=i, **{k: v[i].item() for k, v in flow.items()})
                  for i in range(f))
    # parents[m, child, parent] is the transpose of the edge list convention.
    subnets = tuple(SubnetSpec(
        subnet_id=i, n_stages=5,
        edges=tuple((int(p), int(c)) for c, p in zip(*np.nonzero(parents[i]))),
        member_nodes=tuple(np.flatnonzero(members[i]).tolist()),
        authorized_peer_subnets=(), priority=1., stage_step_rate=float(rates[i]),
    ) for i in range(m))
    return flows, subnets


def _state(block, n, m, f):
    shapes = dict.fromkeys(_FLOW_STATE, (f,))
    shapes.update(pos=(n, 3), vel=(n, 3), energy=(n,), alive=(n,), los_mat=(n, n),
                  sinr_linear=(n, n, 3), cap_mbps=(n, n, 3), jam_power_w=(n, n, 3),
                  bw_scale=(), slice_w=(n, m), dag_progress=(m, 5),
                  subnet_closed=(m,), subnet_lct_s=(m,))
    state = _arrays(block, shapes)
    band = state["flow_band"]
    if band.dtype.kind not in "iu" or (band < 0).any() or (band >= 3).any():
        raise ValueError("Invalid flow_band")
    if any((v.dtype.kind == "b") != (k in _FLAGS) for k, v in state.items()):
        raise ValueError("Invalid state flag dtype")
    return state


class B6:
    """Fixed expert baseline. Reset before each new episode at slot zero."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.step_t = 0

    def observe(self, values, masks, cfg):
        from eval_suite.candidates import fixed_observation
        return fixed_observation(values,masks)

    def step(self, old_state, action, cfg) -> dict[str, np.ndarray]:
        flows, subnets = specs(cfg)
        n, m, f = int(cfg["n_nodes"]), len(subnets), len(flows)
        s = _state(old_state, n, m, f)
        a = _arrays(action, dict(accel=(n, 3), slice_w_req=(n, m),
                                 tx_power_scale=(n,), flow_rate_req=(f,)))
        if any(v.dtype.kind == "b" for v in a.values()) or (a["flow_rate_req"] <= 0).any():
            raise ValueError("Expected numeric actions and positive rate caps")
        dt, slot = float(cfg["dt_s"]), self.step_t + 1
        tx = np.clip(a["tx_power_scale"].astype(np.float64), .1, 2.)
        pos, vel, energy, alive, los = step_physics(
            pos=s["pos"], vel=s["vel"], energy=s["energy"], alive=s["alive"],
            accel=a["accel"], tx_power_w_per_node=tx * sum(x.tx_power_w for x in DEFAULT_LINK_SPECS),
            peaks=(), dt_s=dt, area_bounds_m=(0., 40000.),
            max_climb_mps=18., max_turn_rate_rad_s=.2,
        )
        # Without delivery draws the public kernel takes the success branch
        # exactly for positive service and PLR < 1. No future RNG is used.
        (sinr, cap, jam, weights, queue, drop, rate, delay, plr, age, sla, delivered) = step_comm(
            pos=pos, alive=alive, los_mat=los, prev_queue_mb=s["queue_mb"],
            prev_aoi_s=s["flow_aoi_s"], slice_w_req=a["slice_w_req"], flows=flows,
            link_specs=DEFAULT_LINK_SPECS, jammers=(), peaks=(), bw_scale=1., step_t=slot,
            dt_s=dt, tx_power_scale=tx, flow_rate_req=a["flow_rate_req"], delivery_draw=None,
        )
        progress, closed, lct = step_mission(
            prev_progress=s["dag_progress"], prev_closed=s["subnet_closed"],
            prev_lct_s=s["subnet_lct_s"], flow_sla_ok=sla & delivered, flow_aoi_s=age,
            subnets=subnets, flows=flows, step_t=slot, dt_s=dt,
        )
        result = _state(dict(
            pos=pos, vel=vel, energy=energy, alive=alive, los_mat=los,
            sinr_linear=sinr, cap_mbps=cap, jam_power_w=jam, bw_scale=np.asarray(1.),
            slice_w=weights, queue_mb=queue, drop_mb=drop, flow_rate_mbps=rate,
            flow_delay_ms=delay, flow_plr=plr, flow_aoi_s=age, flow_sla_ok=sla,
            flow_delivered=delivered, flow_band=np.array(cfg["link_type"], dtype=np.int64, copy=True),
            dag_progress=progress, subnet_closed=closed, subnet_lct_s=lct,
        ), n, m, f)
        self.step_t = slot
        return result
