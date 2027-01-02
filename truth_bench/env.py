"""Unified AeroNet-TruthBench Environment with Controlled Causal Intervention API."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from truth_bench.links import flow_groups, step_comm
from truth_bench.mission_dag import prepare_mission, step_mission
from truth_bench.physics import constrain_velocity, step_physics
from truth_bench.scenario_ac import exogenous_noise_factor
from truth_bench.state_types import (
    FlowSpec,
    GlobalState,
    InterventionSpec,
    JammerSpec,
    JointAction,
    LinkParams,
    LinkType,
    LocalObservation,
    StepMetrics,
    SubnetSpec,
    TerrainPeak,
)
from truth_bench.terrain import RayClearance, terrain_height_xy
from truth_bench.truth_perceptor import extract_local_observation, record_reports


DEFAULT_LINK_SPECS: tuple[LinkParams, ...] = (
    # Synthetic finite range and link loss assumptions. No measured calibration.
    LinkParams(LinkType.C2, 1.2e9, 5.0e6, 12.0, 1.5, 4.0, 0.08, max_range_m=18000.0, sys_loss_db=10.0),
    LinkParams(LinkType.COOP, 2.4e9, 20.0e6, 15.0, 4.5, 6.0, 0.02, max_range_m=13000.0, sys_loss_db=8.0),
    LinkParams(LinkType.SENS, 5.8e9, 60.0e6, 20.0, 8.0, 8.0, 0.0, max_range_m=9500.0, sys_loss_db=4.0),
)


@dataclass
class InterventionResult:
    probe_id: str
    intervention_type: str
    trajectory: list[GlobalState]
    metrics: list[StepMetrics]


def _integer(x: Any) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


class AeroNetTruthEnv:
    """Synthetic network reference simulator with detached evaluator snapshots."""

    def __init__(self, scenario_cfg: dict[str, Any]) -> None:
        self.cfg = scenario_cfg = deepcopy(scenario_cfg)
        self.scenario_id: str = str(scenario_cfg["scenario_id"])
        self.group: str = str(scenario_cfg.get("group", "A"))
        self.context_text: str = str(scenario_cfg.get("context_text", ""))
        self.ground_truth_cause: str = str(scenario_cfg.get("ground_truth_cause", "nominal"))

        dims = {"n_nodes": 32, "n_subnets": 6, "n_flows": 112, "horizon": 50, "stages_per_subnet": 5}
        if not all(_integer(scenario_cfg.get(k, v)) for k, v in dims.items()):
            raise ValueError("Network sizes and horizon must be integers")
        self.n_nodes: int = int(scenario_cfg.get("n_nodes", 32))
        self.n_subnets: int = int(scenario_cfg.get("n_subnets", 6))
        self.n_flows: int = int(scenario_cfg.get("n_flows", 112))
        self.horizon: int = int(scenario_cfg.get("horizon", 50))
        if (not 32 <= self.n_nodes <= 128 or not 6 <= self.n_subnets <= 10 or self.n_flows < 100
                or self.horizon < 1 or not 4 <= scenario_cfg.get("stages_per_subnet", 5) <= 6
                or isinstance(scenario_cfg.get("dt_s"), bool)):
            raise ValueError("Invalid Day 3–6 experiment dimensions")
        self.dt_s: float = float(scenario_cfg.get("dt_s", 1.0))
        self.area_m: float = float(scenario_cfg.get("area_m", 30000.0))
        self.max_speed_mps = scenario_cfg.get("max_speed_mps", 120.)
        self.max_accel_mps2 = scenario_cfg.get("max_accel_mps2", 18.)
        # Explicit development assumptions for legacy synthetic scenarios.
        # No platform-specific interpretation. Scalar or per-node overrides.
        self.max_climb_mps = scenario_cfg.get("max_climb_mps", 18.)
        self.max_turn_rate_rad_s = scenario_cfg.get("max_turn_rate_rad_s", 0.2)
        if self.max_climb_mps is None or self.max_turn_rate_rad_s is None:
            raise ValueError("The simulator requires vertical speed and turn rate limits")
        self.alt_bounds_m = tuple(scenario_cfg.get("alt_bounds_m", (150., 6500.)))
        self.min_clearance_m = float(scenario_cfg.get("min_clearance_m", 30.))
        if (self.dt_s not in (0.5, 1.) or not 0 < self.area_m < np.inf
                or not 0 <= self.min_clearance_m < np.inf or len(self.alt_bounds_m) != 2
                or not -np.inf < self.alt_bounds_m[0] < self.alt_bounds_m[1] < np.inf):
            raise ValueError("Invalid slot length or airspace bounds")
        self.sensor_radius_m: float = float(scenario_cfg.get("sensor_radius_m", 12000.0))
        self.aoi_max_s: float = float(scenario_cfg.get("aoi_max_s", 12.0))
        self.aoi_decay_kappa = float(scenario_cfg.get("aoi_decay_kappa", 0.15))
        if not all(0 <= x < np.inf for x in (self.sensor_radius_m, self.aoi_max_s, self.aoi_decay_kappa)):
            raise ValueError("Invalid radius, report age or confidence decay")
        self._history_slots = int(self.aoi_max_s / self.dt_s)
        self.max_queue_mb: float = float(scenario_cfg.get("max_queue_mb", 20.0))
        self.bg_load_factor: float = float(scenario_cfg.get("bg_load_factor", 0.5))

        # Dynamic disruption schedule (supports extreme <30% BW & node churn OOD events)
        self.bw_nominal: float = float(scenario_cfg.get("bw_scale_nominal", 1.0))
        self.bw_ood_scale: float = float(scenario_cfg.get("bw_scale_ood", self.bw_nominal))
        if not (0.15 <= self.bw_nominal <= 1. and 0.15 <= self.bw_ood_scale <= 1.):
            raise ValueError("Bandwidth scale must be in [0.15,1]")
        self.ood_start_t: int = int(scenario_cfg.get("ood_start_t", 9999))
        self.node_churn_ratio: float = float(scenario_cfg.get("node_churn_ratio", 0.0))
        self.node_churn_step: int = int(scenario_cfg.get("node_churn_step", 9999))
        self.churn_duration = scenario_cfg.get("churn_duration_steps", 1)
        self.relay_step = scenario_cfg.get("relay_failure_step")
        self.relay_node = scenario_cfg.get("relay_node_id")
        self.matched = scenario_cfg.get("matched_workload", False)
        self.target_flow = scenario_cfg.get("target_flow_id")
        self.extra_delay = float(scenario_cfg.get("virtual_delay_ms", 0.))
        self.reservation = scenario_cfg.get("priority_reservation")
        if (not _integer(self.churn_duration) or self.churn_duration not in (1, 2)
                or (self.node_churn_ratio and self.node_churn_step < 1)):
            raise ValueError("Invalid churn schedule")
        if self.relay_step is not None and (
            not _integer(self.relay_step) or not 1 <= self.relay_step <= self.horizon
            or not _integer(self.relay_node) or not 0 <= self.relay_node < self.n_nodes
        ):
            raise ValueError("Invalid relay event")
        if self.matched and (self.n_nodes, self.n_subnets, self.n_flows, self.target_flow,
                             self.relay_node, self.area_m) != (32, 6, 108, 18, 1, 28000.):
            raise ValueError("Unexpected matched workload dimensions or endpoints")
        if (not 0 <= self.extra_delay < np.inf or (self.extra_delay and (
                not _integer(self.target_flow) or not 0 <= self.target_flow < self.n_flows))):
            raise ValueError("Virtual path delay requires a valid target")
        if self.reservation is not None and (not self.matched or not 0 <= self.reservation <= 1):
            raise ValueError("Invalid high-priority reservation")
        exogenous_noise_factor(0, scenario_cfg)

        self.link_specs: tuple[LinkParams, ...] = self._build_link_specs(scenario_cfg.get("links"))
        self._band_ceilings = np.array(
            [sp.bw_nom_hz * sp.mcs_max_bps_hz * 1e-6 for sp in self.link_specs]
        )
        self.peaks: list[TerrainPeak] = [
            TerrainPeak(
                x=float(p["x"]),
                y=float(p["y"]),
                height_m=float(p["height_m"]),
                sigma_x=float(p["sigma_x"]),
                sigma_y=float(p["sigma_y"]),
            )
            for p in scenario_cfg.get("terrain_peaks", [])
        ]
        self.jammers: list[JammerSpec] = [
            JammerSpec(
                jammer_id=str(j["jammer_id"]),
                pos=(float(j["pos"][0]), float(j["pos"][1]), float(j["pos"][2])),
                power_w=float(j["power_w"]),
                target_bands=tuple(int(b) for b in j.get("target_bands", [0, 1, 2])),
                mode=str(j.get("mode", "broadband")),
                active_start_t=int(j.get("active_start_t", 0)),
                active_end_t=int(j.get("active_end_t", 1000)),
                reactive_threshold_w=float(j.get("reactive_threshold_w", 10.0)),
            )
            for j in scenario_cfg.get("jammers", [])
        ]

        self.subnets: list[SubnetSpec] = []
        self.flows: list[FlowSpec] = []
        self._flow_cache: dict[str, np.ndarray] | None = None
        self.state: GlobalState | None = None
        self.rng: np.random.Generator = np.random.default_rng(42)
        if not 0. <= self.node_churn_ratio <= 1.:
            raise ValueError("node_churn_ratio must be in [0,1]")
        self._max_stages: int = 5

    @classmethod
    def from_yaml(cls, path: str | Path) -> AeroNetTruthEnv:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cls(cfg)

    def _build_link_specs(self, overrides: dict[str, Any] | None) -> tuple[LinkParams, ...]:
        if not overrides:
            return DEFAULT_LINK_SPECS
        name_map = {"C2": 0, "Coop": 1, "Sens": 2}
        if not isinstance(overrides, dict) or set(overrides) - name_map.keys():
            raise ValueError("Unknown link class")
        out = list(DEFAULT_LINK_SPECS)
        for name, idx in name_map.items():
            if name in overrides:
                base = out[idx]
                ov = overrides[name]
                if not isinstance(ov, dict) or set(ov) - (vars(base).keys() - {"link_type"}):
                    raise ValueError(f"Unknown field for {name}")
                out[idx] = LinkParams(
                    link_type=base.link_type,
                    freq_hz=float(ov.get("freq_hz", base.freq_hz)),
                    bw_nom_hz=float(ov.get("bw_nom_hz", base.bw_nom_hz)),
                    tx_power_w=float(ov.get("tx_power_w", base.tx_power_w)),
                    min_sinr_db=float(ov.get("min_sinr_db", base.min_sinr_db)),
                    mcs_max_bps_hz=float(ov.get("mcs_max_bps_hz", base.mcs_max_bps_hz)),
                    rho_nlos=float(ov.get("rho_nlos", base.rho_nlos)),
                    max_range_m=float(ov.get("max_range_m", base.max_range_m)),
                    sys_loss_db=float(ov.get("sys_loss_db", base.sys_loss_db)),
                )
                s = out[idx]
                if (not all(0 < value < np.inf for value in
                            (s.freq_hz, s.bw_nom_hz, s.tx_power_w, s.mcs_max_bps_hz, s.max_range_m))
                        or not 0 <= s.rho_nlos <= 1
                        or not np.isfinite([s.min_sinr_db, s.sys_loss_db]).all()):
                    raise ValueError(f"Invalid physical link parameters for {name}")
        return tuple(out)

    def _init_subnets_and_flows(self, pos: np.ndarray) -> None:
        """Deterministically build >=6 logically decoupled mission subnets & >=100 flows."""
        self.subnets = []
        self.flows = []
        n = self.n_nodes
        m_cnt = self.n_subnets
        max_stages = int(self.cfg.get("stages_per_subnet", 5))
        self._max_stages = max_stages

        # Partition nodes across subnets (with overlap allowed for relay bridges)
        for m in range(m_cnt):
            members = tuple(i for i in range(n) if (i % m_cnt == m) or ((i + 1) % m_cnt == m and i % 3 == 0))
            if len(members) < 4:
                members = tuple(sorted(set(members) | {m % n, (m + 1) % n, (m + 2) % n, (m + 3) % n}))
            # Structured 5-stage mission DAG: 0 -> 1, 0 -> 2, 1 -> 3, 2 -> 3, 3 -> 4
            if max_stages == 5:
                edges = ((0, 1), (0, 2), (1, 3), (2, 3), (3, 4))
            else:
                edges = tuple((s, s + 1) for s in range(max_stages - 1))
            peer_subs = ((m + 1) % m_cnt,) if m % 2 == 0 else ()
            self.subnets.append(
                SubnetSpec(
                    subnet_id=m,
                    n_stages=max_stages,
                    edges=edges,
                    member_nodes=members,
                    authorized_peer_subnets=peer_subs,
                    priority=float(1.0 + 0.35 * (m_cnt - m) / m_cnt),
                    stage_step_rate=float(self.cfg.get("stage_step_rate", 0.25)),
                )
            )

        # Pairwise distances to pick realistic communicating pairs inside each subnet
        dists = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)

        # Construct F >= 100 dedicated mission flows distributed across subnets & 3 link types
        fid = 0
        flows_per_sub = max(1, self.n_flows // m_cnt)
        rem = self.n_flows - flows_per_sub * m_cnt
        for m, sub in enumerate(self.subnets):
            cnt_m = flows_per_sub + (1 if m < rem else 0)
            mem = list(sub.member_nodes)
            for k_idx in range(cnt_m):
                src = mem[k_idx % len(mem)]
                # Choose nearest or second-nearest member in subnet as destination
                cand = [u for u in mem if u != src]
                cand.sort(key=lambda u: float(dists[src, u]))
                dst = cand[k_idx % min(3, len(cand))]
                if self.matched and m == 1:
                    # The first two stages share a relay. Reserve the monitored
                    # directed edge for one flow so all cases expose the same service.
                    if k_idx == 0:
                        src, dst = 0, 1
                    elif k_idx == 1:
                        src, dst = 1, 7
                    elif src == 0 and dst == 1:
                        dst = 7
                stage_idx = k_idx % sub.n_stages

                # Assign heterogeneous link class by mission stage role
                if stage_idx in (0, 2):
                    ltype = int(LinkType.SENS)
                    base_arr = (4.5 + 3.0 * self.bg_load_factor)
                    min_r = 2.5
                    max_d = 180.0
                    max_plr = 0.08
                    is_crit = (k_idx % 4 == 0)
                elif stage_idx in (1, 3):
                    ltype = int(LinkType.COOP)
                    base_arr = (2.2 + 1.5 * self.bg_load_factor)
                    min_r = 1.2
                    max_d = 90.0
                    max_plr = 0.04
                    is_crit = (k_idx % 3 == 0)
                else:
                    ltype = int(LinkType.C2)
                    base_arr = (0.4 + 0.3 * self.bg_load_factor)
                    min_r = 0.25
                    max_d = 45.0
                    max_plr = 0.02
                    is_crit = True

                # Optional congestion trigger override for Group B causal ambiguity scenarios
                if self.cfg.get("congestion_subnet_id") == m and self.cfg.get("congestion_boost", 1.0) > 1.0:
                    base_arr *= float(self.cfg["congestion_boost"])

                self.flows.append(
                    FlowSpec(
                        flow_id=fid,
                        subnet_id=m,
                        src_node=src,
                        dst_node=dst,
                        link_type=ltype,
                        arrival_rate_mbps=float(base_arr),
                        min_rate_mbps=float(min_r),
                        max_delay_ms=float(max_d),
                        max_plr=float(max_plr),
                        priority_weight=float(sub.priority * (1.8 if is_crit else 1.0)),
                        stage_idx=stage_idx,
                        is_critical=is_crit,
                    )
                )
                fid += 1

        # Pre-pack vectorized flow arrays for fast step_comm execution
        self._flow_cache = {
            "src": np.array([fl.src_node for fl in self.flows], dtype=np.int64),
            "dst": np.array([fl.dst_node for fl in self.flows], dtype=np.int64),
            "sub": np.array([fl.subnet_id for fl in self.flows], dtype=np.int64),
            "lnk": np.array([fl.link_type for fl in self.flows], dtype=np.int64),
            "arr_rate": np.array([fl.arrival_rate_mbps for fl in self.flows], dtype=np.float64),
            "min_rate": np.array([fl.min_rate_mbps for fl in self.flows], dtype=np.float64),
            "max_delay": np.array([fl.max_delay_ms for fl in self.flows], dtype=np.float64),
            "max_plr": np.array([fl.max_plr for fl in self.flows], dtype=np.float64),
            "prio_w": np.array([fl.priority_weight for fl in self.flows], dtype=np.float64),
            "crit": np.array([fl.is_critical for fl in self.flows], dtype=bool),
        }
        cache = self._flow_cache
        cache["slice_group"], cache["link_group"] = flow_groups(
            cache["src"], cache["dst"], cache["lnk"], cache["sub"], self.n_nodes, self.n_subnets
        )

    def reset(self, scenario_cfg: dict[str, Any] | int | None = None, seed: int | None = None) -> GlobalState:
        """Start a new episode. Accept both reset(seed) and reset(scenario_cfg, seed)."""
        if isinstance(scenario_cfg, dict):
            # A failed replacement must leave the active episode intact.
            other = type(self)(scenario_cfg)
            snapshot = other.reset(seed=seed)
            vars(self).update(vars(other))
            return snapshot
        if scenario_cfg is not None:
            if seed is not None:
                raise ValueError("Ambiguous reset arguments")
            seed = scenario_cfg
        seed = 42 if seed is None else seed
        if not _integer(seed) or seed < 0:
            raise ValueError("A nonnegative integer seed is required")
        self.rng = np.random.default_rng(seed)
        self._report_seed = int(seed)
        n = self.n_nodes
        m = self.n_subnets

        # Place aerial nodes in mission formations across airspace
        xy = self.rng.uniform(0.15 * self.area_m, 0.85 * self.area_m, size=(n, 2))
        # Special cluster placement for terrain-occlusion causal scenarios
        if self.cfg.get("force_ridge_pair", False) and self.peaks:
            pk = self.peaks[0]
            xy[0] = [pk.x - 1.6 * pk.sigma_x, pk.y]
            xy[1] = [pk.x + 1.6 * pk.sigma_x, pk.y]

        ground_h = terrain_height_xy(xy[:, 0], xy[:, 1], self.peaks)
        base_alt = float(self.cfg.get("init_alt_m", 1400.0))
        z = np.maximum(ground_h + 80.0, self.rng.normal(base_alt, 220.0, size=n))
        if self.cfg.get("force_ridge_pair", False) and self.peaks:
            # A synthetic test pair for the discrete visibility predicate.
            z[0] = max(ground_h[0] + 60.0, self.peaks[0].height_m * 0.85)
            z[1] = max(ground_h[1] + 60.0, self.peaks[0].height_m * 0.85)
        floor = np.maximum(self.alt_bounds_m[0], ground_h + self.min_clearance_m)
        if np.any(floor > self.alt_bounds_m[1]):
            raise ValueError("Initial terrain clearance exceeds altitude ceiling")
        z = np.clip(np.clip(z, 180., 6000.), floor, self.alt_bounds_m[1])
        pos = np.column_stack([xy, z]).astype(np.float64)

        vel = self.rng.uniform(-25.0, 25.0, size=(n, 3)).astype(np.float64)
        vel[:, 2] *= 0.15
        if self.matched:
            # Matched fixture in local metres. Fixed service endpoints and a
            # compact workflow cohort make the no-fault comparison observable.
            pos[:, 2] = np.maximum(pos[:, 2], 2600.)
            cohort = np.array([i for i in range(n) if i % 6 in (0, 1)])
            pos[cohort, 0] = 16880. + (cohort % 6) * 180.
            pos[cohort, 1] = 14000. + (cohort // 6) * 250.
            pos[cohort, 2] = 2040.
            pos[0, :2] = (11120., 14000.)
            pos[1, 0] = 16880.
            vel[cohort] = 0.
            if np.any(pos[:, 2] < terrain_height_xy(pos[:, 0], pos[:, 1], self.peaks) + self.min_clearance_m):
                raise ValueError("Matched layout conflicts with terrain")
        vel = constrain_velocity(vel, np.zeros_like(vel), self.dt_s, self.max_speed_mps,
                                 self.max_climb_mps, self.max_turn_rate_rad_s)
        # Preserve the prototype's duration: it sampled 800–1000 and debited kJ.
        # GlobalState and the slot energy balance now both use J.
        energy = 1000. * self.rng.uniform(800., 1000., size=n)
        alive = np.ones(n, dtype=bool)
        self._rays = RayClearance(self.peaks)
        los_mat = self._rays.compute(pos)

        self._init_subnets_and_flows(pos)
        self._mission_plan = prepare_mission(self.subnets, self.flows)
        f_cnt = len(self.flows)

        # Default uniform valid slicing across subnets each node participates in
        slice_w = np.zeros((n, m), dtype=np.float64)
        for sub in self.subnets:
            for u in sub.member_nodes:
                slice_w[u, sub.subnet_id] = 1.0
        row_s = np.maximum(1.0, np.sum(slice_w, axis=1, keepdims=True))
        slice_w = slice_w / row_s
        if self.reservation is not None:
            slice_w[0, :2] = self.reservation, 1. - self.reservation

        # Initial geometry has a channel budget. No service slot has elapsed.
        sinr_lin, cap_mbps, jam_w, slice_w, *_ = step_comm(
            pos=pos,
            alive=alive,
            los_mat=los_mat,
            prev_queue_mb=np.zeros(f_cnt, dtype=np.float64),
            prev_aoi_s=np.zeros(f_cnt, dtype=np.float64),
            slice_w_req=slice_w,
            flows=self.flows,
            link_specs=self.link_specs,
            jammers=self.jammers,
            peaks=self.peaks,
            bw_scale=self.bw_nominal,
            step_t=0,
            dt_s=self.dt_s,
            max_queue_mb=self.max_queue_mb,
            flow_cache=self._flow_cache,
        )

        self.state = GlobalState(
            step_t=0,
            pos=pos,
            vel=vel,
            energy=energy,
            alive=alive,
            los_mat=los_mat,
            sinr_linear=sinr_lin,
            cap_mbps=cap_mbps,
            jam_power_w=jam_w,
            bw_scale=self.bw_nominal,
            slice_w=slice_w,
            queue_mb=np.zeros(f_cnt),
            drop_mb=np.zeros(f_cnt),
            flow_rate_mbps=np.zeros(f_cnt),
            flow_delay_ms=np.zeros(f_cnt),
            flow_plr=np.zeros(f_cnt),
            flow_aoi_s=np.zeros(f_cnt),
            flow_sla_ok=np.zeros(f_cnt, dtype=bool),
            flow_delivered=np.zeros(f_cnt, dtype=bool),
            flow_band=self._flow_cache["lnk"].copy(),
            dag_progress=np.zeros((m, self._max_stages), dtype=np.float64),
            subnet_closed=np.zeros(m, dtype=bool),
            subnet_lct_s=np.full(m, -1.0, dtype=np.float64),
        )
        return self.state.clone()

    def default_action(self) -> JointAction:
        assert self.state is not None
        return JointAction(
            accel=np.zeros((self.n_nodes, 3), dtype=np.float64),
            slice_w_req=self.state.slice_w.copy(),
            tx_power_scale=np.ones(self.n_nodes, dtype=np.float64),
        )

    def _step_from_state(
        self,
        cur: GlobalState,
        action: JointAction,
        rng: np.random.Generator,
        direct_flow: int | None = None,
        ray_cache: RayClearance | None = None,
    ) -> tuple[GlobalState, StepMetrics]:
        next_t = cur.step_t + 1
        bw_scale = self.bw_ood_scale if next_t >= self.ood_start_t else self.bw_nominal

        # Scheduled extreme node churn (if configured)
        fail_mask = None
        offset = next_t - self.node_churn_step
        if self.node_churn_ratio > 0.0 and 0 <= offset < self.churn_duration:
            total = max(1, int(round(self.n_nodes * self.node_churn_ratio)))
            n_drop = total if self.churn_duration == 1 else (total + 1 - offset) // 2
            alive_ids = np.flatnonzero(cur.alive)
            if len(alive_ids) and n_drop:
                drop_ids = rng.choice(alive_ids, size=min(n_drop, len(alive_ids)), replace=False)
                fail_mask = np.zeros(self.n_nodes, dtype=bool)
                fail_mask[drop_ids] = True
        if next_t == self.relay_step:
            if fail_mask is None:
                fail_mask = np.zeros(self.n_nodes, dtype=bool)
            fail_mask[self.relay_node] = True

        tx_scale = (
            np.ones(self.n_nodes, dtype=np.float64)
            if action.tx_power_scale is None
            else np.clip(action.tx_power_scale, 0.1, 2.0)
        )
        tx_power_per_node = sum(sp.tx_power_w for sp in self.link_specs) * tx_scale

        # Layer 1: Physics
        next_pos, next_vel, next_energy, next_alive, next_los = step_physics(
            pos=cur.pos,
            vel=cur.vel,
            energy=cur.energy,
            alive=cur.alive,
            accel=action.accel,
            tx_power_w_per_node=tx_power_per_node,
            peaks=self.peaks,
            dt_s=self.dt_s,
            area_bounds_m=(0.0, self.area_m),
            alt_bounds_m=self.alt_bounds_m,
            min_clearance_m=self.min_clearance_m,
            max_speed_mps=self.max_speed_mps,
            max_accel_mps2=self.max_accel_mps2,
            max_climb_mps=self.max_climb_mps,
            max_turn_rate_rad_s=self.max_turn_rate_rad_s,
            fail_mask=fail_mask,
            ray_cache=ray_cache,
        )

        # Event-indexed draws preserve pairing across probes, retries and observations.
        draw = np.random.default_rng([self._report_seed, next_t, 0x414f49]).random(len(self.flows))
        band = (self._flow_cache["lnk"] if action.flow_link_override is None
                else action.flow_link_override)
        # Layer 2: Heterogeneous Wireless Links, Jamming, Slicing Projection & Queues
        (
            sinr_lin,
            cap_mbps,
            jam_w,
            slice_w,
            q_mb,
            drop_mb,
            f_rate,
            f_delay,
            f_plr,
            f_aoi,
            f_sla,
            delivered,
        ) = step_comm(
            pos=next_pos,
            alive=next_alive,
            los_mat=next_los,
            prev_queue_mb=cur.queue_mb,
            prev_aoi_s=cur.flow_aoi_s,
            slice_w_req=action.slice_w_req,
            flows=self.flows,
            link_specs=self.link_specs,
            jammers=self.jammers,
            peaks=self.peaks,
            bw_scale=bw_scale,
            step_t=next_t,
            dt_s=self.dt_s,
            max_queue_mb=self.max_queue_mb,
            tx_power_scale=tx_scale,
            flow_link_override=action.flow_link_override,
            flow_rate_req=action.flow_rate_req,
            flow_cache=self._flow_cache,
            delivery_draw=draw,
            interference_multiplier=exogenous_noise_factor(next_t, self.cfg),
            virtual_delay=(self.target_flow, self.extra_delay)
            if self.extra_delay and direct_flow != self.target_flow else None,
        )
        history = ()
        if self._history_slots:
            reports = record_reports(cur, self.dt_s, band, f_delay, delivered)
            history = (*cur.report_history, reports)[-self._history_slots:]

        # Layer 3: Mission DAG Progression
        next_prog, next_closed, next_lct = step_mission(
            prev_progress=cur.dag_progress,
            prev_closed=cur.subnet_closed,
            prev_lct_s=cur.subnet_lct_s,
            flow_sla_ok=f_sla & delivered,
            flow_aoi_s=f_aoi,
            subnets=self.subnets,
            flows=self.flows,
            step_t=next_t,
            dt_s=self.dt_s,
            aoi_max_s=self.aoi_max_s,
            plan=self._mission_plan,
        )

        nxt = GlobalState(
            step_t=next_t,
            pos=next_pos,
            vel=next_vel,
            energy=next_energy,
            alive=next_alive,
            los_mat=next_los,
            sinr_linear=sinr_lin,
            cap_mbps=cap_mbps,
            jam_power_w=jam_w,
            bw_scale=bw_scale,
            slice_w=slice_w,
            queue_mb=q_mb,
            drop_mb=drop_mb,
            flow_rate_mbps=f_rate,
            flow_delay_ms=f_delay,
            flow_plr=f_plr,
            flow_aoi_s=f_aoi,
            flow_sla_ok=f_sla,
            flow_delivered=delivered,
            flow_band=band.copy(),
            report_history=history,
            dag_progress=next_prog,
            subnet_closed=next_closed,
            subnet_lct_s=next_lct,
        )

        crit_mask = self._flow_cache["crit"] if self._flow_cache is not None else np.array([fl.is_critical for fl in self.flows], dtype=bool)
        msr_all = float(np.mean(f_sla))
        msr_crit = float(np.mean(f_sla[crit_mask])) if np.any(crit_mask) else msr_all
        cvr = self.check_hard_invariants(cur, nxt)

        metrics = StepMetrics(
            step_t=next_t,
            msr_all=msr_all,
            msr_critical=msr_crit,
            total_throughput_mbps=float(np.sum(f_rate)),
            active_dedicated_channels=int(np.sum(f_sla)),
            avg_delay_ms=float(np.mean(f_delay)),
            avg_aoi_s=float(np.mean(f_aoi)),
            mean_dag_progress=float(np.mean(next_prog)),
            subnets_closed=int(np.sum(next_closed)),
            alive_ratio=float(np.mean(next_alive)),
            bw_scale=bw_scale,
            cvr_violations=cvr,
        )
        return nxt, metrics

    def step(self, joint_action: JointAction | None = None, *,
             action: JointAction | None = None) -> tuple[GlobalState, StepMetrics]:
        if self.state is None:
            raise RuntimeError("Call reset() before step()")
        if joint_action is not None:
            if action is not None:
                raise ValueError("Supply one joint action")
            action = joint_action
        act = self.default_action() if action is None else action
        if act.slice_w_req.shape != (self.n_nodes, self.n_subnets):
            raise ValueError("Slice requests must have shape [N,M]")
        if act.tx_power_scale is not None and not np.isfinite(act.tx_power_scale).all():
            raise ValueError("Invalid transmit power scale")
        # A rejected action must not consume the scheduled failure draw.
        event = (self.node_churn_ratio > 0 and
                 0 <= self.state.step_t + 1 - self.node_churn_step < self.churn_duration)
        rng = deepcopy(self.rng) if event else self.rng
        try:
            nxt, metrics = self._step_from_state(self.state, act, rng, ray_cache=self._rays)
        except Exception:
            # Discard derived margins from any rejected transition.
            self._rays = RayClearance(self.peaks)
            raise
        self.rng = rng
        self.state = nxt
        return nxt.clone(), metrics

    def get_global_state(self) -> GlobalState:
        """Return a detached snapshot for the evaluator."""
        if self.state is None:
            raise RuntimeError("Call reset() before get_global_state()")
        return self.state.clone()

    def get_local_obs(self, node_id: int, compression_level: int = 0) -> LocalObservation:
        if self.state is None:
            raise RuntimeError("Call reset() before get_local_obs()")
        return extract_local_observation(
            state=self.state,
            node_id=node_id,
            flows=self.flows,
            subnets=self.subnets,
            link_specs=self.link_specs,
            sensor_radius_m=self.sensor_radius_m,
            aoi_max_s=self.aoi_max_s,
            aoi_decay_kappa=self.aoi_decay_kappa,
            compression_level=compression_level,
        )

    def intervene(self, do_action: InterventionSpec | None = None, horizon: int = 3, *,
                  spec: InterventionSpec | None = None) -> InterventionResult:
        """Evaluate a paired, simulated intervention on an isolated snapshot."""
        if self.state is None:
            raise RuntimeError("Call reset() before intervene()")
        if do_action is not None:
            if spec is not None:
                raise ValueError("Supply one intervention")
            spec = do_action
        if not isinstance(spec, InterventionSpec) or not _integer(horizon) or horizon < 1:
            raise ValueError("Expected an intervention and a positive integer horizon")
        kind, node, flow, subnet = (spec.intervention_type, spec.target_node_id,
                                    spec.target_flow_id, spec.target_subnet_id)
        if (kind not in {"noop", "alt_delta_m", "freq_hop_band", "slice_quota_boost",
                         "tx_power_boost", "direct_path"}
                or not all(_integer(x) for x in (node, flow, subnet))
                or not np.isfinite(spec.value) or not 0 <= spec.action_cost < np.inf):
            raise ValueError("Invalid probe type, target or value")
        if not 0 <= node < self.n_nodes and not (kind == "slice_quota_boost" and node == -1):
            raise ValueError("Invalid node")
        if kind == "freq_hop_band" and (not -1 <= flow < self.n_flows or spec.value not in (0, 1, 2)):
            raise ValueError("Invalid flow or band")
        if kind == "direct_path" and not 0 <= flow < self.n_flows:
            raise ValueError("Direct path requires one existing flow")
        if kind == "slice_quota_boost" and (not 0 <= subnet < self.n_subnets or spec.value < 0.):
            raise ValueError("Invalid subnet or quota change")
        if kind == "slice_quota_boost" and node != -1 and node not in self.subnets[subnet].member_nodes:
            raise ValueError("Quota target must belong to the subnet")
        if kind == "tx_power_boost" and not 0.1 <= spec.value <= 2.:
            raise ValueError("Invalid scale")
        if kind == "alt_delta_m" and not self.state.alive[node]:
            raise ValueError("A failed node cannot move")
        sim_state = self.state.clone()
        rng = deepcopy(self.rng)
        traj: list[GlobalState] = []
        mets: list[StepMetrics] = []

        for h in range(horizon):
            act = JointAction(
                accel=np.zeros((self.n_nodes, 3), dtype=np.float64),
                slice_w_req=sim_state.slice_w.copy(),
                tx_power_scale=np.ones(self.n_nodes, dtype=np.float64),
            )

            if kind == "alt_delta_m" and h == 0:
                # do(initial state) changes an initial coordinate, never a motion command.
                x, y, z = sim_state.pos[node]
                floor = max(self.alt_bounds_m[0], float(terrain_height_xy(x, y, self.peaks)) + self.min_clearance_m)
                sim_state.pos[node, 2] = np.clip(z + spec.value, floor, self.alt_bounds_m[1])
            elif spec.intervention_type == "freq_hop_band":
                # Temporarily switch target flow (or all flows of target node) to new LinkType band
                override = np.array([fl.link_type for fl in self.flows], dtype=np.int64)
                new_band = int(spec.value)
                if 0 <= spec.target_flow_id < len(self.flows):
                    override[spec.target_flow_id] = new_band
                else:
                    for idx, fl in enumerate(self.flows):
                        if fl.src_node == spec.target_node_id or fl.dst_node == spec.target_node_id:
                            override[idx] = new_band
                act.flow_link_override = override
            elif kind == "slice_quota_boost" and h == 0:
                # Apply once. step_comm projects the raw request and carries the result forward.
                targets = [node] if node >= 0 else list(self.subnets[subnet].member_nodes)
                act.slice_w_req[targets, subnet] += spec.value
            elif spec.intervention_type == "tx_power_boost":
                assert act.tx_power_scale is not None
                act.tx_power_scale[node] = spec.value

            sim_state, met = self._step_from_state(
                sim_state, act, rng, direct_flow=flow if kind == "direct_path" else None
            )
            traj.append(sim_state.clone())
            mets.append(met)

        return InterventionResult(
            probe_id=spec.probe_id,
            intervention_type=spec.intervention_type,
            trajectory=traj,
            metrics=mets,
        )

    def check_hard_invariants(self, prev: GlobalState, nxt: GlobalState) -> int:
        """Count violations of implemented checks. A zero count is no formal proof."""
        violations = 0
        if not all(np.isfinite(a).all() for a in (
            nxt.pos, nxt.vel, prev.energy, nxt.energy, nxt.cap_mbps, nxt.queue_mb, nxt.slice_w,
            nxt.flow_rate_mbps, nxt.flow_delay_ms, nxt.flow_plr, nxt.flow_aoi_s,
        )):
            return 1
        if np.any(np.linalg.norm(nxt.vel, axis=1) > np.asarray(self.max_speed_mps) + 1e-9):
            violations += 1
        if self.max_climb_mps is not None:
            cap = np.asarray(self.max_climb_mps) + 1e-9
            if np.any(np.abs(nxt.vel[:, 2]) > cap) or np.any(
                np.abs(nxt.pos[:, 2] - prev.pos[:, 2]) > cap * self.dt_s + 1e-9
            ):
                violations += 1
        if self.max_turn_rate_rad_s is not None:
            x, y = prev.vel[:, 0], prev.vel[:, 1]
            u, v = nxt.vel[:, 0], nxt.vel[:, 1]
            turning = (x * x + y * y > 0) & (u * u + v * v > 0)
            angle = np.abs(np.arctan2(x * v - y * u, x * u + y * v))
            if np.any(turning & (angle > np.asarray(self.max_turn_rate_rad_s) * self.dt_s + 1e-9)):
                violations += 1
        ground = terrain_height_xy(nxt.pos[:, 0], nxt.pos[:, 1], self.peaks)
        floor = np.maximum(self.alt_bounds_m[0], ground + self.min_clearance_m)
        if (np.any(nxt.pos[:, 2] < floor - 1e-9) or np.any(nxt.pos[:, 2] > self.alt_bounds_m[1])
                or np.any(nxt.pos[:, :2] < 0) or np.any(nxt.pos[:, :2] > self.area_m)):
            violations += 1
        if np.any(nxt.alive & (~prev.alive | (nxt.energy <= 0.))):
            violations += 1
        if not prev.alive.all() and not np.array_equal(nxt.pos[~prev.alive], prev.pos[~prev.alive]):
            violations += 1
        # C1a: Energy monotonic non-increasing & non-negative
        if np.any(nxt.energy < -1e-9) or np.any(nxt.energy > prev.energy + 1e-6):
            violations += 1
        # C1b: Dead nodes have zero velocity
        dead = ~nxt.alive
        if np.any(dead) and np.any(np.linalg.norm(nxt.vel[dead], axis=1) > 1e-6):
            violations += 1
        if dead.any() and (nxt.cap_mbps[dead].any() or nxt.cap_mbps[:, dead].any()):
            violations += 1
        if (not 0.15 <= nxt.bw_scale <= 1. or nxt.cap_mbps.min() < 0 or
                (nxt.cap_mbps.max(axis=(0, 1)) > nxt.bw_scale * self._band_ceilings + 1e-9).any()):
            violations += 1
        # C2a: Strict zero capacity on Sens link when NLoS
        if self.link_specs[LinkType.SENS].rho_nlos <= 0.0:
            if np.any(nxt.cap_mbps[:, :, LinkType.SENS][~nxt.los_mat] > 1e-9):
                violations += 1
        # C2b: Slicing simplex sum <= 1 and non-negative
        if np.any(nxt.slice_w < -1e-9) or np.any(np.sum(nxt.slice_w, axis=1) > 1.0 + 1e-6):
            violations += 1
        # C2c: Queue bounds [0, max_queue_mb]
        if np.any(nxt.queue_mb < -1e-9) or np.any(nxt.queue_mb > self.max_queue_mb + 1e-6):
            violations += 1
        # C2d: check the actual band used by each flow, including action overrides.
        cache = self._flow_cache
        band = nxt.flow_band
        if (band.shape != (self.n_flows,) or band.dtype.kind not in "iu"
                or (band < 0).any() or (band >= 3).any()):
            return violations + 1
        src, dst, sub = cache["src"], cache["dst"], cache["sub"]
        if np.array_equal(band, cache["lnk"]):
            sl, link = cache["slice_group"], cache["link_group"]
        else:
            sl, link = flow_groups(src, dst, band, sub, self.n_nodes, self.n_subnets)
        rate = nxt.flow_rate_mbps
        cap = nxt.cap_mbps[src, dst, band]
        if ((rate < 0.).any() or (nxt.flow_delivered & (rate <= 0.)).any()
                or (np.bincount(link, weights=rate)[link] > cap + 1e-9).any()
                or (np.bincount(sl, weights=rate)[sl] > cap * nxt.slice_w[src, sub] + 1e-9).any()):
            violations += 1
        return violations
