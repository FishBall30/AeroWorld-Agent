"""Core typed data structures for AeroNet-TruthBench (Single Source of Truth)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np


class LinkType(IntEnum):
    C2 = 0      # Low-rate, high-reliability command & control link
    COOP = 1    # Mid-rate, low-latency cooperative relay link
    SENS = 2    # High-rate telemetry / sensing / ISR link


@dataclass(frozen=True)
class LinkParams:
    link_type: LinkType
    freq_hz: float
    bw_nom_hz: float
    tx_power_w: float
    min_sinr_db: float
    mcs_max_bps_hz: float
    rho_nlos: float  # 0.0 for strict line-of-sight links (e.g., Sens)
    max_range_m: float = 16000.0
    sys_loss_db: float = 20.0  # Receiver NF + antenna/atmospheric/implementation loss


@dataclass(frozen=True)
class TerrainPeak:
    x: float
    y: float
    height_m: float
    sigma_x: float
    sigma_y: float


@dataclass(frozen=True)
class JammerSpec:
    jammer_id: str
    pos: tuple[float, float, float]
    power_w: float
    target_bands: tuple[int, ...]  # tuple of LinkType ints
    mode: str = "broadband"  # broadband | narrowband | reactive | pulsed
    active_start_t: int = 0
    active_end_t: int = 1000
    reactive_threshold_w: float = 10.0


@dataclass(frozen=True)
class FlowSpec:
    flow_id: int
    subnet_id: int
    src_node: int
    dst_node: int
    link_type: int  # LinkType int
    arrival_rate_mbps: float
    min_rate_mbps: float
    max_delay_ms: float
    max_plr: float
    priority_weight: float
    stage_idx: int
    is_critical: bool = False


@dataclass(frozen=True)
class SubnetSpec:
    subnet_id: int
    n_stages: int
    # List of (parent_stage, child_stage) edges in the mission DAG
    edges: tuple[tuple[int, int], ...]
    member_nodes: tuple[int, ...]
    authorized_peer_subnets: tuple[int, ...]
    priority: float
    stage_step_rate: float = 0.25


@dataclass
class JointAction:
    accel: np.ndarray                     # [N, 3] m/s^2
    slice_w_req: np.ndarray               # [N, M] requested simplex weights
    tx_power_scale: np.ndarray | None = None  # [N] clipped to [0.1, 2.0]
    flow_link_override: np.ndarray | None = None  # [F] optional LinkType int override
    flow_rate_req: np.ndarray | None = None       # [F] optional requested rate Mbps


@dataclass(frozen=True)
class InterventionSpec:
    """Controlled causal intervention do(a_probe) for Agent 4 Active Causal Probing."""
    probe_id: str
    intervention_type: str  # noop | alt_delta_m | freq_hop_band | slice_quota_boost | tx_power_boost | direct_path
    target_node_id: int = 0
    target_flow_id: int = -1
    target_subnet_id: int = -1
    value: float = 0.0
    action_cost: float = 0.1


@dataclass(frozen=True, slots=True)
class ReportBatch:
    """One immutable slot of transmission history, shared by snapshot clones."""
    sample_step: int
    dt_s: float
    pos: bytes                 # float64 [N,3] at slot start
    vel: bytes                 # float64 [N,3]
    energy: bytes              # float64 [N]
    band: bytes                # uint8 [F], including action overrides
    delay_ms: bytes            # float64 [F], -1 for an unsuccessful transmission


@dataclass
class GlobalState:
    step_t: int
    # Layer 1: Physical state
    pos: np.ndarray              # [N, 3] m
    vel: np.ndarray              # [N, 3] m/s
    energy: np.ndarray           # [N] J, synthetic energy budget
    alive: np.ndarray            # [N] bool
    los_mat: np.ndarray          # [N, N] bool
    # Layer 2: Heterogeneous wireless & slicing state
    sinr_linear: np.ndarray      # [N, N, 3]
    cap_mbps: np.ndarray         # [N, N, 3]
    jam_power_w: np.ndarray      # [N, N, 3]
    bw_scale: float              # scalar in [0.15, 1.0]
    slice_w: np.ndarray          # [N, M] projected valid simplex weights
    queue_mb: np.ndarray         # [F]
    drop_mb: np.ndarray          # [F]
    flow_rate_mbps: np.ndarray   # [F]
    flow_delay_ms: np.ndarray    # [F]
    flow_plr: np.ndarray         # [F]
    flow_aoi_s: np.ndarray       # [F]
    flow_sla_ok: np.ndarray      # [F] bool
    flow_delivered: np.ndarray   # [F] sampled success, distinct from SLA
    flow_band: np.ndarray        # [F] actual link class
    # Layer 3: Mission DAG state
    dag_progress: np.ndarray     # [M, max_stages] in [0, 1]
    subnet_closed: np.ndarray    # [M] bool
    subnet_lct_s: np.ndarray     # [M] float (-1.0 if not yet closed)
    report_history: tuple[ReportBatch, ...] = ()

    def clone(self) -> GlobalState:
        return GlobalState(
            step_t=self.step_t,
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            energy=self.energy.copy(),
            alive=self.alive.copy(),
            los_mat=self.los_mat.copy(),
            sinr_linear=self.sinr_linear.copy(order="K"),
            cap_mbps=self.cap_mbps.copy(order="K"),
            jam_power_w=self.jam_power_w.copy(),
            bw_scale=float(self.bw_scale),
            slice_w=self.slice_w.copy(),
            queue_mb=self.queue_mb.copy(),
            drop_mb=self.drop_mb.copy(),
            flow_rate_mbps=self.flow_rate_mbps.copy(),
            flow_delay_ms=self.flow_delay_ms.copy(),
            flow_plr=self.flow_plr.copy(),
            flow_aoi_s=self.flow_aoi_s.copy(),
            flow_sla_ok=self.flow_sla_ok.copy(),
            flow_delivered=self.flow_delivered.copy(),
            flow_band=self.flow_band.copy(),
            report_history=self.report_history,
            dag_progress=self.dag_progress.copy(),
            subnet_closed=self.subnet_closed.copy(),
            subnet_lct_s=self.subnet_lct_s.copy(),
        )


@dataclass
class LocalObservation:
    node_id: int
    step_t: int
    visible_phys_nodes: tuple[int, ...]
    visible_link_neighbors: tuple[int, ...]
    authorized_subnets: tuple[int, ...]
    self_state: dict[str, Any]
    neighbor_states: dict[int, dict[str, Any]]
    link_summaries: dict[int, dict[str, Any]]
    subnet_summaries: dict[int, dict[str, Any]]
    aoi_map: dict[int, float]
    confidence_map: dict[int, float]
    serialized_bytes: int


@dataclass
class StepMetrics:
    step_t: int
    msr_all: float
    msr_critical: float
    total_throughput_mbps: float
    active_dedicated_channels: int
    avg_delay_ms: float
    avg_aoi_s: float
    mean_dag_progress: float
    subnets_closed: int
    alive_ratio: float
    bw_scale: float
    cvr_violations: int = 0
    extra: dict[str, Any] = field(default_factory=dict)
