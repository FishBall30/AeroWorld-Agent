"""Layer 2: Heterogeneous Aerial Datalinks (C2/Coop/Sens), Jamming, Slicing Projection, and Queues."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy.spatial.distance import cdist

from truth_bench.state_types import FlowSpec, JammerSpec, LinkParams, TerrainPeak
from truth_bench.terrain import terrain_height_xy

SPEED_OF_LIGHT_MPS = 299_792_458.0


def project_simplex_slice_weights(slice_w_req: np.ndarray) -> np.ndarray:
    """Deterministic hard projection Pi_Delta: w_im >= 0 and sum_m w_im <= 1 per node."""
    w_pos = np.maximum(0.0, slice_w_req.astype(np.float64))
    row_sum = np.sum(w_pos, axis=1, keepdims=True)
    denom = np.maximum(1.0, row_sum)
    return w_pos / denom


def compute_jamming_power_matrix(
    pos: np.ndarray,
    jammers: Sequence[JammerSpec],
    link_specs: Sequence[LinkParams],
    step_t: int,
    peaks: Sequence[TerrainPeak],
    tx_power_scale: np.ndarray,
    custom_jam_fn: Callable[[np.ndarray, int], np.ndarray] | None = None,
    multiplier: float = 1.,
) -> np.ndarray:
    """Compute receiver-side jamming power I_jam[i, j, k] in Watts across [N, N, 3]."""
    n = pos.shape[0]
    jam_rx = np.zeros((n, 3), dtype=np.float64)

    for jm in jammers:
        if not (jm.active_start_t <= step_t <= jm.active_end_t):
            continue
        j_pos = np.asarray(jm.pos, dtype=np.float64)
        diff = pos - j_pos[None, :]
        dist = np.maximum(np.linalg.norm(diff, axis=1), 50.0)

        # Midpoint terrain shielding check for jammer-to-receiver path
        mid = 0.5 * (pos + j_pos[None, :])
        mid_terr = terrain_height_xy(mid[:, 0], mid[:, 1], peaks)
        j_los = (mid[:, 2] > mid_terr).astype(np.float64)
        j_att = j_los + 0.05 * (1.0 - j_los)

        # Pulsed jamming toggles every 4 steps
        pulse_mult = 1.0
        if jm.mode == "pulsed":
            pulse_mult = 1.0 if ((step_t - jm.active_start_t) % 4) < 2 else 0.05

        for k in jm.target_bands:
            f_hz = link_specs[k].freq_hz
            fspl = (SPEED_OF_LIGHT_MPS / (4.0 * np.pi * f_hz * dist)) ** 2
            eff_p = jm.power_w * pulse_mult
            if jm.mode == "reactive":
                # Reactive jammer intensifies on nodes transmitting above threshold
                node_tx = link_specs[k].tx_power_w * tx_power_scale
                reactive_gain = np.where(node_tx >= jm.reactive_threshold_w, 2.5, 0.25)
                jam_rx[:, k] += eff_p * reactive_gain * fspl * j_att
            else:
                jam_rx[:, k] += eff_p * fspl * j_att

    # Broadcast receiver j's jamming power to [i, j, k]
    # Receiver-only values do not need N identical rows in the live state.
    # GlobalState.clone() materializes a detached writable array for callers.
    if not 0 < multiplier < np.inf:
        raise ValueError("Invalid background multiplier")
    if multiplier != 1.:
        jam_rx *= multiplier
    jam_mat = np.broadcast_to(jam_rx[None, :, :], (n, n, 3))
    if custom_jam_fn is not None:
        extra = np.asarray(custom_jam_fn(pos, step_t), dtype=np.float64)
        if extra.shape != (n, n, 3) or not np.isfinite(extra).all():
            raise ValueError("Custom interference must be a finite [N,N,3] array")
        jam_mat = jam_mat + np.maximum(0., extra)
    return jam_mat


def flow_groups(
    src: np.ndarray, dst: np.ndarray, link: np.ndarray, sub: np.ndarray,
    n_nodes: int, n_subnets: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compact indices for (source, destination, band, slice) and its physical link."""
    key = (src * n_nodes + dst) * 3 + link
    return (np.unique(key * n_subnets + sub, return_inverse=True)[1],
            np.unique(key, return_inverse=True)[1])


def step_comm(
    pos: np.ndarray,
    alive: np.ndarray,
    los_mat: np.ndarray,
    prev_queue_mb: np.ndarray,
    prev_aoi_s: np.ndarray,
    slice_w_req: np.ndarray,
    flows: Sequence[FlowSpec],
    link_specs: Sequence[LinkParams],
    jammers: Sequence[JammerSpec],
    peaks: Sequence[TerrainPeak],
    bw_scale: float,
    step_t: int,
    dt_s: float = 1.0,
    noise_psd_w_per_hz: float = 4.0e-21,
    max_queue_mb: float = 20.0,
    tx_power_scale: np.ndarray | None = None,
    flow_link_override: np.ndarray | None = None,
    flow_rate_req: np.ndarray | None = None,
    custom_jam_fn: Callable[[np.ndarray, int], np.ndarray] | None = None,
    flow_cache: dict[str, np.ndarray] | None = None,
    delivery_draw: np.ndarray | None = None,
    interference_multiplier: float = 1.,
    virtual_delay: tuple[int, float] | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Advance Layer 2 heterogeneous links, priority-weighted conflict projection, and queues.

    Returns:
        (sinr_linear, cap_mbps, jam_power_w, slice_w,
         next_queue_mb, drop_mb, flow_rate_mbps, flow_delay_ms,
         flow_plr, next_aoi_s, flow_sla_ok, delivered)

    Each slot carries one representative update per flow. The environment
    supplies paired uniform draws. Standalone analytic calls without draws
    evaluate the success branch for positive service with PLR < 1.
    """
    n = pos.shape[0]
    f_count = len(flows)
    if delivery_draw is not None and (
        delivery_draw.shape != (f_count,) or delivery_draw.dtype.kind != "f"
        or not ((delivery_draw >= 0.) & (delivery_draw < 1.)).all()
    ):
        raise ValueError("Delivery draws must be a floating [F] vector in [0,1)")
    if not 0.15 <= bw_scale <= 1.0:
        raise ValueError("bw_scale must lie in [0.15, 1]")
    if (slice_w_req.ndim != 2 or slice_w_req.shape[0] != n or not np.isfinite(slice_w_req).all()):
        raise ValueError("Expected a finite [N,M] slice request")
    if n == 0 or len(link_specs) != 3 or alive.shape != (n,) or alive.dtype != bool:
        raise ValueError("Expected three link classes and a Boolean availability vector")
    if tx_power_scale is not None and (tx_power_scale.shape != (n,) or not np.isfinite(tx_power_scale).all()):
        raise ValueError("Expected a finite [N] power scale")
    if flow_link_override is not None and (
        flow_link_override.shape != (f_count,) or flow_link_override.dtype.kind not in "iu"
        or (flow_link_override < 0).any() or (flow_link_override >= len(link_specs)).any()
    ):
        raise ValueError("Expected a valid integer link index per flow")
    if flow_rate_req is not None and (
        flow_rate_req.shape != (f_count,) or not np.isfinite(flow_rate_req).all() or (flow_rate_req < 0).any()
    ):
        raise ValueError("Rate requests must be finite, nonnegative and shape [F]")
    if not 0. < noise_psd_w_per_hz < np.inf or not 0. < dt_s < np.inf or not 0. < max_queue_mb < np.inf:
        raise ValueError("Expected positive finite noise density, step and queue bound")

    if tx_power_scale is None:
        tx_scale = np.ones(n, dtype=np.float64)
    else:
        tx_scale = np.clip(tx_power_scale.astype(np.float64), 0.1, 2.0)

    # 1. Pairwise distances [N, N]
    # cdist avoids materializing a full [N,N,3] difference tensor.
    dist = cdist(pos, pos)
    np.maximum(dist, 10., out=dist)
    inv_d2 = np.reciprocal(np.square(dist))
    np.fill_diagonal(inv_d2, 0.)
    inv_d2[~alive, :] = 0.
    inv_d2[:, ~alive] = 0.

    # 2. Jamming matrix [N, N, 3]
    jam_mat = compute_jamming_power_matrix(
        pos=pos,
        jammers=jammers,
        link_specs=link_specs,
        step_t=step_t,
        peaks=peaks,
        tx_power_scale=tx_scale,
        custom_jam_fn=custom_jam_fn,
        multiplier=interference_multiplier,
    )

    # 3. SINR & MCS-capped Shannon capacity per heterogeneous link type [N, N, 3]
    # Each band has a contiguous plane. The public indexing remains [i,j,k].
    sinr_linear = np.empty((3, n, n), dtype=np.float64).transpose(1, 2, 0)
    cap_mbps = np.empty_like(sinr_linear)

    for k, spec in enumerate(link_specs):
        gain = (SPEED_OF_LIGHT_MPS / (4.0 * np.pi * spec.freq_hz)) ** 2
        gain *= 10.0 ** (-spec.sys_loss_db / 10.0) * spec.tx_power_w
        bw_eff_hz = bw_scale * spec.bw_nom_hz
        noise_w = noise_psd_w_per_hz * bw_eff_hz
        sinr_k = sinr_linear[:, :, k]
        np.multiply(inv_d2, (gain * tx_scale)[:, None], out=sinr_k)
        sinr_k *= np.where(los_mat, 1., spec.rho_nlos)
        sinr_k *= dist <= spec.max_range_m
        # Default interference depends on the receiver only. A custom model
        # may depend on both indices, in which case retain its full matrix.
        interference = jam_mat[0, :, k] if custom_jam_fn is None else jam_mat[:, :, k]
        sinr_k /= noise_w + interference

        gamma_min = 10.0 ** (spec.min_sinr_db / 10.0)
        cap = cap_mbps[:, :, k]
        np.add(1., sinr_k, out=cap)
        np.log2(cap, out=cap)
        np.minimum(spec.mcs_max_bps_hz, cap, out=cap)
        cap *= bw_eff_hz * 1e-6
        cap *= sinr_k >= gamma_min

    # 4. Deterministic simplex projection for node-subnet slicing quotas
    slice_w = project_simplex_slice_weights(slice_w_req)

    # 5. Concurrent multi-flow conflict resolution & priority-weighted capacity projection
    if flow_cache is not None:
        src_arr = flow_cache["src"]
        dst_arr = flow_cache["dst"]
        sub_arr = flow_cache["sub"]
        lnk_arr = flow_link_override.astype(np.int64) if flow_link_override is not None else flow_cache["lnk"]
        arr_rate = flow_cache["arr_rate"]
        min_rate = flow_cache["min_rate"]
        max_delay = flow_cache["max_delay"]
        max_plr = flow_cache["max_plr"]
        prio_w = flow_cache["prio_w"]
    else:
        src_arr = np.array([fl.src_node for fl in flows], dtype=np.int64)
        dst_arr = np.array([fl.dst_node for fl in flows], dtype=np.int64)
        sub_arr = np.array([fl.subnet_id for fl in flows], dtype=np.int64)
        lnk_arr = (
            flow_link_override.astype(np.int64)
            if flow_link_override is not None
            else np.array([fl.link_type for fl in flows], dtype=np.int64)
        )
        arr_rate = np.array([fl.arrival_rate_mbps for fl in flows], dtype=np.float64)
        min_rate = np.array([fl.min_rate_mbps for fl in flows], dtype=np.float64)
        max_delay = np.array([fl.max_delay_ms for fl in flows], dtype=np.float64)
        max_plr = np.array([fl.max_plr for fl in flows], dtype=np.float64)
        prio_w = np.array([fl.priority_weight for fl in flows], dtype=np.float64)

    # Desired service rate clears backlog + new arrivals (or explicit rate request)
    desired_rate = prev_queue_mb / max(dt_s, 1e-6) + arr_rate
    if flow_rate_req is not None:
        desired_rate = np.minimum(desired_rate, np.maximum(0.0, flow_rate_req))

    # Available sliced link capacity for each flow's (src, dst, link, subnet)
    raw_link_cap = cap_mbps[src_arr, dst_arr, lnk_arr]
    node_slice_quota = slice_w[src_arr, sub_arr]
    sliced_cap_per_flow = raw_link_cap * node_slice_quota

    # Aggregate weighted demand per (src, dst, link, subnet) bucket for conflict resolution
    weighted_req = prio_w * desired_rate
    if (flow_cache is not None and flow_link_override is None
            and "slice_group" in flow_cache and "link_group" in flow_cache):
        inv_idx, inv_lidx = flow_cache["slice_group"], flow_cache["link_group"]
    else:
        # A band change can merge or split both link and slice groups.
        inv_idx, inv_lidx = flow_groups(src_arr, dst_arr, lnk_arr, sub_arr, n, slice_w.shape[1])
    # §2.2, lines 54-56. An oversubscribed node or link uses the whole
    # directed link as denominator. A slice cannot borrow spare capacity
    # from other slices even if the link as a whole is underloaded.
    link_demand = np.bincount(inv_lidx, weights=desired_rate)[inv_lidx]
    over_node = np.maximum(0., slice_w_req).sum(axis=1) > 1. + 1e-12
    over_link = (link_demand > raw_link_cap) | over_node[src_arr]
    over_slice = np.bincount(inv_idx, weights=desired_rate)[inv_idx] > sliced_cap_per_flow
    denominator = np.where(over_link, np.bincount(inv_lidx, weights=weighted_req)[inv_lidx],
                           np.bincount(inv_idx, weights=weighted_req)[inv_idx])
    share = weighted_req / np.maximum(denominator, 1e-12) * sliced_cap_per_flow
    flow_rate_mbps = np.where(over_link | over_slice, np.minimum(desired_rate, share), desired_rate)

    # 6. First-order queue, overflow drop, PLR, delay, AoI, and SLA indicator
    q_cand = np.maximum(0.0, prev_queue_mb + (arr_rate - flow_rate_mbps) * dt_s)
    next_queue_mb = np.minimum(max_queue_mb, q_cand)
    drop_mb = np.maximum(0.0, q_cand - max_queue_mb)

    incoming_mb = np.maximum(arr_rate * dt_s, 1e-9)
    # Add small PHY bit-error loss component when near SINR threshold
    flow_sinr = sinr_linear[src_arr, dst_arr, lnk_arr]
    phy_loss = np.where(flow_rate_mbps > 0.0, np.exp(-0.35 * np.maximum(flow_sinr, 0.0)) * 0.05, 1.0)
    queue_loss = np.clip(drop_mb / incoming_mb, 0.0, 1.0)
    flow_plr = np.clip(1.0 - (1.0 - queue_loss) * (1.0 - phy_loss), 0.0, 1.0)

    prop_delay_ms = (dist[src_arr, dst_arr] / SPEED_OF_LIGHT_MPS) * 1000.0
    if virtual_delay is not None:
        flow, extra_ms = virtual_delay
        if (not isinstance(flow, (int, np.integer)) or isinstance(flow, bool)
                or not 0 <= flow < f_count or not 0 <= extra_ms < np.inf):
            raise ValueError("Invalid virtual path delay")
        prop_delay_ms[flow] += extra_ms
    # Spec 03 §2.2. With zero service this is an epsilon-regularized
    # backlog proxy, never a measurement of a successfully delivered packet.
    queue_delay_ms = 1000. * next_queue_mb / np.maximum(flow_rate_mbps, 1e-6)
    flow_delay_ms = prop_delay_ms + queue_delay_ms

    accepted = flow_plr < 1. if delivery_draw is None else delivery_draw >= flow_plr
    delivered = (flow_rate_mbps > 0.) & accepted
    next_aoi_s = np.where(delivered, flow_delay_ms * 1e-3 + dt_s, prev_aoi_s + dt_s)

    flow_sla_ok = (
        (flow_rate_mbps >= min_rate - 1e-9)
        & (flow_delay_ms <= max_delay + 1e-9)
        & (flow_plr <= max_plr + 1e-9)
    )

    return (
        sinr_linear,
        cap_mbps,
        jam_mat,
        slice_w,
        next_queue_mb,
        drop_mb,
        flow_rate_mbps,
        flow_delay_ms,
        flow_plr,
        next_aoi_s,
        flow_sla_ok,
        delivered,
    )
