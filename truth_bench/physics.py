"""Layer 1: 3D Aerial Kinematics, Hard Safety Envelopes, Energy Conservation, and LoS."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from truth_bench.state_types import TerrainPeak
from truth_bench.terrain import RayClearance, compute_los_matrix, terrain_height_xy

Limit = float | np.ndarray | Sequence[float]


def _limit(value: Limit, n: int, name: str) -> float | np.ndarray:
    """Accept one scalar or one value per node. Never broadcast an [N,1] vector."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value >= 0:
            return float(value)
    else:
        v = np.asarray(value)
        if v.shape == (n,) and v.dtype.kind in "iuf" and np.isfinite(v).all() and (v >= 0).all():
            return v.astype(np.float64, copy=False)
    raise ValueError(f"{name} must be finite and nonnegative, scalar or shape ({n},)")


def _cap_norm(vector: np.ndarray, limit: float | np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norms = np.linalg.norm(vector, axis=1)
    if not np.isfinite(norms).all():
        raise ValueError("Non-finite vector norm")
    scale = np.ones_like(norms)
    np.divide(limit, norms, out=scale, where=norms > limit)
    return vector * scale[:, None]


def constrain_velocity(
    candidate: np.ndarray, previous: np.ndarray, dt_s: float, max_speed_mps: Limit,
    max_climb_mps: Limit | None, max_turn_rate_rad_s: Limit | None,
) -> np.ndarray:
    """Constrain speed and optional vertical speed and horizontal heading change.

    Heading is measured counterclockwise from +x in a local Cartesian frame.
    A node starting from horizontal rest has no prior heading. Limits are
    synthetic scenario inputs, with no inferred aircraft-specific defaults.
    """
    n = len(candidate)
    v = _cap_norm(candidate, _limit(max_speed_mps, n, "max_speed_mps"))
    if max_climb_mps is not None:
        climb = _limit(max_climb_mps, n, "max_climb_mps")
        v[:, 2] = np.clip(v[:, 2], -climb, climb)
    if max_turn_rate_rad_s is not None:
        turn = _limit(max_turn_rate_rad_s, n, "max_turn_rate_rad_s") * dt_s
        x, y = previous[:, 0], previous[:, 1]
        u, w = v[:, 0], v[:, 1]
        angle = np.arctan2(x * w - y * u, x * u + y * w)
        # For excessive turns, project onto the nearest permitted ray. Stopping
        # is the nearest feasible horizontal velocity if the dot product is negative.
        mask = ((x != 0) | (y != 0)) & (np.abs(angle) > turn)
        if mask.any():
            heading = np.arctan2(y, x) + np.clip(angle, -turn, turn)
            dx, dy = np.cos(heading), np.sin(heading)
            speed = np.maximum(0., u * dx + w * dy)
            v[mask, 0], v[mask, 1] = (speed * dx)[mask], (speed * dy)[mask]
    return v


def step_physics(
    pos: np.ndarray,
    vel: np.ndarray,
    energy: np.ndarray,
    alive: np.ndarray,
    accel: np.ndarray,
    tx_power_w_per_node: np.ndarray,
    peaks: Sequence[TerrainPeak],
    dt_s: float = 1.0,
    max_speed_mps: Limit = 120.0,
    max_accel_mps2: Limit = 18.0,
    alt_bounds_m: tuple[float, float] = (150.0, 6500.0),
    min_clearance_m: float = 30.0,
    area_bounds_m: tuple[float, float] = (0.0, 40000.0),
    los_samples: int = 16,
    ray_cache: RayClearance | None = None,
    fail_mask: np.ndarray | None = None,
    *,
    max_climb_mps: Limit | None = None,
    max_turn_rate_rad_s: Limit | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One synthetic slot. Positions in m, energy in J, power in W, time in s.

    Movement uses availability at slot start. Failures take effect at the slot
    boundary before communication. Position clipping is a discrete state
    constraint and does not describe a continuous path along the boundary.

    Returns:
        (next_pos, next_vel, next_energy, next_alive, next_los_mat)
    """
    if isinstance(dt_s, bool) or dt_s not in (0.5, 1.0):
        raise ValueError("dt_s must be 0.5 or 1.0")
    if not math.isfinite(min_clearance_m) or min_clearance_m < 0:
        raise ValueError("Invalid minimum clearance")
    for bounds in (alt_bounds_m, area_bounds_m):
        if len(bounds) != 2 or not -math.inf < bounds[0] < bounds[1] < math.inf:
            raise ValueError("Expected ordered finite bounds")
    n = len(pos)
    for array, shape in ((pos, (n, 3)), (vel, (n, 3)), (accel, (n, 3)),
                         (energy, (n,)), (tx_power_w_per_node, (n,))):
        if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
            raise ValueError(f"Expected finite numeric array with shape {shape}")
    for mask in (alive, fail_mask):
        if mask is not None and (mask.shape != (n,) or mask.dtype != bool):
            raise ValueError("Expected one Boolean per node")
    pos = pos.astype(np.float64, copy=False)
    vel = vel.astype(np.float64, copy=False)
    energy = energy.astype(np.float64, copy=False)
    tx_power_w_per_node = tx_power_w_per_node.astype(np.float64, copy=False)
    if (energy < 0).any() or (tx_power_w_per_node < 0).any() or (alive & (energy == 0)).any():
        raise ValueError("Invalid energy, availability or transmit power")
    bound = _limit(max_accel_mps2, n, "max_accel_mps2")
    v_cand = vel + _cap_norm(accel, bound) * dt_s
    next_vel = constrain_velocity(v_cand, vel, dt_s, max_speed_mps, max_climb_mps, max_turn_rate_rad_s)
    next_vel[~alive] = 0.

    # 3. Position update with airspace & terrain clearance projection
    next_pos = pos + next_vel * dt_s
    next_pos[:, 0] = np.clip(next_pos[:, 0], area_bounds_m[0], area_bounds_m[1])
    next_pos[:, 1] = np.clip(next_pos[:, 1], area_bounds_m[0], area_bounds_m[1])

    ground_h = terrain_height_xy(next_pos[:, 0], next_pos[:, 1], peaks)
    z_floor = np.maximum(alt_bounds_m[0], ground_h + min_clearance_m)
    if (alive & (z_floor > alt_bounds_m[1])).any():
        raise ValueError("Terrain clearance exceeds the altitude ceiling")
    next_pos[:, 2] = np.clip(next_pos[:, 2], z_floor, alt_bounds_m[1])
    next_pos[~alive] = pos[~alive]
    if (np.linalg.norm(next_pos - pos, axis=1) > np.asarray(max_speed_mps) * dt_s + 1e-9).any():
        raise ValueError("Terrain clearance or boundary correction exceeds the displacement limit")
    if max_climb_mps is not None:
        dz = np.abs(next_pos[:, 2] - pos[:, 2])
        if (dz > np.asarray(max_climb_mps) * dt_s + 1e-9).any():
            raise ValueError("Terrain clearance conflicts with vertical speed limit")

    # 4. Monotonic non-increasing energy conservation
    speed_mag = np.linalg.norm(next_vel, axis=1)
    # Retain the prototype's synthetic power law. W * s = J.
    prop_power = 40.0 + 0.012 * (speed_mag ** 2)
    total_draw = (prop_power + tx_power_w_per_node) * dt_s
    next_energy = np.maximum(0.0, energy - alive * total_draw)

    # 5. Alive state update (energy depletion + external node churn / failure)
    next_alive = alive & (next_energy > 0.0)
    if fail_mask is not None:
        next_alive &= ~fail_mask
    # Enforce zero velocity for newly failed nodes
    next_vel[~next_alive] = 0.

    # 6. Pairwise 3D terrain LoS occlusion matrix
    if ray_cache is not None and ray_cache.matches(peaks, los_samples):
        next_los = ray_cache.compute(next_pos)
    else:
        next_los = compute_los_matrix(next_pos, peaks, n_samples=los_samples)

    return next_pos, next_vel, next_energy, next_alive, next_los
