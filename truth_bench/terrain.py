"""Vectorized 3D analytical terrain elevation and symmetric upper-triangle ray-marching LoS."""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence

import numpy as np

from truth_bench.state_types import TerrainPeak


def _check_peaks(peaks: Sequence[TerrainPeak]) -> None:
    for pk in peaks:
        if not all(map(math.isfinite, (pk.x, pk.y, pk.height_m, pk.sigma_x, pk.sigma_y))):
            raise ValueError("Terrain parameters must be finite")
        if pk.height_m < 0 or pk.sigma_x <= 0 or pk.sigma_y <= 0:
            raise ValueError("Terrain heights must be nonnegative and widths positive")


def _elevation(x: np.ndarray, y: np.ndarray, peaks: Sequence[TerrainPeak]) -> np.ndarray:
    h = np.zeros(np.broadcast_shapes(x.shape, y.shape), dtype=np.float64)
    for pk in peaks:
        dx = (x - pk.x) / pk.sigma_x
        dy = (y - pk.y) / pk.sigma_y
        h += pk.height_m * np.exp(-0.5 * (dx * dx + dy * dy))
    return h


def terrain_height_xy(
    x: np.ndarray,
    y: np.ndarray,
    peaks: Sequence[TerrainPeak],
) -> np.ndarray:
    """Sum anisotropic Gaussian peaks on broadcastable Cartesian coordinates in metres."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Terrain coordinates must be finite")
    _check_peaks(peaks)
    return _elevation(x, y, peaks)


@lru_cache(maxsize=8)
def _pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n, k=1)


# These bins only control how many rays require the exact sample test.
_BINS_PER_RADIUS_SQUARED = 64


@lru_cache(maxsize=8)
def _radial_bounds(peaks: tuple[TerrainPeak, ...]) -> tuple[np.ndarray, ...]:
    """Static height bounds for this terrain, independent of nodes and time.

    Enclose each peak by a circular Gaussian of width w = max(sigma_x, sigma_y).
    Assign each point to a nearest centre q by normalized distance r = d_q/w_q.
    In a ring L <= r < U, every peak p has d_p/w_p >= L by nearestness and
    d_p >= distance(p, q) - w_q * U by the triangle inequality. The larger
    lower bound gives an upper bound on p's contribution throughout the ring.
    """
    if not peaks:
        return ()
    x, y, heights, widths = np.array(
        [(p.x, p.y, p.height_m, max(p.sigma_x, p.sigma_y)) for p in peaks], dtype=np.float64
    ).T
    lower = np.sqrt(np.arange(16 * _BINS_PER_RADIUS_SQUARED + 1) / _BINS_PER_RADIUS_SQUARED)
    upper = np.append(lower[1:], np.inf)  # Last ring includes every radius >= 4.
    tables = []
    for pk, width in zip(peaks, widths):
        separation = np.hypot(x - pk.x, y - pk.y)
        distance = np.maximum(lower, (separation[:, None] - width * upper) / widths[:, None])
        bound = np.sum(heights[:, None] * np.exp(-0.5 * distance**2), axis=0)
        # A ray may pass through any ring outside its minimum radius.
        tables.append(np.maximum.accumulate(bound[::-1])[::-1].copy())
    return tuple(tables)


def _possible_obstructions(
    pos: np.ndarray, i: np.ndarray, j: np.ndarray, peaks: Sequence[TerrainPeak], alpha: float
) -> np.ndarray:
    """Only skip a ray when its lowest sample clears every possible height bound."""
    x, y, z = (axis[i] for axis in pos.T)
    x_end, y_end, z_end = (axis[j] for axis in pos.T)
    dx, dy = x_end - x, y_end - y
    upper = np.zeros_like(x)
    scale = max(1.0, np.abs(pos).max())
    error_scale = scale
    guard = (64 + len(peaks)) * np.finfo(np.float64).eps
    inv_norm2 = 1.0 / np.maximum(dx * dx + dy * dy, np.finfo(np.float64).tiny)
    for pk, table in zip(peaks, _radial_bounds(tuple(peaks))):
        u, v = pk.x - x, pk.y - y
        t = np.clip((u * dx + v * dy) * inv_norm2, alpha, 1.0 - alpha)
        dist2 = (u - t * dx) ** 2 + (v - t * dy) ** 2
        # Round towards a closer ring and inflate the height bound. Neither
        # allowance enters the final strict comparison with the actual terrain.
        extent = max(scale, abs(pk.x), abs(pk.y))
        width = max(pk.sigma_x, pk.sigma_y)
        factor = _BINS_PER_RADIUS_SQUARED / width / width
        ring = np.clip((dist2 - guard * extent**2) * factor, 0, len(table) - 1)
        np.maximum(upper, table[ring.astype(np.intp)], out=upper)
        error_scale += pk.height_m * (1.0 + extent / min(pk.sigma_x, pk.sigma_y))
    z_min = np.minimum(z, z_end) + alpha * np.abs(z_end - z)
    return z_min <= upper + guard * error_scale


def compute_los_matrix(
    pos: np.ndarray,
    peaks: Sequence[TerrainPeak],
    n_samples: int = 16,
) -> np.ndarray:
    """Test strict clearance at k/(L+1), k=1..L. Self visibility is reflexive."""
    if isinstance(n_samples, bool) or not isinstance(n_samples, (int, np.integer)) or n_samples <= 0:
        raise ValueError("n_samples must be a positive integer")
    pos = np.asarray(pos, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3 or not np.isfinite(pos).all():
        raise ValueError("pos must be a finite [N, 3] array")
    _check_peaks(peaks)
    n = pos.shape[0]
    los = np.ones((n, n), dtype=bool)
    if n < 2 or (not peaks and np.all(pos[:, 2] > 0)):
        return los

    i, j = _pairs(n)
    den = int(n_samples) + 1
    with np.errstate(over="raise", invalid="raise"):
        check = np.flatnonzero(_possible_obstructions(pos, i, j, peaks, 1.0 / den))
        if not check.size:
            return los
        i, j = i[check], j[check]
        # Centre the same k/(L+1) samples on the midpoint. This keeps constant
        # altitudes exact and makes reversing a pair reverse its sample order.
        offset = (np.arange(1, den, dtype=np.float64)[:, None] - den / 2) / den
        rx, ry, rz = (
            0.5 * (start + end) + offset * (end - start)
            for start, end in zip(pos[i].T, pos[j].T)
        )
        clear = np.all(rz > _elevation(rx, ry, peaks), axis=0)
    los[i, j] = los[j, i] = clear
    return los


class RayClearance:
    """Incremental 16-point LoS for one fixed synthetic terrain.

    For signed sample clearance g = z - h(x,y), let m be its minimum on
    the 16 points of a ray. The sign of m is unchanged if |m| exceeds
    the largest change of any sample. Each sample is a convex combination
    of the endpoints, so max(|dz| + L * ||dxy||) over those two endpoints
    bounds that change, with L a Lipschitz bound for h. Remaining margins
    accumulate this cost until the full sample test must be repeated.
    """

    def __init__(self, peaks: Sequence[TerrainPeak]) -> None:
        self._peaks = tuple(peaks)
        _check_peaks(self._peaks)
        # The radial derivative of exp(-r²/2) has maximum magnitude exp(-1/2).
        self._slope = math.exp(-0.5) * math.fsum(
            p.height_m / min(p.sigma_x, p.sigma_y) for p in self._peaks
        )
        self._extent = max((max(abs(p.x), abs(p.y)) for p in self._peaks), default=0.)
        self._height = math.fsum(p.height_m for p in self._peaks)
        self._offset = (np.arange(1, 17, dtype=np.float64)[:, None] - 8.5) / 17.
        self._previous: np.ndarray | None = None
        self._scale = 0.
        self._remaining = np.empty(0)
        self._los = np.empty((0, 0), dtype=bool)

    def matches(self, peaks: Sequence[TerrainPeak], samples: int) -> bool:
        return samples == 16 and tuple(peaks) == self._peaks

    def compute(self, pos: np.ndarray) -> np.ndarray:
        """Return a detached symmetric Boolean matrix. No trajectory continuity is required."""
        pos = np.asarray(pos, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] != 3 or not np.isfinite(pos).all():
            raise ValueError("pos must be a finite [N, 3] array")
        i, j = _pairs(len(pos))
        scale = max(1., self._extent, np.abs(pos).max(initial=0.))
        with np.errstate(over="raise", invalid="raise"):
            if self._previous is None or self._previous.shape != pos.shape:
                remaining = np.zeros(len(i))
                los = np.ones((len(pos), len(pos)), dtype=bool)
            else:
                dx, dy, dz = (pos - self._previous).T
                movement = np.abs(dz) + self._slope * np.hypot(dx, dy)
                # Inflate the debit for rounding in the two sampled states and
                # the recurrence. This does not change the strict LoS predicate.
                guard = (128 + 4 * len(self._peaks)) * np.finfo(float).eps * (
                    (1. + self._slope) * max(scale, self._scale) + self._height
                )
                remaining = self._remaining - np.maximum(movement[i], movement[j]) - guard
                los = self._los.copy()

            refresh = np.flatnonzero(remaining <= 0.)
            # Limit each temporary sample array to 16 * 1024 float64 entries,
            # including the initial frame when every pair must be evaluated.
            batch_size = 1024
            for begin in range(0, refresh.size, batch_size):
                pairs = refresh[begin:begin + batch_size]
                u, v = i[pairs], j[pairs]
                rx, ry, rz = (
                    0.5 * (a + b) + self._offset * (b - a)
                    for a, b in zip(pos[u].T, pos[v].T)
                )
                margin = (rz - _elevation(rx, ry, self._peaks)).min(axis=0)
                los[u, v] = los[v, u] = margin > 0.
                remaining[pairs] = np.abs(margin)
        self._previous, self._scale = pos.copy(), scale
        self._remaining, self._los = remaining, los
        return los.copy()
