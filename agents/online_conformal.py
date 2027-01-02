"""Delayed adaptive conformal intervals for a normalized scalar in [0, 1].

One stream owns a calibrator, including across model switches. The controller
follows Gibbs and Candès (NeurIPS 2021, Eq. 2). Each horizon updates only on
its own revealed labels. Selection is a width heuristic and carries no
conditional or joint-trajectory coverage guarantee.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil

import numpy as np


HORIZONS = 15


def _unit(value) -> float:
    if (not (type(value) in (int, float) or isinstance(value, (np.integer, np.floating)))
            or not 0. <= value <= 1.):
        raise ValueError("Expected a finite real scalar in [0,1]")
    return float(value)


@dataclass(frozen=True, slots=True)
class Band:
    """Closed interval intersected with the known support. An empty set has no endpoints."""

    point: float
    lo: float | None
    hi: float | None
    alpha: float
    q: float | None
    count: int
    width: float
    empty: bool


@dataclass(frozen=True, slots=True)
class Forecast:
    origin: int
    bands: tuple[Band, ...]
    safe_horizon: int | None


@dataclass(frozen=True, slots=True)
class ScoredBand:
    origin: int
    h: int
    hit: bool
    width: float
    selected: bool
    score: float
    alpha_after: float


def _band(point: float, scores: deque[float], alpha: Fraction) -> Band:
    # Exact decimal parameter arithmetic avoids shifting an integer rank by one.
    n = len(scores)
    rank = ceil((n + 1) * (1 - alpha))
    if rank <= 0:
        return Band(point, None, None, float(alpha), None, n, 0., True)
    if rank > n:
        return Band(point, 0., 1., float(alpha), None, n, 1., False)
    q = sorted(scores)[rank-1]
    lo, hi = max(0., point-q), min(1., point+q)
    return Band(point, lo, hi, float(alpha), q, n, hi-lo, False)


class OnlineConformal:
    """Alternate observe(t, y) and issue(t, points) for slots t = 1, 2, ...

    Inputs use the same [0,1] scale. Point index h-1 is the prediction for
    t+h. A missing observation (None) expires the due tickets without updates.
    Each score window contains at most the last 'window' revealed scores.
    """

    def __init__(self, *, alpha: float = .1, gamma: float = .05, window: int = 64,
                 min_count: int = 16, max_width: float = .20):
        if (type(window) is not int or type(min_count) is not int
                or not 1 <= min_count <= window):
            raise ValueError("Expected integer 1 <= min_count <= window")
        if not 0. < _unit(alpha) < 1. or _unit(gamma) == 0.:
            raise ValueError("Expected alpha in (0,1) and gamma in (0,1]")
        self._target = Fraction(str(float(alpha)))
        self._gamma = Fraction(str(float(gamma)))
        self._max_width = _unit(max_width)
        self._min_count = min_count
        self._alphas = [self._target] * HORIZONS
        self._scores = [deque(maxlen=window) for _ in range(HORIZONS)]
        self._pending: deque[Forecast] = deque(maxlen=HORIZONS)
        self._next = 1
        self._observed = False

    def observe(self, t: int, y: float | None) -> tuple[ScoredBand, ...]:
        """Score immutable tickets due now, in ascending h, and update each controller once."""
        if self._observed or type(t) is not int or t != self._next:
            raise ValueError(f"Expected one observation before issue at slot {self._next}")
        if y is None:
            self._observed = True
            return ()
        value = _unit(y)
        rows = []
        for i, forecast in enumerate(reversed(self._pending)):
            h = i + 1
            band = forecast.bands[i]
            selected = forecast.safe_horizon is not None and h <= forecast.safe_horizon
            hit = band.lo is not None and band.hi is not None and band.lo <= value <= band.hi
            score = abs(value-band.point)
            self._scores[i].append(score)
            # Never clip alpha. A delayed feedback burst may push it outside
            # [0,1], where the next issued band is explicitly full or empty.
            self._alphas[i] += self._gamma * (self._target - int(not hit))
            rows.append(ScoredBand(forecast.origin, h, hit, band.width, selected,
                                   score, float(self._alphas[i])))
        self._observed = True
        return tuple(rows)

    def issue(self, t: int, points: Sequence[float] | np.ndarray) -> Forecast:
        """Publish 15 bands. None means abstention if even h=1 fails the width/count rule."""
        if not self._observed or type(t) is not int or t != self._next:
            raise ValueError(f"Expected observe then issue at slot {self._next}")
        if (not isinstance(points, (Sequence, np.ndarray)) or isinstance(points, (str, bytes, bytearray))
                or (isinstance(points, np.ndarray) and points.ndim != 1) or len(points) != HORIZONS):
            raise ValueError("Expected 15 ordered point forecasts")
        bands = tuple(_band(_unit(p), scores, alpha)
                      for p, scores, alpha in zip(points, self._scores, self._alphas, strict=True))
        safe = None
        for h, band in enumerate(bands, 1):
            if band.count < self._min_count or band.q is None or band.width > self._max_width:
                break
            safe = h
        forecast = Forecast(t, bands, safe)
        self._pending.append(forecast)
        self._observed = False
        self._next += 1
        return forecast
