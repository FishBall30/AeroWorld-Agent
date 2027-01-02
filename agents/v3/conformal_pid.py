"""V3 C2 intervals. Run with python -m agents.v3.conformal_pid for the paired gate.

The live calibrator discards in-flight tickets on a version change. The scorer
has its own immutable issue log: a switch never erases an eventual miss.
"""
from __future__ import annotations

from collections import Counter, deque
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from statistics import mean

import yaml

from agents.online_conformal import Band, Forecast, ScoredBand, _band, _unit
from agents.records import ROOT, digest

_CONFIG = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf8"))
_AGENTS = _CONFIG["agents"]
HORIZONS = _AGENTS["conformal_horizons"]
MIN_COUNT = _AGENTS["conformal_min_count"]
TARGET = Fraction(str(_AGENTS["conformal_alpha"]))
GAMMA_P = Fraction(str(_AGENTS["conformal_gamma"]))
GAMMA_I = Fraction("0.015")
W_I = 6
RHO = Fraction("0.88")


@lru_cache(maxsize=64)
def _masses(n):
    # Keep the empirical CDF exact at a threshold. Common denominator cancels.
    weights = tuple(RHO.numerator**(n-k-1) * RHO.denominator**k for k in range(n))
    return weights, sum(weights)


def weighted_quantile(scores, alpha):
    """Scores are oldest first. None denotes no finite selected quantile."""
    alpha = Fraction(str(alpha))
    if not 0 < alpha < 1 or len(scores) < MIN_COUNT:
        return None
    weights, total = _masses(len(scores))
    threshold = total * (alpha.denominator - alpha.numerator)
    cumulative = 0
    for residual, mass in sorted(zip(scores, weights, strict=True)):
        cumulative += mass
        if cumulative * alpha.denominator >= threshold:
            return residual
    raise ArithmeticError("Incomplete empirical CDF")


def _pid_band(point, scores, alpha):
    n = len(scores)
    if alpha >= 1:
        return Band(point, None, None, float(alpha), None, n, 0., True)
    q = weighted_quantile(scores, alpha)
    if q is None:
        return Band(point, 0., 1., float(alpha), None, n, 1., False)
    lo, hi = max(0., point-q), min(1., point+q)
    return Band(point, lo, hi, float(alpha), q, n, hi-lo, False)


class ConformalPID:
    """Single registered node. Observe slot t, then issue for t+1 through t+10."""

    def __init__(self, *, enabled=True):
        if type(enabled) is not bool:
            raise ValueError("A gate decision is required")
        self.enabled = enabled
        self.next_t = 1
        self.observed = False
        self.version = None
        self._reset()

    def _reset(self):
        self.alphas = [TARGET] * HORIZONS
        self.errors = [deque(maxlen=W_I) for _ in range(HORIZONS)]
        self.scores = [deque(maxlen=64) for _ in range(HORIZONS)]
        self.pending = deque(maxlen=HORIZONS)

    def observe(self, t, y):
        if self.observed or type(t) is not int or t != self.next_t:
            raise ValueError("Out-of-order or duplicate receipt")
        value = None if y is None else _unit(y)
        self.observed = True
        if value is None:
            return ()
        scored = []
        for i, ticket in enumerate(reversed(self.pending)):
            band = ticket.bands[i]
            hit = not band.empty and band.lo <= value <= band.hi
            residual = abs(value - band.point)
            self.scores[i].append(residual)
            innovation = TARGET - int(not hit)
            self.alphas[i] += GAMMA_P * innovation
            if self.enabled:
                self.errors[i].append(innovation)
                self.alphas[i] += GAMMA_I * sum(self.errors[i])
            scored.append(ScoredBand(ticket.origin, i+1, hit, band.width, ticket.safe_horizon == i+1,
                                     residual, float(self.alphas[i])))
        return tuple(scored)

    def issue(self, t, points, *, version=None):
        if not self.observed or type(t) is not int or t != self.next_t or len(points) != HORIZONS:
            raise ValueError("Expected one observation and ten future points")
        points = tuple(_unit(p) for p in points)
        if self.enabled and self.version != version:
            self._reset()
        self.version = version
        fn = _pid_band if self.enabled else _band
        bands = tuple(fn(p, scores, alpha)
                      for p, scores, alpha in zip(points, self.scores, self.alphas, strict=True))
        safe = None
        for h, band in enumerate(bands, 1):
            limit = .20 + .015*(h-1) if self.enabled else .20
            if band.count >= MIN_COUNT and band.q is not None and band.width <= limit:
                safe = h
            elif not self.enabled:
                break  # Original ACI selects a contiguous prefix.
        result = Forecast(t, bands, safe)
        self.pending.append(result)
        self.observed = False
        self.next_t += 1
        return result


class ConformalPanel:
    """One independent calibrator per node. The point forecast is persistent."""

    def __init__(self, n, *, enabled):
        if type(n) is not int or n < 1:
            raise ValueError("Invalid panel size")
        self.streams = [ConformalPID(enabled=enabled) for _ in range(n)]
        self.version = None

    def publish(self, t, y, points, peak=1., *, version=None):
        if len(y) != len(self.streams) or len(points) != len(y):
            raise ValueError("Misaligned node vectors")
        values = [None if v is None else _unit(v) for v in y]
        predicted = [_unit(p) for p in points]
        if version is not None:
            self.version = version
        bands, safe = [], []
        for stream, value, point in zip(self.streams, values, predicted, strict=True):
            stream.observe(t, value)
            issue = stream.issue(t, [point] * HORIZONS, version=self.version)
            bands.append([(b.lo, b.hi, b.alpha, b.q, b.count, b.empty) for b in issue.bands])
            safe.append(issue.safe_horizon)
        return bands, safe


def recalibrate(run, *, enabled):
    """Replace intervals in panel_online output using only already issued points.

    Interval width never enters the frozen controller's point or drift logic.
    The last observed slot has no new origin in panel_online.
    """
    from eval_suite.panel_online import _coverage

    rows = run["rows"]
    if rows:
        panel = ConformalPanel(len(rows[0]["c2"]["y"]), enabled=enabled)
        for prev, row in zip(rows, rows[1:]):
            origin = prev["t"]
            issue = row["c2"]["issued"]
            if issue["origin"] != origin or row["t"] != origin+1:
                raise ValueError("Noncausal C2 point clock")
            bands, safe = panel.publish(origin, prev["c2"]["y"], issue["point"],
                                        version=issue["version"])
            issue.update(bands=bands, safe=safe, bands_hash=digest(bands))
    run["c2"].update(horizons=HORIZONS, coverage=_coverage(rows))
    return run


def _score(rows, drift, switch):
    """Independent settlement over all registered nodes, including departures."""
    counts = Counter(dict.fromkeys(
        ("due", "hit", "empty", "right_censored", "selected_due", "selected_hit",
         "cross_due", "cross_miss", "cross_selected_due", "cross_selected_miss",
         "post_nodes", "post_safe", "unrecovered", "switched", "streams"), 0))
    counts.update(streams=1, switched=int(switch is not None))
    first = [None] * len(rows[0]["y"])
    for row in rows:
        t = row["t"]
        for node, (bands, safe) in enumerate(zip(row["bands"], row["safe"], strict=True)):
            if switch is not None and t >= switch:
                counts.update(post_nodes=1, post_safe=int(safe is not None))
                if first[node] is None and safe is not None:
                    first[node] = t-switch
            for h, (lo, hi, _, _, _, empty) in enumerate(bands, 1):
                if t+h > len(rows):
                    counts["right_censored"] += 1
                    continue
                value = rows[t+h-1]["y"][node]
                hit = not empty and lo <= value <= hi
                counts.update(due=1, hit=int(hit), empty=int(empty))
                if h == safe:
                    counts.update(selected_due=1, selected_hit=int(hit))
                if t < drift <= t+h:
                    counts.update(cross_due=1, cross_miss=int(not hit))
                    if h == safe:
                        counts.update(cross_selected_due=1, cross_selected_miss=int(not hit))
    if switch is not None:
        counts["unrecovered"] = first.count(None)
    if counts["due"] + counts["right_censored"] != len(first)*len(rows)*HORIZONS:
        raise ValueError("Inconsistent ticket accounting")
    return dict(counts=dict(counts), recovery_by_node=first)


def _pool(items):
    counts = Counter()
    for item in items:
        counts.update(item["counts"])

    def ratio(num, den):
        return counts[num] / counts[den] if counts[den] else None

    recovered = [r for item in items for r in item["recovery_by_node"] if r is not None]
    return dict(**counts, marginal=ratio("hit", "due"), conditional=ratio("selected_hit", "selected_due"),
                post_fraction=ratio("post_safe", "post_nodes"), cross_rate=ratio("cross_miss", "cross_due"),
                cross_selected_rate=ratio("cross_selected_miss", "cross_selected_due"),
                max_recovery_observed=max(recovered, default=None))


def _signed_rank(gains):
    """Exact one-sided paired signed ranks with midranks and zero removal."""
    nonzero = [g for g in gains if g]
    ranks2 = [1 + sum(abs(x) < abs(g) for x in nonzero) + sum(abs(x) <= abs(g) for x in nonzero)
              for g in nonzero]
    observed = sum(r for r, g in zip(ranks2, nonzero, strict=True) if g > 0)
    tails = sum(sum(r*bit for r, bit in zip(ranks2, mask, strict=True)) >= observed
                for mask in product((0, 1), repeat=len(nonzero)))
    return tails / 2**len(nonzero)
