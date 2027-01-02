"""Delayed causal clock, weighted inversion and backward-compatible metrics."""
from fractions import Fraction
from hashlib import sha256
import json

import pytest

from agents.online_conformal import OnlineConformal
from agents.v3 import conformal_pid as cp
from eval_suite.metrics import extract


def test_empirical_cdf_uses_age_before_sort_and_is_finite_at_six():
    assert (cp.HORIZONS, cp.MIN_COUNT, cp.RHO, cp.W_I) == (10, 6, Fraction(22, 25), 6)
    assert cp.weighted_quantile([.1]*5, .1) is None
    assert cp.weighted_quantile([.1]*6, .1) == .1
    assert cp.weighted_quantile([.7]+[.1]*7, .1) == .1
    assert cp.weighted_quantile([.1]*7+[.7], .1) == .7
    full = cp._pid_band(.4, [.2]*8, 0)
    empty = cp._pid_band(.4, [.2]*8, 1)
    assert full.q is None and not full.empty and (full.lo, full.hi) == (0., 1.)
    assert empty.empty and empty.lo is empty.hi is empty.q is None


def test_pi_integral_expiration_and_effective_receipt_clock():
    stream = cp.ConformalPID()
    deltas = []
    for t in range(1, 12):
        scored = stream.observe(t, None if t in (3, 4) else .4)
        if scored:
            deltas.append(.1)
        issued = stream.issue(t, [.4]*10)
        expected = .1 + .005*len(deltas) + .0015*sum(min(i, 6) for i in range(1, len(deltas)+1))
        assert issued.bands[0].alpha == pytest.approx(expected)
        assert issued.bands[0].count == len(deltas)
        # h=4 first matures at 5, after both missing labels.
        assert issued.safe_horizon == {9: 1, 10: 4, 11: 5}.get(t)
    first = stream.observe(12, 1.)[0]
    assert not first.hit and first.alpha_after == pytest.approx(expected-.045-.015*.4)


def test_version_reset_discards_pending_and_integral_without_rewriting_forecasts():
    stream = cp.ConformalPID()
    for t in range(1, 19):
        scored = stream.observe(t, .5)
        ticket = stream.issue(t, [.5]*10, version="A" if t < 12 else "B")
        if t == 11:
            old = ticket
        if t == 12:
            assert all(b.count == 0 and b.alpha == .1 and b.q is None for b in ticket.bands)
        if t > 12:
            assert all(r.origin >= 12 for r in scored)
            assert ticket.safe_horizon == (None if t < 18 else 1)
    assert old.bands[0].count == 10 and old.safe_horizon == 5


def test_width_gate_uses_maximum_eligible_index_even_with_gap():
    stream = cp.ConformalPID()
    for t in range(1, 9):
        stream.observe(t, .5)
        ticket = stream.issue(t, [.35, .395]+[0.]*8)
    assert ticket.bands[0].width > .20 and .20 < ticket.bands[1].width <= .215
    assert ticket.safe_horizon == 2


def test_fallback_matches_unclipped_legacy_aci_for_each_horizon_and_no_reset():
    new, old = cp.ConformalPID(enabled=False), OnlineConformal(min_count=6)
    for t in range(1, 53):
        label = float(t >= 24)
        old.observe(t, label)
        new.observe(t, label)
        current = new.issue(t, [.1]*10, version=t//19)
        reference = old.issue(t, [.1]*15)
        assert current.bands == reference.bands[:10]
        assert current.safe_horizon == (min(10, reference.safe_horizon) if reference.safe_horizon else None)


def test_scorer_retains_old_tickets_and_cold_start_denominator():
    panel = cp.ConformalPanel(1, enabled=True)
    rows = []
    for t in range(1, 21):
        y = [float(t >= 12)]
        bands, safe = panel.publish(t, y, y, version=int(t >= 12))
        rows.append(dict(t=t, y=y, bands=bands, safe=safe))
    item = cp._score(rows, drift=12, switch=12)
    result = cp._pool([item])
    assert result["cross_due"] == 54 and result["cross_miss"] > 0  # 11+10 is censored.
    assert result["post_nodes"] == 9 and result["post_safe"] == 3
    assert result["max_recovery_observed"] == 6 and result["due"] == 145
    assert cp._signed_rank([2, 3, 1, 4, 3]) == 1/32
    assert cp._signed_rank([0]*5) == 1 and cp._signed_rank([-1, 1]) == .75


def test_recalibration_keeps_point_forecasts_and_legacy_metric_default():
    rows = [dict(t=1, c2=dict(y=[0.], issued=None))]
    for t in range(2, 6):
        rows.append(dict(t=t, c2=dict(y=[.5], issued=dict(origin=t-1, point=[.5], version="A"))))
    run = dict(rows=rows, requested=5, completed=True, failure=None,
               state=dict(n=5, cvr_slots=0, obs=dict(violating_viewers=0, viewers=5)),
               c2=dict(forecast_nodes=4))
    cp.recalibrate(run, enabled=False)
    assert rows[-1]["c2"]["issued"]["point"] == [.5]
    assert extract(online_result=run)["conformal_coverage"]["d"] == 10
    run["c2"].pop("horizons")
    with pytest.raises(ValueError):
        extract(online_result=run)
    run["c2"]["coverage"]["right_censored"] += 20
    assert extract(online_result=run)["conformal_coverage"]["d"] == 10
    run["c2"]["horizons"] = 0
    with pytest.raises(ValueError):
        extract(online_result=run)
