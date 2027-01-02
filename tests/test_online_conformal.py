"""Only predictions released before a target may enter its score."""
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from agents.online_conformal import OnlineConformal


def test_exact_maturity_across_predictor_switch_and_missing_observation():
    cal = OnlineConformal()
    assert cal.observe(1, .8) == ()
    points = np.linspace(0., 1., 15)
    first = cal.issue(1, points)
    points[:] = .25
    with pytest.raises(FrozenInstanceError):
        first.bands[0].point = .25
    assert first.origin == 1 and first.safe_horizon is None
    assert first.bands[0].lo == 0 and first.bands[0].hi == 1
    assert first.bands[0].q is None and first.bands[0].count == 0
    assert cal.observe(2, None) == ()
    second = cal.issue(2, points)
    assert second.bands[0].alpha == .10 and second.bands[0].count == 0
    for t in range(3, 18):
        rows = cal.observe(t, 0.)
        assert [(r.origin, r.h) for r in rows] == [(t-h, h) for h in range(1, min(t, 16))]
        assert rows[0].score == .25
        if t == 16:
            assert (rows[-1].origin, rows[-1].score, rows[-1].width) == (1, 1., 1.)
            assert rows[-1].hit and not rows[-1].selected
            assert rows[-1].alpha_after == .105
        bands = cal.issue(t, points).bands
        assert bands[0].count == t - 2
        assert bands[-1].count == max(0, t-15)


def test_hand_computed_finite_sample_rank_and_eviction():
    cal = OnlineConformal(alpha=.5, gamma=.1, window=3, min_count=1)
    alpha = [.5, .55, .60, .65, .60, .55]
    quantile = [None, .9, .9, .2, .2, .3]
    for t, y in enumerate((0., .9, .1, .2, .3, .4), 1):
        cal.observe(t, y)
        band = cal.issue(t, [0.] * 15).bands[0]
        assert (band.alpha, band.q) == (alpha[t-1], quantile[t-1])
        assert band.count == min(t-1, 3)
        assert band.width == (band.q if band.q is not None else 1.)


def test_warmup_and_prefix_stop_at_first_wide_band():
    cal = OnlineConformal()
    for t in range(1, 35):
        rows = cal.observe(t, 0.)
        out = cal.issue(t, [0., .7] + [0.] * 13)
        assert out.safe_horizon == (None if t <= 16 else 1)
        if t == 31:
            assert [band.width for band in out.bands] == [0., 1.] + [0.] * 13
        if t == 34:
            assert rows[0].selected and not rows[2].selected
            assert rows[2].origin == 31 and rows[2].width == 0.
            assert all(r.hit for r in rows)


def test_selection_is_fixed_at_issue_and_zero_is_a_valid_label():
    cal = OnlineConformal()
    for t in range(1, 32):
        cal.observe(t, 0.)
        out = cal.issue(t, [0.] * 15)
    assert out.safe_horizon == 15
    rows = cal.observe(32, 1.)
    assert rows[0].selected and not rows[0].hit
    assert rows[-1].origin == 17 and not rows[-1].selected
    assert rows[-1].score == 1.


def test_explicit_empty_intervals_and_delayed_overshoot():
    cal = OnlineConformal(alpha=.5, gamma=.5, min_count=1)
    for t in range(1, 31):
        rows = cal.observe(t, 0.)
        out = cal.issue(t, [0.] * 15)
        if t == 3:
            band = out.bands[0]
            assert band.alpha == 1. and band.empty and band.width == 0.
            assert band.lo is None and band.hi is None and band.q is None
            assert out.safe_horizon is None
        if t == 4:
            assert rows[0].score == 0. and not rows[0].hit
            assert rows[0].alpha_after == .75
    assert out.bands[-1].empty and out.bands[-1].alpha == 4.25


def test_exact_aci_identity_with_misses_delays_and_missing_values():
    cal = OnlineConformal(gamma=.2)
    counts, misses = [0] * 15, [0] * 15
    below_zero = False
    for t in range(1, 111):
        y = None if t in (49, 50) else float(t >= 31)
        for row in cal.observe(t, y):
            i = row.h - 1
            counts[i] += 1
            misses[i] += int(not row.hit)
            assert row.alpha_after == pytest.approx(.1 + .2 * (.1 * counts[i] - misses[i]))
            assert -.2 * row.h * .9 <= row.alpha_after <= 1. + .2 * row.h * .1
        for i, band in enumerate(cal.issue(t, [0.] * 15).bands):
            assert band.count == min(64, counts[i])
            if band.alpha < 0.:
                below_zero = True
                assert (band.lo, band.hi, band.q) == (0., 1., None)
                assert not band.empty
    assert below_zero


@pytest.mark.parametrize("bad", [None, 0, 1.0, 2, True])
def test_contiguous_observe_then_issue_only(bad):
    cal = OnlineConformal()
    with pytest.raises(ValueError):
        cal.observe(bad, 0.)
    with pytest.raises(ValueError):
        cal.issue(1, [0.] * 15)
    cal.observe(1, None)
    with pytest.raises(ValueError):
        cal.observe(1, 0.)
    with pytest.raises(ValueError):
        cal.issue(bad, [0.] * 15)
    cal.issue(1, [0.] * 15)
    with pytest.raises(ValueError):
        cal.issue(1, [0.] * 15)
    with pytest.raises(ValueError):
        cal.observe(1, 0.)


@pytest.mark.parametrize("bad", [True, -.1, 1.01, float("nan"), float("inf"), "0", [0.]])
def test_invalid_data_rejected_before_mutation(bad):
    cal = OnlineConformal()
    cal.observe(1, 0.)
    cal.issue(1, [0.] * 15)
    with pytest.raises(ValueError):
        cal.observe(2, bad)
    assert cal.observe(2, 0.)[0].alpha_after == .105
    for invalid in ([0.] * 14 + [bad], [0.] * 16, [0.] * 14, np.zeros((15, 1)), None):
        with pytest.raises(ValueError):
            cal.issue(2, invalid)
    assert cal.issue(2, (0.,) * 15).bands[0].count == 1


@pytest.mark.parametrize("kwargs", [
    dict(alpha=0.), dict(alpha=1.), dict(gamma=0.), dict(gamma=float("nan")),
    dict(window=True), dict(window=0), dict(min_count=65), dict(min_count=0),
    dict(max_width=-.1), dict(max_width=1.01),
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        OnlineConformal(**kwargs)


def test_delayed_counterexample_to_immediate_arbitrary_window_bound():
    """Constant forecasts and a single piecewise constant level change suffice."""
    cal = OnlineConformal()
    window = []
    for t in range(1, 234):
        rows = cal.observe(t, float(t >= 210))
        band = cal.issue(t, [0.] * 15).bands[-1]
        if t == 209:
            assert band.alpha == 1.07
        if 195 <= t <= 210:
            assert band.empty
        if 211 <= t <= 218:
            assert band.q == 0.
        if t >= 210:
            window.append(rows[-1])
    assert window[-1].alpha_after == -.01
    assert window[-1].selected and window[-1].width == 0.
    misses = sum(not row.hit for row in window)
    assert misses == len(window) == 24
    discrepancy = abs(misses / len(window) - .10)
    assert 1.05 / (.05 * len(window)) < discrepancy <= 1.75 / (.05 * len(window))


def test_marginal_coverage_does_not_transfer_to_selected_prefix():
    """At h=1, each ten-release cycle has nine full hits and one selected miss."""
    cal = OnlineConformal()
    cal.observe(1, None)
    out = cal.issue(1, [0.] * 15)
    window = []
    for i in range(1, 244):
        # Release i matures at slot i+1, so the warm-up cannot use its own label.
        high = i in (17, 18, 25, 35, 44, 54, 64, 76) or (i >= 83 and (i-83) % 10 == 0)
        row = cal.observe(i+1, float(high))[0]
        if i >= 144:
            phase = (i-144) % 10
            band = out.bands[0]
            assert row.origin == i and band.count == 64
            assert band.alpha == (13+phase)/200
            assert band.width == (0. if phase == 9 else 1.)
            assert row.selected == (phase == 9)
            window.append(row)
        out = cal.issue(i+1, [0.] * 15)
    selected = [r for r in window if r.selected]
    assert (sum(r.hit for r in window), len(window)) == (90, 100)
    assert (sum(r.hit for r in selected), len(selected)) == (0, 10)
