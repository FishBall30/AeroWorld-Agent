"""Fast-path software checks on normalized, synthetic single-flow rows."""
import math

import pytest

from agents.fast_residual import FastCalibrator, FastResidualHead


ROW = (.8, .8, 1., .8)
WINDOW = (ROW,) * 32


def test_size_zero_head_and_exact_projection():
    import torch

    model = FastResidualHead()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 1_000_000 <= n < 2_000_000
    assert torch.equal(model(torch.ones(3, 4)), torch.zeros(3))
    fast = FastCalibrator()
    assert fast.parameter_count == n
    # Binary32 round-up must never loosen a binary64 resource limit.
    assert fast.predict([ROW, (1., .7, .1, .6), (1., .1, .4, 1.), (1., 0., 1., .5)]) == (
        .8, .1, .1, 0.)
    assert fast.predict([ROW] * 15) == (.8,) * 15


@pytest.mark.parametrize("base,target", [(.8, .68), (.55, .67)])
def test_five_step_update_improves_small_stationary_offset(monkeypatch, base, target):
    import torch

    calls = []
    step = torch.optim.AdamW.step

    def tracked(optimizer, *args, **kwargs):
        calls.append(optimizer)
        return step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", tracked)
    fast = FastCalibrator(seed=1024)
    row = (target, .8, 1., base)
    report = fast.fit_window([row] * 32, [target] * 32)
    assert len(calls) == 5
    assert 0. < report.elapsed_ms < math.inf
    corrected, = fast.predict([row])
    assert report.mse_after == pytest.approx((corrected-target) ** 2, abs=1e-8)
    assert report.mse_after < (base-target) ** 2 / 4
    assert abs(corrected-base) <= .15
    assert fast.predict([(0., .1, 1., .6), (.7, .98, 0., .9)]) == (.1, 0.)


def test_latest_data_gets_more_weight_and_correction_is_bounded():
    fast = FastCalibrator()
    mixed = [1.] * 16 + [0.] * 16
    fast.fit_window(WINDOW, mixed)
    first, = fast.predict([ROW])
    assert .8 - .15 <= first < .8
    fast.fit_window(WINDOW, [0.] * 32)
    assert .8 - .15 <= fast.predict([ROW])[0] < .8
    assert fast.predict([(1., .01, 1., .01)]) == (0.,)


def test_reproducibility_reset_warmup_and_rng_isolation():
    import torch

    rng = torch.get_rng_state()
    a = FastCalibrator(seed=2026)
    b = FastCalibrator(seed=2026)
    for fast in a, b:
        fast.fit_window(WINDOW, [.71] * 32)
    a.warmup()
    assert a.predict([ROW]) == b.predict([ROW])
    for fast in a, b:
        fast.fit_window(WINDOW, [.75] * 32)
    assert a.predict([ROW]) == b.predict([ROW])
    a.reset()
    assert a.predict([ROW]) == (.8,)
    a.fit_window(WINDOW, [.71] * 32)
    fresh = FastCalibrator(seed=2026)
    fresh.fit_window(WINDOW, [.71] * 32)
    assert a.predict([ROW]) == fresh.predict([ROW])
    assert torch.equal(rng, torch.get_rng_state())


def test_bad_rows_do_not_mutate_valid_state():
    fast = FastCalibrator()
    for invalid in (None, True, "0", -1., 1.1, math.nan, math.inf):
        with pytest.raises(ValueError):
            fast.predict([(invalid, .5, .5, 0.)])
        with pytest.raises(ValueError):
            fast.fit_window(WINDOW, [.65] * 31 + [invalid])
    for rows in ([], [ROW] * 16, [(.8,) * 3], [(.8,) * 5], [None]):
        with pytest.raises(ValueError):
            fast.predict(rows)
    for n in (0, 31, 33):
        with pytest.raises(ValueError):
            fast.fit_window(WINDOW, [.65] * n)
        with pytest.raises(ValueError):
            fast.fit_window([ROW] * n, [.65] * 32)
    assert fast.predict([ROW]) == (.8,)
