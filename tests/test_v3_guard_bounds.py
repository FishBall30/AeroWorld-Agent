"""Online flight envelope on public synthetic inputs, without scenario metadata."""
from types import SimpleNamespace

import numpy as np
import pytest

from eval_suite import feedback, panel, panel_online
from truth_bench import GlobalState


def _trial(pos=(32_000., 38_000., 1_200.), vel=(0., 0., 0.), *, departed=False, dt=1.):
    state, cfg = panel.start(feedback._case(), 670001)
    cfg["dt_s"] = dt
    if departed:
        feedback._departed(state)
    before = GlobalState(step_t=0, **state)
    before.pos[0] = pos
    before.vel[0] = vel
    after = before.clone()
    after.step_t += 1
    after.vel.fill(0.)
    after.vel[0] = vel
    after.pos = np.clip(before.pos + after.vel * dt, [0., 0., 150.], [40_000., 40_000., 6_500.])
    after.queue_mb += cfg["arrival_rate_mbps"] * dt
    after.flow_aoi_s += cfg["dt_s"]
    return SimpleNamespace(after=after), before, cfg, panel.action_at(cfg, 1)


@pytest.mark.parametrize("pos,vel", [
    ((32_000., 38_000., 1_200.), (0., 0., 0.)),
    ((29_990., 38_000., 1_200.), (120., 0., 0.)),
    ((38_000., 31_000., 1_200.), (52., -42., 18.)),
    ((39_990., 39_990., 6_495.), (50., 50., 18.)),
    ((1., 2., 155.), (-5., -5., -18.)),
])
def test_public_envelope_accepts_stationary_moving_and_clipped_nodes(pos, vel):
    pred, before, cfg, action = _trial(pos, vel)
    endpoints = before.pos.copy(), pred.after.pos.copy()
    panel_online._guard(pred, before, cfg, action)
    np.testing.assert_array_equal(before.pos, endpoints[0])
    np.testing.assert_array_equal(pred.after.pos, endpoints[1])
    if max(endpoints[1][0, :2]) > 30_000.:
        assert not feedback._probe(None, ("motion",), before, pred.after, cfg, action)["motion"]


@pytest.mark.parametrize("start,end,speed,dt,valid", [
    (0., .2, 12., 1., True),
    (0., -.2, 12., 1., True),
    (0., .2 + 5.e-10, 12., 1., True),
    (0., .2 + 2.e-9, 12., 1., False),
    (0., -.2 - 2.e-9, 12., 1., False),
    (0., .1, 12., .5, True),
    (0., .11, 12., .5, False),
    (0., np.pi, 12., 1., False),
    (np.pi - .05, -np.pi + .05, 12., 1., True),
    (-np.pi + .05, np.pi - .05, 12., 1., True),
    (np.pi - .11, -np.pi + .11, 12., 1., False),
    (0., .19, 1.e-10, 1., True),
    (0., -.21, 1.e-10, 1., False),
])
def test_horizontal_turn_rate(start, end, speed, dt, valid):
    # Vertical motion must neither create a turn nor hide one at low speed.
    pred, before, cfg, action = _trial(
        vel=(speed * np.cos(end), speed * np.sin(end), 4.), dt=dt)
    before.vel[0] = (speed * np.cos(start), speed * np.sin(start), 4.)
    if valid:
        panel_online._guard(pred, before, cfg, action)
    else:
        with pytest.raises(panel.ContractError, match="unsafe_patch motion"):
            panel_online._guard(pred, before, cfg, action)


@pytest.mark.parametrize("old,new", [(12., 0.), (0., -12.), (0., 0.)])
def test_horizontal_stop_or_restart_has_no_heading(old, new):
    pred, before, cfg, action = _trial(vel=(new, 0., 3.))
    before.vel[0] = (old, 0., 3.)
    panel_online._guard(pred, before, cfg, action)


@pytest.mark.parametrize("field,value", [
    ("pos", (40_001., 38_000., 1_200.)),
    ("pos", (32_000., -1., 1_200.)),
    ("pos", (32_000., 38_000., 149.)),
    ("pos", (32_000., 38_000., 6_501.)),
    ("vel", (90., 90., 0.)),
    ("vel", (0., 0., -18.1)),
    ("energy", -1.),
    ("energy", 2.e6),
])
def test_motion_and_energy_remain_mandatory(field, value):
    pred, before, cfg, action = _trial()
    getattr(pred.after, field)[0] = value
    if field == "pos":
        before.pos[0] = value  # A stationary hold outside the box is still invalid.
    if field == "vel":
        pred.after.pos[0] += value
    with pytest.raises(panel.ContractError, match="unsafe_patch motion"):
        panel_online._guard(pred, before, cfg, action)


@pytest.mark.parametrize("fault", ["revive", "move", "velocity", "capacity"])
def test_inactive_node_is_locked_even_beyond_30_km(fault):
    pred, before, cfg, action = _trial(departed=True)
    panel_online._guard(pred, before, cfg, action)
    after = pred.after
    if fault == "revive":
        after.alive[0] = True
    elif fault == "move":
        after.pos[0, 0] += 1.
    elif fault == "velocity":
        after.vel[0, 0] = 1.
    else:
        after.sinr_linear[0, 1, 0] = 10.
        after.cap_mbps[0, 1, 0] = 1.
    with pytest.raises(panel.ContractError, match="unsafe_patch exit"):
        panel_online._guard(pred, before, cfg, action)
