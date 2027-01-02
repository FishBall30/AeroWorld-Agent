"""unit and integration checks using dimensioned synthetic inputs."""
from dataclasses import fields

import numpy as np
import pytest

from truth_bench import AeroNetTruthEnv, InterventionSpec, SCENARIO_DIR, TerrainPeak
from truth_bench.physics import step_physics


def sample():
    return dict(
        pos=np.array([[12., 30., 300.], [14., 40., 400.]]),
        vel=np.array([[10., 0., 0.], [0., 0., 0.]]),
        energy=np.array([1000., 1000.]),
        alive=np.ones(2, dtype=bool),
        accel=np.zeros((2, 3)),
        tx_power_w_per_node=np.array([2., 10.]),
        peaks=[],
    )


@pytest.mark.parametrize("dt", [0.5, 1.0])
def test_watts_times_seconds_are_joules_and_inputs_unchanged(dt):
    args = sample()
    before = {key: a.copy() for key, a in args.items()}
    pos, vel, energy, alive, _ = step_physics(**args, dt_s=dt)
    np.testing.assert_allclose(energy, [1000 - 43.2 * dt, 1000 - 50 * dt])
    np.testing.assert_allclose(pos, args["pos"] + args["vel"] * dt)
    assert alive.all()
    for key, value in args.items():
        np.testing.assert_array_equal(value, before[key])


def test_individual_speed_vertical_and_heading_limits():
    args = sample()
    args["accel"][:] = [[-20, 20, 4], [12, 16, 0]]
    pos, vel, _, _, _ = step_physics(
        **args, dt_s=0.5, max_accel_mps2=40, max_speed_mps=np.array([12., 5.]),
        max_climb_mps=np.array([1., 2.]), max_turn_rate_rad_s=np.array([np.pi / 3, 0.]),
    )
    assert np.arctan2(vel[0, 1], vel[0, 0]) == pytest.approx(np.pi / 6)
    assert vel[0, 2] == pytest.approx(1.)
    # Heading is undefined at rest, so a new direction can be established.
    np.testing.assert_allclose(vel[1], [3., 4., 0.])
    np.testing.assert_allclose(pos, args["pos"] + 0.5 * vel)


def test_wraparound_and_acceleration_bound():
    args = sample()
    args["vel"][0] = [-10., 0.1, 0.]
    args["accel"][:] = [[0., -0.2, 0.], [30., 40., 0.]]
    _, vel, *_ = step_physics(**args, max_accel_mps2=5, max_turn_rate_rad_s=0.03)
    np.testing.assert_allclose(vel, [[-10., -0.1, 0.], [3., 4., 0.]])


def test_depletion_failure_and_absorbing_state():
    args = sample()
    args["energy"][0] = 1.0
    pos, vel, energy, alive, _ = step_physics(**args, fail_mask=np.array([False, True]))
    assert not alive.any() and not vel.any()
    np.testing.assert_allclose(energy, [0., 950.])
    args.update(pos=pos, vel=vel, alive=alive, energy=energy, accel=np.ones_like(vel))
    pos2, vel2, energy2, alive2, _ = step_physics(**args)
    assert not alive2.any() and not vel2.any()
    np.testing.assert_array_equal(pos2, pos)
    np.testing.assert_array_equal(energy2, energy)


def test_height_constraints_and_impossible_terrain():
    args = sample()
    args["pos"][:, 2] = [151., 6499.]
    args["vel"][:, 2] = [-6., 4.]
    pos, *_ = step_physics(**args)
    np.testing.assert_array_equal(pos[:, 2], [150., 6500.])
    args["peaks"] = [TerrainPeak(22., 30., 6500., 1., 1.)]
    with pytest.raises(ValueError, match="clearance"):
        step_physics(**args)


@pytest.mark.parametrize("bad", [
    {"dt_s": 0}, {"dt_s": np.nan}, {"max_climb_mps": -1},
    {"max_turn_rate_rad_s": np.inf}, {"max_speed_mps": [20., 30., 40.]},
    {"alt_bounds_m": (400., 300.)}, {"energy": np.array([1., -1.])},
    {"accel": np.full((2, 3), np.nan)}, {"vel": np.ones((2, 1))},
    {"tx_power_w_per_node": np.array([-1., 10.])}, {"alive": np.array([1, 0])},
])
def test_invalid_inputs(bad):
    with pytest.raises(ValueError):
        step_physics(**(sample() | bad))


def test_env_limits_and_invariant_diagnostics():
    env = AeroNetTruthEnv.from_yaml(next(SCENARIO_DIR.glob("A01_*.yaml")))
    env = AeroNetTruthEnv(dict(env.cfg, max_speed_mps=30., max_climb_mps=1.,
                               max_turn_rate_rad_s=0.2, max_accel_mps2=8.))
    initial = env.reset(seed=42)
    assert np.all((initial.energy >= 800_000.) & (initial.energy <= 1_000_000.))
    action = env.default_action()
    action.accel[:] = [0., 20., 20.]
    after, metrics = env.step(action)
    assert metrics.cvr_violations == 0
    assert np.max(np.linalg.norm(after.vel, axis=1)) <= 30 + 1e-10
    assert np.max(np.abs(after.vel[:, 2])) <= 1
    for name, bad in [("pos", -1.), ("vel", 121.), ("energy", np.nan), ("queue_mb", np.nan)]:
        corrupt = after.clone()
        getattr(corrupt, name).flat[-1] = bad
        assert env.check_hard_invariants(initial, corrupt) > 0, name
    copied = env.get_global_state()
    copied.pos[0, 0] = -1.
    assert env.state.pos[0, 0] >= 0
    for field in fields(after):
        np.testing.assert_array_equal(getattr(after, field.name), getattr(env.state, field.name))


def test_default_synthetic_motion_limits_are_active_without_editing_scenarios():
    for path in sorted(SCENARIO_DIR.glob("*.yaml")):
        env = AeroNetTruthEnv.from_yaml(path)
        assert 0 < env.max_climb_mps < env.max_speed_mps
        assert 0 < env.max_turn_rate_rad_s * env.dt_s < np.pi
    env = AeroNetTruthEnv({"scenario_id": "synthetic", "init_alt_m": 3000.})
    before = env.reset(42)
    act = env.default_action()
    act.accel[:, :2] = np.column_stack((-before.vel[:, 1], before.vel[:, 0]))
    after, metrics = env.step(act)
    cross = before.vel[:, 0] * after.vel[:, 1] - before.vel[:, 1] * after.vel[:, 0]
    dot = (before.vel[:, :2] * after.vel[:, :2]).sum(axis=1)
    assert np.abs(np.arctan2(cross, dot)).max() == pytest.approx(env.max_turn_rate_rad_s)
    assert metrics.cvr_violations == 0


@pytest.mark.parametrize("key", ["max_turn_rate_rad_s", "max_climb_mps"])
def test_null_does_not_disable_a_required_limit(key):
    with pytest.raises(ValueError):
        AeroNetTruthEnv({"scenario_id": "missing", key: None}).reset()


def test_float32_inputs_use_double_precision_for_speed_limit():
    args = sample()
    args["accel"] = np.array([[3., 4., 2.], [0., 0., 0.]], dtype=np.float32)
    args["vel"] = np.zeros_like(args["accel"])
    _, vel, *_ = step_physics(**args, max_speed_mps=3.14)
    assert vel.dtype == np.float64
    assert np.linalg.norm(vel[0]) == pytest.approx(3.14, abs=1e-12)


def test_impossible_displacement_is_not_silently_projected():
    args = sample()
    args["peaks"] = [TerrainPeak(22., 30., 1200., 1., 1.)]
    with pytest.raises(ValueError, match="clearance"):
        step_physics(**args)


def test_churn_is_matched_for_noop_and_survives_failed_step():
    cfg = AeroNetTruthEnv.from_yaml(next(SCENARIO_DIR.glob("A01_*.yaml"))).cfg
    env = AeroNetTruthEnv(dict(cfg, node_churn_step=1, node_churn_ratio=0.25))
    env.reset(seed=42)
    rng_before = env.rng.bit_generator.state
    probe = env.intervene(InterventionSpec("neutral", "noop"), horizon=1)
    action = env.default_action()
    action.accel[0, 0] = np.nan
    with pytest.raises(ValueError):
        env.step(action)
    assert env.rng.bit_generator.state == rng_before
    assert env.state.step_t == 0
    actual, _ = env.step()
    assert actual.alive.sum() == 24
    assert not actual.cap_mbps[~actual.alive].any()
    assert not actual.cap_mbps[:, ~actual.alive].any()
    for field in fields(actual):
        np.testing.assert_array_equal(getattr(actual, field.name), getattr(probe.trajectory[0], field.name))
