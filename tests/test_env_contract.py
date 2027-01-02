"""public calls, transactional resets, and isolated counterfactuals."""
from dataclasses import fields, replace

import numpy as np
import pytest

from truth_bench import AeroNetTruthEnv, InterventionSpec, SCENARIO_DIR


def same(a, b):
    for field in fields(a):
        np.testing.assert_array_equal(getattr(a, field.name), getattr(b, field.name), field.name)


def test_documented_interface_and_legacy_keywords():
    env = AeroNetTruthEnv({"scenario_id": "old"})
    cfg = AeroNetTruthEnv.from_yaml(next(SCENARIO_DIR.glob("A07*.yaml"))).cfg
    a = env.reset(cfg, seed=1024)
    assert env.n_nodes == 64 and env.scenario_id == cfg["scenario_id"]
    same(a, env.reset(1024))
    same(a, env.reset(scenario_cfg=cfg, seed=1024))
    cfg["terrain_peaks"][0]["x"] = 0.
    assert env.cfg["terrain_peaks"][0]["x"] != 0.
    probe = InterventionSpec("control", "noop")
    expected = env.intervene(do_action=probe, horizon=1).trajectory[0]
    same(expected, env.intervene(spec=probe, horizon=1).trajectory[0])
    actual, _ = env.step(joint_action=env.default_action())
    same(expected, actual)
    env.reset(seed=1024)
    same(expected, env.step(action=env.default_action())[0])


def test_failed_reset_preserves_original_episode():
    env = AeroNetTruthEnv({"scenario_id": "old"})
    env.reset(42)
    state, _ = env.step()
    with pytest.raises(ValueError):
        env.reset({"scenario_id": "bad", "stages_per_subnet": 7}, seed=0)
    assert env.scenario_id == "old"
    same(env.get_global_state(), state)


@pytest.mark.parametrize("data", [
    {"n_nodes": 31}, {"n_nodes": 129}, {"n_subnets": 5}, {"n_subnets": 11},
    {"n_flows": 99}, {"n_nodes": 32.9}, {"stages_per_subnet": 3},
    {"bw_scale_ood": .14}, {"dt_s": True},
])
def test_invalid_experiment_shapes_are_not_silently_coerced(data):
    with pytest.raises(ValueError):
        AeroNetTruthEnv(dict(data, scenario_id="bad")).reset(seed=1)


@pytest.mark.parametrize("spec,horizon", [
    (InterventionSpec("a", "unsupported"), 1),
    (InterventionSpec("b", "noop"), 0),
    (InterventionSpec("c", "noop"), True),
    (InterventionSpec("d", "alt_delta_m", target_node_id=-1), 2),
    (InterventionSpec("e", "freq_hop_band", target_flow_id=999), 2),
    (InterventionSpec("f", "freq_hop_band", value=1.5), 2),
    (InterventionSpec("g", "slice_quota_boost", target_subnet_id=9), 2),
    (InterventionSpec("h", "slice_quota_boost", target_subnet_id=0, target_node_id=32), 1),
    (InterventionSpec("i", "slice_quota_boost", target_subnet_id=0, value=np.nan), 1),
    (InterventionSpec("j", "tx_power_boost", value=9.), 1),
])
def test_unknown_probes_and_invalid_targets_cannot_expand_scope(spec, horizon):
    env = AeroNetTruthEnv({"scenario_id": "probe"})
    before = env.reset(42)
    rng_before = env.rng.bit_generator.state
    with pytest.raises(ValueError):
        env.intervene(spec, horizon=horizon)
    same(before, env.get_global_state())
    assert env.rng.bit_generator.state == rng_before


def test_quota_probe_is_one_change_and_isolated_to_members():
    env = AeroNetTruthEnv({"scenario_id": "slice"})
    before = env.reset(42)
    spec = InterventionSpec("slice", "slice_quota_boost", target_node_id=-1,
                            target_subnet_id=0, value=.3)
    result = env.intervene(spec, horizon=3)
    outsider = next(i for i in range(env.n_nodes) if i not in env.subnets[0].member_nodes)
    with pytest.raises(ValueError):
        env.intervene(replace(spec, target_node_id=outsider))
    expected = before.slice_w.copy()
    expected[list(env.subnets[0].member_nodes), 0] += .3
    expected /= np.maximum(expected.sum(axis=1, keepdims=True), 1.)
    for state in result.trajectory:
        np.testing.assert_allclose(state.slice_w, expected, atol=1e-12, rtol=0.)
    result.trajectory[0].slice_w[:] = 0.
    same(before, env.get_global_state())
    np.testing.assert_allclose(result.trajectory[1].slice_w, expected)


def test_runtime_capacity_and_delivered_flow_checks_follow_actual_band():
    env = AeroNetTruthEnv({"scenario_id": "capacity"})
    prev = env.reset(seed=42)
    act = replace(env.default_action(), flow_link_override=np.zeros(env.n_flows, dtype=int))
    current, metrics = env.step(act)
    assert metrics.cvr_violations == 0
    nonzero = np.flatnonzero(current.flow_rate_mbps > 0.)
    assert len(nonzero)
    bad = current.clone()
    bad.flow_rate_mbps[nonzero[0]] = 1e6
    assert env.check_hard_invariants(prev, bad)
    bad = current.clone()
    bad.flow_delivered[0] = True
    bad.flow_rate_mbps[0] = 0.
    assert env.check_hard_invariants(prev, bad)
    bad = current.clone()
    bad.flow_rate_mbps[0] = np.nan
    assert env.check_hard_invariants(prev, bad)


def test_expanded_interference_is_writable_only_in_detached_snapshots():
    env = AeroNetTruthEnv.from_yaml(next(SCENARIO_DIR.glob("C05*.yaml")))
    env.reset(1024)
    for _ in range(22):
        state, _ = env.step()
    assert state.jam_power_w.any()
    assert env.state.jam_power_w.strides[0] == 0
    assert not env.state.jam_power_w.flags.writeable
    before = env.get_global_state()
    state.jam_power_w[0, 1, 2] = -100.
    assert state.jam_power_w[1, 1, 2] >= 0.
    np.testing.assert_array_equal(before.jam_power_w, env.state.jam_power_w)
