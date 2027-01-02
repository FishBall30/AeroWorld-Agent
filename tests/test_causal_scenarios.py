"""Matched synthetic service experiments. Labels are never simulator switches."""
from dataclasses import fields

import numpy as np
import pytest

from truth_bench import AeroNetTruthEnv, InterventionSpec, build_all_scenarios
from truth_bench.terrain import compute_los_matrix


@pytest.mark.parametrize("case", ["A07", "B01", "C05"])
def test_incremental_los_matches_stateless_forks(case):
    env = AeroNetTruthEnv(next(c for c in build_all_scenarios() if c["scenario_id"].startswith(case)))
    for seed in (42, 1024):
        env.reset(seed)
        for _ in range(5):
            reference = env.intervene(InterventionSpec("independent", "noop"), horizon=3).trajectory
            for expected in reference:
                actual, _ = env.step()
                np.testing.assert_array_equal(actual.los_mat, compute_los_matrix(actual.pos, env.peaks))
                for field in fields(expected):
                    np.testing.assert_array_equal(getattr(actual, field.name), getattr(expected, field.name))
                actual.los_mat[:] = False


def configs():
    return [cfg for cfg in build_all_scenarios() if cfg["group"] == "B"]


def test_same_workload_and_observable_context():
    cases = configs()
    assert len(cases) == 5
    assert len({cfg["context_text"] for cfg in cases}) == 1
    assert len({cfg["ground_truth_cause"] for cfg in cases}) == 5
    reference = None
    for cfg in cases:
        env = AeroNetTruthEnv(cfg)
        env.reset(42)
        assert env.flows[18].src_node == 0 and env.flows[18].dst_node == 1
        assert env.flows[18].subnet_id == 1 and env.flows[18].link_type == 2
        assert env.flows[19].src_node == 1 and env.flows[19].dst_node == 7
        if reference is None:
            reference = env.flows
        assert env.flows == reference


@pytest.mark.parametrize("idx", range(5))
def test_five_physical_witnesses_and_metadata_independence(idx):
    cfg = configs()[idx]
    env = AeroNetTruthEnv(cfg)
    shadow = AeroNetTruthEnv(dict(cfg, scenario_id="neutral", context_text="", group="A",
                                  ground_truth_cause="another_label"))
    for obj in (env, shadow):
        obj.reset(42)
    for _ in range(4):
        s, metrics = env.step()
        alt, _ = shadow.step()
        for field in fields(s):
            np.testing.assert_array_equal(getattr(s, field.name), getattr(alt, field.name))
        assert metrics.cvr_violations == 0
        assert not s.flow_sla_ok[18]
    if idx == 0:
        assert not s.los_mat[0, 1] and s.cap_mbps[0, 1, 2] == 0.
    elif idx == 1:
        assert np.count_nonzero(s.jam_power_w[0, 1] > 0.) >= 2
        assert s.los_mat[0, 1] and s.jam_power_w[0, 1, 2] > 0 and s.cap_mbps[0, 1, 2] == 0.
    elif idx == 2:
        assert s.cap_mbps[0, 1, 2] > 0. and s.drop_mb[18] > 0.
        assert s.slice_w[0, 0] > s.slice_w[0, 1]
    elif idx == 3:
        assert s.flow_delivered[18] and s.flow_rate_mbps[18] >= env.flows[18].min_rate_mbps
        assert s.flow_plr[18] <= env.flows[18].max_plr
        assert s.flow_delay_ms[18] > env.flows[18].max_delay_ms and s.queue_mb[18] == 0.
    else:
        assert not s.alive[1] and s.alive[0] and s.alive[7]
        assert not s.flow_delivered[[18, 19]].any() and not s.dag_progress[1].any()


def test_invalid_direct_path_is_rejected():
    env = AeroNetTruthEnv(configs()[3])
    env.reset(42)
    with pytest.raises(ValueError):
        env.intervene(InterventionSpec("invalid", "direct_path", target_flow_id=999))


@pytest.mark.parametrize("settings", [
    {"churn_duration_steps": 3}, {"node_churn_ratio": .2, "node_churn_step": 0},
    {"virtual_delay_ms": -1.}, {"virtual_delay_ms": np.nan}, {"target_flow_id": 1},
    {"relay_failure_step": -1}, {"relay_failure_step": 51}, {"relay_node_id": -1},
    {"priority_reservation": 1.1}, {"priority_reservation": np.nan},
])
def test_invalid_synthetic_incidents_are_rejected(settings):
    with pytest.raises(ValueError):
        AeroNetTruthEnv(configs()[4] | settings)


def test_ood_paired_churn_and_unseen_noise_affect_outputs():
    cfg = next(c for c in build_all_scenarios() if c["scenario_id"].startswith("C05"))
    clean = cfg.copy()
    clean.pop("evaluator_noise")
    env, ref = AeroNetTruthEnv(cfg), AeroNetTruthEnv(clean)
    for obj in (env, ref):
        obj.reset(1024)
    for _ in range(cfg["node_churn_step"] - 1):
        env.step()
        ref.step()
    trajectory = env.intervene(InterventionSpec("same", "noop"), horizon=2).trajectory
    for expected, lost in zip(trajectory, (10, 20), strict=True):
        current, _ = env.step()
        paired, _ = ref.step()
        assert (~current.alive).sum() == lost
        np.testing.assert_array_equal(current.alive, paired.alive)
        np.testing.assert_array_equal(current.alive, expected.alive)
        assert np.any(current.sinr_linear != paired.sinr_linear)
        np.testing.assert_array_equal(current.sinr_linear, expected.sinr_linear)
