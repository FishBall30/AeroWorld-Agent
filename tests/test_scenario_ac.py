"""Generator and held-out scalar checks without writing the benchmark YAML."""
from copy import deepcopy

import pytest
import yaml

from truth_bench.scenario_ac import build_ac_scenarios, exogenous_noise_factor


def test_primary_roster_and_independent_builds():
    configs = build_ac_scenarios()
    expected = [f"A{i:02}" for i in range(1, 11)] + [f"C{i:02}" for i in range(1, 6)]
    assert [cfg["scenario_id"][:3] for cfg in configs] == expected
    for cfg in configs:
        assert cfg["group"] == cfg["scenario_id"][0]
        assert cfg["n_nodes"] in (32, 64, 128)
        assert f'_{cfg["n_nodes"]}uav_' in cfg["scenario_id"]
        assert 6 <= cfg["n_subnets"] <= 10 and cfg["n_flows"] >= 100
        assert cfg["context_text"].strip()
        assert yaml.safe_load(yaml.safe_dump(cfg)) == cfg
    baseline = deepcopy(configs)
    configs[0]["terrain_peaks"][0]["x"] = -1
    configs[-1]["evaluator_noise"]["seed"] = -1
    assert build_ac_scenarios() == baseline


def test_a_loads_at_primary_and_supplemental_sizes():
    cases = build_ac_scenarios()[:10]
    assert cases[6]["scenario_id"] == "A07_nominal_64uav_midload"
    for cfg in cases:
        assert cfg["n_nodes"] in (32, 64)
        assert 6 <= cfg["n_subnets"] <= 8
        assert cfg["bg_load_factor"] in (.3, .6, .8)
        assert cfg["bw_scale_nominal"] == cfg["bw_scale_ood"]
        assert "evaluator_noise" not in cfg and exogenous_noise_factor(29, cfg) == 1.
    supplement = [cfg for cfg in cases if cfg.get("supplemental_n_nodes")]
    assert [cfg["scenario_id"][:3] for cfg in supplement] == ["A04", "A05", "A09"]
    assert all(cfg["supplemental_n_nodes"] == [48] for cfg in supplement)
    for size in (32, 48, 64):
        assert {cfg["bg_load_factor"] for cfg in cases
                if size == cfg["n_nodes"] or size in cfg.get("supplemental_n_nodes", [])} == {.3, .6, .8}


def test_c_events_and_realized_node_counts():
    cases = build_ac_scenarios()[10:]
    assert cases[0]["scenario_id"] == "C01_extreme_32uav_bw25_jam"
    assert cases[-1]["scenario_id"] == "C05_extreme_128uav_scale_ood"
    assert {cfg["n_nodes"] for cfg in cases} == {32, 64, 128}
    for cfg in cases:
        start = cfg["ood_start_t"]
        assert cfg["churn_duration_steps"] == 2
        assert 20 <= start <= cfg["node_churn_step"] <= 29 < cfg["horizon"]
        assert .20 <= cfg["bw_scale_ood"] / cfg["bw_scale_nominal"] <= .28
        n = cfg["n_nodes"]
        assert .15 <= cfg["node_churn_ratio"] <= .25
        assert .15 <= round(cfg["node_churn_ratio"] * n) / n <= .25
        assert all(entry["active_start_t"] == start for entry in cfg["jammers"])


def test_noise_is_bounded_nonstationary_and_replayable_by_slot():
    traces = []
    for cfg in build_ac_scenarios()[10:]:
        before = deepcopy(cfg)
        start, stop = cfg["ood_start_t"], cfg["horizon"]
        assert exogenous_noise_factor(0, cfg) == exogenous_noise_factor(start - 1, cfg) == 1.
        assert exogenous_noise_factor(stop + 1, cfg) == 1.
        values = tuple(exogenous_noise_factor(t, cfg) for t in range(start, stop + 1))
        assert all(1. < x <= 1.15 for x in values)
        assert values[0] < values[-1]
        assert values[::-1] == tuple(exogenous_noise_factor(t, cfg) for t in range(stop, start - 1, -1))
        assert cfg == before
        assert cfg["evaluator_noise"]["kind"] not in cfg["context_text"]
        traces.append(values[:10])
    assert len(set(traces)) == 5


@pytest.mark.parametrize("bad", [-1, 3.5, True])
def test_bad_time_rejected(bad):
    with pytest.raises(ValueError):
        exogenous_noise_factor(bad, {})


@pytest.mark.parametrize("change", [
    {"evaluator_noise": None}, {"evaluator_noise": {"kind": "other", "seed": 5}},
    {"ood_start_t": 0}, {"horizon": 1}, {"ood_start_t": 3.2},
])
def test_malformed_evaluator_config_is_not_nominal(change):
    with pytest.raises(ValueError):
        exogenous_noise_factor(20, build_ac_scenarios()[-1] | change)
