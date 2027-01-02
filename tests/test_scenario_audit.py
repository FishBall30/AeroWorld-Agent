"""Checks for the offline inventory. No changes to the source scenarios."""
import json
from dataclasses import replace

import pytest
import yaml

from scripts import audit_scenarios as audit


def test_original_inventory_and_scope():
    report = audit.audit()
    assert report["passed"], report["failures"]
    assert report["group_counts"] == {"A": 10, "B": 5, "C": 5}
    assert report["roster_matches"] and not report["generator_differences"]
    assert len(report["matrix"]) == 20
    assert report["missing_load_levels"] == []
    assert report["primary_nodes"] == [32, 64, 128]
    assert report["A_main_loads"] == {"32": [.3, .6, .8], "64": [.3, .6, .8]}
    assert report["A_supplemental_loads"] == {"48": [.3, .6, .8]}
    assert report["B_shared_context"] and report["no_mapped_primary_label"] == []
    assert report["B_target_checks"] == 15 and report["B_target_errors"] == []
    assert report["audience"] == "evaluator_only"
    assert "agent_blinding" in report["unverified"]
    assert "unknown_interference" in report["unverified"]
    assert report["role_errors"] == []
    assert report["role_views"] == 3 * sum(row["n_nodes"] for row in report["matrix"]
                                            if row["case"].startswith("B"))
    assert [r["seed"] for r in report["B01_pair"]] == [42, 1024, 2026]
    assert all(0 < r["sens"] <= r["all"] for r in report["B01_pair"])
    json.dumps(report, allow_nan=False)


def test_sop_and_math_scales_are_distinct():
    row = audit.describe(dict(group="A", scenario_id="A04", n_nodes=48, n_subnets=9, n_flows=100,
                              context_text="Synthetic case", bg_load_factor=0.55))
    assert {"math_nodes", "A_nodes", "A_subnets", "A_extra_load", "supplemental_nodes"} <= set(row["differences"])


@pytest.mark.parametrize("case,extras,valid", [
    ("A04", [48], True), ("A05", [], False), ("A09", [48, 64], False), ("A01", [48], False),
])
def test_only_designated_supplements(case, extras, valid):
    cfg = dict(group="A", scenario_id=case, n_nodes=64, n_subnets=6, n_flows=100,
               context_text="Example", bg_load_factor=.6, supplemental_n_nodes=extras)
    assert ("supplemental_nodes" not in audit.describe(cfg)["differences"]) == valid


@pytest.mark.parametrize("start,bw,churn", [(20, 0.20, 0.15), (29, 0.28, 0.25)])
def test_schedule_endpoints_are_inclusive(start, bw, churn):
    cfg = dict(group="C", scenario_id="C01", n_nodes=32, n_subnets=6, n_flows=100,
               context_text="Synthetic case", ood_start_t=start, bw_scale_ood=bw, bw_scale_nominal=1.,
               node_churn_step=start, node_churn_ratio=churn, horizon=50,
               churn_duration_steps=2, evaluator_noise=dict(kind="drift_v1", seed=10),
               jammers=[dict(mode="example", active_start_t=start, active_end_t=50)])
    row = audit.describe(cfg)
    assert not row["differences"]
    assert row["rounded_churn_ratio"] == (5 / 32 if start == 20 else 8 / 32)
    late = audit.describe(dict(cfg, ood_start_t=30, node_churn_step=30))["differences"]
    assert "C_onset" not in late and "C_churn_window" in late
    changed = dict(cfg, ood_start_t=19, bw_scale_ood=0.29, node_churn_ratio=0.125, jammers=[])
    assert set(audit.describe(changed)["differences"]) >= {
        "C_onset", "C_bandwidth", "C_churn", "C_no_overlap",
    }


def test_rounded_churn_schedule_and_noise_are_independent_checks():
    # 0.15 passes the declared minimum. 19 / 128 falls just below it.
    cfg = dict(group="C", scenario_id="C05", n_nodes=128, n_subnets=10, n_flows=100,
               context_text="Synthetic case", ood_start_t=22, bw_scale_ood=.25, bw_scale_nominal=.5,
               node_churn_step=24, node_churn_ratio=.15, horizon=50, churn_duration_steps=1)
    row = audit.describe(cfg)
    assert row["rounded_churn_ratio"] == 19 / 128
    assert {"C_churn_rounded", "C_churn_window", "C_bandwidth", "C_noise"} <= set(row["differences"])
    assert "C_churn" not in row["differences"]


def test_diagnostic_shape_label_and_context():
    cfg = dict(group="B", scenario_id="B04_causal_delay_stall", n_nodes=32, n_subnets=6,
               n_flows=108, context_text="An observation is missing.", ground_truth_cause="delay_stall",
               matched_workload=True, target_flow_id=18, relay_node_id=1)
    assert not audit.describe(cfg)["differences"]
    wrong = dict(cfg, n_flows=107, n_subnets=7, n_nodes=64, target_flow_id=19,
                 ground_truth_cause="relay_cascade", context_text="B05 label is relay_cascade")
    assert {"B_shape", "B_label", "B_context", "B_target"} <= set(audit.describe(wrong)["differences"])
    assert "B_target" in audit.describe(dict(cfg, target_flow_id=18.))["differences"]
    assert "B_target" in audit.describe(dict(cfg, relay_node_id=True))["differences"]


def test_yaml_bool_is_not_a_matching_integer(tmp_path):
    src = next(audit.SCENARIO_DIR.glob("B01_*.yaml"))
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    cfg["relay_node_id"] = True
    (tmp_path / src.name).write_text(yaml.safe_dump(cfg), encoding="utf-8")
    report = audit.audit(tmp_path)
    assert src.name in report["generator_differences"]
    assert "B01.B_target" in report["failures"]


def test_missing_48_load_and_distinct_context_detected_even_if_generator_agrees(monkeypatch, tmp_path):
    generated = audit.build_all_scenarios()
    for cfg in generated:
        if cfg["scenario_id"].startswith("A04"):
            cfg["bg_load_factor"] = .8
        if cfg["scenario_id"].startswith("B01"):
            cfg["context_text"] = "A different unobtrusive description."
        (tmp_path / (cfg["scenario_id"] + ".yaml")).write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(audit, "build_all_scenarios", lambda: generated)
    report = audit.audit(tmp_path)
    assert not report["passed"] and not report["generator_differences"]
    assert not report["B_shared_context"]
    assert report["A_supplemental_loads"]["48"] == [.6, .8]
    assert "A_supplemental_loads" in report["failures"]


def test_detects_reversed_diagnostic_flow(monkeypatch, tmp_path):
    src = next(audit.SCENARIO_DIR.glob("B01_*.yaml"))
    (tmp_path / src.name).write_bytes(src.read_bytes())
    original = audit.AeroNetTruthEnv.reset

    def swapped(self, seed):
        state = original(self, seed=seed)
        self.flows[18] = replace(self.flows[18], src_node=1, dst_node=0)
        return state

    monkeypatch.setattr(audit.AeroNetTruthEnv, "reset", swapped)
    report = audit.audit(tmp_path)
    assert len(report["B_target_errors"]) == 3
    assert "B_target_errors" in report["failures"]


def test_strict_returns_nonzero_and_valid_json_for_missing_or_invalid_data(tmp_path, capsys):
    assert audit.main(["--strict", "--folder", str(tmp_path)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["passed"] and "roster_matches" in result["failures"]
    assert audit.main(["--folder", str(tmp_path)]) == 0
    assert not json.loads(capsys.readouterr().out)["passed"]
    (tmp_path / "broken.yaml").write_text("x: [", encoding="utf-8")
    assert audit.main(["--strict", "--folder", str(tmp_path)]) == 1
    assert "broken.yaml" in str(json.loads(capsys.readouterr().out)["failures"])


def test_strict_reports_success_without_extra_stdout(monkeypatch, capsys):
    monkeypatch.setattr(audit, "audit", lambda folder: dict(passed=True, failures=[]))
    assert audit.main(["--strict"]) == 0
    assert json.loads(capsys.readouterr().out) == {"passed": True, "failures": []}


def test_missing_and_different_files_remain_untouched(tmp_path):
    original = next(audit.SCENARIO_DIR.glob("A01_*.yaml"))
    path = tmp_path / original.name
    cfg = yaml.safe_load(original.read_text(encoding="utf-8"))
    cfg["context_text"] = "Synthetic edit"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    before = path.read_bytes()
    report = audit.audit(tmp_path)
    assert not report["roster_matches"]
    assert len(report["generator_differences"]) == 20
    assert original.name in report["generator_differences"]
    assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == before


def test_detects_unexpected_subnet_and_direct_label(monkeypatch, tmp_path):
    original = next(audit.SCENARIO_DIR.glob("B02_*.yaml"))
    (tmp_path / original.name).write_bytes(original.read_bytes())
    observe = audit.AeroNetTruthEnv.get_local_obs

    def corrupted(self, node_id):
        obs = observe(self, node_id)
        if node_id == 0:
            obs.subnet_summaries[99] = {}
            obs.self_state["ground_truth_cause"] = self.ground_truth_cause
        return obs

    monkeypatch.setattr(audit.AeroNetTruthEnv, "get_local_obs", corrupted)
    report = audit.audit(tmp_path)
    assert len(report["role_errors"]) == 3
    for error in report["role_errors"]:
        assert error["node"] == 0 and error["extra_subnets"] == [99]
        assert error["direct_label"]
