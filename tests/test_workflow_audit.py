"""Independent, hand-calculated workflow traces. No scenario files are written."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from scripts.audit_workflows import audit_rollout, replay, summarize
from scripts import audit_workflows as audit
from truth_bench import AeroNetTruthEnv
from truth_bench.state_types import FlowSpec, SubnetSpec


def test_event_log_tracks_the_surviving_task_multigraph():
    path = next(audit.SCENARIO_DIR.glob("C05_*.yaml"))
    env = AeroNetTruthEnv.from_yaml(path)
    events = audit_rollout(env, 1024, verify_slots=True)["events"]
    losses = [e for e in events if e["withdrawn_flows"]]
    assert len(losses) == 2
    assert all(0 < e["affected_subnets"] <= env.n_subnets for e in losses)
    assert losses[-1]["surviving_flows"] == len(env.flows) - sum(e["withdrawn_flows"] for e in losses)


def _subnet(sid, stages=1, edges=(), rate=1.0):
    return SubnetSpec(sid, stages, edges, (0, 1), (), 1., rate)


def _flow(i, sid, stage=0, critical=False):
    return FlowSpec(i, sid, 0, 1, i % 3, 1., .5, 50., .1, 1., stage, critical)


def test_replay_waits_for_every_parent_in_previous_slot():
    # Non-topological numbering. Branch 3 finishes a slot later than branch 1.
    subnet = _subnet(7, 4, ((2, 1), (2, 3), (1, 0), (3, 0)), rate=.5)
    passes = np.ones((7, 1), dtype=bool)
    passes[3] = False
    trace = replay([subnet], [_flow(0, 7, 3)], passes)
    np.testing.assert_array_equal(trace[:, 0], [
        [0., 0., .5, 0.], [0., 0., 1., 0.], [0., .5, 1., .5],
        [0., 1., 1., .5], [0., 1., 1., 1.], [.5, 1., 1., 1.], [1., 1., 1., 1.],
    ])


class SyntheticRollout:
    scenario_id = "toy"
    dt_s = .5
    aoi_max_s = 12.
    subnets = [_subnet(2), _subnet(4), _subnet(6)]
    flows = [_flow(0, 2, critical=True), _flow(1, 2), _flow(2, 4), _flow(3, 6)]

    def reset(self, seed):
        self.slot = 0

    def step(self):
        self.slot += 1
        # Subnet 2 closes at the freshness boundary on slot 3. Subnet 4
        # never has capacity. Subnet 6 has capacity but never meets its SLA.
        cap = np.ones((2, 2, 3))
        cap[0, 1, 2] = 0.
        closed = np.array([self.slot >= 3, False, False])
        state = SimpleNamespace(
            step_t=self.slot, cap_mbps=cap, dag_progress=closed[:, None].astype(float),
            subnet_closed=closed, subnet_lct_s=np.where(closed, 1.5, -1.),
            flow_sla_ok=np.array([True, self.slot >= 2, False, False]),
            flow_delivered=np.ones(4, dtype=bool),
            flow_aoi_s=np.array([1., 12.1 if self.slot == 2 else 12., 1., 1.]),
        )
        return state, SimpleNamespace(cvr_violations=0)


def test_censoring_capacity_and_paired_legacy_counts():
    row = audit_rollout(SyntheticRollout(), seed=42, steps=4)
    first, second, third = row["subnets"]
    assert first["lct_steps"] == 3 and first["lct_s"] == 1.5
    assert first["legacy_lct_steps"] == 1
    assert second["lct_steps"] is None and third["lct_s"] is None
    assert second["zero_capacity_flows"] == 1 and third["zero_capacity_flows"] == 0
    assert row["status"] == "partial"
    summary = summarize([row])
    assert summary["completed"] == 1 and summary["right_censored"] == 2
    assert summary["censored_with_zero_capacity_flow"] == 1
    assert summary["legacy_completed"] == 1 and summary["rollouts_without_completion"] == 0


@pytest.mark.parametrize("name", ["dag_progress", "subnet_closed", "subnet_lct_s"])
def test_replay_detects_even_a_transient_mismatch(name):
    class Corrupt(SyntheticRollout):
        def step(self):
            state, metrics = super().step()
            if self.slot == 2:
                getattr(state, name).flat[0] = 1
            return state, metrics

    with pytest.raises(AssertionError, match=name):
        audit_rollout(Corrupt(), seed=42, steps=4)


def test_replay_rejects_progress_on_dropped_input():
    class Drop(SyntheticRollout):
        def step(self):
            state, metrics = super().step()
            if self.slot == 3:
                state.flow_delivered[0] = False
            return state, metrics

    with pytest.raises(AssertionError, match="dag_progress"):
        audit_rollout(Drop(), seed=42, steps=4)


def test_runtime_reference_checks_each_layer_and_event_boundary():
    from scripts.audit_workflows import check_slot
    env = AeroNetTruthEnv({"scenario_id": "toy", "node_churn_ratio": .25,
                            "node_churn_step": 1, "bw_scale_ood": .2, "ood_start_t": 1})
    prev = env.reset(42)
    state, _ = env.step()
    check_slot(env, prev, state, 42)
    for field in ("queue_mb", "flow_aoi_s", "cap_mbps", "flow_plr", "flow_delivered",
                  "flow_sla_ok", "bw_scale", "alive"):
        bad = state.clone()
        if field == "bw_scale":
            bad.bw_scale = 1.
        else:
            data = getattr(bad, field)
            data.flat[0] = not data.flat[0] if data.dtype == bool else data.flat[0] + 1.
        with pytest.raises(AssertionError, match=field):
            check_slot(env, prev, bad, 42)


@pytest.mark.parametrize("duration,counts", [
    (None, [32, 27, 27, 27]), (2, [32, 29, 27, 27]),
])
def test_churn_is_checked_by_slot_including_odd_total(duration, counts):
    cfg = dict(n_nodes=32, node_churn_step=2, node_churn_ratio=.15625)
    if duration:
        cfg["churn_duration_steps"] = duration
    for t, alive in enumerate(counts, 1):
        audit.check_availability(cfg, t, np.arange(32) < alive)
    with pytest.raises(AssertionError, match="alive"):
        audit.check_availability(cfg, 2, np.arange(32) < 28)


def test_requires_the_configured_relay_and_slot():
    cfg = dict(n_nodes=32, relay_failure_step=1, relay_node_id=1)
    audit.check_availability(cfg, 0, np.ones(32, bool))
    audit.check_availability(cfg, 1, np.arange(32) != 1)
    for bad in (np.arange(32) != 2, np.ones(32, bool)):
        with pytest.raises(AssertionError, match="alive"):
            audit.check_availability(cfg, 1, bad)


def test_delay_applies_only_to_the_target_flow():
    env = AeroNetTruthEnv(dict(scenario_id="toy", n_flows=108, area_m=1000.))
    prev = env.reset(seed=42)
    state, _ = env.step()
    env.cfg.update(virtual_delay_ms=500., target_flow_id=18)
    with pytest.raises(AssertionError, match="flow_delay_ms"):
        audit.check_slot(env, prev, state, 42)
    state.flow_delay_ms[18] += 500.
    state.flow_sla_ok[18] = False
    if state.flow_delivered[18]:
        state.flow_aoi_s[18] += .5
    audit.check_slot(env, prev, state, 42)
    state.flow_delay_ms[17] += 500.
    with pytest.raises(AssertionError, match="flow_delay_ms"):
        audit.check_slot(env, prev, state, 42)


def test_reject_mismatched_flow_roster_and_nonfinite_sinr():
    env = AeroNetTruthEnv(dict(scenario_id="toy", n_nodes=32, n_flows=108))
    prev = env.reset(seed=42)
    state, _ = env.step()
    state.sinr_linear[0, 0, 0] = np.nan
    with pytest.raises(AssertionError, match="sinr_linear"):
        audit.check_slot(env, prev, state, 42)
    env.flows.pop()
    with pytest.raises(AssertionError, match="flow"):
        audit.check_roster(env)


def test_reset_quota_and_external_activity_are_checked():
    env = AeroNetTruthEnv(dict(scenario_id="toy", n_nodes=32, n_flows=108))
    prev = env.reset(seed=42)
    state, _ = env.step()
    state.jam_power_w[0, 1, 0] = 1.
    with pytest.raises(AssertionError, match="jam_power_w"):
        audit.check_slot(env, prev, state, 42)
    state.jam_power_w.fill(0.)
    state.slice_w[0, :2] = [.2, .8]
    with pytest.raises(AssertionError, match="slice_w"):
        audit.check_slot(env, prev, state, 42)


def test_initial_reservation_must_be_present_even_if_later_slots_are_consistent():
    from truth_bench.scenario_generator import build_b_scenarios

    env = AeroNetTruthEnv(build_b_scenarios()[2])
    state = env.reset(seed=42)
    audit.check_reset(env, state)
    state.slice_w[0, :2] = .5
    with pytest.raises(AssertionError, match="reservation"):
        audit.check_reset(env, state)


def test_roster_preserves_original_flow_counts_and_splits_only_48(monkeypatch, tmp_path):
    from truth_bench.scenario_generator import build_all_scenarios

    scenarios = build_all_scenarios()
    paths = []
    for cfg in scenarios:
        path = tmp_path / (cfg["scenario_id"] + ".yaml")
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        paths.append(path)

    def roster_only(env, seed, *, verify_slots):
        assert verify_slots
        return dict(scenario=env.scenario_id, nodes=env.n_nodes, seed=seed, flows=env.n_flows,
                    subnets=[{}] * env.n_subnets)

    monkeypatch.setattr(audit, "audit_rollout", roster_only)
    rows = list(audit.run_cases(paths))
    assert len(rows) == 69
    for cohort, row in rows:
        cfg = next(c for c in scenarios if c["scenario_id"] == row["scenario"])
        assert row["flows"] == cfg["n_flows"] >= 100
        assert row["nodes"] == (48 if cohort == "supplementary" else cfg["n_nodes"])
    assert [(r["scenario"][:3], r["seed"]) for c, r in rows if c == "supplementary"] == [
        (sid, seed) for sid in ("A04", "A05", "A09") for seed in (42, 1024, 2026)
    ]
    with pytest.raises(ValueError, match="Expected exactly"):
        list(audit.run_cases(paths[:-1]))


def test_jsonl_exclusive_hash_and_separate_supplement(monkeypatch, tmp_path, capsys):
    row = audit_rollout(SyntheticRollout(), seed=42, steps=4)
    rows = [("primary", dict(row, nodes=32)), ("supplementary", dict(row, nodes=48))]
    monkeypatch.setattr(audit, "run_cases", lambda paths: iter(rows))
    audit.main([])
    report = json.loads(capsys.readouterr().out)
    assert len(report["rollouts"]) == len(report["supplementary"]["rollouts"]) == 1
    assert report["rollouts"][0]["nodes"] == 32
    assert report["supplementary"]["rollouts"][0]["nodes"] == 48
    path = tmp_path / "audit.jsonl"
    audit.main(["--jsonl", str(path)])
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    first, second, summary = map(json.loads, lines)
    assert first["kind"] == second["kind"] == "rollout"
    assert first["cohort"] == "primary" and second["cohort"] == "supplementary"
    assert summary["kind"] == "summary"
    assert summary["source_sha256"] == report["source_sha256"]
    assert summary["records_sha256"] == hashlib.sha256(b"".join(lines[:-1])).hexdigest()
    assert summary["summary"]["rollouts"] == summary["supplementary"]["summary"]["rollouts"] == 1
    with pytest.raises(FileExistsError):
        audit.main(["--jsonl", str(path)])
    assert path.read_bytes() == raw


def test_partial_evidence_never_gets_a_summary(monkeypatch, tmp_path):
    path = tmp_path / "partial.jsonl"

    def interrupt(paths):
        yield "primary", audit_rollout(SyntheticRollout(), seed=42, steps=4)
        assert json.loads(path.read_text(encoding="utf-8"))["kind"] == "rollout"
        raise AssertionError("bad trace")

    monkeypatch.setattr(audit, "run_cases", interrupt)
    with pytest.raises(AssertionError, match="bad trace"):
        audit.main(["--jsonl", str(path)])
    assert len(path.read_bytes().splitlines()) == 1
