"""synthetic wiring checks, without a language model or frozen episodes."""
from copy import deepcopy
import json

import numpy as np
import pytest

from agents.records import digest
from eval_suite import panel, panel_online as online


CASE = dict(scenario_id="online_unit", group="A", context_text="Daily transport.",
            n_nodes=32, n_subnets=6, n_flows=108, dt_s=1., horizon=50, terrain_peaks=[],
            bg_load_factor=.5, bw_scale_ood=.2, ood_start_t=2)
SEED = 810482


def _modules(cap="prev_comm['cap_mbps']"):
    """Transport fixture with zero service and bounded conserved queues."""
    phys = {k: f"state['{k}']" for k in panel.LAYERS[0]}
    phys["pos"] = "state['pos'] + state['vel']"
    comm = {k: f"prev_comm['{k}']" for k in panel.LAYERS[1]}
    load = "(prev_comm['queue_mb'] + cfg['arrival_rate_mbps'])"
    comm.update(cap_mbps=cap, queue_mb=f"np.minimum({load}, 20.)",
                drop_mb=f"np.maximum({load} - 20., 0.)", flow_aoi_s="prev_comm['flow_aoi_s'] + 1.")

    def body(parts):
        return "{" + ", ".join(f"'{k}':{v}" for k, v in parts.items()) + "}"

    return dict(step_physics="def step_physics(state, action, cfg): return " + body(phys),
                step_comm="def step_comm(state_phys, prev_comm, action, cfg): return " + body(comm),
                step_mission="def step_mission(state_comm, prev_miss, cfg): return prev_miss",
                filter_observation=panel.observation_source())


CHILD = _modules("np.minimum(prev_comm['cap_mbps'], 4.)")


def _run(*, proposal, ss_ib=True, slow_path=True, modules=None, slots=4, ticket=3):
    return online.online(_modules() if modules is None else modules, CASE, SEED, ss_ib=ss_ib,
                         slow_path=slow_path, propose=proposal, slots=slots, dev_ticket_at=ticket)


def test_real_sandbox_causal_patch_and_wire_transport():
    received = []

    def propose(parent, aggregate):
        assert parent == _modules()
        parent.clear()
        received.append(json.loads(aggregate))
        return CHILD.copy()

    report = _run(proposal=propose)
    assert report["completed"], report["failure"]
    assert report["events"][0]["reason"] == "accepted", report["events"]
    assert report["calls"] == dict(transitions=5, view_pairs=5, proposals=1, replays=1, switches=1)
    assert report["fast_parameters"] == 1055745
    assert len(received) == 1
    summary, = received
    assert set(summary) == {"through", "units", "mean_by_slot", "peak_by_slot", "raw_mae",
                            "deployed_mae", "cusum", "peak_stat"}
    assert summary["through"] == 3 and summary["peak_by_slot"] == [1., .2, .2]
    assert report["events"][0]["replay_mae"] < summary["raw_mae"]
    rows = report["rows"]
    assert [r["version"] for r in rows] == [digest(_modules())]*3 + [digest(CHILD)]
    assert rows[2]["c2"]["switch"] and rows[2]["c2"]["raw_mae"] > .5
    assert rows[3]["c2"]["raw_mae"] < .05
    assert rows[0]["c2"]["issued"] is None and rows[0]["c2"]["mae"] is None
    assert rows[1]["c2"]["fit"]["steps"] == 1
    assert rows[2]["c2"]["issued"]["point"] != rows[2]["c2"]["prior"]
    assert rows[3]["c2"]["issued"]["bands"][0][0][4] == 2
    assert set(report["state"]["mean_scaled"]) == set(panel.STATE)
    for r in rows:
        assert r["obs"]["violating_viewers"] == 0 and r["publish_ns"] > 0
        np.testing.assert_allclose(r["c2"]["raw_mae"] if r["t"] > 1 else 0.,
                                   np.mean(np.abs(np.subtract(r["c2"]["y"], r["c2"]["prior"]))))
    count = report["c2"]["coverage"]
    assert count["due"] == 6 * 32 and count["right_censored"] == 39 * 32
    packets = report["packets"]
    assert packets["messages"] == 128 and 0 < packets["bytes"] < packets["full_bytes"]
    assert packets["bytes"] == sum(m["size"] for r in rows for m in r["packets"])
    assert report["c2"]["forecast_nodes"] == 96 and report["c2"]["fast_fits"] > 0
    json.dumps(report, allow_nan=False)


@pytest.fixture
def numerical(monkeypatch):
    """Repeat fault paths on the same public tensors. The first test uses real workers."""
    source = CHILD["step_comm"]
    bad = _modules("prev_comm['cap_mbps'] - 50.")["step_comm"]

    def step(model, state, action, cfg):
        state["pos"] += state["vel"]
        load = state["queue_mb"] + cfg["arrival_rate_mbps"]
        state["queue_mb"] = np.minimum(load, 20.)
        state["drop_mb"] = np.maximum(load-20., 0.)
        state["flow_aoi_s"] += 1.
        if model.modules["step_comm"] == source:
            state["cap_mbps"] = np.minimum(state["cap_mbps"], 4.)
        elif model.modules["step_comm"] == bad:
            state["cap_mbps"] -= 50.
        model.t += 1
        return state

    def observe(model, values, masks, cfg):
        if model.modules["filter_observation"] == panel.observation_source():
            return online.candidates.fixed_observation(values, masks)
        return values

    monkeypatch.setattr(online.candidates.Candidate, "step", step)
    monkeypatch.setattr(online.candidates.Candidate, "observe", observe)


def test_a5_only_changes_encoding_a6_keeps_fitting(numerical, monkeypatch):
    full = _run(proposal=lambda *_: CHILD)
    fast = _run(proposal=lambda *_: pytest.fail("slow callback despite A6"), slow_path=False)
    assert fast["completed"] and not fast["events"]
    assert fast["c2"]["fast_fits"] > 0 and fast["calls"]["proposals"] == 0
    assert [r["forecast"] for r in fast["rows"][:3]] == [r["forecast"] for r in full["rows"][:3]]
    assert [r["c2"]["issued"] for r in fast["rows"][:3]] == [r["c2"]["issued"] for r in full["rows"][:3]]
    assert fast["rows"][3]["forecast"] != full["rows"][3]["forecast"]
    monkeypatch.setattr(online.ssib, "pack", lambda *_: pytest.fail("compression despite A5"))
    monkeypatch.setattr(online.ssib, "beta", lambda *_: pytest.fail("width ranking despite A5"))
    uncompressed = _run(proposal=lambda *_: CHILD, ss_ib=False)
    assert uncompressed["completed"] and uncompressed["calls"] == full["calls"]
    assert uncompressed["packets"]["mean_ratio"] == 1. and uncompressed["packets"]["widths"] == {"0": 128}
    assert uncompressed["packets"]["full_bytes"] == full["packets"]["full_bytes"]
    assert uncompressed["packets"]["packet_utility"] is None
    for a, b in zip(full["rows"], uncompressed["rows"], strict=True):
        for k in ("outcome", "forecast", "version", "rmse", "obs", "local"):
            assert a[k] == b[k]
        assert a["c2"]["issued"] == b["c2"]["issued"]


@pytest.mark.parametrize(("proposal", "reason"), [
    (None, "no_provider"),
    (lambda *_: _modules(), "unchanged"),
    (lambda *_: {"junk": "not a bundle"}, "invalid_modules"),
    (lambda *_: CHILD | {"step_mission": CHILD["step_mission"] + " "}, "wrong_target"),
    (lambda *_: _modules("prev_comm['cap_mbps'] + 0."), "no_improvement"),
    (lambda *_: _modules("prev_comm['cap_mbps'] - 50."), "unsafe_patch"),
])
def test_invalid_or_nonimproving_replay_never_switches(numerical, proposal, reason):
    result = _run(proposal=proposal)
    assert result["completed"] and result["events"][0]["reason"] == reason
    assert result["calls"]["switches"] == 0
    assert all(r["version"] == digest(_modules()) for r in result["rows"])
    assert not any(r["c2"]["switch"] for r in result["rows"])


def test_postfit_detector_without_injection_proposal_failure_is_redacted(numerical):
    def reject(parent, summary):
        raise online.ProposalRejected("confidential rejection detail")

    result = _run(proposal=reject, slots=12, ticket=None)
    assert result["completed"] and result["calls"]["proposals"] == 1
    event, = result["events"]
    assert event["reason"] == "proposal_rejected" and event["error_type"] == "ProposalRejected"
    assert not event["injected"] and event["t"] >= 5
    assert result["rows"][event["t"]-1]["c2"]["eligible"]
    assert "confidential" not in json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("ss_ib", [True, False])
def test_invisible_values_stop_before_compression_even_for_a5(numerical, ss_ib):
    bad = deepcopy(_modules())
    bad["filter_observation"] = "def filter_observation(global_state, node_id, vis_mask, cfg): return global_state"
    result = _run(modules=bad, proposal=None, ss_ib=ss_ib)
    assert not result["completed"] and result["packets"]["messages"] == 0
    assert result["failure"] == dict(t=1, kind="visibility", field="filter_observation")
    assert not result["events"] and not result["rows"]


def test_invalid_inputs_and_zero_success_do_not_create_coverage():
    for kw in (dict(slots=True), dict(slots=51), dict(ticket=True), dict(ticket=4),
               dict(ss_ib=0), dict(slow_path=1)):
        with pytest.raises(ValueError):
            _run(proposal=None, **kw)
    result = _run(modules={}, proposal=None)
    assert not result["completed"] and result["failure"]["t"] == 0
    assert result["c2"]["calibrated_mae"] is None and not result["c2"]["coverage"]["due"]
    assert result["packets"]["mean_ratio"] is None


def test_subsequent_bad_child_rolls_back_without_using_current_outcome(numerical, monkeypatch):
    step = online.candidates.Candidate.step

    def late_fault(model, state, action, cfg):
        result = step(model, state, action, cfg)
        if model.modules == CHILD and model.t == 4:
            result["queue_mb"].fill(-1.)
        return result

    monkeypatch.setattr(online.candidates.Candidate, "step", late_fault)
    result = _run(proposal=lambda *_: CHILD)
    assert result["completed"] and [e["reason"] for e in result["events"]] == ["accepted", "rollback"]
    assert result["events"][1]["t"] == 4 and result["events"][1]["kind"] == "unsafe_patch"
    assert result["rows"][3]["version"] == result["source"]
    assert result["rows"][3]["c2"]["issued"]["version"] == result["source"]
    assert result["calls"]["transitions"] == 6 and result["state"]["n"] == 4


def test_hidden_future_cannot_change_proposal_or_preoutcome_prediction(numerical):
    def run(scenario):
        return online.online(_modules(), scenario, SEED, ss_ib=True, slow_path=True,
                             propose=lambda *_: CHILD, slots=4, dev_ticket_at=3)

    left = run(CASE)
    right = run(CASE | dict(node_churn_step=4, node_churn_ratio=.5))
    assert left["events"][0]["report"] == right["events"][0]["report"]
    assert left["actions"] == right["actions"] and left["initial"] == right["initial"]
    a, b = left["rows"][-1], right["rows"][-1]
    assert a["outcome"] != b["outcome"] and a["forecast"] == b["forecast"]
    assert a["c2"]["y"] != b["c2"]["y"] and a["c2"]["issued"] == b["c2"]["issued"]
    for x, y in zip(a["packets"], b["packets"], strict=True):
        assert {**x, "reference": None} == {**y, "reference": None}

def test_log_or_infrastructure_failure_aborts(numerical):
    def unavailable(*args):
        raise OSError("confidential rejection detail")

    with pytest.raises(RuntimeError, match="infrastructure") as exc:
        _run(proposal=unavailable)
    assert "confidential" not in str(exc.value)


def test_exit_position_check_not_overwritten_by_velocity_check(numerical):
    from types import SimpleNamespace
    state, cfg = panel.start(CASE, SEED)
    before = online.GlobalState(step_t=0, **state)
    before.alive[0] = False
    before.vel[0] = 0.
    after = deepcopy(before)
    after.pos[0, 0] += 1.
    after.pos[1:] += after.vel[1:]
    after.cap_mbps[0] = 0.
    after.cap_mbps[:, 0] = 0.
    after.flow_rate_mbps[:] = 0.
    after.queue_mb[:] = np.minimum(before.queue_mb + cfg["arrival_rate_mbps"], 20.)
    after.drop_mb[:] = np.maximum(0., before.queue_mb + cfg["arrival_rate_mbps"] - 20.)
    action = panel.action_at(cfg, 1)
    assert not online.assessment.extra_checks(before, after, cfg, action)["exit"]
    assert not online.feedback._probe(None, ("exit",), before, after, cfg, action)["exit"]
    with pytest.raises(panel.ContractError, match="unsafe_patch exit"):
        online._guard(SimpleNamespace(after=after), before, cfg, action)
