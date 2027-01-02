"""A fixed panel checks the benchmark, not an adaptive diagnostic policy."""
from dataclasses import replace
import json

import pytest

from scripts import audit_identifiability as audit
from truth_bench import AeroNetTruthEnv
from truth_bench.scenario_generator import build_b_scenarios


def test_binary_js_in_bits_and_failure_if_two_codes_coincide():
    assert audit.js_bits(0., 1.) == pytest.approx(1.)
    assert audit.js_bits(.5, .5) == 0.
    assert audit.js_bits(.1, .8) == pytest.approx(audit.js_bits(.8, .1))
    cases = build_b_scenarios()
    rows = [audit.trial(c, 42) for c in cases]
    assert audit.compare(rows)["passed"]
    # A repeated signature must fail even with distinct labels.
    rows[4]["responses"] = rows[2]["responses"]
    assert not audit.compare(rows)["passed"]


def test_passive_mismatch_is_not_identifiability():
    rows = [audit.trial(c, 42) for c in build_b_scenarios()]
    rows[0]["passive"] = "1000"
    assert not audit.compare(rows)["passed"]


def test_clean_configuration_and_common_witness_time():
    rows = [audit.trial(c, 42) for c in build_b_scenarios()]
    assert {r["witness_step"] for r in rows} == {7}
    assert len({r["clean_config_sha256"] for r in rows}) == 1
    rows[0]["clean_config_sha256"] = "0" * 64
    assert not audit.compare(rows)["passed"]


@pytest.mark.parametrize("seed", [42, 1024, 2026])
def test_blind_responses_and_clean_controls(seed):
    rows = [audit.trial(c, seed) for c in build_b_scenarios()]
    assert {r["passive"] for r in rows} == {"0000"}
    assert all(r["witness"] and r["clean"] and r["isolated"] and r["noop_paired"] for r in rows)
    result = audit.compare(rows)
    assert result["passed"] and len(result["pairs"]) == 10
    assert all(p["max_js_bits"] > 0. for p in result["pairs"])
    for i, action in enumerate(result["actions"], 1):
        assert result["collisions_without"][action] == [[f"B0{i}", "B05"]]


def test_probe_input_is_only_an_endpoint_receipt():
    env = AeroNetTruthEnv(build_b_scenarios()[0])
    env.reset(42)
    state, _ = env.step()
    receipt = audit.receipt(env, state)
    assert type(receipt) is bool
    with pytest.raises(PermissionError):
        audit.receipt(env, state, node_id=2)
    env.flows[18] = replace(env.flows[18], subnet_id=5)
    with pytest.raises(PermissionError):
        audit.receipt(env, state)


def test_label_text_cannot_change_the_response():
    cfg = build_b_scenarios()[1]
    before = audit.trial(cfg, 42)
    after = audit.trial(dict(cfg, context_text="dummy", ground_truth_cause="unrelated"), 42)
    assert before["responses"] == after["responses"]
    assert not after["witness"]
    assert not any(k in json.dumps(before["responses"]) for k in ("B02", "cause", "scenario_id"))
