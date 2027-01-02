"""Synthetic generation traces and independent dev callbacks. No provider or benchmark."""
from hashlib import sha256
import json
from unittest.mock import Mock, call

import pytest

from agents.sandbox import run_rule
from baselines import b2_reflexion as b2, b3_worldcoder_walle as b3, b4_agent2world as b4


TASK = "Generate the four public synthetic functions as JSON."
THREE = "Generate three synthetic transition functions as JSON."
PREV = {
    "step_physics": "def step_physics(state, action, cfg): return state['z']",
    "step_comm": "def step_comm(state_phys, prev_comm, action, cfg): return prev_comm['r']",
    "step_mission": "def step_mission(state_comm, prev_miss, cfg): return prev_miss['p']",
}
FIXED = ("def filter_observation(global_state, node_id, vis_mask, cfg):\n"
         "    return np.where(vis_mask, global_state['r'], 0.)")
NEXT = PREV | {"step_comm": PREV["step_comm"] + " + action['d']"}
FIRST = PREV | {"filter_observation": FIXED}
SECOND = NEXT | {"filter_observation": FIXED}
RAW, REVISED = map(json.dumps, (FIRST, SECOND))
LESSON = "Retain the incoming demand in the next update."
HYPOTHESIS = '{"step_comm":{"when":"The request is positive","effect":"Include incoming demand"}}'
PLAN = '{"checks":["competition","capacity"]}'
PROBLEM = dict(ok=False, score=.125, summary="Synthetic residual is two.")
PERFECT = dict(ok=True, score=1., summary="Matched all development cases.")


def prompts(backend):
    return [args[0] for args, kwargs in backend.call_args_list]


def receipts(result, backend, answers):
    assert len(result["calls"]) == backend.call_count == len(answers) <= result["max_calls"]
    for record, request, answer in zip(result["calls"], prompts(backend), answers, strict=True):
        assert record["prompt_sha256"] == sha256(request.encode()).hexdigest()
        assert record["raw"] == answer
        assert record["response_sha256"] == sha256(answer.encode()).hexdigest()
        assert record["elapsed_ns"] >= 0
    json.dumps(result, allow_nan=False)


def test_b2_observation_reflection_action_and_cold_restart():
    answers = [RAW, LESSON, REVISED]
    backend = Mock(side_effect=answers)
    feedback = Mock(side_effect=[PROBLEM, PERFECT])
    result = b2.run(TASK, backend, feedback)
    receipts(result, backend, answers)
    assert [r["role"] for r in result["calls"]] == ["actor", "reflection", "actor"]
    assert feedback.call_args_list == [call(FIRST, ()), call(SECOND, ())]
    assert result["modules"] == SECOND and result["selected_round"] == 2
    assert result["stop_reason"] == "perfect_development"
    sent = prompts(backend)
    assert PROBLEM["summary"] in sent[1] and LESSON in sent[2]
    assert "0.125" not in sent[1] + sent[2]
    fresh = Mock(return_value=RAW)
    b2.run(TASK, fresh, lambda *_: PERFECT)
    fresh.assert_called_once_with(sent[0])


def test_b2_rejected_text_cannot_enter_memory_or_trigger_development():
    answers = ["not JSON", "bad-advice\nopen('file')", RAW]
    backend = Mock(side_effect=answers)
    feedback = Mock(return_value=PERFECT)
    result = b2.run(TASK, backend, feedback)
    receipts(result, backend, answers)
    assert [c["status"] for c in result["calls"]] == ["invalid_json", "invalid_reflection", "syntax_ok"]
    assert "bad-advice" not in prompts(backend)[2]
    assert "invalid_json" in prompts(backend)[1] and "not JSON" not in prompts(backend)[1]
    feedback.assert_called_once_with(FIRST, ())


def test_b3_execution_alignment_and_adapter_separation():
    # Hand-computed independent one-slot target: 3 carried plus 2 new units.
    def dev(modules, checks):
        assert checks == () and modules["filter_observation"] == FIXED
        out = run_rule(modules["step_comm"], "step_comm", [{}, {"r": 3.}, {"d": 2.}, {}])
        assert out.ok, out.error
        error = abs(5. - out.value)
        return dict(ok=error == 0, score=1 / (1 + error), summary=f"Residual {error} on demand 2.")

    answers = [json.dumps(PREV), HYPOTHESIS, json.dumps(NEXT)]
    backend = Mock(side_effect=answers)
    result = b3.run(THREE, backend, dev, observation_source=FIXED)
    receipts(result, backend, answers)
    assert result["modules"] == SECOND and result["selected_round"] == 2
    assert result["observation_source_sha256"] == sha256(FIXED.encode()).hexdigest()
    assert result["history"][0]["feedback"]["score"] == pytest.approx(1/3)
    assert "Residual 2.0" in prompts(backend)[1]
    assert "Include incoming demand" in prompts(backend)[2]
    assert all("filter_observation" not in request for request in prompts(backend))


@pytest.mark.parametrize("invalid,status", [
    (RAW, "invalid_modules"),
    ('{"step_physics":"bad",' + json.dumps(PREV)[1:], "invalid_json"),
    (json.dumps(PREV | {"step_mission": PREV["step_physics"]}), "invalid_dsl"),
    (json.dumps(PREV | {"step_comm": "import os\n" + PREV["step_comm"]}), "invalid_dsl"),
])
def test_b3_no_observation_override_or_rules_from_unexecuted_code(invalid, status):
    backend = Mock(side_effect=[invalid, json.dumps(PREV)])
    feedback = Mock(return_value=PERFECT)
    result = b3.run(THREE, backend, feedback, observation_source=FIXED, rounds=2)
    assert [r["status"] for r in result["calls"]] == [status, "syntax_ok"]
    feedback.assert_called_once_with(FIRST, ())


def test_b3_bad_adapter_fails_before_dispatch():
    backend = Mock()
    with pytest.raises(ValueError):
        b3.run(THREE, backend, Mock(), observation_source=PREV["step_comm"])
    backend.assert_not_called()


def test_b3_discard_foreign_rules_and_keep_earliest_equal_score():
    backend = Mock(side_effect=[json.dumps(PREV), '{"unknown":"private-rule"}', json.dumps(NEXT)])
    result = b3.run(THREE, backend, lambda *_: PROBLEM, observation_source=FIXED, rounds=2)
    assert "private-rule" not in prompts(backend)[2]
    assert result["calls"][1]["status"] == "invalid_rules"
    assert result["modules"] == FIRST and result["selected_round"] == 1


def test_b4_adaptive_feedback_never_changes_common_ranking():
    answers = [LESSON, RAW, PLAN, REVISED, '{"checks":["delay"]}']
    backend = Mock(side_effect=answers)
    regression = dict(ok=False, score=0, summary="Adaptive collision in the development case.")
    feedback = Mock(side_effect=[PERFECT, regression, PROBLEM, PERFECT])
    result = b4.run(TASK, backend, feedback, rounds=2)
    receipts(result, backend, answers)
    assert [r["role"] for r in result["calls"]] == [
        "researcher", "developer", "unit_tester", "developer", "unit_tester"]
    assert feedback.call_args_list == [
        call(FIRST, ()), call(FIRST, ("competition", "capacity")),
        call(SECOND, ()), call(SECOND, ("delay",))]
    assert LESSON in prompts(backend)[1] and regression["summary"] in prompts(backend)[3]
    assert regression["summary"] in prompts(backend)[4]
    assert result["modules"] == FIRST and result["selected_round"] == 1
    assert result["stop_reason"] == "round_limit"


@pytest.mark.parametrize("invalid", [
    "def test_x(): return True", '{"checks":["os.system()"]}', '{"checks":[[]]}',
    '{"checks":["exit","exit"]}', '{"checks":["motion","capacity","exit","delay"]}',
    '{"checks":["motion"],"seed":42}', '{"checks":["motion"],"checks":["exit"]}',
    '{"checks":[]}', '{"checks":["visibility"],"code":"private"}',
])
def test_b4_rejects_non_declarative_tests_and_unlisted_arguments(invalid):
    feedback = Mock(return_value=PERFECT)
    result = b4.run(TASK, Mock(side_effect=[LESSON, RAW, invalid]), feedback, rounds=1)
    feedback.assert_called_once_with(FIRST, ())
    assert result["calls"][-1]["status"] == "invalid_checks"
    assert result["stop_reason"] != "perfect_development"


@pytest.mark.parametrize("runner,kwargs", [
    (b2.run, {}), (b3.run, {"observation_source": FIXED}), (b4.run, {}),
])
def test_failed_backend_is_charged_once_and_does_not_leak(runner, kwargs):
    backend = Mock(side_effect=TimeoutError("secret-transport"))
    feedback = Mock()
    result = runner(TASK, backend, feedback, **kwargs)
    assert result["modules"] is None and result["status"] == "backend_error"
    assert result["calls"][0]["raw"] is result["calls"][0]["response_sha256"] is None
    assert backend.call_count == len(result["calls"]) == 1
    assert "secret-transport" not in json.dumps(result)
    feedback.assert_not_called()


@pytest.mark.parametrize("report", [
    PROBLEM | {"score": float("nan")}, PROBLEM | {"score": True}, PROBLEM | {"ok": 1},
    PROBLEM | {"summary": "x" * 4097}, PROBLEM | {"cti": "secret-development"},
    RuntimeError("secret-development"),
])
def test_reject_malformed_or_privileged_feedback_before_new_calls(report):
    backend = Mock(return_value=RAW)
    result = b2.run(TASK, backend, Mock(side_effect=[report]))
    assert result["status"] == "feedback_error" and result["modules"] is None
    assert backend.call_count == 1 and "secret-development" not in json.dumps(result)


def test_budget_and_feedback_cannot_modify_candidate():
    def dev(modules, checks):
        modules.clear()
        return PROBLEM

    backend = Mock(side_effect=[RAW, LESSON, "bad JSON"])
    result = b2.run(TASK, backend, dev, rounds=4, max_calls=3)
    assert backend.call_count == 3 and result["stop_reason"] == "call_budget"
    assert result["modules"] == FIRST and result["calls"][-1]["raw"] == "bad JSON"


@pytest.mark.parametrize("options", [{"rounds": 0}, {"max_calls": False}, {"max_calls": -1}])
def test_invalid_limits_prevent_dispatch(options):
    backend = Mock()
    with pytest.raises(ValueError):
        b2.run(TASK, backend, Mock(), **options)
    backend.assert_not_called()


def test_tester_call_budget_cannot_be_mistaken_for_complete_validation():
    backend = Mock(side_effect=[LESSON, RAW])
    result = b4.run(TASK, backend, lambda *_: PERFECT, rounds=1, max_calls=2)
    assert backend.call_count == 2 and result["history"][0]["tester_status"] == "call_budget"
    assert result["stop_reason"] == "call_budget"


def test_b4_early_stop_cannot_claim_a_different_tied_candidate_was_perfect():
    backend = Mock(side_effect=[LESSON, RAW, PLAN, REVISED, PLAN])
    feedback = Mock(side_effect=[PERFECT, PROBLEM, PERFECT, PERFECT])
    result = b4.run(TASK, backend, feedback, rounds=2)
    assert result["modules"] == FIRST and result["stop_reason"] == "round_limit"
    assert result["history"][0]["adaptive"] == PROBLEM


def test_b4_adaptive_report_must_obey_same_development_boundary():
    backend = Mock(side_effect=[LESSON, RAW, PLAN])
    feedback = Mock(side_effect=[PROBLEM, PROBLEM | {"case_seed": 42}])
    result = b4.run(TASK, backend, feedback)
    assert result["modules"] is None and result["stop_reason"] == "feedback_error"
    assert "case_seed" not in json.dumps(result)
