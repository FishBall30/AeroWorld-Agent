"""Phase 2 score checks against independent flow indexing, fake results and an isolated worker."""
from copy import deepcopy
import math
import struct

import numpy as np
import pytest
from pydantic import ValidationError

from agents import phase2_evaluator as metrics, sandbox
from truth_bench import AeroNetTruthEnv, build_all_scenarios


CFG = next(c for c in build_all_scenarios() if c["scenario_id"].startswith("A01_"))
RULES = {
    "step_physics": "def step_physics(state, action, cfg): return state['z']",
    "step_comm": "def step_comm(state_phys, prev_comm, action, cfg): return action['d']",
    "step_mission": "def step_mission(state_comm, prev_miss, cfg): return prev_miss['p']",
    "filter_observation": ("def filter_observation(global_state, node_id, vis_mask, cfg): "
                           "return np.where(vis_mask, global_state['r'], 0.)"),
}


@pytest.fixture(scope="module")
def evaluator():
    return metrics.Phase2Evaluator(CFG)


@pytest.fixture(scope="module")
def reference():
    env = AeroNetTruthEnv(CFG)
    initial = env.reset(seed=42)
    flows = env.flows
    start = dict(z=[initial.pos[f.src_node, 2] for f in flows],
                 dz=[initial.vel[f.src_node, 2] * env.dt_s for f in flows],
                 r=[0.] * len(flows), p=[0.] * len(flows),
                 d=[f.arrival_rate_mbps for f in flows], threshold=[f.min_rate_mbps for f in flows],
                 mask=[f.src_node == 0 for f in flows])
    truth = {k: [] for k in "zrpo"}
    for _ in range(50):
        state, _ = env.step()
        truth["z"].append([float(state.pos[f.src_node, 2]) for f in flows])
        truth["r"].append([float(state.flow_rate_mbps[f.flow_id]) for f in flows])
        truth["p"].append([float(state.dag_progress[f.subnet_id, f.stage_idx]) for f in flows])
        truth["o"].append([r if f.src_node == 0 else 0. for r, f in zip(truth["r"][-1], flows)])
    return start, dict(truth, elapsed_ms=25.)


def fake(monkeypatch, value):
    monkeypatch.setattr(sandbox, "run_rollout", lambda *args: sandbox.RuleResult(True, value))


def test_reference_is_built_once_and_only_initial_fields_reach_worker(reference, monkeypatch):
    expected, truth = reference
    calls = []

    class CountingEnv(AeroNetTruthEnv):
        def reset(self, *args, **kwargs):
            calls.append("reset")
            return super().reset(*args, **kwargs)

        def step(self, *args, **kwargs):
            assert not args and not kwargs
            calls.append("step")
            return super().step()

    def worker(rules, initial):
        assert rules == RULES and initial == expected
        assert all(len(v) == CFG["n_flows"] for v in initial.values())
        initial["mask"].clear()
        return sandbox.RuleResult(True, deepcopy(truth))

    monkeypatch.setattr(metrics, "AeroNetTruthEnv", CountingEnv)
    monkeypatch.setattr(sandbox, "run_rollout", worker)
    evaluator = metrics.Phase2Evaluator(CFG)
    evaluator.initial["z"].clear()
    score = evaluator.evaluate(RULES)
    assert score == evaluator.evaluate(RULES)
    assert calls == ["reset"] + ["step"] * 50
    assert evaluator.initial == expected
    assert score.nrmse == score.o_nrmse == 0. and score.fitness == 1.
    assert score.latency_ms == .5
    assert metrics.Score.model_validate_json(score.model_dump_json()) == score
    with pytest.raises(ValidationError):
        metrics.Score.model_validate(score.model_dump() | {"fitness": math.nan})


def test_scale_weights_and_authorized_error_not_diluted_by_hidden_flows(evaluator, reference, monkeypatch):
    initial, truth = reference
    mask = np.array(initial["mask"])
    predicted = deepcopy(truth)
    predicted["z"] = (np.array(truth["z"]) + 63.5).tolist()
    predicted["r"] = (np.array(truth["r"]) + .75).tolist()
    predicted["p"] = (1. - np.array(truth["p"])).tolist()
    fake(monkeypatch, predicted)
    before = evaluator.evaluate(RULES)
    predicted["o"] = (np.array(truth["o"]) + 1.5 * mask).tolist()
    score = evaluator.evaluate(RULES)
    p_error = float(np.sqrt(np.mean((1. - 2 * np.array(truth["p"]))**2)))
    assert score.z_nrmse == pytest.approx(.01)
    assert score.r_nrmse == pytest.approx(.10)
    assert score.p_nrmse == pytest.approx(p_error)
    assert score.o_nrmse == pytest.approx(.20)
    assert before.nrmse == score.nrmse == pytest.approx((.11 + p_error) / 3)
    assert score.fitness == pytest.approx(math.exp(-(.31 + p_error) / 4))
    assert score.fitness < before.fitness


def test_sparse_receipt_bytes_can_be_decoded_in_known_order():
    values = np.zeros(10)
    values[[1, 9]] = [1.25, 9.]
    assert metrics.encode_receipt(values) == b"\x01\x02\x02" + struct.pack("<dd", 1.25, 9.)
    assert metrics.encode_receipt(values[[1, 9]]) == b"\x00" + struct.pack("<dd", 1.25, 9.)
    # An 8-byte bitmap plus 63 doubles ties the dense payload. Prefer dense.
    tied = np.ones(64)
    tied[-1] = 0.
    assert metrics.encode_receipt(tied) == b"\x00" + tied.astype("<f8").tobytes()


def test_byte_ratio_counts_only_authorized_values_and_per_slot_tags(evaluator, reference, monkeypatch):
    initial, truth = reference
    n = sum(initial["mask"])
    assert 0 < n < CFG["n_flows"]
    values = [[0.] * len(initial["mask"])] * 25 + [list(map(float, initial["mask"]))] * 25
    fake(monkeypatch, dict(truth, o=values))
    score = evaluator.evaluate(RULES)
    assert score.dense_bytes == 50 * (1 + 8 * n)
    assert score.encoded_bytes == 25 * (1 + 8 * n) + 25 * (1 + math.ceil(n / 8))
    assert score.compression == 1. - score.encoded_bytes / score.dense_bytes


@pytest.mark.parametrize("key,value,layer", [
    ("z", 149.99, "physics"), ("z", 6500.01, "physics"), ("z", math.nan, "physics"),
    ("r", -1., "comm"), ("r", True, "comm"), ("r", math.inf, "comm"),
    ("p", 1.00001, "mission"), ("p", -.01, "mission"), ("p", "0", "mission"),
    ("o", -.1, "perceptor"), ("o", math.nan, "perceptor"),
    ("elapsed_ms", 0., "unknown"), ("elapsed_ms", math.inf, "unknown"),
    ("elapsed_ms", True, "unknown"),
])
def test_invalid_predictions_report_layer(evaluator, reference, monkeypatch, key, value, layer):
    predicted = deepcopy(reference[1])
    if key == "elapsed_ms":
        predicted[key] = value
    else:
        predicted[key][-1][-1] = value
    fake(monkeypatch, predicted)
    with pytest.raises(metrics.EvaluationError) as exc:
        evaluator.evaluate(RULES)
    assert exc.value.layer == layer


@pytest.mark.parametrize("key,layer", [("z", "physics"), ("r", "comm"), ("p", "mission"), ("o", "perceptor")])
def test_invalid_time_and_flow_shape(evaluator, reference, monkeypatch, key, layer):
    trace = reference[1][key]
    for wrong in (trace[:-1], trace + trace[:1], trace[:49] + [trace[-1][:-1]]):
        fake(monkeypatch, reference[1] | {key: wrong})
        with pytest.raises(metrics.EvaluationError) as exc:
            evaluator.evaluate(RULES)
        assert exc.value.layer == layer


def test_unauthorized_even_tiny_nonzero_is_rejected(evaluator, reference, monkeypatch):
    initial, truth = reference
    predicted = deepcopy(truth)
    predicted["o"][49][initial["mask"].index(False)] = 1.e-100
    fake(monkeypatch, predicted)
    with pytest.raises(metrics.EvaluationError) as exc:
        evaluator.evaluate(RULES)
    assert exc.value.layer == "perceptor"


@pytest.mark.parametrize("function,layer", [
    ("step_physics", "physics"), ("step_comm", "comm"), ("step_mission", "mission"),
    ("filter_observation", "perceptor"), ("<rollout>", "unknown"),
])
def test_worker_errors_are_attributed(evaluator, monkeypatch, function, layer):
    error = sandbox.RuntimeErrorReport(function, "RuleError", "bad shape", 2, ())
    monkeypatch.setattr(sandbox, "run_rollout", lambda *a: sandbox.RuleResult(False, error=error))
    with pytest.raises(metrics.EvaluationError) as exc:
        evaluator.evaluate(RULES)
    assert exc.value.layer == layer


def test_only_frozen_a_cases_and_valid_seed():
    for cfg in (dict(CFG, group="B"), dict(CFG, horizon=49), dict(CFG, n_flows=100)):
        with pytest.raises(ValueError):
            metrics.Phase2Evaluator(cfg)
    for invalid in (True, -1, 1.5):
        with pytest.raises(ValueError):
            metrics.Phase2Evaluator(CFG, invalid)


@pytest.mark.parametrize("cfg", [c for c in build_all_scenarios() if c["group"] == "A"],
                         ids=lambda cfg: cfg["scenario_id"][:3])
def test_all_primary_a_cases_have_consistent_projection(cfg, monkeypatch):
    before = deepcopy(cfg)
    evaluator = metrics.Phase2Evaluator(cfg)
    initial = evaluator.initial
    assert cfg == before
    assert all(len(v) == cfg["n_flows"] for v in initial.values())
    assert all(type(m) is bool for m in initial["mask"])
    assert 0 < sum(initial["mask"]) < cfg["n_flows"]
    data = {k: [initial[k]] * 50 for k in "zrp"}
    fake(monkeypatch, dict(data, o=data["r"], elapsed_ms=10.))
    score = evaluator.evaluate(RULES)
    assert score.dense_bytes == 50 * (1 + 8 * sum(initial["mask"]))
    assert math.isfinite(score.nrmse) and score.latency_ms == .2


def test_malformed_responses_and_worker_transport_failure(evaluator, reference, monkeypatch):
    for bad in (None, {}, dict(reference[1], extra=0)):
        fake(monkeypatch, bad)
        with pytest.raises(metrics.EvaluationError):
            evaluator.evaluate(RULES)

    def fail(*args):
        raise OSError("simulation of unavailable process")

    monkeypatch.setattr(sandbox, "run_rollout", fail)
    with pytest.raises(metrics.EvaluationError) as exc:
        evaluator.evaluate(RULES)
    assert exc.value.layer == "unknown"


def test_high_finite_rates_do_not_overflow_squares(evaluator, reference, monkeypatch):
    predicted = deepcopy(reference[1])
    predicted["r"][0][0] = 1.e300
    fake(monkeypatch, predicted)
    score = evaluator.evaluate(RULES)
    assert math.isfinite(score.r_nrmse) and score.r_nrmse > 1.e290
    assert score.fitness == 0.


def test_real_worker_and_flow_mask(evaluator):
    score = evaluator.evaluate(RULES)
    assert 0 < score.fitness < 1 and score.latency_ms > 0
    assert score.compression == 0 and score.dense_bytes == score.encoded_bytes
    unmasked = RULES | {"filter_observation": RULES["filter_observation"].split("return")[0]
                        + "return global_state['r']"}
    with pytest.raises(metrics.EvaluationError) as exc:
        evaluator.evaluate(unmasked)
    assert exc.value.layer == "perceptor"
