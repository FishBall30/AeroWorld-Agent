"""Offline B1 contract checks. Only the explicit smoke test runs generated rules."""
from hashlib import sha256
import json
import subprocess
from unittest.mock import Mock

import pytest
import yaml

from agents import sandbox
from baselines import b1_zeroshot_llm as b1
from truth_bench.scenario_generator import SCENARIO_DIR


PUBLIC = dict(n_nodes=32, n_subnets=6, n_flows=108, dt_s=1., horizon=50,
              terrain_peaks=2, bg_load_factor=.3)
MODULES = {
    "step_physics": "def step_physics(state, action, cfg):\n    return state['z'] + action['dz']\n",
    "step_comm": ("def step_comm(state_phys, prev_comm, action, cfg):\n"
                  "    return prev_comm['r'] + action['d']\n"),
    "step_mission": ("def step_mission(state_comm, prev_miss, cfg):\n"
                     "    return np.clip(prev_miss['p'] + 0.25, 0., 1.)\n"),
    "filter_observation": ("def filter_observation(global_state, node_id, vis_mask, cfg):\n"
                           "    return np.where(vis_mask, global_state['r'], 0.)\n"),
}
RAW = json.dumps(MODULES, indent=2) + "\n"


def test_public_projection_and_matched_cases():
    matched = []
    paths = sorted(SCENARIO_DIR.glob("*.yaml"))
    assert len(paths) == 20
    for path in paths:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        expected = {key: cfg[key] for key in ("n_nodes", "n_subnets", "n_flows", "dt_s", "horizon")}
        if cfg["group"] != "B":
            expected.update(terrain_peaks=len(cfg["terrain_peaks"]), bg_load_factor=cfg["bg_load_factor"])
        public = b1.public_input(cfg)
        assert public == expected
        text = b1.prompt(public)
        assert cfg["scenario_id"] not in text and cfg["context_text"] not in text
        if cfg["group"] == "B":
            matched.append(text)
    # Even a peak count would identify B01 in the matched workload.
    assert len(matched) == 5 and len(set(matched)) == 1


@pytest.mark.parametrize("change", [
    {"ground_truth_cause": "private"}, {"seed": 42}, {"context_text": "private"},
    {"terrain_peaks": [{"x": 12}]}, {"n_nodes": True}, {"bg_load_factor": float("nan")},
])
def test_no_dispatch_with_private_or_malformed_input(change):
    backend = Mock()
    with pytest.raises(ValueError):
        b1.prompt(PUBLIC | change)
    with pytest.raises(ValueError):
        b1.once(PUBLIC | change, backend)
    backend.assert_not_called()


def _one(raw, status, modules=None):
    backend = Mock(return_value=raw)
    result = b1.once(PUBLIC.copy(), backend)
    sent = b1.prompt(PUBLIC)
    backend.assert_called_once_with(sent)
    assert all(name in sent for name in MODULES)
    assert result["status"] == status
    assert result["raw"] == raw and result["modules"] == modules
    assert result["prompt_sha256"] == sha256(sent.encode("utf-8")).hexdigest()
    assert result["response_sha256"] == sha256(raw.encode("utf-8")).hexdigest()
    return result["modules"]


def test_syntax_acceptance_preserves_unmasked_code_without_execution_or_repair(monkeypatch):
    import z3

    def forbidden(*args, **kwargs):
        pytest.fail("B1 generation must not execute or prove the candidate")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(sandbox, "run_rule", forbidden)
    monkeypatch.setattr(z3.Solver, "check", forbidden)
    unmasked = ("def filter_observation(global_state, node_id, vis_mask, cfg):\n"
                "    return global_state['r']  # 原始输出\n")
    modules = MODULES | {"filter_observation": unmasked}
    _one(json.dumps(modules, ensure_ascii=False), "syntax_ok", modules)


def test_independent_four_entry_sandbox_smoke():
    accepted = _one(RAW, "syntax_ok", MODULES)
    cases = {
        "step_physics": ([{"z": 200.}, {"dz": 1.}, {}], 201.),
        "step_comm": ([{}, {"r": 2.}, {"d": 1.}, {}], 3.),
        "step_mission": ([{}, {"p": .5}, {}], .75),
        "filter_observation": ([{"r": [2., 3.]}, 0, [True, False], {}], [2., 0.]),
    }
    for name, (args, expected) in cases.items():
        result = sandbox.run_rule(accepted[name], name, args)
        assert result.ok and result.value == expected, result.error


@pytest.mark.parametrize("raw,status", [
    ("```json\n" + RAW + "```", "invalid_json"),
    (RAW + "{}", "invalid_json"),
    ('{"step_physics":"discarded",' + RAW[1:], "invalid_json"),
    ("{}", "invalid_modules"),
    (json.dumps({"modules": MODULES}), "invalid_modules"),
    (json.dumps(MODULES | {"hint": "extra"}), "invalid_modules"),
    (json.dumps(MODULES | {"step_comm": None}), "invalid_modules"),
])
def test_invalid_response_preserves_receipt_without_retry(raw, status):
    _one(raw, status)


@pytest.mark.parametrize("source", [
    "def step_physics(:",
    "def step_physics(state, action, cfg): return abs(state['z'])",
    "def step_physics(state, action): return state['z']",
    MODULES["step_comm"],
    MODULES["step_physics"] + MODULES["step_comm"],
])
def test_invalid_dsl_rejects_whole_bundle(source):
    _one(json.dumps(MODULES | {"step_physics": source}), "invalid_dsl")


def test_backend_error_no_retry_or_exception_text():
    backend = Mock(side_effect=TimeoutError("private-backend-message"))
    result = b1.once(PUBLIC.copy(), backend)
    sent = b1.prompt(PUBLIC)
    backend.assert_called_once_with(sent)
    assert result["status"] == "backend_error" and result["modules"] is None
    assert result["raw"] is None and result["response_sha256"] is None
    assert result["prompt_sha256"] == sha256(sent.encode("utf-8")).hexdigest()
    assert "private-backend-message" not in json.dumps(result)
