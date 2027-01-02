"""Unit tests for AeroRule-DSL static verifier, log2_env accuracy, and SQLite LLM cache."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from agents.dsl_spec import log2_env, project_simplex, validate_dsl_source
from llm_backend.cache import LLMDiskCache


def test_dsl_accepts_valid_vectorized_rule() -> None:
    src = """
import numpy as np
def step_comm_rule(sinr, bw_hz, los_mask):
    eff = np.minimum(8.0, np.log2(1.0 + np.maximum(0.0, sinr)))
    cap = np.where(los_mask, bw_hz * eff * 1e-6, 0.0)
    return cap
"""
    res = validate_dsl_source(src)
    assert res.valid, f"Unexpected errors: {res.errors}"
    assert "step_comm_rule" in res.defined_functions


def test_dsl_rejects_unsafe_imports_and_while_loops() -> None:
    bad_src = """
import os
def bad_rule(x):
    while True:
        os.system("echo hi")
    return x
"""
    res = validate_dsl_source(bad_src)
    assert not res.valid
    assert any("while" in e for e in res.errors)
    assert any("forbidden import 'os'" in e for e in res.errors)


def test_log2_env_piecewise_accuracy_and_bounds() -> None:
    # Exact at breakpoints and tight concave lower bound across [0, 1023]
    xs = np.linspace(0.0, 255.0, 2000)
    exact = np.log2(1.0 + xs)
    approx = log2_env(xs)
    assert np.all(approx <= exact + 1e-9), "Piecewise chord must be a valid lower envelope of concave log2(1+x)"
    max_abs_err = float(np.max(np.abs(exact - approx)))
    assert max_abs_err < 0.05


def test_project_simplex_constraints() -> None:
    w = np.array([[0.8, 0.6, -0.2], [0.2, 0.3, 0.1]])
    p = project_simplex(w)
    assert np.all(p >= 0.0)
    assert np.all(np.sum(p, axis=1) <= 1.0 + 1e-9)
    assert np.isclose(np.sum(p[0]), 1.0)
    assert np.isclose(np.sum(p[1]), 0.6)


def test_llm_disk_cache_roundtrip(tmp_path: Path) -> None:
    cache = LLMDiskCache(tmp_path / "test_cache.sqlite")
    msgs = [{"role": "user", "content": "Synthesize AeroRule-DSL comm rule."}]
    k = cache.make_key("deepseek-reasoner", msgs, temperature=0.0, schema_tag="v1")
    assert cache.get(k) is None
    cache.put(k, "deepseek-reasoner", 0.0, "def f(): pass", prompt_tokens=100, completion_tokens=50, latency_ms=250.0, cost_usd=0.002)
    hit = cache.get(k)
    assert hit is not None
    assert hit.from_cache is True
    assert hit.response_text == "def f(): pass"
    assert np.isclose(cache.total_cost_usd(), 0.002)
