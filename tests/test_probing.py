"""Paired synthetic branch accounting and cost-aware inference."""
from dataclasses import astuple
from hashlib import sha256
import json

import numpy as np
import pytest

from agents.v3 import active_probing as ap
from eval_suite.metrics import extract


def _bank():
    # Two equal-information probes have different prices.
    channel = ap._channel(.10)
    return {str(k): [channel[7 if k == 0 and j in (0, 8) else 0].tolist()
                     for j in range(len(ap.ACTIONS))] for k in range(5)}


def test_distinct_actions_preserve_catalog_prices_and_split():
    assert 18 <= len(ap.ACTIONS) <= 24
    assert ap.ACTIONS[:12] == ap.CATALOG
    assert len(set(astuple(a)[1:-1] for a in ap.ACTIONS)) == len(ap.ACTIONS)
    assert 0 < ap.COSTS.min() < ap.COSTS.max() <= 1.
    assert not set(ap.CALIBRATION) & (set(ap.ONLINE) | set(ap.PAIRED))
    assert not set(ap.PAIRED) & set(ap.ONLINE)


def test_binary_symmetric_channel_keeps_eight_distinct_categories():
    q = ap._channel(.1)
    np.testing.assert_allclose(q.sum(1), 1.)
    assert q[0, 7] == pytest.approx(.001) and q[5, 5] == pytest.approx(.729)
    assert q[0, 1] == pytest.approx(.081)
    np.testing.assert_allclose(ap.information(np.tile(q[0], (5, 3, 1)), [.2]*5), 0., atol=1.e-12)
    a = [ap._noise("000", 321, 4, j) for j in range(20)]
    b = [ap._noise("000", 321, 4, j) for j in reversed(range(20))]
    assert a == b[::-1]


def test_cost_normalized_ranking_and_charge_before_failed_response():
    reply = ap.infer(_bank(), lambda j: "111", policy="jsd_per_cost", seed=42)
    assert reply["identified_candidate"] == "0" and reply["calls"] == 1
    assert reply["turns"][0]["probe"] == ap.ACTIONS[8].probe_id
    assert reply["cost"] == ap.COSTS[8]
    assert reply["turns"][0]["jsd_per_cost"] == pytest.approx(
        reply["turns"][0]["jsd"]/(ap.COSTS[8]+.05))
    failed = ap.infer(_bank(), lambda j: None, policy="jsd_per_cost", seed=42)
    assert failed["status"] == "observation_error" and failed["calls"] == 1
    assert failed["cost"] == reply["cost"] and failed["identified_candidate"] is None
    random = ap.infer(_bank(), lambda j: "111", policy="informative_random", seed=42)
    assert random["turns"][0]["eligible"] == reply["turns"][0]["eligible"]


def test_group_b_snapshot_charges_budget_and_refuses_repeated_interventions():
    exp = ap._Experiment(ap.configs()[0], 54012)
    assert "".join(exp.step() for _ in range(4)) == "0000"
    assert exp.query(0) in ap.CODES
    with pytest.raises(ValueError):
        exp.query(0)
    with pytest.raises(ValueError):
        exp.step()
    for i in range(1, 10):
        exp.query(i)
    with pytest.raises(ValueError):
        exp.query(10)


def test_slow_dispatch_requires_three_consecutive_structural_receipts():
    stream = ap.SlowPath()
    stable = [stream.observe(1, 1) for _ in range(10)]
    assert not any(x["trigger"] for x in stable)
    changes = [stream.observe(1, 0) for _ in range(15)]
    assert sum(r["trigger"] for r in changes) == 1
    assert next(r for r in changes if r["trigger"])["streak"] == 3
    result = ap.dispatch(_bank(), lambda j: "111", 42, {"0": "step_comm"})
    assert result["faulty_function"] == "step_comm"
    unobserved = ap.SlowPath()
    assert not any(unobserved.observe(1, None)["trigger"] for _ in range(20))
