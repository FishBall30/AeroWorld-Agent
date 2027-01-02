"""Contracts for the offline report selection and the combined fitness."""
from dataclasses import replace
import math

import pytest

from agents import ssib as s
from agents.audit_schema import AuditDomain
from agents.verification_examples import examples
from agents.z3_verifier import verify
from truth_bench.state_types import LocalObservation
from truth_bench.truth_perceptor import serialize_observation


def message():
    obs = LocalObservation(0, 4, (0, 2), (1, 2), (1,), {"alive": True, "pos": [1., 2., 3.]},
                           {2: {"pos": [1., 2., 4.]}}, {1: {"cap_c2": 10.}, 2: {"cap_coop": 5.}},
                           {1: {"local_queue_mb": 2., "closed": False}}, {2: 0.}, {2: 1.}, 0)
    obs.serialized_bytes = len(serialize_observation(obs))
    return obs


def test_bottleneck_uses_age_not_raw_link_speed():
    x = message()
    before = serialize_observation(x)
    assert s.proxy(x) == 2
    assert s.proxy(s.pack(x, 1)) == 1
    assert s.proxy(s.pack(x, 2)) == 2
    assert before == serialize_observation(x)
    for width in s.WIDTHS:
        packet = s.pack(x, width)
        assert packet.serialized_bytes == len(serialize_observation(packet)) <= len(before)
        assert packet.subnet_summaries[1]["local_queue_mb"] == 2.
        assert set(packet.link_summaries) <= set(x.link_summaries)
        assert set(packet.aoi_map) == set(packet.confidence_map)
        if width:
            assert not packet.neighbor_states
        else:
            assert before == serialize_observation(packet)


def test_empty_and_tie():
    x = message()
    assert s.proxy(replace(x, link_summaries={})) is None
    x.confidence_map[1] = .5
    assert s.proxy(x) == 1


@pytest.mark.parametrize("bad", [True, -1, 3, 1.0, None])
def test_bad_width(bad):
    with pytest.raises(ValueError):
        s.pack(message(), bad)


@pytest.mark.parametrize("bad", [False, 0., .149, 1.1, math.inf, math.nan])
def test_bad_bandwidth(bad):
    with pytest.raises(ValueError):
        s.beta(bad)


def test_threshold_and_per_message_ratio():
    assert s.beta(.3) == s.beta(1.) == .10
    assert s.beta(.20) == .5
    assert s.beta(.2999) == pytest.approx(.10/.2999)
    m = s.Measurements()
    m.add(1, 1, 200, 100, 0.)
    m.add(1, 2, 100, 10, None)
    out = m.finish(.2)
    assert out["mean_ratio"] == pytest.approx(.3)
    assert out["agreement"] == .5
    assert out["ssib"] == pytest.approx(.35)
    assert out["changed"] == 1 and out["bytes"] == 110 and out["full_bytes"] == 300


@pytest.mark.parametrize("size", [(0, 1), (1, 0), (1, 2), (1, True)])
def test_invalid_size(size):
    with pytest.raises(ValueError):
        s.Measurements().add(0, 0, *size, 0.)


def test_nonvacuous_projection_and_negative_control():
    assert s.prove_projection() is True
    assert s.prove_projection(leak=True) is False


@pytest.fixture(scope="module")
def proofs():
    cases = examples()
    return {name: (modules, verify(modules)) for name, modules in cases.items()
            if name in ("control", "negative_queue", "hidden_dependency")}


def test_hard_gate_before_ranking(proofs):
    for name, (modules, verdict) in proofs.items():
        score = s.joint(modules, AuditDomain(), verdict, .6, .8)
        assert score == (pytest.approx(.7) if name == "control" else -1.)
    good, verdict = proofs["control"]
    assert s.joint(good, AuditDomain(eta=.3), verdict, 1., 1.) == -1.
    assert s.joint(proofs["hidden_dependency"][0], AuditDomain(), verdict, 1., 1.) == -1.
    assert s.joint(good, AuditDomain(), None, 1., 1.) == -1.
    assert s.joint(good, AuditDomain(), verdict, 1., float("nan")) == -1.
    assert s.joint(good, AuditDomain(), verdict, True, 1.) == -1.


def test_inconclusive_projection_is_not_a_counterexample(monkeypatch):
    class Inconclusive:
        def set(self, **kw):
            pass
        def add(self, *args):
            pass
        def check(self, *conditions):
            return s.z3.unknown
    monkeypatch.setattr(s.z3, "SolverFor", lambda _: Inconclusive())
    s.prove_projection.cache_clear()
    with pytest.raises(s.z3.Z3Exception):
        s.prove_projection(leak=True)
