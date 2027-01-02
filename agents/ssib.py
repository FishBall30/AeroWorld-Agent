"""Deterministic packet programs on *already authorized* local reports.

The global-to-local extractor, permissions, freshness and delay are the frozen
reference implementation. The compressor never receives global state. The
scalar SMT lemma concerns redaction given a shared field mask. Any deterministic
selection and serialization of the resulting public view preserves equality.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math

import z3

from agents.audit_schema import AuditDomain, AuditVerdict
from agents.records import digest
from truth_bench.state_types import LocalObservation
from truth_bench.truth_perceptor import serialize_observation

WIDTHS = (0, 32, 8, 2, 1)  # zero denotes the unchanged authorized report


def beta(eta):
    if type(eta) is not float or not .15 <= eta <= 1.:
        raise ValueError("Expected a finite bandwidth fraction")
    return .10 / eta if eta < .30 else .10


@lru_cache(maxsize=2)
def prove_projection(*, leak=False):
    """SMT lemma for one arbitrary field and its presence, before deterministic packing.

    A field can represent a whole byte string by its length-prefixed integer
    encoding. Presence and order are part of the public view. This argument
    assumes the trusted extractor respects that view. It does not verify it.
    """
    mask = z3.Bool("field_visible")
    a, b = z3.Ints("payload_a payload_b")
    guard = z3.And(a >= 0, b >= 0, z3.Implies(mask, a == b))
    solver = z3.SolverFor("QF_LIA")
    solver.set(timeout=2000)
    solver.add(guard)
    if solver.check(z3.Not(mask), a != b) != z3.sat:
        raise z3.Z3Exception("Hidden pair not established")

    def release(x):
        return x if leak else z3.If(mask, x, -1)

    answer = solver.check(release(a) != release(b))
    if answer == z3.unknown:
        raise z3.Z3Exception("Projection proof inconclusive")
    return answer == z3.unsat


def _peak(obs, j):
    rates = obs.link_summaries[j]
    if not rates or any(type(r) not in (float, int) or not 0 <= r <= 480. for r in rates.values()):
        raise ValueError("Invalid authorized capacity")
    return max(rates.values())


def proxy(obs):
    """Choose one outgoing neighbor. Absence of telemetry has a fixed discount."""
    def order(j):
        confidence = obs.confidence_map.get(j, .125)
        if type(confidence) not in (int, float) or not 0. <= confidence <= 1.:
            raise ValueError("Invalid confidence")
        return -_peak(obs, j) * confidence, j

    return min(obs.link_summaries, key=order, default=None)


def pack(obs, width):
    """Keep full local task summaries. Rank link candidates before applying the proxy."""
    if (type(width) is not int or width not in WIDTHS or type(obs) is not LocalObservation
            or set(obs.visible_link_neighbors) != set(obs.link_summaries)
            or set(obs.confidence_map) != set(obs.aoi_map)
            or not set(obs.subnet_summaries) <= set(obs.authorized_subnets)):
        raise ValueError("Invalid packet program or public view")
    if not width:
        return deepcopy(obs)
    ids = tuple(sorted(obs.link_summaries, key=lambda j: (-_peak(obs, j), j))[:width])
    # Sorted integer keys give deterministic ties and stable UTF-8 payloads.
    visible = tuple(sorted(ids))
    compressed = LocalObservation(
        obs.node_id, obs.step_t, (obs.node_id,), visible, obs.authorized_subnets,
        {"alive": obs.self_state["alive"]}, {}, {j: dict(obs.link_summaries[j]) for j in visible},
        deepcopy(obs.subnet_summaries), {j: obs.aoi_map[j] for j in visible if j in obs.aoi_map},
        {j: obs.confidence_map[j] for j in visible if j in obs.confidence_map}, 0)
    compressed.serialized_bytes = len(serialize_observation(compressed))
    return compressed


class Measurements:
    """Mean of per-message ratios. Preserve bytes and decisions for independent checks."""
    def __init__(self):
        self.rows = []

    def add(self, truth, predicted, full_bytes, sent_bytes, age):
        if (any(type(x) is not int for x in (full_bytes, sent_bytes)) or not 0 < sent_bytes <= full_bytes
                or any(x is not None and (type(x) is not int or not 0 <= x < 128)
                       for x in (truth, predicted))
                or age is not None and (type(age) not in (float, int) or not 0 <= age <= 12.)):
            raise ValueError("Invalid packet measurement")
        self.rows.append((truth, predicted, full_bytes, sent_bytes, age))

    def finish(self, eta):
        n = len(self.rows)
        if not n:
            raise ValueError("Empty packet panel")
        a, b, full, used, ages = zip(*self.rows, strict=True)
        changed = sum(x != y for x, y in zip(a, b, strict=True))
        agreement = (n-changed)/n
        ratio = math.fsum(y/x for x, y in zip(full, used, strict=True))/n
        known = [x for x in ages if x is not None]
        return dict(messages=n, changed=changed, agreement=agreement, bytes=sum(used),
                    full_bytes=sum(full), mean_ratio=ratio, beta=beta(eta), empty=a.count(None),
                    without_age=n-len(known), mean_age_s=math.fsum(known)/len(known) if known else None,
                    ssib=agreement-beta(eta)*ratio)


def joint(modules, domain, verdict, parent_fitness, utility):
    """Fail closed. Accept only a freshly verified slot bound to this source and domain."""
    try:
        if (type(verdict) is not AuditVerdict or type(domain) is not AuditDomain
                or domain.profile != "slot" or not AuditVerdict.model_validate(verdict).passed
                or not verdict.z3_non_interference_passed or verdict.solver_calls <= 0
                or verdict.domain != domain or verdict.source_sha256 != digest(modules)
                or type(parent_fitness) is not float or not 0 <= parent_fitness <= 1.
                or type(utility) is not float or not -beta(domain.eta) <= utility <= 1.
                or not prove_projection()):
            return -1.
        return .5 * (parent_fitness + utility)
    except (TypeError, ValueError, z3.Z3Exception):
        return -1.
