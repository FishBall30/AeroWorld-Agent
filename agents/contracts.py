"""graph and Z3 predicate templates for spec 03 §§3.2 and 4.1.

The caller binds state variables, model outputs and their domain assumptions.
These constructors do not lift code, solve constraints or issue certificates.
"""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from fractions import Fraction
import math
from typing import Literal, Self, get_args

import networkx as nx
from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator
import z3

from agents.envelope import KNOTS


Vertex = Literal["physics.pos_los", "comm.sinr_cap", "comm.rate_delay", "mission.dag_progress"]
Link = Literal["C2", "Coop", "Sens"]
ContractID = Literal["C1_kinematics_energy", "C2_shannon_slice_queue",
                     "C3_layer_acyclic", "C4_non_interference"]
CONTRACT_IDS = get_args(ContractID)
_VERTICES = get_args(Vertex)
_EDGES = tuple(zip(_VERTICES, _VERTICES[1:]))
_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False,
                     serialize_by_alias=True)


class Edge(BaseModel):
    model_config = _STRICT
    source: Vertex = Field(alias="from")
    target: Vertex = Field(alias="to")


class CausalDAGSpec(RootModel[list[Edge]]):
    """Both cross-layer edges are mandatory. The within-communication edge is optional."""
    model_config = ConfigDict(strict=True, frozen=True, revalidate_instances="always")

    @model_validator(mode="after")
    def check_graph(self) -> Self:
        pairs = [(e.source, e.target) for e in self.root]
        graph = nx.DiGraph()
        graph.add_edges_from(pairs)
        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError("Cyclic causal graph")
        if len(set(pairs)) != len(pairs):
            raise ValueError("Duplicate causal edge")
        if not set(_EDGES[::2]) <= set(pairs) <= set(_EDGES):
            raise ValueError("Missing cross-layer edge or unsupported dependency")
        return self


def canonical_dag() -> CausalDAGSpec:
    """Include the internal edge to make the entire dependency path explicit."""
    return CausalDAGSpec.model_validate([{"from": a, "to": b} for a, b in _EDGES])


Number = float | int | z3.ArithRef
Mask = bool | z3.BoolRef


def _real(value: Number) -> z3.ArithRef:
    # Use the decimal value on the JSON wire. Binary64 transition errors are separate.
    if z3.is_arith(value):
        return value
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return z3.RealVal(str(value))
    raise ValueError("Expected a finite number or a Z3 arithmetic expression")


def _bool(value: Mask) -> z3.BoolRef:
    if z3.is_bool(value):
        return value
    if type(value) is bool:
        return z3.BoolVal(value)
    raise ValueError("Expected a Boolean or a Z3 Boolean expression")


def _equal(a: Number | Mask, b: Number | Mask) -> z3.BoolRef:
    if type(a) is bool or z3.is_bool(a):
        return _bool(a) == _bool(b)
    return _real(a) == _real(b)


def shannon_upper_mbps(
    *, sinr_linear: float, min_sinr_linear: float, bw_nom_hz: float,
    bw_scale: float, mcs_max_bps_hz: float,
) -> z3.RatNumRef:
    """Fixed-input §2.2 upper bound using the exact rational tangents.

    The SINR threshold is linear, with no dB conversion inside the predicate.
    For SINR above 1023, ceilings up to 10 bits/s/Hz are known to bind
    without extrapolating the envelope.
    """
    values = (sinr_linear, min_sinr_linear, bw_nom_hz, bw_scale, mcs_max_bps_hz)
    if any(type(v) not in (float, int) or not -math.inf < v < math.inf for v in values):
        raise ValueError("Expected finite scalar link parameters")
    gamma, threshold, width, scale, mcs = (Fraction(str(v)) for v in values)
    if (min(gamma, threshold) < 0 or min(width, mcs) <= 0
            or not Fraction(15, 100) <= scale <= 1):
        raise ValueError("Invalid §2.2 link parameters")
    if gamma < threshold:
        return z3.RealVal(0)
    if gamma > KNOTS[-1].x:
        if mcs > KNOTS[-1].lo:
            raise ValueError("SINR exceeds the envelope without a guaranteed MCS ceiling")
        efficiency = mcs
    else:
        j = max(1, bisect_left(KNOTS, gamma, key=lambda p: p.x))
        a, b = KNOTS[j - 1], KNOTS[j]
        efficiency = min(mcs, a.hi + a.d_hi * (gamma - a.x), b.hi + b.d_lo * (gamma - b.x))
    return z3.RealVal(str(scale * width * efficiency / 1_000_000))


class FormalContractSpec(BaseModel):
    """Serializable scenario parameters. Predicate calls operate on explicit scalar bindings."""
    model_config = _STRICT
    causal_dag: CausalDAGSpec
    z3_contracts: tuple[ContractID, ...] = CONTRACT_IDS
    max_queue_mb: float = Field(gt=0)
    alt_bounds_m: tuple[float, float]
    zero_nlos: tuple[Link, ...]
    n_subnets: int = Field(ge=6, le=10)

    @model_validator(mode="after")
    def check_parameters(self) -> Self:
        if self.z3_contracts != CONTRACT_IDS:
            raise ValueError("Expected the four ordered §4.1 contracts")
        if self.alt_bounds_m[0] >= self.alt_bounds_m[1]:
            raise ValueError("Altitude bounds must increase")
        if len(set(self.zero_nlos)) != len(self.zero_nlos):
            raise ValueError("Duplicate zero-NLoS link class")
        return self

    def c1_kinematics_energy(
        self, *, velocity: Sequence[Number], max_speed: Number, altitude: Number,
        terrain: Number, energy: Number, next_energy: Number, alive: Mask,
    ) -> z3.BoolRef:
        """One node. Squaring a symbolic velocity requires nonlinear real arithmetic."""
        if len(velocity) != 3:
            raise ValueError("Expected three next-velocity components")
        v = tuple(map(_real, velocity))
        limit, height, remaining = map(_real, (max_speed, altitude, next_energy))
        low, high = map(_real, self.alt_bounds_m)
        return z3.And(limit >= 0, z3.Sum([x*x for x in v]) <= limit*limit,
                      height >= low, height <= high, height >= _real(terrain),
                      remaining >= 0, remaining <= _real(energy),
                      z3.Implies(z3.Not(_bool(alive)), z3.And([x == 0 for x in v])))

    def c2_shannon_slice_queue(
        self, *, link: Link, los: Mask, capacity_mbps: Number, capacity_upper_mbps: Number,
        rate_mbps: Number, queue_mb: Number, weights: Sequence[Number],
    ) -> z3.BoolRef:
        """One link, rate, next queue and source row. Bind C_UB independently, e.g. shannon_upper_mbps."""
        if link not in get_args(Link) or len(weights) != self.n_subnets:
            raise ValueError("Unknown link or incomplete slice allocation")
        cap, rate, queue = map(_real, (capacity_mbps, rate_mbps, queue_mb))
        shares = tuple(map(_real, weights))
        blocked = z3.And(z3.Not(_bool(los)), link in self.zero_nlos)
        return z3.And(cap >= 0, cap <= _real(capacity_upper_mbps), rate >= 0, rate <= cap,
                      z3.Implies(blocked, z3.And(cap == 0, rate == 0)),
                      z3.And([w >= 0 for w in shares]), z3.Sum(shares) <= 1,
                      queue >= 0, queue <= _real(self.max_queue_mb))

    def c3_layer_acyclic(self, ranks: Mapping[str, Number] | None = None) -> z3.BoolRef:
        """Check the declared edges against a topological order. AST dependencies remain unverified."""
        graph = CausalDAGSpec.model_validate(self.causal_dag)
        if ranks is None:
            ranks = {name: i for i, name in enumerate(_VERTICES)}
        if set(ranks) != set(_VERTICES):
            raise ValueError("A topological rank is required for every graph vertex")
        return z3.And([_real(ranks[e.source]) < _real(ranks[e.target]) for e in graph.root])

    def role_visibility(self, scope: Sequence[Mask], authorization: Sequence[Mask]) -> tuple[z3.BoolRef, ...]:
        """Per-subnet role component of §3.1. Other visibility components are supplied separately."""
        if len(scope) != self.n_subnets or len(authorization) != self.n_subnets:
            raise ValueError("Expected one scope and authorization bit per subnet")
        return tuple(z3.And(_bool(s), _bool(a)) for s, a in zip(scope, authorization, strict=True))

    @staticmethod
    def c4_non_interference(
        *, visible_a: Sequence[Mask], visible_b: Sequence[Mask],
        state_a: Sequence[Number | Mask], state_b: Sequence[Number | Mask],
        output_a: Sequence[Number | Mask], output_b: Sequence[Number | Mask],
    ) -> z3.BoolRef:
        """Two executions with aligned, flattened fields. Supply a visibility bit per input field."""
        if not (0 < len(visible_a) == len(visible_b) == len(state_a) == len(state_b)
                and 0 < len(output_a) == len(output_b)):
            raise ValueError("Expected aligned nonempty state masks, fields and outputs")
        same_view = []
        for va, vb, a, b in zip(visible_a, visible_b, state_a, state_b, strict=True):
            same_view.extend((_bool(va) == _bool(vb), z3.Implies(_bool(va), _equal(a, b))))
        same_output = [_equal(a, b) for a, b in zip(output_a, output_b, strict=True)]
        return z3.Implies(z3.And(same_view), z3.And(same_output))


def make_contracts(
    dag: CausalDAGSpec, *, max_queue_mb: float, alt_bounds_m: tuple[float, float],
    zero_nlos: list[str], n_subnets: int,
) -> FormalContractSpec:
    if not isinstance(dag, CausalDAGSpec) or type(zero_nlos) is not list:
        raise ValueError("Expected a validated graph and a list of zero-NLoS link names")
    return FormalContractSpec(causal_dag=dag, max_queue_mb=max_queue_mb, alt_bounds_m=alt_bounds_m,
                              zero_nlos=tuple(zero_nlos), n_subnets=n_subnets)
