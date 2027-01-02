"""Typed Agent 2 descendants and Agent 3 admission for the experiment."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from pydantic import Field, model_validator

from agents.agent2_synthesizer import WorldModelBundle
from agents.audit_schema import AuditDomain, AuditVerdict
from agents.phase3_transition import extend
from agents.records import Strict, digest
from agents.ssib import Measurements, WIDTHS, joint, pack, proxy
from truth_bench import AeroNetTruthEnv
from truth_bench.truth_perceptor import serialize_observation

ETAS = (1., .30, .20, .15)
SEEDS = (42, 1024, 2026)
NODES = (0, 8, 16, 24)
CASES = tuple(f"A0{i}" for i in range(1, 6))


class Descendant(Strict):
    kind: Literal["agent2_slot"] = "agent2_slot"
    candidate_id: str
    parent: str
    origin: str
    domain: AuditDomain
    modules: dict[str, str]
    widths: tuple[int, ...] = WIDTHS
    parent_fitness: float = Field(ge=0., le=1.)

    @model_validator(mode="after")
    def validate_id(self):
        payload = self.model_dump(mode="json", exclude={"candidate_id", "kind"})
        if (self.widths != WIDTHS or self.domain.profile != "slot"
                or self.candidate_id != "slot-" + digest(payload)):
            raise ValueError("Invalid descendant identity")
        return self


@dataclass(frozen=True)
class Entry:
    parent: str
    modules: dict[str, str]
    domain: AuditDomain
    verdict: AuditVerdict | None
    parent_fitness: float


def offspring(bundle, meta, elite, eta):
    """Versioned specialization of a real archived Agent 2 program, never re-label the parent."""
    b = WorldModelBundle.model_validate(bundle)
    if (elite.modules != b.modules or elite.candidate_id != b.candidate_id
            or meta.scenario_id != b.provenance.origin_scenario):
        raise ValueError("Bundle/elite provenance mismatch")
    domain = AuditDomain(n_subnets=meta.formal_contracts.n_subnets, eta=eta)
    modules = extend(b.modules, eta=eta)
    body = dict(parent=b.candidate_id, origin=meta.scenario_id, domain=domain, modules=modules,
                widths=WIDTHS, parent_fitness=elite.fitness)
    return Descendant(candidate_id="slot-"+digest(body | dict(domain=domain.model_dump())), **body)


def select(pool, train, held):
    """Use only development measurements to choose, then look up reporting results."""
    order = [str(w) for w in WIDTHS]
    if set(train) != set(order) or set(held) != set(order):
        raise ValueError("Incomplete compression panel")
    if len({row.parent for row in pool}) != len(pool) or len({row.domain for row in pool}) != 1:
        raise ValueError("Duplicate candidates or mixed domains")
    ranking = []
    for row in pool:
        for width in WIDTHS:
            utility = train[str(width)]["ssib"]
            score = joint(row.modules, row.domain, row.verdict, row.parent_fitness, utility)
            ranking.append(dict(parent=row.parent, width=width, parent_fitness=row.parent_fitness,
                                ssib=utility, joint=score))
    winner = max(ranking, key=lambda r: r["joint"])
    if winner["joint"] == -1.:
        raise ValueError("No admissible compression program")
    return dict(**winner, ranking=ranking, held=held[str(winner["width"])])


def _encode(obs):
    count = len(serialize_observation(obs))
    if count != obs.serialized_bytes or count <= 0:
        raise ValueError("Inconsistent serialized payload")
    return count


def messages(cfg, seed, eta):
    """Replay the reference scheduler. Neither the proxy nor the encoder changes its actions."""
    case = cfg["scenario_id"][:3]
    if case not in CASES or seed not in SEEDS or eta not in ETAS:
        raise ValueError("Outside the fixed A panel")
    env = AeroNetTruthEnv(cfg | dict(bw_scale_nominal=eta, bw_scale_ood=eta))
    env.reset(seed=seed)
    for t in range(1, 51):
        state, metrics = env.step()
        if state.step_t != t or state.bw_scale != eta or metrics.cvr_violations != 0:
            raise ValueError("Invalid reference slot")
        for i in NODES:
            obs = env.get_local_obs(i)
            if obs.node_id != i or obs.step_t != t:
                raise ValueError("Misaligned public observation")
            full, route = _encode(obs), proxy(obs)
            results = []
            for width in WIDTHS[1:]:
                packet = pack(obs, width)
                selected = proxy(packet)
                results.append([_encode(packet), selected, packet.aoi_map.get(selected)])
            yield [seed, case, t, i, full, route, results, float(metrics.msr_all)]


def reduce_rows(rows, eta):
    seen = set()
    reference = {}
    data = {w: Measurements() for w in WIDTHS}
    service = []
    for seed, case, t, node, full, route, packets, msr in rows:
        key = seed, case, t, node
        if (key in seen or len(packets) != len(WIDTHS)-1 or type(msr) is not float or not 0 <= msr <= 1
                or any(type(x) is not int for x in (seed, t, node))
                or reference.setdefault(key[:3], msr) != msr):
            raise ValueError("Invalid or repeated observation")
        seen.add(key)
        service.append(msr)
        data[0].add(route, route, full, full, None)
        for width, (length, choice, age) in zip(WIDTHS[1:], packets, strict=True):
            if (route is None) != (choice is None):
                raise ValueError("Report invented or lost all outgoing neighbors")
            data[width].add(route, choice, full, length, age)
    result = {}
    for w, measurements in data.items():
        summary = measurements.finish(eta)
        valid = summary["messages"]-summary["empty"]
        summary["nonempty_agreement"] = (valid-summary["changed"])/valid if valid else None
        summary["reference_msr"] = math.fsum(service)/len(service)
        if w == 0:
            # Reference age is not needed for the decision agreement calculation.
            summary.pop("without_age")
            summary.pop("mean_age_s")
        result[str(w)] = summary
    return result


def summarize(rows, eta, pool):
    expected = [(s, c, t, i) for s in SEEDS for c in CASES for t in range(1, 51) for i in NODES]
    if [tuple(row[:4]) for row in rows] != expected:
        raise ValueError("Missing or misordered A panel")
    train = reduce_rows([r for r in rows if r[0] == SEEDS[0]], eta)
    held = reduce_rows([r for r in rows if r[0] != SEEDS[0]], eta)
    decision = select(pool, train, held)
    detail = {f"{s}/{c}": reduce_rows([r for r in rows if r[:2] == [s, c]], eta)
              for s in SEEDS for c in CASES}
    return dict(eta=eta, train=train, held=held, decision=decision, by_seed_case=detail)
