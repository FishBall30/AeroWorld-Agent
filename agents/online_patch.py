"""Offline quota-rule hot swap. Only receipts, public actions and the active parent enter.

The evolving program is interpreted in an isolated worker on the *entire*
finite quota menu. Deployment reads its rate table. The queue cannot bind
since 0 <= proposed <= d and the nominal ceiling exceeds every d.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from pydantic import Field

from agents.agent4_causal_prober import Action, diagnose
from agents.ast_patcher import replace_function
from agents.audit_schema import AuditDomain, AuditVerdict
from agents.contracts import CONTRACT_IDS
from agents.receipt_models import fit, majority
from agents.records import ROOT, Strict, digest
from agents.rule_expressions import lower
from agents.sandbox import run_rule
from agents.skill_library import SkillLibrary
from agents.z3_verifier import verify

QUOTAS = (6., 6.5, 7.5, 7.)
BOOSTS = (.15, .275, .4, .55, .7, .8, 1., 1.1, 1.2, 1.3, 1.4, 1.5)
SLOPES = (0., .25, .5, .75, 1.)


class DriftCausalSummary(Strict):
    step_t: int = Field(ge=4)
    parent: str = Field(min_length=1)
    cusum_stat: float = Field(gt=3.5)
    recent_mbps: tuple[float, float, float, float]
    quotas: tuple[float, float, float, float]

    @property
    def anchor(self):
        return round(median(self.recent_mbps), 3)


@dataclass(frozen=True)
class Rule:
    identity: str
    comm: str
    rates: tuple[float, ...]
    ceiling: float


@dataclass(frozen=True)
class Revision:
    rule: Rule | None
    record: dict


def _baseline():
    from agents.verification_examples import examples
    modules = examples()["control"]
    modules["step_comm"] = modules["step_comm"].replace(
        "    capacity =", "    proposed = action['d']\n    capacity ="
    ).replace("np.minimum(capacity, action['d'])", "np.minimum(capacity, proposed)")
    if not verify(modules).passed:
        raise ValueError("Unverified baseline")
    return modules


def _run(comm):
    menu = [*QUOTAS, *(6.+u for u in BOOSTS)]
    result = run_rule(comm, "step_comm", [
        {"z":1000.}, {"queue":0., "r":0.},
        {"d":menu, "gamma":15., "los":True, "slice_w":[1.,0.,0.,0.,0.,0.]},
        {"min_gamma":10.**.8, "mcs":8., "bw_mhz":60.}])
    if not result.ok:
        raise ValueError("Isolated transition failed")
    rates, cap = result.value["r"], result.value["capacity"]
    if (not 7.5 <= cap <= 480.
            or any(not 0 <= y <= d for d, y in zip(menu, rates, strict=True))):
        raise ValueError("Infeasible specialization")
    return tuple(rates), cap


def load_parent():
    source = _baseline()["step_comm"]
    rates, cap = _run(source)
    if rates[:4] != QUOTAS:
        raise ValueError("Parent and detector baseline disagree")
    return Rule("slot-" + digest(source), source, rates[:4], cap)


def diagnose_stream(summary, ask):
    """Reuse Agent 4's joint panel interface with simulated candidate responses.

    The twelve rows per model are deterministic design replicates, not
    independent training data. Omit two cells per row as in the Phase 3 API.
    """
    a = summary.anchor
    threshold = a+.24
    catalog = [Action(probe_id=f"probe_{i:02d}", intervention_type="slice_quota_boost",
                      target_node_id=0, target_flow_id=0, target_subnet_id=0,
                      value=u, action_cost=u/1.5) for i,u in enumerate(BOOSTS, 1)]
    history = "".join(str(int(y >= threshold)) for y in summary.recent_mbps)
    slopes = {"hyp-"+digest(["quota", s])[:16]:s for s in SLOPES}
    models = []
    for key, s in slopes.items():
        row = [str(int(a+s*u >= threshold))*3 for u in BOOSTS]
        panel = [[None if j in (i, (i+1)%12) else x for j,x in enumerate(row)] for i in range(12)]
        models.append(fit(key, ["0000"]*12, panel))

    def collect(probe_id):
        return ask(6.+catalog[int(probe_id[-2:])-1].value, threshold)

    return diagnose(models, history, catalog, collect), slopes


def _propose(parent, anchor, slope):
    # Use Agent 2's unit-checked expression lowering. Leave all feasibility
    # and disclosure code intact, including the archived nominal domain.
    source = lower("comm", f"minimum(d, {anchor} + {slope} * (d - 6.0))")
    tree = ast.parse(parent.comm)
    first = tree.body[0].body[0]
    if not isinstance(first, ast.Assign) or ast.unparse(first.targets[0]) != "proposed":
        raise ValueError("Unexpected patch site")
    first.value = ast.parse(source).body[0].body[0].value
    return replace_function(parent.comm, "step_comm", ast.unparse(tree))


def revise(summary: DriftCausalSummary, parent: Rule, ask, path: Path) -> Revision:
    """No switch on ambiguity, unsupported syntax, failed proof or missing publication."""
    summary = DriftCausalSummary.model_validate(summary)
    record = dict(summary=summary.model_dump(mode="json"), attempts=[], status="unsupported")
    if (summary.parent != parent.identity or summary.quotas != (6.,)*4
            or not all(0 <= y <= 6. and abs(y-summary.anchor) <= .025 for y in summary.recent_mbps)):
        return Revision(None, record)
    decision, slopes = diagnose_stream(summary, ask)
    record.update(diagnosis=decision.model_dump(mode="json"), status=decision.status)
    if decision.status != "identified":
        return Revision(None, record)
    winner = slopes[decision.identified_candidate]
    # First synthesize the constant rule from passive estimates. A contradicting
    # measured receipt admits one localized refinement from the identified bank.
    for s in dict.fromkeys([0., winner]):
        trial = dict(slope=s)
        record["attempts"].append(trial)
        try:
            comm = _propose(parent, summary.anchor, s)
            trial["source"] = comm
            rates, cap = _run(comm)
            if not all(math.isclose(y, min(d, summary.anchor+s*(d-6.)), abs_tol=1e-10)
                       for d,y in zip((*QUOTAS, *(6.+x for x in BOOSTS)), rates, strict=True)):
                raise ValueError("Response and program disagree")
            witnesses = [turn.chosen_probe.probe_id for turn in decision.turns
                         if majority(turn.raw) != int(rates[3+int(turn.chosen_probe.probe_id[-2:])]
                                                      >= summary.anchor+.24)]
            if witnesses:
                trial["counterexample"] = witnesses
                continue
            if s != winner or abs(rates[0]-summary.anchor) > .001:
                break
            modules = _baseline() | {"step_comm":comm}
            child = "hot-"+digest(modules)
            proof = verify(modules, candidate_id=child)
            trial["audit"] = proof.model_dump(mode="json")
            if (not proof.passed or proof.source_sha256 != digest(modules)
                    or proof.candidate_id != child or proof.domain != AuditDomain()):
                break
            skills = SkillLibrary.load(path) if path.exists() else SkillLibrary()
            skill = skills.record(layer="comm", code_template=comm, tags=["quota", "single-flow"],
                                  origin_scenario="public-"+digest(record["summary"]),
                                  valid_param_envelope={"d":[6., 7.5], "dt_s":[1,1]},
                                  parent_lineage=[parent.identity], z3_contracts=list(CONTRACT_IDS),
                                  passed=True, repair_rounds=len(record["attempts"])-1)
            if skill.skill_id not in skills.provenance_graph():
                raise ValueError("New skill evicted")
            skills.save(path)
            record.update(status="accepted", child=child, skill=skill.skill_id)
            return Revision(Rule(child, comm, rates[:4], cap), record)
        except (ValueError, ArithmeticError, OSError, RuntimeError) as error:
            trial["rejection"] = type(error).__name__
            break
    record["status"] = "rejected"
    return Revision(None, record)
