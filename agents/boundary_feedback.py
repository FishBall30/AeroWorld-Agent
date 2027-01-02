"""Narrow bridge from the two pilot discrepancies to a single Agent 2 edit."""
from __future__ import annotations

from typing import Literal

from pydantic import Field

from agents.agent2_synthesizer import WorldModelBundle
from agents.records import Strict, digest
from agents.redteam_fuzzer import BUDGET, Point, bind, check_panel, ranking


class RedTeamCounterexample(Strict):
    index: int = Field(ge=1,lt=BUDGET)
    point: Point
    channel: Literal["r","o","z","p"]
    step: int = Field(ge=1,le=20)
    direction: Literal["high","low"]
    max_rel_err: float = Field(gt=0)
    row_sha256: str = Field(pattern="^[0-9a-f]{64}$")


class Feedback(Strict):
    kind: Literal["agent3b"] = "agent3b"
    candidate_id: str
    source_sha256: str
    cases: list[RedTeamCounterexample] = Field(min_length=2,max_length=2)
    feedback: str = Field(min_length=1,max_length=512)


def diagnose(parent, rows):
    """The local evidence retains parameters. Only the fixed-vocabulary text leaves this layer."""
    parent = bind(parent,"A01")
    if len(rows)!=BUDGET or any(r["candidate_id"]!=parent.candidate_id or r["case"]!="A01"
                               or type(r["index"]) is not int or r["index"]!=i
                               or type(r["seed"]) is not int or r["seed"]!=42 for i,r in enumerate(rows)):
        raise ValueError("Wrong pilot trial roster")
    check_panel([r["point"] for r in rows])
    cases = []
    for i in ranking(rows)[:2]:
        row = rows[i]
        m = row["metrics"]
        p = m["peak"]
        if (m["max_rel_err"] != abs(p["prediction"]-p["reference"])/p["denominator"]
                or m["max_rel_err"] != m["channels"][p["channel"]]["max_rel_err"]):
            raise ValueError("Inconsistent peak")
        cases.append(RedTeamCounterexample(index=i,point=Point.model_validate(row["point"]),
                     channel=p["channel"],step=p["step"],max_rel_err=m["max_rel_err"],
                     direction="high" if p["prediction"]>p["reference"] else "low",row_sha256=digest(row)))
    if any(x.channel!="r" for x in cases):
        raise ValueError("This experiment only supports two rate diagnostics")
    feedback = ("Two synthetic rollout checks. " +
                " ".join(f"Check {i}: rate too {x.direction} at step {x.step}."
                         for i,x in enumerate(cases,1)) +
                " Revise the comm expression for stable service estimates over repeated updates.")
    return Feedback(candidate_id=parent.candidate_id,source_sha256=digest(parent.modules),
                    cases=cases,feedback=feedback)


def revise(synth,meta,parent,rows):
    msg = diagnose(parent,rows)
    if parent.provenance.origin_scenario != meta.scenario_id:
        raise ValueError("Feedback does not match public model")
    child = synth.mutate(meta,parent.model_copy(deep=True),layer="comm",feedback=msg.feedback)
    child = WorldModelBundle.model_validate(child)
    changed = [key for key,value in child.modules.items() if parent.modules[key]!=value]
    if changed!=["step_comm"] or child.parent_ids!=[parent.candidate_id]:
        raise ValueError("Expected a single local communication edit")
    return bind(child,"A01")
