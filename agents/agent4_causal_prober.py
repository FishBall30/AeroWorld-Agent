"""Sequential diagnosis from receipts. No simulator, truth label or evaluation file access.

The public catalog fixes the column order. A top-K working group proposes
observations. Every surviving hypothesis participates in inference, including
hypotheses outside that group. Costs are dimensionless design choices.
"""
from __future__ import annotations

import math
import random
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from agents.probe_information import condition, entropy, information
from agents.receipt_models import ReceiptModel, majority
from agents.records import Strict

Probability = Annotated[float, Field(ge=0., le=1.)]
Weights = dict[str, Probability]


class Settings(Strict):
    policy: Literal["jsd", "random", "informative_random", "passive"] = "jsd"
    k: int = Field(default=4, ge=3, le=4)
    draw: int = Field(default=0, ge=0)
    limit: int = Field(default=10, ge=0, le=10)
    penalty: float = Field(default=.05, ge=0., le=1.)
    fit_threshold: Probability = .05
    min_jsd: Probability = .01


class Action(Strict):
    probe_id: str = Field(pattern=r"^probe_[0-9]{2}$")
    intervention_type: Literal["alt_delta_m","slice_quota_boost","freq_hop_band","direct_path"]
    target_node_id: int = Field(ge=0)
    target_flow_id: int = Field(ge=-1)
    target_subnet_id: int = Field(ge=-1)
    value: float
    action_cost: Probability


class InterventionSpec(Action):
    expected_jsd_bits: Probability


class Turn(Strict):
    competing_candidates: list[str] = Field(min_length=2,max_length=4)
    chosen_probe: InterventionSpec
    full_jsd_bits: Probability
    pairwise_bits: list[list[Probability]]
    # Vectors in catalog order. Unavailable actions have already been observed.
    working_jsd: list[Probability]
    population_jsd: list[Probability]
    predictive_success: dict[str, list[Probability]]
    remaining_rows: dict[str,int]
    posterior_before: Weights
    entropy_before: float = Field(ge=0.)
    raw: str | None = None
    likelihoods: Weights | None = None
    posterior_weights_after: Weights | None = None

    @model_validator(mode="after")
    def consistent(self):
        ids = self.posterior_before.keys()
        work = self.competing_candidates
        j = int(self.chosen_probe.probe_id[-2:])-1
        if (len(ids)!=5 or not 0<=j<12 or len(set(work))!=len(work) or not set(work)<=ids
                or set(self.remaining_rows)!=ids or set(self.predictive_success)!=ids
                or any(len(v)!=12 for v in [self.working_jsd,self.population_jsd,*self.predictive_success.values()])
                or self.full_jsd_bits!=self.population_jsd[j]
                or self.chosen_probe.expected_jsd_bits!=self.working_jsd[j]
                or len(self.pairwise_bits)!=len(work) or any(len(r)!=len(work) for r in self.pairwise_bits)
                or not math.isclose(self.entropy_before,entropy(list(self.posterior_before.values())),abs_tol=1e-12)):
            raise ValueError("Misaligned action or hypothesis records")
        if self.raw is None:
            if self.likelihoods is not None or self.posterior_weights_after is not None:
                raise ValueError("No update without a receipt")
            return self
        bit = majority(self.raw)
        likelihoods = {key:(v[j] if bit else 1.-v[j]) for key,v in self.predictive_success.items()}
        if self.likelihoods!=likelihoods:
            raise ValueError("Inconsistent likelihood")
        if any(self.posterior_before[key]*likelihoods[key] for key in ids):
            updated = condition(list(self.posterior_before.values()),[likelihoods[key] for key in ids])
            if dict(zip(ids,updated,strict=True))!=self.posterior_weights_after:
                raise ValueError("Posterior differs from Bayes update")
        elif self.posterior_weights_after is not None:
            raise ValueError("No posterior for an unsupported outcome")
        return self


class Diagnosis(Strict):
    settings: Settings
    history: str = Field(pattern=r"^[01]{4}$")
    history_errors: Weights
    status: Literal["identified","poor_fit","no_disagreement","passive","budget",
                    "unsupported","observation_error"]
    turns: list[Turn]
    calls: int = Field(ge=0,le=10)
    cost: float = Field(ge=0.,le=10.)
    posterior_weights_after: Weights | None
    identified_candidate: str | None

    @model_validator(mode="after")
    def consistent(self):
        ids = self.history_errors.keys()
        if (len(ids)!=5 or self.calls!=len(self.turns) or self.calls>self.settings.limit
                or self.cost!=math.fsum(t.chosen_probe.action_cost for t in self.turns)
                or len({t.chosen_probe.probe_id for t in self.turns})!=self.calls):
            raise ValueError("Inconsistent trial accounting")
        prior = dict.fromkeys(ids,.2)
        for t in self.turns:
            if prior!=t.posterior_before or len(t.competing_candidates)>self.settings.k:
                raise ValueError("Discontinuous history")
            prior=t.posterior_weights_after
        winner = None if prior is None else next((k for k,v in prior.items() if v==1.),None)
        invalid = prior is None
        if (prior!=self.posterior_weights_after or winner!=self.identified_candidate
                or (winner is not None)!=(self.status=="identified")
                or invalid!=(self.status in ("unsupported","observation_error"))
                or invalid and (self.turns[-1].raw is None)!=(self.status=="observation_error")
                or self.status=="budget" and self.calls!=self.settings.limit
                or self.status in ("passive","poor_fit") and self.calls):
            raise ValueError("Inconsistent identification or stopping reason")
        return self


class Forecasts:
    """Condition a joint empirical response table on the entire observed prefix."""
    def __init__(self, models):
        # Axes: candidate, matched calibration row, public action, future slot.
        paths=np.array([[[[int(b) for b in triple] for triple in row]
                        for row in model.paths] for model in models],dtype=np.int8)
        self.bits=paths.sum(axis=-1)>=2
        self.live=np.ones(paths.shape[:2],dtype=bool)

    def sizes(self):
        return self.live.sum(axis=1).tolist()

    def probabilities(self):
        counts=(self.bits & self.live[:,:,None]).sum(axis=1)
        # A zero placeholder in an eliminated row always has posterior mass zero.
        return (counts/np.maximum(1,self.live.sum(axis=1))[:,None]).tolist()

    def observe(self,index,bit):
        self.live &= self.bits[:,:,index]==bit


def diagnose(models, history, catalog, ask, settings=Settings()):
    """Query only the chosen ID. The evaluator maps a final opaque ID to a class."""
    settings=Settings.model_validate(settings)
    bank=sorted((ReceiptModel.model_validate(m) for m in models),key=lambda m:m.candidate_id)
    names=[m.candidate_id for m in bank]
    actions=[Action.model_validate(x) for x in catalog]
    if (len(bank)!=5 or len(set(names))!=5 or len(actions)!=12
            or [a.probe_id for a in actions]!=[f"probe_{i:02d}" for i in range(1,13)]):
        raise ValueError("Expected five anonymous models and the fixed 12-column order")
    errors={m.candidate_id:m.history_error(history) for m in bank}
    rng=random.Random(settings.draw)
    turns=[]
    unused=list(range(len(actions)))
    table=Forecasts(bank)
    weights=[.2]*5

    def finish(reason, winner=None):
        return Diagnosis(settings=settings,history=history,history_errors=errors,status=reason,
                         turns=turns,calls=len(turns),cost=math.fsum(t.chosen_probe.action_cost for t in turns),
                         posterior_weights_after=None if weights is None else dict(zip(names,weights,strict=True)),
                         identified_candidate=winner)

    if max(errors.values())>=settings.fit_threshold:
        return finish("poor_fit")
    if settings.policy=="passive":
        return finish("passive")
    while True:
        live=[i for i,w in enumerate(weights) if w>0.]
        if len(live)==1:
            return finish("identified",names[live[0]])
        if len(turns)>=settings.limit:
            return finish("budget")
        work=sorted(live,key=lambda i:(-weights[i],bank[i].cv_loss,names[i]))[:settings.k]
        probabilities=table.probabilities()
        mass=math.fsum(weights[i] for i in work)
        proposal=information([probabilities[i] for i in work],[weights[i]/mass for i in work])
        full=information(probabilities,weights)["jsd"]
        gains=proposal["jsd"]
        if (not turns and max(gains[j] for j in unused)<=settings.min_jsd
                or max(full[j] for j in unused)<=settings.min_jsd):
            return finish("no_disagreement")
        if settings.policy=="jsd":
            pool=[j for j in unused if gains[j]>settings.min_jsd]
            if not pool:
                return finish("no_disagreement")
            selected=max(pool,key=lambda j:gains[j]-settings.penalty*actions[j].action_cost)
        else:
            pool=unused if settings.policy=="random" else [j for j in unused if full[j]>settings.min_jsd]
            selected=rng.choice(pool)
        unused.remove(selected)
        action=actions[selected]
        evidence=dict(competing_candidates=[names[i] for i in work],
                      chosen_probe=InterventionSpec(**action.model_dump(),expected_jsd_bits=gains[selected]),
                      full_jsd_bits=full[selected],pairwise_bits=proposal["pairwise"][selected],
                      working_jsd=gains,population_jsd=full,predictive_success=dict(zip(names,probabilities)),
                      remaining_rows=dict(zip(names,table.sizes())),posterior_before=dict(zip(names,weights)),
                      entropy_before=entropy(weights))
        try:
            raw=ask(action.probe_id)
            bit=majority(raw)
        except Exception:
            turns.append(Turn(**evidence))
            weights=None
            return finish("observation_error")
        likelihood=[v[selected] if bit else 1.-v[selected] for v in probabilities]
        evidence.update(raw=raw,likelihoods=dict(zip(names,likelihood)))
        if not any(w*p for w,p in zip(weights,likelihood,strict=True)):
            turns.append(Turn(**evidence))
            weights=None
            return finish("unsupported")
        weights=condition(weights,likelihood)
        table.observe(selected,bit)
        turns.append(Turn(**evidence,posterior_weights_after=dict(zip(names,weights))))
