"""Disjoint LinUCB. One synchronous request per decision, selected feedback only.

Tier 0 and 1 are the local final adapters. Tier 2 is optional and requires
an explicitly admitted cloud backend outside this selection policy.
"""
from dataclasses import dataclass
import math

import numpy as np

BUDGET = 40*(1024+768)
LAMBDAS = (0.,.05,.15,.3,.6)
MODEL = ("3b","7b","cloud")


def _valid(x):
    return type(x) in (float,int) and 0 <= x < math.inf


@dataclass(frozen=True, slots=True)
class Context:
    """Information available before generating a candidate."""
    skill_hit: bool
    functions: int
    depth: int
    constraints: int
    channel: bool
    failures: int
    remaining_tokens: int
    subnet_nodes: int

    def __post_init__(self):
        bounds=((self.functions,1,4),(self.depth,0,2),(self.constraints,0,4),
                (self.failures,0,40),(self.remaining_tokens,0,BUDGET),(self.subnet_nodes,1,128))
        if (type(self.skill_hit) is not bool or type(self.channel) is not bool or
                any(type(i) is not int or not low<=i<=high for i,low,high in bounds)):
            raise ValueError("Invalid public context")

    def vector(self):
        return (float(self.skill_hit),self.functions/4,self.depth/2,self.constraints/4,
                float(self.channel),self.failures/40,self.remaining_tokens/BUDGET,self.subnet_nodes/128)


def utility(passed,cost_usd,latency_ms,lambda_c):
    if (type(passed) is not bool or not all(map(_valid,(cost_usd,latency_ms,lambda_c)))
            or latency_ms==0):
        raise ValueError("Invalid feedback or cost coefficient")
    value=float(passed)-lambda_c*(cost_usd/.01)-.05*(latency_ms/1000.)
    if not math.isfinite(value):
        raise ValueError("Nonfinite utility")
    return value


@dataclass(frozen=True)
class Decision:
    tier: int
    scores: dict[int,float]


class LinUCB:
    """Ridge regularization and exploration coefficient both equal one."""
    def __init__(self,lambda_c):
        if not _valid(lambda_c):
            raise ValueError("Invalid cost penalty")
        self.lambda_c=lambda_c
        self._arms=[(np.eye(8),np.zeros(8)) for _ in MODEL]
        self._pending=None

    def choose(self,context: Context,available: tuple[int,...]) -> Decision:
        if self._pending is not None:
            raise RuntimeError("Feedback outstanding")
        if (not isinstance(context,Context) or type(available) is not tuple or not available or
                any(type(a) is not int or a not in range(len(MODEL)) for a in available)
                or len(set(available))!=len(available)):
            raise ValueError("Expected public context and unique eligible tiers")
        if not context.remaining_tokens:
            raise ValueError("Token budget exhausted")
        x=np.array(context.vector(),dtype=np.float64)
        scores={}
        for arm in sorted(available):
            a,b=self._arms[arm]
            v=np.linalg.solve(a,x)
            score=float(v@b)+math.sqrt(float(x@v))
            if not math.isfinite(score):
                raise ArithmeticError("Invalid LinUCB score")
            scores[arm]=score
        tier=max(scores,key=scores.get)
        self._pending=(tier,x)
        return Decision(tier,scores)

    def update(self,tier,passed,cost_usd,latency_ms):
        if self._pending is None:
            raise RuntimeError("No decision awaiting feedback")
        selected,x=self._pending
        if type(tier) is not int or tier!=selected or (tier<2 and cost_usd!=0):
            raise ValueError("Feedback does not match selected tier or local charge")
        reward=utility(passed,cost_usd,latency_ms,self.lambda_c)
        a,b=self._arms[tier]
        self._arms[tier]=(a+np.outer(x,x),b+reward*x)
        self._pending=None
        return reward
