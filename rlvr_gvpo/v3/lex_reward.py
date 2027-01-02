"""§3.4.1 formal gate and a global cross-class inversion count."""
from __future__ import annotations

from bisect import bisect_left
import math


def reward(dsl, z3, non_leak, nrmse20, worst, length):
    """length is completion tokens divided by budget. Missing errors never earn credit."""
    if any(type(x) not in (int, float, bool) or not 0 <= x <= 1
           for x in (dsl, z3, non_leak, length)):
        raise ValueError("Invalid bounded component")
    if any(x is not None and (type(x) not in (int, float) or not math.isfinite(x) or x < 0)
           for x in (nrmse20, worst)):
        raise ValueError("Invalid rollout error")
    proof = dsl == z3 == non_leak == 1
    fidelity, robustness = (0. if x is None else math.exp(-x) for x in (nrmse20, worst))
    total = (.50 + .30*fidelity + .15*robustness + .05*(1-length) if proof else
             min(.30, -1. + .45*dsl + .45*z3 + .40*non_leak))
    return dict(r_dsl=dsl, r_z3=z3, r_non_leak=non_leak, r_fidelity=fidelity,
                r_redteam=robustness, r_len=length, r_total=total)


def scan(rows):
    """Compare every proof/failure pair, treating ties as ordering failures."""
    failures, proofs = [], []
    for item in rows:
        value = item["reward"]
        ok = value["r_dsl"] == value["r_z3"] == value["r_non_leak"] == 1
        score = value["r_total"]
        if ok != item["proof"] or not math.isfinite(score):
            raise ValueError("Proof or reward evidence mismatch")
        (proofs if ok else failures).append(score)
    failures.sort()
    inversions = sum(len(failures) - bisect_left(failures, score) for score in proofs)
    return dict(candidates=len(failures)+len(proofs), proved=len(proofs),
                cross_pairs=len(failures)*len(proofs), inversions=inversions,
                ranges_ok=all(-1 <= x <= .30 for x in failures) and all(.50 <= x <= 1 for x in proofs))
