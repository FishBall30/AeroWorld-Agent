"""Paired 40-task development comparison for one model scale at a time.

The deterministic first-choice outcomes are the two binary endpoints.
Probabilities for one stochastic draw and adversarial errors are separate.
Only the two overall 3B endpoints are primary under the protocol.
The same computations on another scale or family are exploratory. Shared
templates can violate independence between pairs.
"""
from __future__ import annotations

import math
import statistics
import sys

_FAMILIES = ("synthesis", "perception", "cti", "drift")
_OUTCOMES = ("passed", "proof")
_ARMS = ("base", "tuned")


def _number(x):
    return type(x) in (int, float) and 0 <= x <= sys.float_info.max


def _valid(record):
    return (type(record) is dict
            and record.keys() == {"passed", "proof", "p_pass", "p_proof", "worst"}
            and all(type(record[key]) is bool for key in _OUTCOMES)
            and (not record["passed"] or record["proof"])
            and all(_number(record[k]) for k in ("p_pass", "p_proof", "worst"))
            and record["p_pass"] <= record["p_proof"] <= 1.)


def _validate(rows):
    if type(rows) is not list or len(rows) != 40:
        raise ValueError("Expected 40 paired validation tasks")
    seen = set()
    for row in rows:
        if type(row) is not dict or row.keys() != {"index", "family", "base", "tuned"}:
            raise ValueError("Unexpected comparison schema")
        index = row["index"]
        if (type(index) is not int or not 360 <= index < 400 or index in seen
                or type(row["family"]) is not str
                or row["family"] != _FAMILIES[(index - 360) // 10]):
            raise ValueError("Validation task identity or family mismatch")
        if not all(_valid(row[arm]) for arm in _ARMS):
            raise ValueError("Invalid paired measurement")
        seen.add(index)


def _mcnemar(b, c):
    # Conditional on the number of discordances, X ~ Binomial(b+c, .5).
    # Double the smaller tail, including the observed point. Ties give p=1.
    n = b+c
    tail = sum(math.comb(n, j) for j in range(min(b,c)+1))
    return min(1., (2*tail)/(1 << n))


def _paired(rows, key):
    n = len(rows)
    base = sum(r["base"][key] for r in rows)
    tuned = sum(r["tuned"][key] for r in rows)
    both = sum(r["base"][key] and r["tuned"][key] for r in rows)
    b, c = base-both, tuned-both
    delta = tuned-base
    return dict(base=base, tuned=tuned, base_rate=base/n, tuned_rate=tuned/n,
                both=both, neither=n-both-b-c, base_only=b, tuned_only=c,
                delta_pp=100*delta/n, relative_pct=100*delta/base if base else None,
                p_exact=_mcnemar(b,c), gain_ge_20pp=5*delta >= n,
                relative_ge_20pct=5*delta >= base if base else None)


def _summary(rows):
    n = len(rows)
    result = dict(n=n, worst={})
    for key in _OUTCOMES:
        result[key] = _paired(rows, key)
    for key in ("p_pass", "p_proof"):
        avgs = {arm:math.fsum(row[arm][key] for row in rows)/n for arm in _ARMS}
        result[key] = dict(**avgs, delta_pp=100*(avgs["tuned"]-avgs["base"]))
    for arm in _ARMS:
        values = [r[arm]["worst"] for r in rows]
        result["worst"][arm+"_mean"] = float(statistics.mean(values))
        result["worst"][arm+"_max"] = max(values)
    return result


def aggregate(rows: list[dict]) -> dict:
    """Validate the exact held-out set, retaining both directions of disagreement."""
    _validate(rows)
    overall = _summary(rows)
    # Holm for the two prespecified endpoints, retaining the original key names.
    ordered = sorted((overall[key] for key in _OUTCOMES), key=lambda x:x["p_exact"])
    adjusted = 0.
    for rank, endpoint in enumerate(ordered):
        adjusted = min(1., max(adjusted, (len(ordered)-rank)*endpoint["p_exact"]))
        endpoint.update(p_holm=adjusted,
                        improved_holm_05=adjusted <= .05 and endpoint["delta_pp"] > 0.)
    return dict(scope="paired_validation", gate4_accepted=False, overall=overall,
                by_family={f:_summary([r for r in rows if r["family"] == f]) for f in _FAMILIES})
