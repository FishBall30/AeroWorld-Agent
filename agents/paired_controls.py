"""Exact fixed-panel control for the offline five-class diagnosis experiment.

A block shares one ordered catalog across the five cases, with each case
stopping at its own first unique signature or ten queries. Randomness in the
reference law is over permutations of the catalog. This is conditional on
the fitted deterministic majority codes being correct, on a uniform prior,
and on activation of the policies. It is not a population significance test.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from math import factorial
from random import Random

_POLICIES = ("jsd", "random", "informative_random")
_CASES = tuple(f"B0{i+1}" for i in range(5))
_LIMIT = 10


def _width(codes):
    if (type(codes) not in (list, tuple) or len(codes) != 5
            or any(type(s) is not str or not 1 <= len(s) <= 12 or set(s) - {"0", "1"} for s in codes)
            or len(set(codes)) != 5 or len({len(s) for s in codes}) != 1):
        raise ValueError("Expected five distinct binary codes of common width up to twelve")
    return len(codes[0])


def panel_distribution(codes, limit=_LIMIT):
    """Joint counts (correct cases, total probes) under all catalog permutations.

    At subset S, every case still ambiguous on S pays for the next column.
    Testing any j outside S leaves state S union {j}. Already resolved cases
    remain unique under any extension. At termination, all orders of the
    untested suffix have the same outcome. Counts are integers, including
    when columns have identical effects but different catalog identifiers.
    """
    width = _width(codes)
    if type(limit) is not int or not 0 <= limit <= _LIMIT:
        raise ValueError("Invalid budget")
    bits = [int(row[::-1], 2) for row in codes]
    differences = [[x ^ y for y in bits if x != y] for x in bits]

    @lru_cache(maxsize=None)
    def solve(mask):
        used = mask.bit_count()
        unresolved = sum(any(mask & diff == 0 for diff in row) for row in differences)
        if not unresolved or used >= limit:
            return {(5-unresolved, 0): factorial(width-used)}
        result = Counter()
        for j in range(width):
            if not mask & (1 << j):
                for (correct, probes), n in solve(mask | (1 << j)).items():
                    result[correct, probes+unresolved] += n
        return result

    counts = dict(solve(0))
    solve.cache_clear()
    if sum(counts.values()) != factorial(width):
        raise ArithmeticError("Lost permutation mass")
    return counts


def _matching_counts(dist, repeats, correct, probes):
    """Convolve independent whole blocks, keeping the joint event inclusive of ties."""
    min_probes = min(q for _, q in dist)
    max_correct = max(c for c, _ in dist)
    state = {(0, 0): 1}
    for remaining in reversed(range(repeats)):
        next_state = Counter()
        for (c, q), ways in state.items():
            for (k, n), count in dist.items():
                if c+k+max_correct*remaining >= correct and q+n+min_probes*remaining <= probes:
                    next_state[c+k, q+n] += ways*count
        state = next_state
    return sum(state.values())


def _replay(codes, i, draw, informative):
    """Check the observed random streams separately from the ideal uniform law."""
    rng = Random(draw)
    live = list(range(5))
    available = list(range(12))
    for t in range(1, _LIMIT+1):
        pool = available
        if informative:
            pool = [j for j in available if len({codes[r][j] for r in live}) > 1]
        selected = rng.choice(pool)
        available.remove(selected)
        live = [r for r in live if codes[r][selected] == codes[i][selected]]
        if len(live) == 1:
            return t, True, "identified"
    return _LIMIT, False, "budget"


def _index(scores, draws):
    if (type(draws) is not dict or not draws
            or any(type(x) is not int or x < 0 for x in (*draws, *draws.values()))
            or len(set(draws.values())) != len(draws)):
        raise ValueError("Use one distinct policy draw per simulator seed")
    if type(scores) is not list:
        raise ValueError("Expected a list of score records")
    by_key = {}
    for row in scores:
        if type(row) is not dict or type(row.get("policy")) is not str:
            raise ValueError("Missing policy")
        name = row["policy"]
        if name not in _POLICIES:
            continue
        seed, case = row.get("seed"), row.get("case")
        ok, identified = row.get("correct"), row.get("identified")
        q, cost, reason = row.get("probes"), row.get("cost"), row.get("status")
        if (type(seed) is not int or seed not in draws or type(case) is not str or case not in _CASES
                or type(q) is not int or not 0 <= q <= _LIMIT
                or type(cost) not in (int, float) or not 0 <= cost <= q
                or type(ok) is not bool or type(identified) is not bool or type(reason) is not str
                or reason not in ("identified", "budget", "poor_fit", "no_disagreement",
                                  "observation_error", "unsupported")
                or identified != (reason == "identified") or (ok and not identified)
                or (reason == "budget" and q != _LIMIT) or (reason == "poor_fit" and q)
                or (not q and reason in ("identified", "observation_error", "unsupported"))):
            raise ValueError("Invalid trial record")
        key = (seed, name, case)
        if key in by_key:
            raise ValueError("Duplicate trial in comparison")
        by_key[key] = (q, ok, reason)
    if len(by_key) != 5*len(_POLICIES)*len(draws):
        raise ValueError("Incomplete policy, case or seed grid")
    return by_key


def _reference(codes, repeats, correct, probes):
    counts = panel_distribution(codes)
    total = sum(counts.values())
    hits = sum(c*n for (c, _), n in counts.items())
    calls = sum(q*n for (_, q), n in counts.items())
    # A single random block vs the measured five-case average, without rounding.
    matched = sum(n for (c, q), n in counts.items()
                  if c*repeats >= correct and q*repeats <= probes)
    joint = Fraction(_matching_counts(counts, repeats, correct, probes), total**repeats)
    return dict(
        random=dict(accuracy=hits/(5*total), mean_probes=calls/(5*total)),
        informative_random=dict(accuracy=1., mean_probes=14/5),
        permutations=total, block_matching_permutations=matched, block_match_probability=matched/total,
        repeated_match_probability=float(joint), repeated_match_fraction=str(joint),
        joint_counts=[dict(correct=c, probes=q, permutations=n) for (c, q), n in sorted(counts.items())],
    )


def compare(codes, scores, *, draws):
    """Compare matched style records, using the 12-column singleton panel.

    Each nonconstant column isolates exactly one case. Every informative
    query resolves one case until the last split resolves two, for a fixed
    1+2+3+4+4 = 14 calls across the five cases. The informative control
    filters by the full pool. Every nonconstant split clears 0.01 bit under
    the deterministic, equally weighted model. The full catalog control is
    the primary comparison. Its single-block joint match threshold is 1/20.
    A distinct initial draw per block supports replay, not an assertion of
    independence of the empirical cases or of pseudorandom number streams.
    """
    if _width(codes) != 12 or any(column.count("1") in (2, 3) for column in zip(*codes, strict=True)):
        raise ValueError("Expected a 12-column singleton-split panel")
    index = _index(scores, draws)
    repeats = len(draws)
    observed, blocks = {}, []
    mismatches = {name: 0 for name in _POLICIES[1:]}
    for seed, draw in sorted(draws.items()):
        block = dict(seed=seed, draw=draw)
        for name in _POLICIES:
            cases = [index[seed, name, case] for case in _CASES]
            if name in mismatches:
                mismatches[name] += sum(row != _replay(codes, i, draw, name == "informative_random")
                                        for i, row in enumerate(cases))
            block[name] = dict(correct=sum(c for _, c, _ in cases), probes=sum(q for q, _, _ in cases))
        blocks.append(block)
    trials = 5*repeats
    for name in _POLICIES:
        correct = sum(block[name]["correct"] for block in blocks)
        probes = sum(block[name]["probes"] for block in blocks)
        observed[name] = dict(trials=trials, correct=correct, probes=probes,
                              accuracy=correct/trials, mean_probes=probes/trials)

    active = observed["jsd"]
    exact = _reference(codes, repeats, active["correct"], active["probes"])
    gaps = {}
    for kind, source in (("observed", observed), ("exact", exact)):
        for name in _POLICIES[1:]:
            gaps[f"{kind}_{name}"] = dict(accuracy_gain=active["accuracy"]-source[name]["accuracy"],
                                          mean_probes_saved=source[name]["mean_probes"]-active["mean_probes"])
    targets = active["correct"]*10 >= 9*trials and active["probes"] <= 8*trials
    consistent = not any(mismatches.values())
    wins = (targets and consistent
            and active["correct"] >= observed["random"]["correct"]
            and active["probes"] < observed["random"]["probes"]
            and active["accuracy"] > exact["random"]["accuracy"]
            and active["mean_probes"] < exact["random"]["mean_probes"]
            and 20*exact["block_matching_permutations"] <= exact["permutations"])
    tie = (active["correct"] == observed["informative_random"]["correct"]
           and active["probes"] == observed["informative_random"]["probes"])
    return dict(scope="Fixed deterministic codes, uniform catalog orders, independent ideal blocks only",
                observed=observed, blocks=blocks, gaps=gaps, exact=exact,
                control_mismatches=mismatches, controls_match_codes=consistent,
                numeric_targets_met=targets, beats_uniform=wins, ties_informative=tie)
