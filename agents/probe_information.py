"""Information in binary observations and exact finite random-policy controls.

This module consumes distributions or binary predictions only. It has no
access to the episode being diagnosed, environment data or evaluator labels.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import math

import numpy as np


def _probabilities(values, rank):
    """Reject mixed Boolean lists before NumPy can silently promote them."""
    if type(values) is np.ndarray:
        if (values.ndim != rank or values.dtype.kind not in "iuf" or values.dtype.itemsize > 8
                or not values.size or not np.isfinite(values).all()
                or values.min() < 0. or values.max() > 1.):
            raise ValueError("Invalid numeric probability array")
        return values.astype(float, copy=False).tolist()
    if type(values) is not list or not values:
        raise ValueError("Expected a nonempty probability list")
    if rank == 2:
        rows = [_probabilities(row, 1) for row in values]
        if any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("Expected the same actions for every hypothesis")
        return rows
    for x in values:
        if not (type(x) in (int, float) or isinstance(x, (np.integer, np.floating))) or not 0. <= x <= 1.:
            raise ValueError("Expected real probabilities in [0,1]")
    return [float(x) for x in values]


def _prior(weights):
    w = _probabilities(weights, 1)
    total = math.fsum(w)
    if abs(total - 1.) > 1e-12:
        raise ValueError("Hypothesis weights must sum to one")
    # Remove only the admitted binary64 summation error.
    return [x / total for x in w]


def _bits(probabilities):
    return math.fsum(-p * math.log2(p) for p in probabilities if p)


def entropy(weights) -> float:
    """Categorical Shannon entropy in bits. Zero masses contribute zero."""
    return _bits(_prior(weights))


def condition(weights, likelihoods) -> list[float]:
    """Bayes update for one observation, with likelihoods conditional on history.

    Exact binary rationals avoid interpreting underflow as impossible evidence.
    No positive floor is added to a hypothesis with zero support.
    """
    prior = _prior(weights)
    likelihood = _probabilities(likelihoods, 1)
    if len(likelihood) != len(prior):
        raise ValueError("One conditional likelihood per hypothesis is required")
    products = [Fraction(w) * Fraction(p) for w, p in zip(prior, likelihood, strict=True)]
    mass = sum(products)
    if not mass:
        raise ValueError("Observation has zero predictive support")
    return [float(x / mass) for x in products]


def _js(column, weights, entropies):
    # Identical active predictions carry exactly zero information, even
    # when the floating-point weights do not add to one bit-for-bit.
    if len({p for p, w in zip(column, weights, strict=True) if w}) == 1:
        return 0.
    mean = math.fsum(w*p for w, p in zip(weights, column, strict=True))
    conditional = math.fsum(w*h for w, h in zip(weights, entropies, strict=True))
    mean = min(1., mean)
    return min(1., max(0., _bits((mean, 1.-mean)) - conditional))


def information(probabilities, weights) -> dict:
    """Per-action information gain and pairwise Bernoulli JS in bits.

    For each column p, the weighted divergence H(sum w*p) - sum w*H(p)
    equals the expected reduction of hypothesis entropy. Each pair uses
    equal weights, regardless of current support. The two are distinct.
    """
    table = _probabilities(probabilities, 2)
    prior = _prior(weights)
    n = len(table)
    if n < 2 or n != len(prior) or len(table[0]) > 18:
        raise ValueError("Expected two or more weighted hypotheses and 1 to 18 actions")
    jsd, pairwise = [], []
    for column in zip(*table, strict=True):
        h = [_bits((p, 1.-p)) for p in column]
        jsd.append(_js(column, prior, h))
        matrix = [[0.] * n for _ in range(n)]
        for i, p in enumerate(column):
            for j in range(i):
                matrix[i][j] = matrix[j][i] = _js((p, column[j]), (.5, .5), (h[i], h[j]))
        pairwise.append(matrix)
    return dict(jsd=jsd, pairwise=pairwise)


def exact_costs(codes: list[str], limit: int = 10) -> dict:
    """Uniform-prior expectations for five noiseless deterministic hypotheses.

    An action is a column. Duplicate columns are distinct catalog entries.
    Both policies sample without replacement. Stop at a singleton, when
    no column splits the survivors, or at the cap. Unresolved means failure.

    Given the surviving rows and t probes, every tested column must be
    constant on the survivors. Thus every splitting column is available.
    The unrestricted policy also has m - t - (# splitting) untested constant
    columns. This count suffices without tracking the full action history.
    """
    if type(limit) is not int or not 0 <= limit <= 10:
        raise ValueError("Expected an integer probe limit in [0,10]")
    if (type(codes) is not list or len(codes) != 5
            or any(type(s) is not str or not 1 <= len(s) <= 18 or set(s) - {"0", "1"} for s in codes)
            or len({len(s) for s in codes}) != 1):
        raise ValueError("Expected five binary strings with the same width in [1,18]")
    width = len(codes[0])

    @lru_cache(maxsize=None)
    def solve(rows, used, informative):
        # Duplicate codes remain distinct hypotheses and can never be
        # separated from one another. A group of copies is not a singleton.
        if len(rows) == 1:
            return Fraction(1), Fraction(0)
        if used >= limit or len(set(rows)) == 1:
            return Fraction(0), Fraction(0)

        success, future = Fraction(0), Fraction(0)
        choices = 0
        for i in range(width):
            yes = tuple(s for s in rows if s[i] == "1")
            if not yes or len(yes) == len(rows):
                continue
            choices += 1
            no = tuple(s for s in rows if s[i] == "0")
            for branch in (yes, no):
                probability = Fraction(len(branch), len(rows))
                correct, cost = solve(branch, used + 1, informative)
                success += probability * correct
                future += probability * cost

        if not informative:
            skipped = width - used - choices
            if skipped:
                correct, cost = solve(rows, used + 1, False)
                success += skipped * correct
                future += skipped * cost
                choices += skipped
        return success / choices, 1 + future / choices

    result = {}
    for name, informative in (("random", False), ("informative_random", True)):
        accuracy, probes = solve(tuple(codes), 0, informative)
        result[name] = dict(accuracy=float(accuracy), probes=float(probes))
    return result
