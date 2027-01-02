"""Rational piecewise bounds for f(x) = log2(1+x) on the real interval [0, 1023].

On [a,b], h=b-a, use a chord through lower endpoint values and the minimum
of two upper tangents. At a use the upper slope, at b the lower slope, since
x-b <= 0. KNOTS and SECANTS are exact rationals for these linear constraints.

Proof of error bounds. With z=(u-1)/(u+1) in [0,1/3], the positive series
for ln u = 2 atanh z has remainder bounded by a geometric tail. Quantizing
the resulting rational intervals gives endpoint and slope errors <= e=2^-39
(checked on every knot). Since |f''| <= M = 1/((1+a)^2 ln 2), interpolation
error and the error of the nearer tangent are each <= M h^2/8. Including
quantization each is <= M h^2/8 + e(1+h/2) < .003, as h/(1+a)<=1/8, h<=128.

For a>0 use f(x)>=a/((1+a) ln 2). The relative width is at most
h^2/(4a(1+a)) + 65 e (2+64) < .013, as a>=1/64 and the first term <=1/80.
On [0,h] with h=1/64 the left tangent and chord both pass through zero.
By ln(1+h)>=h-h^2/2 and ln(1+x)>=x/(1+h), relative width for x>0 is
at most (1+h)(h/2+e(1+1/h)) < .008. Both bounds equal zero at the origin.

In binary64, all coefficients are representable. The outward rounding of
each affine evaluation for a>0 costs < 2^-40 in absolute error: |x-b|<=128,
slopes <2 and intermediates <512. Each rounded operation plus nextafter
costs <=2^-43, and only the offset error is amplified (by <2). On the
first interval, bound width using only the two lines through zero. Their
slopes lie in (1,2), so at normal positive x their products stay normal
and rounding costs < 2^-48 x per line. Even adding e to each error budget
leaves the stated strict bounds. Positive binary64 subnormals are rejected
because this relative precision is impossible near the smallest value.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import ceil, floor
from typing import NamedTuple

import numpy as np


class Knot(NamedTuple):
    x: Fraction
    lo: Fraction
    hi: Fraction
    d_lo: Fraction
    d_hi: Fraction


@lru_cache(maxsize=16)
def _ln(u: Fraction) -> tuple[Fraction, Fraction]:
    """Enclose ln u for 1 <= u <= 2 without a floating-point logarithm."""
    z = (u - 1) / (u + 1)
    lower = 2 * sum(z**k / k for k in range(1, 32, 2))
    return lower, lower + 2 * z**33 / (33 * (1 - z**2))


def _dyadic(lo: Fraction, hi: Fraction) -> tuple[Fraction, Fraction]:
    unit = 2**40
    lower = Fraction(floor(lo * unit), unit)
    upper = Fraction(ceil(hi * unit), unit)
    if not 0 <= lower <= lo <= hi <= upper <= lower + Fraction(2, unit):
        raise ArithmeticError("Envelope coefficient exceeds its error budget")
    return lower, upper


def _knot(x: Fraction) -> Knot:
    y = 1 + x
    octave = int(y).bit_length() - 1
    lo, hi = _ln(y / 2**octave)
    l2, u2 = _ln(Fraction(2))
    value = _dyadic(octave + lo / u2, octave + hi / l2)
    slope = _dyadic(1 / (y * u2), 1 / (y * l2))
    return Knot(x, *value, *slope)


_GRID = ([Fraction(i, 64) for i in (0, 1, 2, 4, 6, 8, 12)]
         + [Fraction(i, 8) for i in range(2, 8)]
         + [Fraction(i * 2**k, 8) - 1 for k in range(1, 10) for i in range(8, 16)]
         + [Fraction(1023)])
KNOTS = tuple(map(_knot, _GRID))
SECANTS = tuple((b.lo - a.lo) / (b.x - a.x) for a, b in zip(KNOTS, KNOTS[1:]))
_X, _LO, _HI, _DLO, _DHI = np.asarray(KNOTS, dtype=np.float64).T
_SLOPE = np.asarray(SECANTS, dtype=np.float64)


def _evaluate(x: np.ndarray | float, upper: bool) -> np.ndarray | float:
    raw = np.asarray(x)
    if (raw.dtype.kind not in "iuf" or raw.dtype.itemsize > 8 or not np.isfinite(raw).all()
            or (raw < 0).any() or (raw > 1023).any()):
        raise ValueError("log2_env requires finite real inputs in [0, 1023] with at most 64 bits")
    if ((raw > 0) & (raw < np.finfo(np.float64).tiny)).any():
        raise FloatingPointError("Positive binary64 subnormals lack the required relative precision")
    v = raw.astype(np.float64, copy=False)
    j = np.searchsorted(_X, v, side="right").clip(1, len(KNOTS) - 1)
    i = j - 1
    # The dyadic coefficients convert exactly. v-a is exact by Sterbenz's
    # lemma (b<=2a) or a=0. v-b needs outward rounding on the first segment.
    dx = v - _X[i]
    with np.errstate(under="ignore"):  # nextafter(0, +/-inf) at a knot
        if upper:
            left = np.nextafter(_HI[i] + np.nextafter(_DHI[i] * dx, np.inf), np.inf)
            offset = np.nextafter(v - _X[j], np.inf)
            right = np.nextafter(_HI[j] + np.nextafter(_DLO[j] * offset, np.inf), np.inf)
            out = np.where(dx == 0., _HI[i], np.minimum(np.minimum(left, right), _HI[j]))
        else:
            value = np.nextafter(_LO[i] + np.nextafter(_SLOPE[i] * dx, -np.inf), -np.inf)
            out = np.where(v == _X[j], _LO[j], np.maximum(value, _LO[i]))
    return np.asarray(out) if isinstance(x, np.ndarray) or raw.ndim else float(out)


def log2_env(x: np.ndarray | float) -> np.ndarray | float:
    """Conservative lower bound for log2(1+x)."""
    return _evaluate(x, upper=False)


def log2_env_upper(x: np.ndarray | float) -> np.ndarray | float:
    """Conservative upper bound for log2(1+x)."""
    return _evaluate(x, upper=True)
