"""Post-step C1/C2 feasibility guard for one synthetic source, link and slice.

The caller supplies terrain at the new horizontal position and linear SINR
after attenuation. The scalar rate is the service on one selected slice.
No trajectory, power draw, multi-flow arbitration or queue recurrence is
reconstructed here. This module neither fills missing model outputs nor
certifies a transition rule.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from fractions import Fraction
from typing import Annotated, Literal, Self

from pydantic import BeforeValidator, Field, model_validator

from agents.envelope import KNOTS, SECANTS
from agents.records import Strict
from truth_bench.env import DEFAULT_LINK_SPECS


_LINKS = dict(zip(("C2", "Coop", "Sens"), DEFAULT_LINK_SPECS, strict=True))
_SPEED, _CLEARANCE, _LOW, _HIGH, _QUEUE = 120, 30, 150, 6500, 20


def _number(value: object) -> float:
    if type(value) is int and abs(value) <= 2**53:
        return float(value)
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError("Expected finite binary64 or an integer within ±2**53")


Scalar = Annotated[float, BeforeValidator(_number)]


class GuardContext(Strict):
    """Frozen synthetic slot parameters. Availability is sampled at slot start."""
    previous_energy_j: Scalar = Field(ge=0)
    alive: bool
    terrain_m: Scalar = Field(ge=0, le=_HIGH - _CLEARANCE)
    link: Literal["C2", "Coop", "Sens"]
    los: bool
    gamma: Scalar = Field(ge=0)
    eta: Scalar = Field(ge=.15, le=1)
    n_subnets: int = Field(default=6, ge=6, le=10)
    subnet_id: int = Field(default=0, ge=0)
    failed: bool = False  # Exogenous failure at the end of this slot.

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.alive and self.previous_energy_j == 0:
            raise ValueError("A live source requires positive initial energy")
        if self.subnet_id >= self.n_subnets:
            raise ValueError("Selected slice outside the source row")
        return self


class RuntimeState(Strict):
    """Finite raw or projected post-step values. Queue is in megabits."""
    velocity_mps: tuple[Scalar, Scalar, Scalar]
    altitude_m: Scalar
    energy_j: Scalar
    queue_mb: Scalar
    capacity_mbps: Scalar
    rate_mbps: Scalar
    slice_w: tuple[Scalar, ...] = Field(min_length=6, max_length=10)


class GuardResult(Strict):
    before: RuntimeState
    after: RuntimeState
    triggered: tuple[str, ...]
    capacity_limit_mbps: Scalar
    rate_limit_mbps: Scalar
    alive_after: bool


# Enclose both the stored binary64 and its shortest decimal representation
# used by the predicates. All nonlinear bound checks use rationals.
def _low(x: float) -> Fraction:
    return min(Fraction(x), Fraction(str(x)))


def _high(x: float) -> Fraction:
    return max(Fraction(x), Fraction(str(x)))


def _down(bound: Fraction) -> float:
    x = float(bound)
    return math.nextafter(x, -math.inf) if _high(x) > bound else x


def _speed2(velocity: tuple[float, ...]) -> Fraction:
    return max(sum(Fraction(x)**2 for x in velocity),
               sum(Fraction(str(x))**2 for x in velocity))


def _velocity(v: tuple[float, ...], alive: bool) -> tuple[float, ...]:
    if not alive:
        return (0., 0., 0.)
    norm2 = _speed2(v)
    if norm2 <= _SPEED**2:
        return v
    # Round the norm upwards on a 2**-53 m/s lattice without overflowing
    # or losing tiny orthogonal components in an intermediate square.
    scaled = math.ceil(norm2 * 2**106)
    root = math.isqrt(scaled)
    norm = Fraction(root + int(root * root < scaled), 2**53)
    return tuple(math.copysign(_down(Fraction(abs(x)) * _SPEED / norm), x) for x in v)


def _shares(row: tuple[float, ...]) -> tuple[float, ...]:
    positive = tuple(max(0., w) for w in row)
    total = max(sum(map(Fraction, positive)), sum(Fraction(str(w)) for w in positive))
    if total <= 1:
        return positive
    return tuple(_down(Fraction(w) / total) for w in positive)


def _capacity(ctx: GuardContext, alive: bool) -> float:
    """Round down the chord, using the MCS ceiling beyond the grid."""
    spec = _LINKS[ctx.link]
    if not alive or (not ctx.los and spec.rho_nlos == 0):
        return 0.
    gamma = _low(ctx.gamma)
    # The three frozen thresholds are integer multiples of half a dB.
    # Check the actual simulator cutoff and the exact real cutoff.
    if (ctx.gamma < 10.**(spec.min_sinr_db / 10)
            or gamma**20 < 10**int(2 * spec.min_sinr_db)):
        return 0.
    mcs = Fraction(spec.mcs_max_bps_hz)
    if gamma >= KNOTS[-1].x:
        efficiency = min(mcs, KNOTS[-1].lo)
    else:
        i = bisect_left(KNOTS, gamma, key=lambda p: p.x) - 1
        a = KNOTS[i]
        efficiency = min(mcs, a.lo + SECANTS[i] * (gamma - a.x))
    return _down(_low(ctx.eta) * Fraction(spec.bw_nom_hz) * efficiency / 1_000_000)


def _postcondition(ctx: GuardContext, s: RuntimeState, alive: bool, capacity_limit: float) -> None:
    """Test explicit inequalities. Idempotence alone would admit an identity map."""
    if not (0 <= s.energy_j <= ctx.previous_energy_j
            and (ctx.alive or s.energy_j == ctx.previous_energy_j)
            and alive == (ctx.alive and s.energy_j > 0 and not ctx.failed)
            and _speed2(s.velocity_mps) <= (_SPEED**2 if alive else 0)
            and _LOW <= s.altitude_m <= _HIGH
            and _low(s.altitude_m) >= _high(ctx.terrain_m) + _CLEARANCE
            and 0 <= s.queue_mb <= _QUEUE
            and min(s.slice_w) >= 0 and sum(map(Fraction, s.slice_w)) <= 1
            and sum(Fraction(str(w)) for w in s.slice_w) <= 1
            and 0 <= s.capacity_mbps <= capacity_limit
            and (s.capacity_mbps == 0 or (alive and (ctx.los or ctx.link != "Sens")))
            and 0 <= _high(s.rate_mbps) <= _low(s.capacity_mbps) * _low(s.slice_w[ctx.subnet_id])):
        raise ArithmeticError("Projection left residual violations")


def project(ctx: GuardContext, state: RuntimeState) -> GuardResult:
    """Apply the guard and require its output to satisfy concrete postconditions."""
    ctx = GuardContext.model_validate(ctx)
    s = RuntimeState.model_validate(state)
    if len(s.slice_w) != ctx.n_subnets:
        raise ValueError("Slice vector length differs from n_subnets")
    energy = min(max(0., s.energy_j), ctx.previous_energy_j) if ctx.alive else ctx.previous_energy_j
    alive = ctx.alive and energy > 0 and not ctx.failed
    # Upward rounding by sign reversal preserves terrain clearance.
    floor = max(float(_LOW), -_down(-_high(ctx.terrain_m) - _CLEARANCE))
    row = _shares(s.slice_w)
    capacity_limit = _capacity(ctx, alive)
    cap = min(max(0., s.capacity_mbps), capacity_limit)
    rate_limit = _down(_low(cap) * _low(row[ctx.subnet_id]))
    after = RuntimeState(
        velocity_mps=_velocity(s.velocity_mps, alive),
        altitude_m=min(float(_HIGH), max(s.altitude_m, floor)),
        energy_j=energy, queue_mb=min(float(_QUEUE), max(0., s.queue_mb)),
        capacity_mbps=cap, rate_mbps=min(max(0., s.rate_mbps), rate_limit), slice_w=row,
    )
    _postcondition(ctx, after, alive, capacity_limit)
    changed = tuple(k for k in RuntimeState.model_fields if getattr(s, k) != getattr(after, k))
    return GuardResult(before=s, after=after, triggered=changed, capacity_limit_mbps=capacity_limit,
                       rate_limit_mbps=rate_limit, alive_after=alive)


def check(ctx: GuardContext, state: RuntimeState) -> tuple[str, ...]:
    """Return fields requiring correction, including downstream effects."""
    return project(ctx, state).triggered


def mask_observation(values: list[float] | tuple[float, ...],
                     visible: list[bool] | tuple[bool, ...]) -> tuple[float, ...]:
    """Suppress hidden coordinates. Visible entries may still depend on hidden inputs."""
    if (type(values) not in (list, tuple) or type(visible) not in (list, tuple)
            or not values or len(values) != len(visible) or any(type(m) is not bool for m in visible)):
        raise ValueError("Expected a nonempty vector and an equally long Boolean mask")
    return tuple(x if m else 0. for x, m in zip(map(_number, values), visible, strict=True))
