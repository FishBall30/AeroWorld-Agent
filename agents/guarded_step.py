"""One offline synthetic source, one selected link and one slot of four isolated rules.

The caller supplies terrain at the new position, post-attenuation SINR and one
visibility bit. The observation is a same-slot sample (AoI zero). This example
does not derive a dynamic visibility domain, prove C4, or model a full network.
The raw receipt and guard diagnostics are evaluator-only and must not be sent
as a node's observation.
"""
from __future__ import annotations

from fractions import Fraction

from pydantic import Field

from agents import runtime_guard, sandbox
from agents.dsl_spec import MODULE_SIGNATURES, validate_dsl_source
from agents.records import Strict
from agents.runtime_guard import GuardContext, GuardResult, RuntimeState, Scalar


class GuardedStepResult(Strict):
    guard: GuardResult
    progress: Scalar = Field(ge=0, le=1)
    observation: Scalar
    raw_observation: Scalar


class _Slot(Strict):
    altitude_m: Scalar = Field(ge=150, le=6500)
    velocity_mps: tuple[Scalar, Scalar, Scalar]
    dz_m: Scalar = Field(ge=-18, le=18)
    previous_rate_mbps: Scalar = Field(ge=0, le=480)
    queue_mb: Scalar = Field(ge=0, le=20)
    demand_mbps: Scalar = Field(ge=0, le=7.5)
    slice_w: tuple[Scalar, ...] = Field(min_length=6, max_length=10)
    progress: Scalar = Field(ge=0, le=1)
    threshold: Scalar = Field(ge=0, le=7.5)
    visible: bool


class _Physics(Strict):
    z: Scalar
    energy: Scalar
    velocity: list[Scalar] = Field(min_length=3, max_length=3)


class _Comm(Strict):
    r: Scalar
    queue: Scalar
    capacity: Scalar
    slice_w: list[Scalar] = Field(min_length=6, max_length=10)


def _run(modules, name, *args):
    result = sandbox.run_rule(modules[name], name, list(args))
    if not isinstance(result, sandbox.RuleResult) or result.ok is not True or result.error is not None:
        raise ValueError(f"Isolated rule failed: {name}")
    return result.value


def guarded_step(
    modules: dict[str, str], ctx: GuardContext, *, altitude_m: float, velocity_mps: tuple,
    dz_m: float, previous_rate_mbps: float, queue_mb: float, demand_mbps: float,
    slice_w: tuple, progress: float, threshold: float, visible: bool,
) -> GuardedStepResult:
    """Run a single extended-schema step. Invalid domains or rule outputs raise ValueError.

    Positions are in metres, velocities in m/s, energy in J, queue in Mb, rates
    and threshold in Mbps. Progress and slice shares are dimensionless.
    """
    ctx = GuardContext.model_validate(ctx)
    slot = _Slot(altitude_m=altitude_m, velocity_mps=velocity_mps, dz_m=dz_m,
                 previous_rate_mbps=previous_rate_mbps, queue_mb=queue_mb, demand_mbps=demand_mbps,
                 slice_w=slice_w, progress=progress, threshold=threshold, visible=visible)
    if ctx.previous_energy_j > 1_000_000 or ctx.gamma > 1023 or runtime_guard._speed2(slot.velocity_mps) > 120**2:
        raise ValueError("Energy, SINR or speed outside the guarded domain")
    if (len(slot.slice_w) != ctx.n_subnets or min(slot.slice_w) < 0
            or sum(map(Fraction, slot.slice_w)) > 1 or sum(Fraction(str(w)) for w in slot.slice_w) > 1):
        raise ValueError("Expected one feasible slice row")
    if type(modules) is not dict or modules.keys() != MODULE_SIGNATURES.keys():
        raise ValueError("Expected exactly four rule modules")
    modules = modules.copy()
    for name, source in modules.items():
        if type(source) is not str:
            raise ValueError("Expected rule source text")
        check = validate_dsl_source(source, strict=True)
        if not check.valid or check.defined_functions != (name,):
            raise ValueError(f"Expected one matching strict rule: {name}")

    phys = _Physics.model_validate(_run(
        modules, "step_physics",
        dict(z=slot.altitude_m, energy=ctx.previous_energy_j, velocity=list(slot.velocity_mps), alive=ctx.alive),
        dict(dz=slot.dz_m), dict(terrain=ctx.terrain_m),
    ))
    spec = runtime_guard._LINKS[ctx.link]
    comm = _Comm.model_validate(_run(
        modules, "step_comm", phys.model_dump(), dict(r=slot.previous_rate_mbps, queue=slot.queue_mb),
        dict(d=slot.demand_mbps, gamma=ctx.gamma, los=ctx.los, slice_w=list(slot.slice_w)),
        dict(min_gamma=10.**(spec.min_sinr_db / 10), mcs=spec.mcs_max_bps_hz,
             bw_mhz=ctx.eta * spec.bw_nom_hz / 1_000_000),
    ))
    guard = runtime_guard.project(ctx, RuntimeState(
        velocity_mps=tuple(phys.velocity), altitude_m=phys.z, energy_j=phys.energy,
        queue_mb=comm.queue, capacity_mbps=comm.capacity, rate_mbps=comm.r, slice_w=tuple(comm.slice_w),
    ))
    state = guard.after
    p = runtime_guard._number(_run(
        modules, "step_mission",
        dict(r=state.rate_mbps, queue=state.queue_mb, capacity=state.capacity_mbps, slice_w=list(state.slice_w)),
        dict(p=slot.progress), dict(threshold=slot.threshold),
    ))
    if not 0 <= p <= 1:
        raise ValueError("Mission progress outside [0, 1]")
    raw = runtime_guard._number(_run(
        modules, "filter_observation",
        dict(r=state.rate_mbps, queue=state.queue_mb, z=state.altitude_m, energy=state.energy_j, p=p, aoi=0.),
        0, slot.visible, {},
    ))
    masked, = runtime_guard.mask_observation([raw], [slot.visible])
    return GuardedStepResult(guard=guard, progress=p, observation=masked, raw_observation=raw)
