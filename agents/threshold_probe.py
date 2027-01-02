"""Compare the frozen decoder thresholds with exact cutoffs in 18 synthetic slots.

There are nine point domains, each with symbolic LoS in the proof. Each domain
is verified again for both concrete LoS values. The independent observer has
a fixed true visibility bit. This is a boundary diagnostic, not a traffic model.
"""
from __future__ import annotations

from fractions import Fraction
import math

from agents.audit_schema import AuditDomain
from agents.guarded_step import guarded_step
from agents.records import digest
from agents.runtime_guard import GuardContext, RuntimeState
from agents.z3_verifier import verify
from truth_bench.env import DEFAULT_LINK_SPECS


# dB and the decimal encoding used by the frozen simulator and real-valued SMT model.
_CUTOFFS = {
    "C2": (1.5, "1.4125375446227544"),
    "Coop": (4.5, "2.8183829312644537"),
    "Sens": (8., "6.309573444801933"),
}
_SHARES = (1., 0., 0., 0., 0., 0.)


def _modules(link):
    condition = "(action['gamma'] >= cfg['min_gamma'])"
    if link == "Sens":
        condition += " & action['los']"
    return {
        "step_physics": """def step_physics(state, action, cfg):
    height = np.maximum(state['z'], cfg['terrain'] + 30.)
    return {'z':height, 'velocity':state['velocity'] * 0., 'energy':state['energy']}""",
        "step_comm": f"""def step_comm(state_phys, prev_comm, action, cfg):
    x = np.where({condition}, 0.25, 0.)
    return {{'r':x, 'capacity':x, 'slice_w':action['slice_w'], 'queue':prev_comm['queue']}}""",
        "step_mission": """def step_mission(state_comm, prev_miss, cfg):
    return np.clip(state_comm['r'], 0., 1.)""",
        "filter_observation": """def filter_observation(global_state, node_id, vis_mask, cfg):
    return np.where(vis_mask, global_state['r'], 0.)""",
    }


def _state(service):
    return RuntimeState(altitude_m=300., velocity_mps=(0., 0., 0.), energy_j=40.,
                        queue_mb=0., slice_w=_SHARES, capacity_mbps=service, rate_mbps=service)


def _case(link, position, gamma, los):
    db, frozen = _CUTOFFS[link]
    origin = f"{link} {position} los={los}"
    # For nonnegative g and dB/10 = a/b, compare g**b to 10**a exactly.
    exponent = Fraction(str(db)) / 10
    rhs = 10**exponent.numerator
    binary_ok = Fraction(gamma)**exponent.denominator >= rhs
    decimal_ok = Fraction(str(gamma))**exponent.denominator >= rhs
    frozen_ok = Fraction(str(gamma)) >= Fraction(frozen)
    if frozen_ok != (gamma >= float(frozen)):
        raise ValueError(f"{origin} inconsistent frozen cutoff")
    eligible = los or link != "Sens"
    expected_raw = .25 if eligible and frozen_ok else 0.
    expected = expected_raw if binary_ok and decimal_ok else 0.
    changed = ("capacity_mbps", "rate_mbps") if expected != expected_raw else ()

    modules = _modules(link)
    domain = AuditDomain(link=link, eta=1., gamma_lo=gamma, gamma_hi=gamma)
    verdict = verify(modules, domain=domain)
    if (not verdict.passed or verdict.status != "proved" or verdict.domain != domain
            or verdict.source_sha256 != digest(modules)):
        raise ValueError(f"{origin} unexpected verifier result {verdict.status}")
    ctx = GuardContext(previous_energy_j=40., alive=True, terrain_m=220., link=link,
                       los=los, gamma=gamma, eta=1.)
    step = guarded_step(modules, ctx, altitude_m=300., velocity_mps=(1., 2., 3.), dz_m=0.,
                        previous_rate_mbps=0., queue_mb=0., demand_mbps=.25, slice_w=_SHARES,
                        progress=0., threshold=.25, visible=True)
    guard = step.guard
    if (guard.before != _state(expected_raw) or guard.after != _state(expected)
            or not guard.alive_after or guard.triggered != changed
            or guard.rate_limit_mbps != expected
            or not (step.progress == step.raw_observation == step.observation == expected)):
        raise ValueError(f"{origin} unexpected transition or guard correction")
    return dict(link=link, min_sinr_db=db, frozen_min_gamma=frozen, exact_exponent=str(exponent),
                position=position, gamma=gamma, gamma_hex=gamma.hex(), los=los, eta=1., visible=True,
                frozen_pass=frozen_ok, exact_binary_pass=binary_ok, exact_decimal_pass=decimal_ok,
                cutoff_disagreement=frozen_ok != (binary_ok and decimal_ok),
                before_capacity_mbps=guard.before.capacity_mbps, before_rate_mbps=guard.before.rate_mbps,
                after_capacity_mbps=guard.after.capacity_mbps, after_rate_mbps=guard.after.rate_mbps,
                triggered=list(guard.triggered), progress=step.progress, observation=step.observation,
                raw_observation=step.raw_observation, capacity_limit_mbps=guard.capacity_limit_mbps,
                source_sha256=verdict.source_sha256, status=verdict.status,
                solver_calls=verdict.solver_calls, z3_latency_ms=verdict.z3_latency_ms)


def probe() -> list[dict]:
    """Run real verification and isolated execution. Fail on unexpected observations."""
    rows = []
    for (link, (db, frozen)), spec in zip(_CUTOFFS.items(), DEFAULT_LINK_SPECS, strict=True):
        cutoff = 10.**(spec.min_sinr_db / 10)
        if (spec.min_sinr_db != db or str(cutoff) != frozen or (spec.rho_nlos == 0) != (link == "Sens")):
            raise ValueError(f"Frozen threshold or obstruction policy changed for {link}")
        for position, gamma in (("below", math.nextafter(cutoff, 0.)), ("at", cutoff),
                                ("above", math.nextafter(cutoff, math.inf))):
            for los in (False, True):
                rows.append(_case(link, position, gamma, los))
    return rows
