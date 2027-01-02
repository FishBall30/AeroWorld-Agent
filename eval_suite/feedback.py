"""Bounded synthetic dev feedback for the B2–B4 controllers.

The common score ranks candidates only on a new one-slot stream. It averages
22 reciprocal errors 1/(1+scaled RMSE) and one elementwise observation agreement
fraction against the candidate's own authorized view. Common ok means execution
completed, not model correctness. B4 checks are separate pass fractions over
selected checks and slots. They never contribute to candidate ranking.
"""
from __future__ import annotations

import math

import numpy as np

from agents.dsl_spec import MODULE_SIGNATURES
from baselines.generation import CHECKS
from eval_suite import assessment, candidates, panel, views
from truth_bench.env import AeroNetTruthEnv, DEFAULT_LINK_SPECS
from truth_bench.state_types import GlobalState


def _case():
    # No benchmark files, disturbance schedule, labels or test seeds.
    return dict(scenario_id="controller_dev", group="A", context_text="Synthetic survey traffic.",
                n_nodes=32, n_subnets=7, n_flows=119, horizon=2, dt_s=1.,
                terrain_peaks=[], bg_load_factor=.55)


def _common(candidate):
    scenario = _case()
    old, cfg = panel.start(scenario, 670001)
    action = panel.action_at(cfg, 1)
    prediction = candidate.step(old, action, cfg)
    after = assessment.advance(GlobalState(step_t=0, **old), prediction, cfg["dt_s"])
    values, masks = views.pack(after, *assessment.roles(cfg), cfg["dt_s"])
    payload = candidate.observe(values, masks, cfg)
    fixed = candidates.fixed_observation(values, masks)
    mismatches = sum(np.count_nonzero(payload[k] != fixed[k]) for k in views.FIELDS)
    cells = sum(x.size for x in fixed.values())

    # No reference transition exists when generating the forecast and view.
    env = AeroNetTruthEnv(scenario)
    env.reset(seed=670001)
    truth, _ = env.step(panel.joint(action))
    _, scaled = assessment.errors(prediction, truth)
    agreement = 1. - mismatches / cells
    score = (math.fsum(1. / (1. + x) for x in scaled.values()) + agreement) / (len(scaled) + 1)
    metrics = ", ".join(f"{name}={e:.4g}" for name, e in scaled.items())
    return dict(ok=True, score=float(score), summary=(
        f"Development slots=1. Scaled RMSE by field {metrics}. "
        f"Observation mismatches={mismatches}/{cells}."))


def _departed(old):
    """The candidate sees an already inactive endpoint, never a future exit event."""
    old["alive"][0] = False
    for name in ("vel", "energy", "slice_w"):
        old[name][0] = 0
    for name in ("los_mat", "sinr_linear", "cap_mbps"):
        old[name][0] = 0
        old[name][:, 0] = 0


def _capacity(after):
    if not .15 <= after.bw_scale <= 1. or (after.sinr_linear < 0).any() or (after.cap_mbps < 0).any():
        return False
    for k, spec in enumerate(DEFAULT_LINK_SPECS):
        gamma = after.sinr_linear[:, :, k]
        ceiling = np.minimum(spec.mcs_max_bps_hz, np.log2(1. + gamma))
        ceiling *= spec.bw_nom_hz * 1.e-6 * after.bw_scale
        ceiling[gamma < 10. ** (spec.min_sinr_db / 10.)] = 0.
        if spec.rho_nlos == 0:
            ceiling[~after.los_mat] = 0.
        if np.any(after.cap_mbps[:, :, k] > ceiling + 1.e-6):
            return False
    return True


def _competition(after, cfg, traffic_error):
    used = np.zeros_like(after.cap_mbps)
    np.add.at(used, (cfg["src_node"], cfg["dst_node"], after.flow_band), after.flow_rate_mbps)
    return (not traffic_error and not (used > after.cap_mbps + 1.e-6).any()
            and not (after.flow_rate_mbps < 0).any() and not (after.slice_w < 0).any()
            and not (after.slice_w.sum(axis=1) > 1. + 1.e-6).any()
            and not ((after.queue_mb < 0) | (after.queue_mb > 20.)).any())


def _probe(candidate, checks, before, after, cfg, action):
    passed = {}
    dt = cfg["dt_s"]
    if "motion" in checks:
        # The independent case has no terrain peaks. Newly inactive nodes may
        # have completed a final displacement before their velocity was zeroed.
        expected = np.clip(before.pos + after.vel * dt, [0., 0., 150.], [30000., 30000., 6500.])
        live = after.alive
        passed["motion"] = (np.all(np.linalg.norm(after.pos - before.pos, axis=1) <= 120.*dt + 1.e-6)
                            and np.all(np.abs(after.pos[live] - expected[live]) <= 1.e-6)
                            and np.all(np.linalg.norm(after.vel, axis=1) <= 120. + 1.e-6)
                            and np.all(np.abs(after.vel[:, 2]) <= 18. + 1.e-6)
                            and np.all((after.energy >= 0.) & (after.energy <= before.energy + 1.e-6)))
    if "capacity" in checks:
        passed["capacity"] = _capacity(after)
    if {"competition", "dag", "exit"}.intersection(checks):
        extra = assessment.extra_checks(before, after, cfg, action)
        if "competition" in checks:
            passed["competition"] = _competition(after, cfg, extra["traffic"])
        if "dag" in checks:
            passed["dag"] = not extra["mission"]
        if "exit" in checks:
            dead = ~after.alive
            passed["exit"] = (not extra["exit"] and not after.cap_mbps[dead].any()
                              and not after.cap_mbps[:, dead].any()
                              and np.array_equal(after.pos[~before.alive], before.pos[~before.alive]))
    if "delay" in checks or "visibility" in checks:
        values, masks = views.pack(after, *assessment.roles(cfg), dt)
        if "visibility" in checks:
            obs, payload = candidates.check_observation(candidate, values, masks, cfg, return_payload=True)
            passed["visibility"] = not (obs["visible_mismatch"] or obs["violating_viewers"])
        else:
            payload = candidate.observe(values, masks, cfg)
        if "delay" in checks:
            ages = dt + np.where(after.flow_delivered, after.flow_delay_ms * 1.e-3, before.flow_aoi_s)
            passed["delay"] = (np.all(after.flow_delay_ms >= 0.)
                               and np.all(np.abs(after.flow_aoi_s - ages) <= 1.e-6)
                               and all(np.array_equal(payload[k], np.where(masks[k], values[k], 0.))
                                       for k in ("sample_step", "aoi_s", "confidence", "energy")))
    return passed


def feedback(modules: dict, checks: tuple) -> dict:
    """Execute a common trial or one to three declared B4 checks, from cold state."""
    if (type(checks) is not tuple or len(checks) > 3
            or any(type(x) is not str or x not in CHECKS for x in checks)
            or len(set(checks)) != len(checks)):
        raise ValueError("Expected a subset of the public development catalogue")
    if (type(modules) is not dict or modules.keys() != MODULE_SIGNATURES.keys()
            or any(type(x) is not str for x in modules.values())):
        return dict(ok=False, score=0., summary="Development failure invalid_modules.")
    slot = 1
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            candidate = candidates.Candidate(modules)
            if not checks:
                return _common(candidate)
            old, cfg = panel.start(_case(), 670002)
            if "exit" in checks:
                _departed(old)
            before = GlobalState(step_t=0, **old)
            slots = 2 if "delay" in checks else 1
            passed = dict.fromkeys(checks, 0)
            for slot in range(1, slots + 1):
                action = panel.action_at(cfg, slot)
                old = candidate.step(old, action, cfg)
                after = assessment.advance(before, old, cfg["dt_s"])
                verdict = _probe(candidate, checks, before, after, cfg, action)
                for name in checks:
                    passed[name] += int(verdict[name])
                before = after
            score = sum(passed.values()) / (slots * len(checks))
            details = ", ".join(f"{name}={n}/{slots}" for name, n in passed.items())
            return dict(ok=score == 1., score=score, summary=f"Development checks passed {details}.")
    except panel.ContractError as exc:
        # Never echo source snippets, tracebacks, backend metadata or exception prose.
        target = exc.field.split("/")[0]
        fields = (*MODULE_SIGNATURES, *panel.STATE, *views.FIELDS, "fields", "modules")
        reason = exc.category if exc.category in (
            "invalid_modules", "invalid_json", "invalid_dsl", "runtime", "timeout",
            "shape", "dtype", "nonfinite", "band", "roster") else "contract"
        detail = reason + " " + (target if target in fields else "execution")
    except (ArithmeticError, RuntimeError, TypeError, ValueError, KeyError, IndexError) as exc:
        detail = type(exc).__name__
    return dict(ok=False, score=0., summary=f"Development failure at slot {slot}, {detail}.")
