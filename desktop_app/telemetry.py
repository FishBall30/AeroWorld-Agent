"""Batch trajectory construction in the dedicated evaluator process."""
from collections import deque
from copy import copy
from functools import lru_cache, partial
from hashlib import sha256
import json
from types import FunctionType
from time import perf_counter

import numpy as np
import yaml

from .scenarios import environment, intermediate_sizes, prospective_scenes


def delivered(state):
    """The outage delay penalty is defined even for a flow with no packet."""
    positive = state["flow_rate_mbps"] > 0
    served = positive & state["flow_delivered"]
    return dict(delay_ms=float(state["flow_delay_ms"][served].mean()) if served.any() else None,
                blocked=int((~positive).sum()), delivered=int(served.sum()), flows=len(positive))


def public_c2(state, spec):
    """Exact uncompressed cap_c2 projection, excluding hidden and inactive endpoints."""
    visible = state.sinr_linear[:, :, 0] >= 10. ** (spec.min_sinr_db / 10.)
    visible &= state.alive[:, None] & state.alive[None, :]
    np.fill_diagonal(visible, False)
    caps = np.where(visible, state.cap_mbps[:, :, 0], 0.)
    if not ((0 <= caps) & (caps <= 20.)).all():
        raise ValueError("无效 C2 回执")
    return caps


@lru_cache(maxsize=1)
def neural():
    from baselines.b5_neural_blackbox_wm import B5
    from .engine_controls import _B5, _B5_SHA
    if not _B5.is_file():
        return None
    if sha256(_B5.read_bytes()).hexdigest() != _B5_SHA:
        raise ValueError("本地神经模型权重摘要不匹配")
    return B5.load(_B5, device="cpu")


@lru_cache(maxsize=8)
def _runtime(eta):
    """Cache lowered instructions only. Each rollout and each replay owns its clock."""
    from agents.v3 import synthesis
    from agents.v3.compiled_runtime import CompiledRuntime
    from .engine_worker import model_source
    program = model_source()
    if eta != 1.:
        edit = {k: program["params"][k] for k in synthesis.fields(repair=True)}
        edit["eta_bw"] = eta
        program = synthesis.compile_slots(json.dumps(edit), parent=program)
    return CompiledRuntime(program)


def _forecast(state, label):
    from .engine_worker import _metrics
    return {label: _metrics(state), label + "_eta": float(state["bw_scale"]),
            label + "_delay_ms": delivered(state)["delay_ms"]}


def _read_case(scenario, bandwidth, interference):
    from truth_bench import SCENARIO_DIR
    if scenario in prospective_scenes():
        case = prospective_scenes()[scenario]
    else:
        files = {p.name[:3]: p for p in SCENARIO_DIR.glob("*.yaml")}
        case = yaml.safe_load(files[scenario].read_bytes())
    if bandwidth is not None:
        if not .15 <= bandwidth <= 1.:
            raise ValueError("带宽系数需在 0.15 至 1 之间")
        case.update(ood_start_t=20, bw_scale_ood=float(bandwidth))
    if interference is False:
        case["jammers"] = []
    if interference and not case.get("jammers"):
        mid = case["area_m"] / 2.
        case["jammers"] = [dict(jammer_id="shared_spectrum", pos=[mid, mid, 1200.],
                                power_w=20., target_bands=[1, 2], active_start_t=20,
                                active_end_t=case["horizon"])]
    return case


def trajectory(scenario, seed, bandwidth=None, interference=None, *, compare=False, split=False,
               edits=None):
    start = perf_counter()
    case = _read_case(scenario, bandwidth, interference)
    with intermediate_sizes(case["n_nodes"], neural=not split):
        frames, terrain = _evaluate(case, seed, compare, split, edits)
    # Display metadata only. The evaluator and its per-slot outputs are unchanged.
    windows = sorted({(max(1, jammer.get("active_start_t", 0)),
                       min(case["horizon"], jammer.get("active_end_t", 1000)))
                      for jammer in case.get("jammers", [])})
    return dict(frames=frames, terrain=terrain, elapsed=perf_counter() - start,
                jam_windows=[(a, b) for a, b in windows if a <= b])


def neural_trajectory(scenario, seed, bandwidth=None, interference=None):
    """Run the recurrent baseline on an independently constructed public panel."""
    from eval_suite import panel
    start = perf_counter()
    case = _read_case(scenario, bandwidth, interference)
    with intermediate_sizes(case["n_nodes"]):
        state, cfg = panel.start(case, seed)
        net = neural()
        if net is None:
            raise FileNotFoundError("没有可用的 B5 权重")
        from .fast_neural import neural_forecast
        records = neural_forecast(state, cfg, net)
    return dict(frames=records, elapsed=perf_counter()-start)


def physical_trajectory(scenario, seed, bandwidth=None, interference=None):
    """Reuse the validated static flow roster and DAG only within this episode."""
    from baselines import b6_static_physics as nominal
    from eval_suite import panel
    from truth_bench.mission_dag import prepare_mission
    start = perf_counter()
    case = _read_case(scenario, bandwidth, interference)
    with intermediate_sizes(case["n_nodes"], neural=False):
        state, cfg = panel.start(case, seed)
        roster = nominal.specs(cfg)
        plan = prepare_mission(roster[1], roster[0])

        def fixed(current):
            if current is not cfg:
                raise ValueError("Unexpected change of panel")
            return roster

        # Bind only this private copy. The archived B6 and the public kernels
        # continue to validate every dynamic argument, action and output.
        original = nominal.B6.step
        step = FunctionType(original.__code__, dict(original.__globals__, specs=fixed,
                            step_mission=partial(nominal.step_mission, plan=plan)))
        base = nominal.B6()
        records = []
        for t in range(1, 51):
            state = step(base, state, panel.action_at(cfg, t), cfg)
            records.append(_forecast(state, "B6"))
    return dict(frames=records, elapsed=perf_counter()-start)


def _evaluate(case, seed, compare, split, edits):
    from agents.v3.slot_worker import allocation_receipt
    from baselines.b6_static_physics import B6
    from eval_suite import panel, assessment
    from agents.v3.online_panel import estimate
    from truth_bench.env import DEFAULT_LINK_SPECS
    from truth_bench.terrain import terrain_height_xy
    from .engine_worker import _metrics
    env, holds = environment(case)
    env.reset(seed=seed)
    state, cfg = panel.start(case, seed)
    assessment._pairing(env, cfg)
    def certified(eta):
        return edits.runtime(eta) if edits is not None else copy(_runtime(eta))

    runtime = certified(1.)
    baseline, rule_state = B6(), state
    network, net_state = (None if compare or split else neural()), state
    if network is not None:
        network.reset()
    axis = np.linspace(0., env.area_m, 45)
    x, y = np.meshgrid(axis, axis)
    terrain = [a.tolist() for a in (x, y, terrain_height_xy(x, y, env.peaks))]
    frames, peaks, last, decision = [], deque(maxlen=4), None, None
    for t in range(1, env.horizon + 1):
        action = panel.action_at(cfg, t)
        previous = state
        with allocation_receipt(last):
            state = runtime.step(previous, action, cfg)
        if not split:
            rule_state = baseline.step(rule_state, action, cfg)
        if network is not None:
            net_state = network.step(net_state, action, cfg)
        real, _ = env.step(panel.joint(action))
        if t != real.step_t:
            raise RuntimeError("时钟不同步")
        c2 = public_c2(real, DEFAULT_LINK_SPECS[0]).max(axis=1) / 20.
        peaks.append(float(c2.max()))
        # Live demonstration: infer a plateau from four settled observations and
        # independently certify the new rule. Replaying t never rewrites its score.
        if (not compare and not decision and len(peaks) == 4 and 0 < max(peaks) < .85):
            eta = estimate(peaks)
            proposal = certified(eta)
            proposal.t = t - 1
            with allocation_receipt(last):
                replay = proposal.step(previous, action, cfg)
            def loss(pred):
                return np.abs(pred["cap_mbps"][:, :, 0].max(axis=1) / 20. - c2).mean()
            if loss(replay) + 1e-12 < loss(state):
                runtime = proposal
                decision = dict(detected=t, effective=t+1, eta=eta)
        last = t, c2.tolist()
        if compare:
            frames.append((_metrics(vars(real)), _metrics(state), _metrics(rule_state)))
            continue
        pos = real.pos
        floor = terrain_height_xy(*pos[:, :2].T, env.peaks) + env.min_clearance_m
        # Count each active directed radio link once even if several flows use it.
        links = sorted({(int(i), int(j), int(k), bool(real.los_mat[i, j]))
                        for i, j, k, rate in zip(cfg["src_node"], cfg["dst_node"], real.flow_band,
                                                 real.flow_rate_mbps, strict=True) if rate > 0.})
        row = dict(t=t, pos=pos, vel=real.vel, energy=real.energy,
                   clearance=pos[:, 2] - floor, peaks=real.cap_mbps.max(axis=1),
                   links=links, alive=real.alive, revision=decision, holds=len(holds),
                   **delivered(vars(real)), **_forecast(vars(real), "truth"),
                   **_forecast(state, "model"))
        if not split:
            row.update(_forecast(rule_state, "B6"))
            for name in ("pos", "vel", "energy", "clearance", "alive", "peaks"):
                row[name] = row[name].tolist()
        if network is not None:
            row.update(_forecast(net_state, "B5"))
        frames.append(row)
    return frames, terrain
