"""Causal experiments and isolated, paired closed-loop simulation for the Studio."""
from __future__ import annotations

import json
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from time import perf_counter_ns
from types import FunctionType, MethodType

import numpy as np

from .engine_worker import BENCH, checkpoint, model_source, read_sealed
from .telemetry import public_c2

_B5 = BENCH / "p5dev/b5/best.pt"
_B5_SHA = "03f4103e6287e8f1765c640a035ce7c2b2f2377a10f6789895d26bec324e2484"


def has_b5():
    return _B5.is_file()


@lru_cache(maxsize=1)
def _response_bank():
    """Use an authenticated local bank when present, otherwise calibrate synthetic receipts."""
    from agents.v3 import active_probing as ap

    if hasattr(ap, "_load_bank") and (ap.OUTPUT / "u6_calibration.json").is_file():
        # The authenticated file preserves the five scenario rows in evaluator order.
        return ap._load_bank()
    channel = ap._channel(ap.FLIP)
    bank = {}
    for i, case in enumerate(ap.configs()):
        clean = []
        for start in range(0, len(ap.ACTIONS), ap.LIMIT):
            exp = ap._Experiment(case, ap.CALIBRATION[0])
            for _ in range(4):
                exp.step()
            for j in range(start, min(start + ap.LIMIT, len(ap.ACTIONS))):
                exp.query(j)
            clean.extend(int(record["clean"], 2) for record in exp.tape.values())
        bank[f"h{i}"] = channel[clean]
    return bank


def probe(scenario="B01", seed=42):
    from agents.v3 import active_probing as ap

    if seed in ap.CALIBRATION or 3101 <= seed <= 3112:
        raise ValueError("校准种子不能用于诊断，请选择其他种子。")
    cases = {c["scenario_id"][:3]: c for c in ap.configs()}
    target = ap._Experiment(cases[scenario], seed)
    history = "".join(target.step() for _ in range(4))
    bank = _response_bank()
    passive = ap.infer(bank, target.query, policy="passive", seed=seed)
    active = ap.infer(bank, target.query, policy="jsd_per_cost", seed=seed)
    labels = dict(zip(bank, cases, strict=True))
    indices = [sorted(bank).index(k) for k in bank]
    winner = labels.get(active["identified_candidate"], "证据不足")
    interventions = {"alt_delta_m": "高度干预", "direct_path": "直连路径",
                     "freq_hop_band": "跳频干预", "slice_quota_boost": "切片增配"}
    for t, turn in enumerate(active["turns"], 1):
        code = turn["probe"]
        spec = next(a for a in ap.ACTIONS if a.probe_id == code)
        status = f"被动回执 {history}  ·  干预回执 {turn['receipt']}"
        if t == active["calls"]:
            status += f"  ·  诊断 {winner}"
        yield dict(t=t, posterior=[turn["posterior"][i] for i in indices],
                   passive=[passive["posterior"][k] for k in bank],
                   probe=f"探针 {code.split('_')[-1]} · {interventions[spec.intervention_type]}", jsd=turn["jsd"], status=status)


def _supply_rule(eta):
    """Prove a C2 rule, run its saturating public fixture, then deploy the measured ceiling."""
    from agents.audit_schema import AuditDomain
    from agents.records import digest
    from agents.sandbox import run_rule
    from agents.verification_examples import examples
    from agents.z3_verifier import verify

    modules = examples()["control"]
    mhz = float(Decimal(str(eta)) * 5)
    modules["step_comm"] = modules["step_comm"].replace("60. * np.minimum", f"{mhz!r} * np.minimum")
    proof = verify(modules, domain=AuditDomain(link="C2", eta=eta))
    if not proof.passed:
        raise ValueError(f"通信规则未获证书 · {proof.status}")
    result = run_rule(modules["step_comm"], "step_comm", [
        {}, {"queue": 0.},
        {"los": [True, True, False], "gamma": [31., 0., 31.], "d": [6.] * 3, "slice_w": [.1] * 6},
        {"min_gamma": 10.**.15, "mcs": 4., "bw_mhz": mhz}])
    if not result.ok or not np.allclose(result.value["capacity"], [20*eta, 0., 0.], rtol=0., atol=1.e-10):
        raise ValueError("通信规则沙箱边界校验失败")
    return dict(child=digest(modules), peak=result.value["capacity"][0] / 20.)


def evolve(scenario="C01", seed=42):
    """Compare same-time forecasts. No future events enter detection or rule selection."""
    from agents.v3.episode import _ReceiptSupply
    from agents.v3.online_fast import Fast
    from agents.v3.online_panel import estimate
    from agents.v3.online_world import World
    from truth_bench import SCENARIO_DIR

    case = {p.name[:3]: p for p in SCENARIO_DIR.glob("C*.yaml")}[scenario]
    world = World(case, seed)
    n = len(world.observe().receipts)
    nominal = _supply_rule(1.)
    supply = _ReceiptSupply(Fast(device="cpu", seed=seed), n, nominal, seed)
    fast_only = _ReceiptSupply(Fast(device="cpu", seed=seed), n, nominal, seed)
    baseline = fast = deployed = 20.
    candidate = None
    for t in range(1, 51):
        checkpoint()
        frame = world.step()
        row = supply.observe(frame)
        comparison = fast_only.issue(fast_only.observe(frame))
        if row["dispatch"]:
            candidate = _supply_rule(estimate(supply.recent))
        revision = None
        if candidate and t == supply.sent + 3:
            # Only receipts revealed after proposing the edit are eligible for replay.
            settled = np.asarray(supply.history[-3:])
            active = settled > 0.
            loss = lambda rule: float(np.abs(settled[active] - rule["peak"]).mean())
            if active.any() and loss(candidate) < loss(supply.active):
                revision = candidate
            candidate = None
        supply.issue(row, revision)
        safe = [h or 0 for h in row["safe"]]
        yield dict(t=t, actual=float(np.mean(row["y"]) * 20.), forecast=baseline, fast=fast,
                   slow=deployed, cusum=row["norm_stat"], alarm=bool(row["fit"] or row["dispatch"]),
                   switch=row["switch"], safe=int(np.median(safe)), dispatch=row["dispatch"],
                   peak=20.*row["peak"], observed=row["y"], issued=row["point"])
        baseline = float(np.mean(row["frozen"]) * 20.)
        fast = float(np.mean(comparison["raw"]) * 20.)
        deployed = float(np.mean(row["point"]) * 20.)


@lru_cache(maxsize=3)
def _c2_stream(scenario, seed, live):
    """Read only C2 messages from an authenticated trace, or produce a fresh live stream."""
    import gzip
    from truth_bench import SCENARIO_DIR
    if scenario not in {p.name[:3] for p in SCENARIO_DIR.glob("C*.yaml")}:
        raise ValueError("请选择突变场景")
    base = BENCH / "v3_formal"
    rel = f"{scenario}/{int(seed)}/full/trajectory.jsonl.gz"
    path = base / rel
    if not live and path.is_file():
        keys = dict(line.split("  ", 1)[::-1] for line in (base / "SHA256SUMS.txt").read_text().splitlines())
        with path.open("rb") as f:
            from hashlib import file_digest
            if file_digest(f, "sha256").hexdigest() != keys.get(rel):
                raise ValueError("轨迹与清单不一致")
        rows = []
        decoder = json.JSONDecoder()
        with gzip.open(path, "rb") as stream:
            for line in stream:
                checkpoint()
                pos = line.index(b'"c2":') + 5
                row, _ = decoder.raw_decode(line[pos:].decode().lstrip())
                rows.append(row)
        if [row["t"] for row in rows] != list(range(1, 51)) or any(
                row["issued"]["origin"] != row["t"]-1 for row in rows[1:]):
            raise ValueError("预测起点与交付时隙不匹配")
        raw = path.with_name("result.json").read_bytes()
        if sha256(raw).hexdigest() != keys.get(
                path.with_name("result.json").relative_to(base).as_posix()):
            raise ValueError("切换记录与清单不一致")
        result = json.loads(raw)
        switches = {r["effective_at"] for r in result["events"] if r["reason"] == "accepted"}
        return "封存预测重放", [dict(t=row["t"], y=row["y"], dispatch=row["dispatch"],
                             switch=row["t"] in switches, point=nxt["issued"]["point"] if nxt else None)
                            for row, nxt in zip(rows, rows[1:]+[None], strict=True)]
    from .engine_worker import request
    return "实时校准", request("evolve", scenario=scenario, seed=seed)


def calibrated(scenario="C01", seed=42, alpha=.10, live=False):
    """Evaluate all due node/horizon tickets. First-horizon bands are plotted separately."""
    from agents.online_conformal import OnlineConformal, HORIZONS
    from agents.v3.conformal_pid import GAMMA_P, MIN_COUNT, HORIZONS as DEPTH
    import yaml
    from truth_bench import SCENARIO_DIR
    origin, rows = _c2_stream(scenario, seed, live)
    scenario_path = next(SCENARIO_DIR.glob(scenario + "_*.yaml"))
    onset = yaml.safe_load(scenario_path.read_bytes())["ood_start_t"]
    streams = [OnlineConformal(alpha=alpha, gamma=float(GAMMA_P), min_count=MIN_COUNT)
               for _ in rows[0]["y"]]
    hits, due, pending = 0, 0, []
    timeline = []
    for row in rows:
        checkpoint()
        t, y, points = row["t"], row["y"], row["point"]
        bands, lengths = [], []
        for i, stream in enumerate(streams):
            scores = stream.observe(t, y[i])[:DEPTH]
            hits += sum(s.hit for s in scores)
            due += len(scores)
            if t < 50:
                prediction = stream.issue(t, [points[i]]*HORIZONS)
                bands.append(prediction.bands[0])
                lengths.append(min(DEPTH, prediction.safe_horizon or 0))
        # Empty sets count as misses and are never plotted as zero-width intervals.
        def average(key):
            if not pending or any(b.empty for b in pending):
                return np.nan
            return float(np.mean([getattr(b, key) for b in pending])*20.)
        timeline.append(dict(t=t, actual=float(np.mean(y))*20., lo=average("lo"), hi=average("hi"),
                             point=average("point"), safe=float(np.median(lengths)) if lengths else np.nan,
                             coverage=hits/due if due else np.nan, dispatch=row["dispatch"], switch=row["switch"]))
        pending = bands
    return dict(origin=origin, rows=timeline, hits=hits, due=due, alpha=alpha, onset=onset)


def _observer(fifo, airtime):
    """Keep the independent FIFO equations. Bind a private allocator without patching globals."""
    from downstream_mpc import v3_fifo_review as review

    def allocate(src, dst, band, sub, request, priority, cap, weights):
        rate = review._allocate(src, dst, band, sub, request, priority, cap, weights)
        occupancy = np.zeros((len(weights), 3))
        np.add.at(occupancy, (src, band), np.divide(rate, cap, out=np.zeros_like(rate), where=cap > 0))
        return rate / np.maximum(1., occupancy[src, band])

    def norms(a, b):
        return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

    def bind(fn, **changes):
        return FunctionType(fn.__code__, dict(fn.__globals__, **changes), fn.__name__)

    rebuild = bind(review.routed_inputs, _allocate=allocate, cdist=norms) if airtime else review.routed_inputs

    def measured(env, before, state, action, request, prior, owner, debt):
        data = rebuild(env, before, state, action, request, prior, owner, debt)
        idx, first = data[:2]
        routes = np.where(prior > 0., owner, request)
        src, dst = env._flow_cache["src"], env._flow_cache["dst"]
        i = np.r_[src, routes[idx]]
        j = np.r_[np.where(routes >= 0, routes, dst), dst[idx]]
        k = np.r_[state.flow_band, state.flow_band[idx]]
        rate = np.r_[first, state.flow_rate_mbps[idx]]
        cap = state.cap_mbps[i, j, k]
        used = np.zeros((env.n_nodes, 3))
        np.add.at(used, (i, k), np.divide(rate, cap, out=np.zeros_like(rate), where=cap > 0))
        fifo.max_theta = float(used.max())
        fifo.relays = [(int(src[f]), int(routes[f]), int(dst[f])) for f in idx
                       if first[f] > 0. or state.flow_rate_mbps[f] > 0.]
        return data

    return MethodType(bind(review.FixedActionFIFO.observe, routed_inputs=measured), fifo)


def _arm(policy, name, scene, initial, cfg, source, seed, airtime, neural):
    from downstream_mpc import qos, wm_mpc_controller as mpc
    from downstream_mpc.v3_fifo_review import FixedActionFIFO, MISMATCHES
    from downstream_mpc.v3_relay_plant import RelayPlant
    from eval_suite import assessment
    from truth_bench import AeroNetTruthEnv
    from truth_bench.env import DEFAULT_LINK_SPECS

    env = AeroNetTruthEnv(scene)
    env.reset(seed=seed)
    assessment._pairing(env, cfg)
    special = {"risk": qos._TieredPlanner, "pareto": qos.ParetoPlanner,
               "direct": qos.DirectFirst, "unified": qos.UnifiedParetoPlanner,
               "regime": qos.RegimeDirectFirst}
    if policy in special:
        planner = special[policy](qos.QOS_ARM, initial, cfg, source, airtime)
    else:
        planner = mpc.Planner(policy, initial, cfg, relay=True, source=source, neural=neural)
    plant = qos.TransmitterAirtimeRelayPlant(env) if airtime else RelayPlant(env)
    fifo = FixedActionFIFO(dict(requests=env.n_flows, trace=name))
    observe = _observer(fifo, airtime)
    groups = cfg["link_type"]
    receipt = None
    for t in range(1, 51):
        checkpoint()
        start = perf_counter_ns()
        action, via, _ = planner.decide(receipt)
        ms = (perf_counter_ns() - start) / 1e6
        before = env.state
        prior, owner = (plant.debt, plant.owner) if airtime else (plant.relay_debt_mb, plant.relay_node)
        state, metrics = plant.step(action, via, visible=planner.visible)
        observe(env, before, state, action, via, prior, owner, plant.debt if airtime else plant.relay_debt_mb)
        links = public_c2(state, DEFAULT_LINK_SPECS[0])
        links.setflags(write=False)
        receipt = t, links
        if airtime and (fifo.max_theta > 1. + 1.e-9 or abs(metrics.extra["max_theta"] - fifo.max_theta) > 1.e-9):
            raise ValueError("空口核算不一致")
        fingerprint = mpc._hash_fields(state.pos, state.alive, state.cap_mbps, state.bw_scale,
                                       state.jam_power_w, receipt[1])
        scores = [float(state.flow_sla_ok[groups == k].mean() * 100) for k in range(3)]
        row = dict(method=name, throughput=float(state.flow_rate_mbps[state.flow_sla_ok].sum()),
                   urllc=scores[0], mmtc=scores[1], embb=scores[2],
                   msr=float(state.flow_sla_ok.mean() * 100), ms=ms, theta=fifo.max_theta,
                   checked=int(fifo.counts["flow_slots"]),
                   differences=int(sum(fifo.counts[k] for k in MISMATCHES)))
        yield fingerprint, row, state.pos, fifo.relays


CONTROLLERS = {"static": "Static", "B5": "B5", "B6": "B6", "full": "Full",
               "risk": "AW-QoS-Risk", "pareto": "AW-QoS-Pareto", "direct": "DirectFirst",
               "unified": "AW-QoS-Unified", "regime": "AW-QoS-Regime"}


def race(airtime=True, flows=110, seed=42, neural=False, selected=None):
    """Each arm owns its evolving state and receives only its own settled local reports."""
    from baselines.b1_zeroshot_llm import public_input
    from downstream_mpc import wm_mpc_controller as mpc
    from eval_suite import panel

    if flows not in {110, 115, 120}:
        raise ValueError("请选择 110、115 或 120 条流")
    if selected is None:
        selected = [p for p in CONTROLLERS if p != "B5" or neural]
    if not selected or len(set(selected)) != len(selected) or set(selected) - CONTROLLERS.keys():
        raise ValueError("请选择有效的控制器组合")
    methods = [(p, CONTROLLERS[p]) for p in selected]
    net = None
    if "B5" in selected:
        from baselines.b5_neural_blackbox_wm import B5
        if not has_b5() or sha256(_B5.read_bytes()).hexdigest() != _B5_SHA:
            raise ValueError("缺少已核验的本地 B5 权重")
        net = B5.load(_B5, device="cpu")
    scene = mpc._fixture("extreme", flows)
    twin = dict(public_input(scene), group="A", scenario_id="nominal",
                context_text="Civil network traffic.", terrain_peaks=[])
    initial, cfg = panel.start(twin, seed)
    source = model_source()
    arms = [_arm(key, name, scene, initial, cfg, source, seed, airtime, net) for key, name in methods]
    for t, records in enumerate(zip(*arms, strict=True), 1):
        if len({r[0] for r in records}) != 1:
            raise RuntimeError("外部事件未配对")
        yield dict(t=t, rows=[r[1] for r in records], pos=records[-1][2], relays=records[-1][3])


def archive_race():
    """Separate two-regime cohort means from live single-seed recalculations."""
    path = next((p for p in BENCH.glob("*/regime_qos_holdout_9.json")
                 if p.with_name("SHA256SUMS.txt").is_file()), None)
    if path is None:
        return None
    data = read_sealed(path)
    names = {"static": "Static", "full": "Full", "AW-QoS-Pareto-DirectFirst": "DirectFirst"}
    summaries, histories = {}, {}
    for model in ("parallel", "airtime"):
        arms = data[model]["policies"]
        summaries[model], histories[model] = [], []
        for raw, arm in arms.items():
            method = names.get(raw, raw)
            rows = [r for r in data["rows"] if r["model"] == model and r["policy"] == raw]
            summaries[model].append(dict(method=method, msr=100*arm["msr"],
                urllc=100*arm["URLLC"], mmtc=100*arm["mMTC"], embb=100*arm["eMBB"],
                ms=arm["max_ms"], checked=sum(r["fifo"]["flow_slots"] for r in rows),
                differences=sum(r["fifo_differences"] for r in rows)))
            for i in range(50):
                if len(histories[model]) <= i:
                    histories[model].append(dict(t=i+1, rows=[]))
                histories[model][i]["rows"].append(dict(method=method,
                    msr=100*np.mean([r["slots"][i]["sla_channels"]/r["requests"] for r in rows]),
                    throughput=np.mean([r["slots"][i]["capacity_mbps"] for r in rows])))
    return dict(summaries=summaries, histories=histories, seeds=sorted({r["seed"] for r in data["rows"]}))
