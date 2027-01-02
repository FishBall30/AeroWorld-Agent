"""Panel controller. A common typed program scaffold, independent calls and lineage.

The model supplies the productions. No score, hidden perturbation, future state,
or reference trajectory enters its input. This is scaffolded code generation,
not free-form source generation. JSON is parsed without fence stripping.
"""
from dataclasses import asdict
from decimal import Decimal
import json
import math
import os
import re
from time import perf_counter

import numpy as np

from agents.ast_patcher import replace_function
from agents.map_elites import MapElites
from agents.records import ROOT
from agents.v3.gcd_patcher import compression
from baselines.b1_zeroshot_llm import public_input
from eval_suite import assessment, candidates, construction, feedback, panel, panel_checks, panel_online
from eval_suite.views import FIELDS
REQUEST_PREFIX = "aeroworld/"
from llm_backend.client import parse_strict_json
from llm_backend.router_bandit import BUDGET, Context
from llm_backend.v3_cascade import VerifierGatedCascade, warmed_router
from llm_backend.v3_gcd import V3LocalBackend
from eval_suite.sla import formal
from truth_bench import AeroNetTruthEnv
from truth_bench.state_types import GlobalState

PARAMS = dict(draw=(40, 150), eta_bw=(.15, 1.), service=(.01, 1.), prop=(1, 10),
              queue_cost=(1, 100), loss=(.01, .99), delivery=(0., 1.),
              buffer_cap=(20., 32.), burst_alpha=(0., .50), stale_weight=(0., .20))
DESCRIPTION = dict(
    draw="node energy per slot (J)",
    eta_bw="current available spectrum fraction, nominal 1, not a per-slot multiplier",
    service="fraction of admitted demand served",
    prop="propagation delay (ms)",
    queue_cost="queue delay slope (ms/Mb)",
    loss="loss per dropped Mb",
    delivery="packet loss threshold",
    buffer_cap="per-flow buffer size (Mb)",
    burst_alpha="optimistic burst admission blend across shared links",
    stale_weight="interpolation weight for telemetry after step 2",
)


def fields(*, transition=False, repair=False):
    return {k: v for k, v in PARAMS.items()
            if not ((transition or repair) and k == "stale_weight" or repair and k == "draw")}


def schema(bounds):
    return dict(type="object", required=list(bounds), additionalProperties=False, properties={
        k: dict(type="number", minimum=lo, maximum=hi)
        for k, (lo, hi) in bounds.items()})


def _validate(values, bounds):
    if (type(values) is not dict or values.keys() != bounds.keys()
            or any(type(values[k]) not in (int, float) or not lo <= values[k] <= hi
                   for k, (lo, hi) in bounds.items())
            or ("invert_mask" in bounds and type(values["invert_mask"]) is not int)):
        raise ValueError("Out-of-domain function slots")


def _admission(eta, *, refined, sparse_c2):
    permitted = "cfg['flow_permitted']" if refined else "cfg['connected']"
    # An unobserved band has no service receipt. Model its available fraction
    # with a lower envelope, radius = observed departure from nominal. This
    # is a conservative prediction, not a measured outage or a capacity update.
    margin = max(0., eta - abs(1. - eta)) / eta
    budget = ("link_budget" if sparse_c2 else
              f"np.where(prev_comm['flow_band'] == 0, link_budget, {margin} * link_budget)")
    # Dyadic lower bounds permit partial service without variable products.
    # Every admitted rate is <= demand * (slice budget / total link demand).
    share = partial = "0."
    for exponent in (range(10, -1, -1) if refined else (1, 0)):
        q = 2. ** -exponent
        share = f"np.where(cfg['requested_share'] >= {q}, {q} * available, {share})"
        partial = f"np.where({q} * cfg['same_link_demand'] <= allowance, {q} * demand, {partial})"
    return f"""    available = {budget}
    allowance = {share}
    grant = {permitted} & cfg['c2_endpoints'] & (allowance > 0.)
    allocation = np.where(grant, {partial}, 0.)"""


def _comm(p, refined=False, *, sparse_c2=False, dynamic_radio=False):
    eta = p["eta_bw"]
    permitted = "cfg['band_permitted']" if refined else "cfg['live_pair'] & cfg['los_view']"
    permitted_flow = "cfg['flow_permitted']" if refined else "cfg['connected']"
    alpha = p["burst_alpha"]
    # Emit complementary decimal literals for the exact-rational checker.
    retained = Decimal(1) - Decimal(str(alpha))
    # Distribute the step over two branches so every product has a literal
    # operand, as required by the frozen strict DSL and QF_LRA lifter.
    if dynamic_radio:
        radio = f"""    next_bw = {eta} + 0. * prev_comm['bw_scale']
    capacity = np.where(permitted, {eta} * cfg['free_cap'], 0.)
    link_budget = {eta} * cfg['free_flow_cap']"""
        sinr = "cfg['free_sinr']"
    else:
        radio = f"""    down = prev_comm['bw_scale'] > {eta}
    next_bw = np.minimum(prev_comm['bw_scale'], {eta})
    scaled = np.where(down, {eta} * prev_comm['cap_mbps'], prev_comm['cap_mbps'])
    capacity = np.where(permitted, scaled, 0.)
    link_budget = np.where(down, {eta} * cfg['last_cap'], cfg['last_cap'])"""
        sinr = "prev_comm['sinr_linear']"
    return f"""def step_comm(state_phys, prev_comm, action, cfg):
    permitted = {permitted}
{radio}
    shares = np.where(cfg['live_row'], project_simplex(action['slice_w_req']), 0.)
    incoming = prev_comm['queue_mb'] + cfg['arrival_rate_mbps']
    demand = np.minimum(incoming, action['flow_rate_req'])
{_admission(eta, refined=refined, sparse_c2=sparse_c2)}
    burst_grant = {permitted_flow} & cfg['c2_endpoints'] & (cfg['requested_share'] >= 0.0625)
    rate = {p["service"]} * ({retained} * allocation + {alpha} * np.where(burst_grant, demand, 0.))
    backlog = incoming - rate
    queue = np.minimum({p["buffer_cap"]}, backlog)
    dropped = np.maximum(0., backlog - {p["buffer_cap"]})
    sent = rate > 0.
    delay = {p["prop"]} + np.where(sent, {p["queue_cost"]} * queue, 1000000000. * queue)
    loss = np.where(sent, np.minimum(1., {p["loss"]} * dropped), 1.)
    delivered = sent & (loss <= {p["delivery"]})
    age = np.where(delivered, delay / 1000., prev_comm['flow_aoi_s']) + 1.
    sla = (rate >= cfg['min_rate_mbps'] - 1.e-9) & (delay <= cfg['max_delay_ms'] + 1.e-9) & (loss <= cfg['max_plr'] + 1.e-9)
    return {{'cap_mbps': capacity, 'sinr_linear': np.where(permitted, {sinr}, 0.),
            'jam_power_w': prev_comm['jam_power_w'], 'bw_scale': next_bw, 'slice_w': shares,
            'queue_mb': queue, 'drop_mb': dropped, 'flow_rate_mbps': rate, 'flow_delay_ms': delay,
            'flow_plr': loss, 'flow_aoi_s': age, 'flow_sla_ok': sla, 'flow_delivered': delivered,
            'flow_band': prev_comm['flow_band']}}"""


def _observation(weight):
    rows = []
    for name in FIELDS:
        value = f"global_state['{name}']"
        hidden = f"np.where({value} > 2., {weight} * {value}, 0.)" if name == "sample_step" else "0."
        rows.append(f"        '{name}': np.where(vis_mask['{name}'], {value}, {hidden}),")
    return ("def filter_observation(global_state, node_id, vis_mask, cfg):\n"
            "    return {\n" + "\n".join(rows) + "\n    }")


def _physics(draw, kinematic=False):
    # The worker projects public acceleration against this program's prior
    # heading. The DSL keeps the velocity box explicit for the linear proof.
    motion = """    v = np.where(cfg['alive_xyz'], np.clip(cfg['turn_vel'], cfg['vel_lo'], cfg['vel_hi']), 0.)
    p = np.where(cfg['alive_xyz'], np.clip(state['pos'] + v, cfg['pos_lo'], cfg['pos_hi']), state['pos'])
    return {'pos': p, 'vel': v, 'energy': e, 'alive': live, 'los_mat': state['los_mat']}""" if kinematic else (
        "    return {'pos': state['pos'], 'vel': 0. * state['vel'], 'energy': e, 'alive': live, 'los_mat': state['los_mat']}")
    return f"""def step_physics(state, action, cfg):
    e = np.maximum(0., state['energy'] - np.where(state['alive'], {draw}, 0.))
    live = state['alive'] & (e > 0.)
{motion}"""


def compile_slots(raw, *, transition=False, parent=None, bounds=None, draw=None, sparse_c2=False):
    values = parse_strict_json(raw)
    expected = fields(transition=transition, repair=parent is not None)
    # Keep the signed offline fixture readable. Every live caller
    # supplies explicit bounds and cannot enter this compatibility path.
    if bounds is None and type(values) is dict and "capacity" in values:
        legacy = {k: v for k, v in expected.items() if k not in ("eta_bw", "burst_alpha",
                                                                  "buffer_cap", "stale_weight")}
        legacy["capacity"] = PARAMS["eta_bw"]
        if "stale_weight" in expected:
            legacy["invert_mask"] = (0, 1)
        _validate(values, legacy)
        values.update(eta_bw=values.pop("capacity"), buffer_cap=20., burst_alpha=0.)
        if "invert_mask" in values:
            # Both v1 encodings implement the same zero-masked projection.
            del values["invert_mask"]
            values["stale_weight"] = 0.
    _validate(values, expected)
    if bounds is not None:
        _validate(values, bounds)
    params = {**(parent["params"] if parent else {}), **values}
    if parent is not None:
        old = parent["modules"]
        # A settled spectrum edit must preserve the parent's dynamics.
        dynamic = draw is not None or "cfg['free_cap']" in old["step_comm"]
        comm = _comm(params, refined=True, sparse_c2=sparse_c2, dynamic_radio=dynamic)
        modules = dict(old, step_comm=replace_function(old["step_comm"], "step_comm", comm))
        if draw is not None:
            _validate({"draw": draw}, {"draw": PARAMS["draw"]})
            params["draw"] = draw
            modules["step_physics"] = replace_function(old["step_physics"], "step_physics",
                                                       _physics(draw, kinematic=True))
        return dict(params=params, modules=modules)
    if draw is not None:
        raise ValueError("A calibrated physics edit requires a parent")
    physics = _physics(params["draw"])
    mission = """def step_mission(state_comm, prev_miss, cfg):
    granted = cfg['stage_ready'] & cfg['parents_done']
    progress = prev_miss['dag_progress'] + np.where(granted, cfg['stage_delta'], 0.)
    closed = (~cfg['pending_blocked']) & (cfg['min_progress'] + cfg['stage_step_rate'] >= 1.)
    return {'dag_progress': np.minimum(1., progress), 'subnet_closed': closed,
            'subnet_lct_s': np.where(closed & (~prev_miss['subnet_closed']), cfg['step_t'], prev_miss['subnet_lct_s'])}"""
    modules = dict(step_physics=physics, step_comm=_comm(params, sparse_c2=sparse_c2), step_mission=mission)
    if not transition:
        modules["filter_observation"] = _observation(params["stale_weight"])
    return dict(params=params, modules=modules)


class LocalPool:
    """Exactly one resident scale. Switch PEFT mode in place on the same scale."""
    def __init__(self):
        self.key = self.backend = None

    def close(self):
        if self.backend:
            self.backend.release()
        self.key = self.backend = None

    def get(self, tier, adapter, seed):
        path = ROOT/"results/checkpoints/v3_dapo"/adapter if adapter else None
        if self.key != tier:
            self.close()
            self.backend = V3LocalBackend(("3b", "7b")[tier], adapter=path, seed=seed)
            self.key = tier
        self.backend.select_adapter(path)
        self.backend.seed = seed
        return self.backend


def _trial(modules, ss_ib, seed=670002, width=8):
    scene = feedback._case()
    old, cfg = panel.start(scene, seed)
    model = candidates.Candidate(modules)
    action = panel.action_at(cfg, 1)
    before = GlobalState(step_t=0, **old)
    pred = panel_online._predict(model, before, cfg, action, assessment.roles(cfg),
                                 dict(transitions=0, view_pairs=0))
    proxy = compression(pred.full, width if ss_ib else 0, 1.)
    env = AeroNetTruthEnv(scene)
    env.reset(seed=seed)
    truth, _ = env.step(panel.joint(action))
    _, scaled = assessment.errors(pred.state, truth)
    return dict(seed=seed, width=width if ss_ib else 0, scaled=scaled, nominal_bw=float(truth.bw_scale),
                proxy=proxy, latency_ms=pred.transition_ns/1e6,
                error=math.fsum(scaled.values())/len(scaled))


def _bounded(key, value):
    lo, hi = PARAMS[key]
    return max(lo, min(hi, round(float(value), 2)))


def _delay_fit(q, y):
    """Least squares with box constraints, including optima on the four edges."""
    choices = list()
    if np.ptp(q) > 0:
        slope = (q - q.mean()) @ (y - y.mean()) / np.sum((q - q.mean())**2)
        choices.append((np.mean(y - slope*q), slope))
    if q @ q > 0:
        choices.extend((p, q @ (y-p) / (q @ q)) for p in PARAMS["prop"])
    choices.extend((np.mean(y - s*q), s) for s in PARAMS["queue_cost"])
    legal = [(_bounded("prop", p), _bounded("queue_cost", s)) for p,s in choices]
    return min(legal, key=lambda pair: np.sum((y-pair[0]-pair[1]*q)**2))


def _fit_dev(parent, bounds=None):
    """Coordinate search on an independent ten-slot closed loop.

    Fixed slots from prior verification must be applied during calibration too.
    No reference state feeds a candidate step.
    """
    scene = dict(feedback._case(), horizon=10)
    initial, cfg = panel.start(scene, 670001)
    actions = [panel.action_at(cfg, t) for t in range(1, 11)]
    env = AeroNetTruthEnv(scene)
    before = env.reset(seed=670001)
    refs, draws = [], []
    for action in actions:
        ref, _ = env.step(panel.joint(action))
        draws.extend((before.energy - ref.energy)[before.alive])
        refs.append(ref)
        before = ref
    base = parent["params"] | {k:lo for k,(lo,hi) in (bounds or {}).items() if lo == hi}
    draw = _bounded("draw", np.mean(draws))
    trials = []
    seen = {}

    def rollout(fit):
        key = tuple(sorted(fit.items()))
        if key in seen:
            return seen[key]
        params = base | fit
        modules = dict(parent["modules"], step_physics=_physics(params["draw"], kinematic=True),
                       step_comm=_comm(params, refined=True, dynamic_radio=True))
        model = candidates.Candidate(modules)
        state = initial
        rates = []
        for action in actions:
            state = model.step(state, action, cfg)
            rates.append(state["flow_rate_mbps"])
        _, scaled = assessment.errors(state, refs[-1])
        trials.append(dict(params=fit, scaled=scaled, error=math.fsum(scaled.values())/len(panel.STATE)))
        seen[key] = np.asarray(rates), state["queue_mb"]
        return seen[key]

    initial_fit = dict(draw=draw, service=base["service"], prop=base["prop"], queue_cost=base["queue_cost"])
    rates, _ = rollout(initial_fit)
    target = np.asarray([ref.flow_rate_mbps for ref in refs])
    match = (rates > 0.) & (target > 0.)
    services = [base["service"], .95, 1.]
    if match.any():
        allocation = rates[match] / base["service"]
        services.append(_bounded("service", allocation @ target[match] / (allocation @ allocation)))
    for service in dict.fromkeys(services):
        fit = dict(initial_fit, service=service)
        predicted, queue = rollout(fit)
        selected = (predicted[-1] > 0.) & (target[-1] > 0.)
        if selected.any():
            prop, slope = _delay_fit(queue[selected], refs[-1].flow_delay_ms[selected])
            rollout(dict(fit, prop=prop, queue_cost=slope))
    def optimum():
        return min(trials, key=lambda r: r["error"])

    # Refine the delay, propagation and energy coordinates in turn. All
    # comparisons include the impact on delivery, age and DAG progress.
    for name, grid in (("queue_cost", (15, 20, 35, 50, 100)), ("prop", (1, 5, 10)),
                       ("draw", (base["draw"], _bounded("draw", np.median(draws))))):
        center = optimum()["params"]
        for value in grid:
            rollout(center | {name:value})
    best = optimum()
    return best["params"], dict(seed=670001, horizon=10, positive_pairs=int(match.sum()),
                                trials=trials, endpoint_error=best["error"])


def audit(modules, flags=None):
    result = {}
    if flags is None or flags.z3_smt:
        result["formal"] = formal(modules, "single")
    if flags is None or flags.red_team:
        result["stress"] = panel_checks.red_team(modules)
    return result


class Builder:
    """One method, one blind task. Selection can see development evidence only."""
    def __init__(self, job, scene, switches, pool, cloud, folder):
        self.job, self.flags, self.switches = job, job["flags"], switches
        self.method = job["method"]
        self.public = public_input(scene)
        self.pool, self.cloud, self.folder = pool, cloud, folder
        self.name = f"{job['case']}/{job['seed']}/{self.method}"
        self.calls, self.offers = [], []
        # Only the journal writer may carry a prior attempt into a new cell.
        # In particular, preserve the observed latency that drove LinUCB.
        prior = self.folder/"resume.jsonl"
        self.prior = [json.loads(x) for x in prior.read_bytes().splitlines()] if prior.exists() else []
        self.archive = MapElites() if self.flags and self.flags.map_elites else None
        self.router = self.cascade = self.selected = self.baseline = None
        if self.flags and self.method != "B7":
            if switches["U2"]:
                self.cascade = VerifierGatedCascade()
            else:
                self.router = warmed_router()

    def ask(self, text, role, tier, bounds=None):
        messages = [dict(role="user", content=text)]
        rid = REQUEST_PREFIX + self.name + f"/{len(self.calls)}/{role}"
        start = perf_counter()
        if len(self.calls) < len(self.prior):
            replay = self.prior[len(self.calls)]
            if (replay["id"], replay["tier"], replay["request"]) != (rid, tier, messages):
                raise ValueError("Changed request on resume")
            receipt = replay["receipt"]
        elif tier == 2:
            receipt = self.cloud.generate(messages, request_id=rid, json_schema=schema(bounds), max_tokens=160)
        else:
            adapter = None
            if self.flags and self.flags.gvpo:
                adapter = ("dapo" if self.switches["U4"] else "grpo") if tier == 0 else "rft_dpo"
            backend = self.pool.get(tier, adapter, self.job["seed"])
            raw, inp, out, _ = backend.generate(messages, bounds=bounds, max_tokens=160 if bounds else 128)
            receipt = dict(response_text=raw, model=backend.model, adapter=adapter,
                           identity=backend.cache_identity, prefill="", http_calls=0, from_cache=False,
                           prompt_tokens=inp, completion_tokens=out, total_tokens=inp+out,
                           list_cny=0., list_usd=0., payable_cny=0., payable_usd=0.,
                           latency_ms=(perf_counter()-start)*1000)
        call = dict(request=messages, role=role, tier=tier, id=rid, receipt=receipt, bounds=bounds)
        self.calls.append(call)
        with (self.folder/"requests.jsonl").open("a", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(call, allow_nan=False)+"\n")
            f.flush()
            os.fsync(f.fileno())
        return receipt["response_text"] if receipt.get("valid", True) else ""

    def instructions(self, bounds, note):
        descriptions = "\n".join(f"{k}: {DESCRIPTION[k]}, inclusive {json.dumps(v)}"
                                 for k, v in bounds.items())
        return ("Public task " + json.dumps(self.public, sort_keys=True, separators=(",", ":")) +
                "\nAeroRule 1 s.\n" + descriptions +
                "\n" + note + "\nRequired JSON keys ONLY: " + json.dumps(list(bounds)) +
                "\nReturn one JSON object. No Markdown or extra keys.")

    def external(self):
        """Use original baseline loops, adapting only the typed generation interface."""
        def generator(request):
            match = re.search(r"\n\nOffline role (\w+), round \d+\.", request)
            role = match.group(1) if match else "zero_shot"
            if role not in ("actor", "developer", "world_model", "zero_shot"):
                return self.ask(request, role, 0)
            transition = role == "world_model"
            bounds = fields(transition=transition)
            note = request[match.start():].split("\nOnly this role")[0] if match else ""
            raw = self.ask(self.instructions(bounds, note), role, 0, bounds)
            try:
                model = compile_slots(raw, transition=transition, bounds=bounds)
            except (ValueError, TypeError):
                return raw
            return json.dumps(model["modules"])
        report = construction.construct(self.method, self.public, generator,
                                        rounds=None if self.method == "B1" else 2)
        self.baseline = report
        return report["modules"]

    def _bounds(self, targeted, peaks):
        """Refine production domains BEFORE decoding, using only enabled checks.

        Queue and masked sample-clock witnesses constrain their own slots.
        Only a failing independent burst trial eliminates per-flow admission.
        Every new program is executed and audited again.
        """
        bounds = fields(repair=targeted)
        for offer in self.offers:
            tests = offer.get("internal", {})
            # The calibration fixture is nominal. Reuse its observed
            # bandwidth until superseded by a settled online interval.
            if "trial" in offer:
                nominal = offer["trial"]["nominal_bw"]
                bounds["eta_bw"] = (nominal, nominal)
            proof = tests.get("formal", {}).get("checks", {})
            for group, field, key in (("C2","queue","buffer_cap"), ("C4","sample_step","stale_weight")):
                check = proof.get(group, {})
                if key in bounds and (field in check.get("violated", ()) or check.get("status") == "proved"):
                    value = (offer["params"][key] if check["status"] == "proved" else PARAMS[key][0])
                    bounds[key] = (value, value)
            stress = tests.get("stress", {}).get("checks", {})
            if self.flags.red_team and any("invariants" in r["violated"] for r in stress.values()):
                bounds["burst_alpha"] = (0., 0.)
        if peaks is not None:
            # The maximum normalized, settled C2 capacity is a proxy for
            # available spectrum. Limit it to the physical support.
            observed = [max(PARAMS["eta_bw"][0], x) for x in peaks]
            bounds["eta_bw"] = (min(observed), max(observed))
        return bounds

    def _offer(self, tier, role, parent, note, ctx, peaks=None, sparse_c2=False):
        targeted = (parent is not None and self.flags.ast_diff and role in ("repair", "slow")
                    and ctx.functions == 1)
        bounds = self._bounds(targeted, peaks)
        fit, calibration = {}, None
        if targeted and self.flags.gvpo and role == "repair":
            fit, calibration = _fit_dev(parent, bounds)
            # draw is a separate deterministic physics patch. The model only
            # receives communication slots, also during an online repair.
            comm_fit = {k:v for k,v in fit.items() if k in bounds}
            note += "\nDevelopment fit " + json.dumps(comm_fit, separators=(",", ":"))
            bounds.update({k:(v,v) for k,v in comm_fit.items()})
        if targeted and role == "slow":
            # The receipt identifies only spectrum. Preserve the selected
            # demand and delay fit through a one-parameter AST edit.
            for k in bounds.keys() - {"eta_bw"}:
                v = parent["params"][k]
                bounds[k] = (v,v)
        if parent:
            prior = {k: parent["params"][k] for k in bounds}
            note += "\nPrevious values " + json.dumps(prior, separators=(",", ":"))
        raw = self.ask(self.instructions(bounds, note), role, tier, bounds)
        index = len(self.calls)-1
        row = dict(index=index, id=f"model-{index}", tier=tier, role=role, context=asdict(ctx), fit=fit,
                   eligible=False, targeted=targeted, calibration=calibration, sparse_c2=sparse_c2,
                   parents=[parent["id"]] if parent else [])
        self.offers.append(row)
        try:
            row.update(compile_slots(raw, parent=parent if targeted else None, bounds=bounds,
                                     draw=fit.get("draw"), sparse_c2=sparse_c2))
            # Probe actual authorized SS-IB packet widths, keeping the fixed
            # archive bins. Deployment always uses the common online selector.
            width = {"cold":32, "explore":8, "repair":2}.get(role, 8)
            row["trial"] = trial = _trial(row["modules"], self.flags.ss_ib, width=width)
        except (ValueError, TypeError, ArithmeticError, KeyError, SyntaxError) as exc:
            row["error"] = type(exc).__name__
            return row
        row["internal"] = tests = audit(row["modules"], self.flags)
        row["eligible"] = all(t["ok"] for t in tests.values())
        row["quality"] = float(row["eligible"]) + .5/(1+trial["error"])
        if self.archive is not None:
            row["admitted"] = self.archive.offer(
                candidate_id=row["id"], parent_ids=row["parents"], modules=row["modules"],
                nrmse=trial["error"], latency_ms=trial["latency_ms"],
                compression=trial["proxy"]["compression"], fitness=row["quality"])
        return row

    def propose(self, role, parent=None, note="", *, peaks=None, sparse_c2=False):
        targeted = parent and self.flags.ast_diff and role in ("repair", "slow")
        ctx = Context(bool(parent), 1 if targeted else 4,
                      2 if parent else 1, 4, bool(parent), sum(not r["eligible"] for r in self.offers),
                      BUDGET-sum(r["receipt"]["total_tokens"] or 0 for r in self.calls),
                      self.public["n_nodes"])
        if self.router:
            # Keep the locked validation warm-up. Explore each arm once on
            # the new slot grammar before exploiting within this blind job.
            untried = tuple(k for k in (0, 1, 2) if all(r["tier"] != k for r in self.calls))
            choice = self.router.choose(ctx, untried or (0, 1, 2))
            row = self._offer(choice.tier, role, parent, note, ctx, peaks, sparse_c2)
            bill = self.calls[-1]["receipt"]
            row["scores"] = choice.scores
            if bill["list_usd"] is None or bill["latency_ms"] is None:
                row.update(reward=None, update_skipped="unsettled_provider_receipt")
            else:
                row["reward"] = self.router.update(choice.tier, row["eligible"], bill["list_usd"],
                                                    max(.001, bill["latency_ms"]))
            return row
        if self.cascade and self.cascade.local_first(ctx):
            row = self._offer(0, role, parent, note, ctx, peaks, sparse_c2)
            self.cascade.update(ctx, row["eligible"])
            if row["eligible"]:
                return row
            note += "\nLocal verification failed: " + self.feedback(row)
        return self._offer(2, role, parent, note, ctx, peaks, sparse_c2)

    @staticmethod
    def feedback(row):
        if "error" in row:
            return "Prior attempt failed strict parsing or execution: " + row["error"]
        tests = row["internal"]
        findings = {k:v.get("violated", v["status"]) for k,v in tests.get("formal", {}).get("checks", {}).items()
                    if v["status"] not in ("proved", "checked")}
        residuals = row["trial"]["scaled"]
        return json.dumps(dict(faults=findings, stress=tests.get("stress", {}).get("summary"),
                               development_scaled_rmse={k:round(residuals[k],6) for k in
                                   ("bw_scale","cap_mbps","flow_rate_mbps","queue_mb","flow_delay_ms")}),
                          separators=(",", ":"))

    def build(self):
        if not self.flags:
            return self.external()
        meta = construction.semantics(self.public, None, self.folder/"semantic.jsonl")
        root = self.propose("cold", note="Nominal spectrum. Contracts: " + ", ".join(meta.z3_contracts))
        current = root
        if self.method != "B7":
            current = self.propose("explore", root if "trial" in root else None,
                                   "Model nominal service. " + self.feedback(root))
        # No archive means only the current lineage can be revised or deployed.
        if self.archive is not None and len(self.archive):
            current = self._best()
        if "trial" in current:
            proof = current["internal"].get("formal", {}).get("checks", {})
            # A communication-only patch cannot fix a rejected observation.
            role = "rebuild" if proof.get("C4", {}).get("status", "proved") != "proved" else "repair"
            current = self.propose(role, current, "Refine nominal service. " + self.feedback(current))
        else:
            current = self.propose("rebuild", note=self.feedback(current))
        if self.archive is not None and len(self.archive):
            current = self._best()
        self.selected = current if current["eligible"] else None
        return self.selected["modules"] if self.selected else None

    def _best(self):
        ids = {e.candidate_id for e in self.archive.elites}
        return max((r for r in self.offers if r["id"] in ids), key=lambda r:r["quality"])

    def slow(self, modules, report):
        if self.selected["modules"] != modules:
            raise ValueError("Stale edit target")
        parsed = parse_strict_json(report)
        peaks = parsed["peak_by_slot"]
        means = parsed.get("mean_by_slot", peaks)
        if not (type(peaks) is list and 1 <= len(peaks) <= 4 and
                all(type(x) in (int, float) and 0 <= x <= 1. for x in peaks)):
            raise panel_online.ProposalRejected("Invalid settled C2 peak")
        if not (type(means) is list and len(means)==len(peaks)
                and all(type(x) in (int,float) and 0 <= x <= p + 1.e-12 for x,p in zip(means,peaks))):
            raise panel_online.ProposalRejected("Invalid settled C2 mean")
        sparse_c2 = means[-1] / max(peaks[-1], 1.e-9) < .30
        row = self.propose("slow", self.selected,
                           "Estimate eta_bw from the latest settled normalized C2 peak. " + report,
                           peaks=peaks, sparse_c2=sparse_c2)
        if not row["eligible"]:
            raise panel_online.ProposalRejected("Failed edit")
        return row["modules"]
