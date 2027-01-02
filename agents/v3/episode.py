"""One formal 50-slot cell. The scorer owns the environment and the log.

Only the predictor's previous output recurs. The C2 head sees local receipts
after publication, and a revision can first act on the next slot. A B5
postprocessing diagnostic never writes back into the raw model or its memory.
"""
from __future__ import annotations

import gzip
import json
from math import dist, fsum
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from agents import ssib
from agents.records import digest
from agents.v3.conformal_pid import ConformalPanel, HORIZONS
from agents.v3.slot_worker import allocation_receipt
from eval_suite import assessment, candidates, metrics, panel, panel_online as online, views
from eval_suite.statistical_audit import DIAGNOSTICS, project_b5
from agents.v3.online_fast import Fast
from agents.v3.online_world import C2_MAX_MBPS, Frame, _receipt
from eval_suite.settlement import delay_groups
from eval_suite.settlement import recovery
from truth_bench.env import AeroNetTruthEnv, DEFAULT_LINK_SPECS
from truth_bench.state_types import GlobalState
from truth_bench.truth_perceptor import extract_local_observation, serialize_observation


SLOTS = 50


def _measure_original(model, before, cfg, action, roles, calls):
    """Score both visibility probes even when the deployed policy leaks.

    The candidate's payload stays in the scorer. Only canonical sparse views
    of its forecast enter packets or C2 priors. Invalid tensors still fail.
    """
    model.t = before.step_t
    calls["transitions"] += 1
    start = perf_counter_ns()
    proposal = model.step(panel.state_dict(before, cfg), action, cfg)
    elapsed = perf_counter_ns() - start
    new = panel.checked(proposal, panel.shapes(cfg), panel.FLAGS)
    after = assessment.advance(before, new, cfg["dt_s"])
    values, masks = views.pack(after, *roles, cfg["dt_s"])
    calls["view_pairs"] += 1
    audit, payload = candidates.check_observation(model, values, masks, cfg, return_payload=True)
    full = [extract_local_observation(after, i, *roles, DEFAULT_LINK_SPECS)
            for i in range(cfg["n_nodes"])]
    return online._Prediction(new, after, payload, masks, audit, full, elapsed,
                              perf_counter_ns() - start - elapsed)


def _uncompressed(obs):
    """External models have no SS-IB utility objective or rate constraints.

    Preserve their authorized reports even when nominal capacity is exceeded.
    The raw report is the entire packet. The routing proxy is diagnostic only.
    """
    route = min(obs.link_summaries, default=None, key=lambda j: (
        -max(obs.link_summaries[j].values()) * obs.confidence_map.get(j, .125), j))
    return dict(node=obs.node_id, size=obs.serialized_bytes, full_bytes=obs.serialized_bytes,
                full_route=route, route=route, age_s=obs.aoi_map.get(route), width=0, merit=None)


class _ReceiptSupply(online._Supply):
    """Keep the native fast head and its detector separate from publication."""

    def reset(self, program):
        super().reset(program)
        self.norm_stat = 0.
        self.norm_streak = 0

    def observe(self, frame):
        trained = self.trained
        native = self.due
        status = super().observe(frame)
        # Track the vector L2 innovation in addition to the
        # historical mean/peak CUSUM. No reference event clock is available.
        innovation = None if native is None else dist(native, status["y"])
        if innovation is not None:
            self.norm_stat = max(0., self.norm_stat + innovation - .02)
        self.norm_streak = self.norm_streak + 1 if trained and self.norm_stat > 3.5 else 0
        trigger = "mean_or_peak" if status["dispatch"] else None
        if (self.sent is None and self.norm_streak >= 3 and len(self.recent) == 4
                and max(self.recent) < .85 and any(status["y"])):
            self.sent = frame.t
            trigger = "node_l2"
            status.update(dispatch=True, drift_level="structural_slow_path_triggered")
        return dict(status, detector=trigger, native_l2=innovation,
                    norm_stat=self.norm_stat, norm_streak=self.norm_streak)


def _publish(supply, t, priors, version, previous):
    if t == 1:
        if previous is not None:
            raise ValueError("Unexpected first-slot receipt")
        return None
    if previous is None or previous[0] != t-1 or len(previous[1]) != len(priors):
        raise ValueError("Missing or stale prior C2 settlement")
    last = previous[1]
    if any(not 0. <= y <= 1. for y in last):
        raise ValueError("Invalid C2 support")
    if supply is None:
        native = [min(1., max(0., p)) for p in priors]
    else:
        if len(supply.history) != t-1 or supply.history[-1] != last or any(
                not 0. <= p <= 1. for p in priors):
            raise ValueError("C2 history mismatch")
        supply.rows = [(v, 1., 1., p) if v > 0. and p > 0. else (v, 0., 0., 0.)
                       for v, p in zip(last, priors, strict=True)]
        supply.frozen = priors.copy()
        native = supply.due = supply.head.apply(supply.rows)
    # The same one-step persistence upper bound applies to every method.
    # Never project the 22 fields, actions, or recurrent state through it.
    point = [min(p, v) for p, v in zip(native, last, strict=True)]
    issue = dict(origin=t-1, version=version, point=point, native_point=native,
                 bounded_nodes=sum(p != x for p, x in zip(native, point, strict=True)))
    if supply is not None:
        bands, safe = supply.intervals.publish(t-1, last, point, 1., version=version)
        issue.update(bands=bands, safe=safe, bands_hash=digest(bands))
    return issue


def _mae(issue, key, y):
    if issue is None:
        return None
    return fsum(abs(p-v) for p, v in zip(issue[key], y, strict=True))/len(y)


def _settle(supply, frame, issue, priors, can_edit):
    t = frame.t
    if supply is None:
        y = [r.cap/C2_MAX_MBPS for r in frame.receipts]
        return dict(t=t, y=y, issued=issue, prior=priors, mae=_mae(issue,"point",y),
                    native_mae=_mae(issue,"native_point",y), injected=False,
                    dispatch=False, switch=False, slow_path_ticket_id=None)
    status = supply.observe(frame)
    if status["mae"] != _mae(issue, "native_point", status["y"]):
        raise ValueError("Native C2 publication mismatch")
    status.update(native_mae=status["mae"], mae=_mae(issue,"point",status["y"]))
    eligible = status["dispatch"]
    dispatch = bool(eligible and can_edit and t < SLOTS)
    status.update(issued=issue, prior=priors, raw_mae=status.pop("frozen_mae"),
                  eligible=eligible, injected=False, dispatch=dispatch,
                  slow_path_ticket_id=f"ticket-{t}" if dispatch else None)
    if eligible and not dispatch:
        status["drift_level"] = "fast_path_calibrated" if status["fit"] else "normal"
    return status


def _projection(env, before, projected, truth, cfg):
    after = assessment.advance(before, projected, cfg["dt_s"])
    raw, scaled = assessment.errors(projected, truth)
    return dict(cvr=env.check_hard_invariants(before, after), rmse=raw, scaled=scaled,
                changed_fields={k: projected[k] for k in
                                ("slice_w", "cap_mbps", "flow_rate_mbps", "flow_delivered")})


def _diagnostic(run, rows, rates):
    state = dict(run["state"], cvr_slots=sum(r["projected_cvr"] > 0 for r in rows),
                 scaled={str(r["t"]): r["projected_scaled"] for r in rows if r["t"] in (10, 50)})
    values = metrics.extract(online_result=dict(run, state=state), rate_pair_50=rates)
    return {k: values[k] for k in DIAGNOSTICS}


def _recovery(scene, run, rows, events, *, native=False):
    if scene["group"] != "C":
        return None
    # All registered C schedules change bandwidth at the first affected slot.
    # Check the reference clock independently of any detector or edit.
    d = scene["ood_start_t"]
    nominal = scene.get("bw_scale_nominal", 1.)
    onset = next((r["t"] for r in rows if r["reference_bw_scale"] != nominal), None)
    if onset != (d if len(rows) >= d else None) or any(
            r["reference_bw_scale"] != scene["bw_scale_ood"] for r in rows[d-1:]):
        raise ValueError("Reference disruption clock mismatch")
    if native:
        # Independent frozen extractor on the pre-envelope point stream.
        raw = []
        for row in rows:
            c = row["c2"]
            issue = c["issued"]
            if issue is not None:
                issue = dict(issue, point=issue["native_point"])
            raw.append(dict(row, c2=dict(c, issued=issue, mae=c["native_mae"])))
        rows = raw
    evidence = dict(run, rows=rows, group="C", nodes=scene["n_nodes"], events=events)
    return dict(recovery(evidence, d), observed_onset=onset)


def _write(stream, row, prediction, reference, action, projected, live):
    # Keep all tensor fields lossless. Store the exact authorized packet
    # inputs outside the in-memory summary and preserve their key order.
    data = dict(row, prediction=prediction.state, truth=reference, action=action, b5_proj=projected)
    body = json.dumps(data, allow_nan=False, separators=(",", ":"),
                      default=lambda x: x.tolist()).encode("utf8")
    stream.write(body[:-1])
    for name, observations in ((b"observations", prediction.full), (b"reference_observations", live)):
        stream.write(b',"' + name + b'":[')
        stream.write(b",".join(map(serialize_observation, observations)))
        stream.write(b"]")
    stream.write(b"}\n")


def evaluate(scene, seed, method, model, flags, switches, propose, folder):
    """Run after construction and independent verification by the caller.

    Return the 15-key extraction with upstream measures still marked not_run.
    A failed predictor keeps its successful prefix and cannot supply a complete
    recovery or paired timing measurement. Infrastructure errors propagate.
    """
    old, cfg = panel.start(scene, seed)
    if cfg["horizon"] < SLOTS:
        raise ValueError("Need the entire formal window")
    env = AeroNetTruthEnv(scene)
    env.reset(seed=seed)
    roles = assessment._pairing(env, cfg)
    before = GlobalState(step_t=0, **old)
    actions = [panel.action_at(cfg, t) for t in range(1, SLOTS+1)]
    n = cfg["n_nodes"]
    initial = panel.fingerprint(old, cfg)
    original = model
    version = digest(model.modules) if hasattr(model, "modules") else method
    supply = None
    if flags is not None:
        supply = _ReceiptSupply(Fast(device="cpu", seed=seed), n, {"child": version}, seed)
        supply.intervals = ConformalPanel(n, enabled=switches["U3"])
    rows, events = [], []
    previous = None

    def edit(modules, report):
        # No evaluated endpoints in development trials or red-team probes.
        with allocation_receipt(None):
            return propose(modules, report)
    calls = dict(transitions=0, view_pairs=0, proposals=0, replays=0, switches=0)
    failure = rate_pair = projected_pair = None
    destination = Path(folder)/"trajectory.jsonl.gz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".gz.tmp")
    with gzip.open(temporary, "wb", compresslevel=1) as stream:
        try:
            model.reset()
        except (ArithmeticError, TypeError, ValueError, KeyError, IndexError, RuntimeError) as exc:
            failure = dict(t=0, field="reset", kind=type(exc).__name__)
        for t, action in enumerate(actions, 1):
            if failure is not None:
                break
            start, first_event = perf_counter_ns(), len(events)
            try:
                with allocation_receipt(previous), np.errstate(over="raise", invalid="raise", divide="raise"):
                    if model is original:
                        pred = _measure_original(original, before, cfg, action, roles, calls)
                    else:
                        # Match the strict checks used during slow-path replay.
                        try:
                            pred = online._predict(model, before, cfg, action, roles, calls)
                            online._guard(pred, before, cfg, action)
                        except panel.ContractError as exc:
                            events.append(dict(t=t, reason="rollback", kind=exc.category,
                                               field=exc.field, injected=False, child=version))
                            model = original
                            supply.reset(supply.nominal)
                            version = supply.active["child"]
                            pred = _measure_original(original, before, cfg, action, roles, calls)
                    packets = ([_uncompressed(o) for o in pred.full] if flags is None else
                               [online._encode(o, flags.ss_ib) for o in pred.full])
                    priors = [online._peak(o) for o in pred.full]
                    issue = _publish(supply, t, priors, version, previous)
                    forecast = panel.fingerprint(pred.state)
                    published = perf_counter_ns()
            except (ArithmeticError, TypeError, ValueError, KeyError, IndexError, RuntimeError, TimeoutError) as exc:
                failure = dict(t=t, kind=getattr(exc, "category", type(exc).__name__),
                               field=getattr(exc, "field", "forecast"))
                break

            projected = project_b5(pred.state, cfg) if method == "B5" else None
            request = panel.joint(action)
            clock = perf_counter_ns()
            truth, measure = env.step(request)
            reference_ns = perf_counter_ns()-clock
            if truth.step_t != t or pred.after.step_t != t:
                raise ValueError("Transition clocks disagree")
            reference = panel.state_dict(truth, cfg)
            live = [env.get_local_obs(i) for i in range(n)]
            if any(o.step_t != t or o.node_id != i for i, o in enumerate(live)):
                raise ValueError("Misaligned receipt")
            frame = Frame(t, tuple(_receipt(o) for o in live))
            links = [[float(v.get("cap_c2", 0.)) for v in o.link_summaries.values()] for o in live]
            for packet, obs in zip(packets, live, strict=True):
                packet["reference"] = ssib.proxy(obs)
            actual = views.pack(truth, *roles, cfg["dt_s"])
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    local = assessment.compare_views(pred.payload, pred.masks, *actual)
                    raw, scaled = assessment.errors(pred.state, truth)
                    violations = env.check_hard_invariants(before, pred.after)
                    extra = assessment.extra_checks(before, pred.after, cfg, action)
            except FloatingPointError:
                failure = dict(t=t, kind="overflow", field="metrics")
                break

            status = _settle(supply, frame, issue, priors, flags is not None and flags.slow_path and not events)
            active = version
            if status["dispatch"]:
                # Replay the exact same information set as the published model.
                with allocation_receipt(previous):
                    child, event = online._plan_edit(supply, status, model, edit if propose else None,
                                                     False, before, cfg, action, roles, calls)
                events.append(event)
                if child is not None:
                    model, version = child, event["child"]
                    calls["switches"] += 1
                    status["switch"] = True
                    supply.reset({"child": version})

            requested = action["slice_w_req"]
            competing = (requested.sum(axis=1) > 1.) & ((requested > 0).sum(axis=1) >= 2) & truth.alive
            row = dict(t=t, method=method, seed=seed, scenario_id=scene["scenario_id"], version=active,
                       forecast=forecast, outcome=panel.fingerprint(reference), transition_ns=pred.transition_ns,
                       reference_ns=reference_ns, publish_ns=published-start, view_audit_ns=pred.view_audit_ns,
                       elapsed_ns=perf_counter_ns()-start, obs=pred.audit, local=local, rmse=raw, scaled=scaled,
                       cvr=violations, reference_cvr=measure.cvr_violations, extra=extra,
                       competing=int(competing.sum()), visible_departures=int((~truth.alive).sum()),
                       packets=packets, c2=status, visible_c2_mbps=links, reference_bw_scale=float(truth.bw_scale),
                       events=events[first_event:])
            if t in (10, 50):
                row["delay_groups"] = delay_groups(pred.after.flow_delay_ms, truth.flow_delay_ms,
                                                    truth.flow_rate_mbps, truth.flow_delivered)
            if t == SLOTS:
                rate_pair = pred.after.flow_rate_mbps, truth.flow_rate_mbps
            companion = None
            if projected is not None:
                companion = _projection(env, before, projected, truth, cfg)
                row.update(projected_cvr=companion["cvr"], projected_scaled=companion["scaled"])
                if t == SLOTS:
                    projected_pair = projected["flow_rate_mbps"], truth.flow_rate_mbps
            _write(stream, row, pred, reference, action, companion, live)
            rows.append(row)
            before = pred.after
            previous = (t, status["y"].copy())

    completed = len(rows) == SLOTS
    run = dict(requested=SLOTS, state=assessment.summary(rows), completed=completed,
               failure=failure, dev_ticket_at=None)
    trace = _recovery(scene, run, rows, events)
    native = _recovery(scene, run, rows, events, native=True)
    diagnostic = _diagnostic(run, rows, projected_pair) if method == "B5" else None
    if supply is not None:
        # Count all original tickets, including pending predictions across revisions.
        run["c2"] = dict(horizons=HORIZONS, forecast_nodes=n*max(0, len(rows)-1), coverage=online._coverage(rows))
    run["packets"] = online._packet_summary(rows, flags is not None and flags.ss_ib)
    times = (tuple(sum(r[key] for r in rows)/1e9 for key in ("reference_ns", "transition_ns"))
             if completed else None)
    result = metrics.extract(online_result=run, rate_pair_50=rate_pair, paired_seconds=times)
    if trace is not None:
        result["ood_recovery_steps"] = trace["metric"]
    if supply is not None and "right_censored" in result["conformal_coverage"]:
        item = result["conformal_coverage"]
        item.update(censored_ticket_count=item["right_censored"], matured_rate=item["value"],
                    horizons=HORIZONS, forecast_nodes=run["c2"]["forecast_nodes"])
    temporary.replace(destination)
    return dict(metrics=result, b5_proj=diagnostic, slots=len(rows), failure=failure, completed=completed,
                events=events, calls=calls, recovery=trace, native_recovery=native,
                packets=run["packets"], initial=initial,
                actions=panel.fingerprint(*actions))
