"""Offline development wiring of the public DSL panel, SS-IB and Agent 5.

The full-state transition recurs on its own outputs. Only a separate local
C2 predictor fits revealed receipts. It never writes a capacity, history or
queue into a transition. A proposal callback supplies the build-side audits
appropriate to the requested variant. This module adds mandatory numerical
replay on an already settled slot. It does not certify arbitrary DSL code.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from math import fsum
from time import perf_counter_ns

import numpy as np

from agents import ssib
from agents.records import digest
from eval_suite import assessment, candidates, feedback, panel, views
from agents.v3.online_fast import Fast
from agents.v3.extended_control import Controller
from agents.v3.online_world import C2_MAX_MBPS, Frame, _receipt
from truth_bench.env import AeroNetTruthEnv, DEFAULT_LINK_SPECS
from truth_bench.state_types import GlobalState
from truth_bench.truth_perceptor import extract_local_observation, serialize_observation


class ProposalRejected(ValueError):
    """A completed, ineligible answer. Infrastructure errors must propagate."""


def _peak(obs):
    """Supply of this single viewer, never a maximum across other viewers."""
    return max((link.get("cap_c2", 0.) for link in obs.link_summaries.values()), default=0.) / C2_MAX_MBPS


def _encode(obs, enabled):
    """Select a width using only this authorized report, before the outcome.

    The bandwidth fraction is an estimate from the visible C2 peak, bounded
    by the SS-IB domain. No eligible C2 report uses the nominal byte penalty.
    This objective measures compression fidelity on the *same* public view.
    Agreement with a distinct live reference is scored after settlement.
    """
    peak = _peak(obs)
    if not 0. <= peak <= 1.:
        raise panel.ContractError("range", "cap_c2")
    eta = max(.15, peak) if peak else 1.
    route = ssib.proxy(obs)
    full = len(serialize_observation(obs))
    options = []
    for width in ssib.WIDTHS if enabled else (0,):
        packet = ssib.pack(obs, width) if width else obs
        sent = ssib.proxy(packet)
        size = len(serialize_observation(packet)) if width else full
        merit = float(sent == route) - ssib.beta(eta) * size/full if enabled else None
        options.append(dict(width=width, route=sent, size=size, merit=merit))
    best = max(options, key=lambda x: x["merit"]) if enabled else options[0]
    return dict(node=obs.node_id, full_route=route, full_bytes=full, eta_proxy=eta,
                age_s=obs.aoi_map.get(best["route"]), **best)


def _packet_summary(rows, enabled):
    sent = [m for row in rows for m in row["packets"]]
    n = len(sent)
    if not n:
        return dict(messages=0, bytes=0, full_bytes=0, mean_ratio=None)
    age = [m["age_s"] for m in sent if m["age_s"] is not None]
    return dict(messages=n, full_bytes=sum(m["full_bytes"] for m in sent),
                bytes=sum(m["size"] for m in sent),
                widths=dict(Counter(str(m["width"]) for m in sent)),
                mean_ratio=fsum(m["size"]/m["full_bytes"] for m in sent)/n,
                empty=sum(m["reference"] is None for m in sent),
                without_age=n-len(age), mean_age_s=fsum(age)/len(age) if age else None,
                compression_agreement=sum(m["full_route"] == m["route"] for m in sent)/n,
                full_reference_agreement=sum(m["full_route"] == m["reference"] for m in sent)/n,
                sent_reference_agreement=sum(m["route"] == m["reference"] for m in sent)/n,
                packet_utility=fsum(m["merit"] for m in sent)/n if enabled else None)


class _Supply(Controller):
    """Online detector and fit, with the DSL's own visible peak as the prior.

    After y[t-1], issue a direct persistent point for h=1..15 from the DSL
    prediction at t. Supply never revives a zero forecast or a zero receipt.
    At t=1 there is no previous local observation or issued interval.
    """

    def forecast(self, t, priors):
        if not self.history:
            return None
        if len(self.history) != t - 1 or any(not 0. <= p <= 1. for p in priors):
            raise ValueError("Bad issue clock or normalized supply")
        last = self.history[-1]
        self.rows = [(v, 1., 1., p) if v > 0. and p > 0. else (v, 0., 0., 0.)
                     for v, p in zip(last, priors, strict=True)]
        self.frozen = priors.copy()
        self.due = self.head.apply(self.rows)
        bands, safe = self.intervals.publish(t-1, last, self.due, 1.)
        return dict(origin=t-1, point=self.due, bands=bands, safe=safe,
                    bands_hash=digest(bands), version=self.active["child"])


@dataclass
class _Prediction:
    state: dict
    after: GlobalState
    payload: dict
    masks: dict
    audit: dict
    full: list
    transition_ns: int
    view_audit_ns: int


def _predict(model, before, cfg, action, roles, calls):
    """A local packet may be released only through the trusted projection.

    Both generated responses must reproduce that projection. The actual wire
    encoder takes the canonical sparse report from *this forecast* only.
    In particular no generated hidden value, field type or signed zero can
    enter the wire. These two finite checks are not a general C4 certificate.
    """
    model.t = before.step_t
    calls["transitions"] += 1
    start = perf_counter_ns()
    new = model.step(panel.state_dict(before, cfg), action, cfg)
    elapsed = perf_counter_ns() - start
    after = assessment.advance(before, new, cfg["dt_s"])
    values, masks = views.pack(after, *roles, cfg["dt_s"])
    calls["view_pairs"] += 1
    audit, payload = candidates.check_observation(model, values, masks, cfg, return_payload=True)
    if audit["violating_viewers"] or audit["visible_mismatch"]:
        raise panel.ContractError("visibility", "filter_observation")
    full = [extract_local_observation(after, i, *roles, DEFAULT_LINK_SPECS)
            for i in range(cfg["n_nodes"])]
    return _Prediction(new, after, payload, masks, audit, full, elapsed, perf_counter_ns()-start-elapsed)


def _guard(prediction, before, cfg, action):
    """Check the public flight envelope, independent of the 30 km B4 fixture."""
    after = prediction.after
    dt = cfg["dt_s"]
    lo, hi = (0., 0., 150.), (40_000., 40_000., 6_500.)
    expected = np.clip(before.pos + after.vel * dt, lo, hi)
    # A newly inactive node may have made a final displacement before its
    # velocity was zeroed. Previously inactive nodes must remain fixed (exit).
    live = after.alive
    delta = after.pos - before.pos
    # Check the actual returned velocity independently of the DSL helper.
    # Neither a stop nor a start from horizontal rest defines a turn.
    x, y = before.vel[:, :2].T
    u, v = after.vel[:, :2].T
    moving = (x*x + y*y > 0.) & (u*u + v*v > 0.)
    angle = np.abs(np.arctan2(x*v - y*u, x*u + y*v))
    if not (np.all((after.pos >= lo) & (after.pos <= hi))
            and np.all(angle[moving] <= .2 * dt + 1.e-9)
            and np.all(np.linalg.norm(delta, axis=1) <= 120. * dt + 1.e-6)
            and np.all(np.abs(delta[:, 2]) <= 18. * dt + 1.e-6)
            and np.all(np.abs(after.pos[live] - expected[live]) <= 1.e-6)
            and np.all(np.linalg.norm(after.vel, axis=1) <= 120. + 1.e-6)
            and np.all(np.abs(after.vel[:, 2]) <= 18. + 1.e-6)
            and np.all((after.energy >= 0.) & (after.energy <= before.energy + 1.e-6))):
        raise panel.ContractError("unsafe_patch", "motion")
    _guard_non_motion(before, after, cfg, action)


def _guard_non_motion(before, after, cfg, action):
    """Common checks for the online gate and the archived v1 motion replay."""
    checks = feedback._probe(None, ("capacity", "competition", "dag", "exit"),
                             before, after, cfg, action)
    for key, violated in assessment.extra_checks(before, after, cfg, action).items():
        # The exit probe additionally freezes the position of already dead nodes.
        checks[key] = checks.get(key, True) and not violated
    src, dst, sub = (cfg[k] for k in ("src_node", "dst_node", "subnet_id"))
    band = after.flow_band
    key = ((src * cfg["n_nodes"] + dst) * 3 + band) * cfg["n_subnets"] + sub
    granted = after.slice_w[src, sub] * after.cap_mbps[src, dst, band]
    checks["slices"] = ((after.slice_w >= 0.).all()
                        and (np.bincount(key, weights=after.flow_rate_mbps)[key] <= granted+1.e-9).all())
    checks["completion"] = not (after.flow_delivered & (after.flow_rate_mbps <= 0.)).any()
    age = cfg["dt_s"] + np.where(after.flow_delivered, after.flow_delay_ms / 1000., before.flow_aoi_s)
    checks["age"] = (np.abs(age-after.flow_aoi_s) <= 1.e-6).all()
    checks["dead_capacity"] = not (after.cap_mbps[~after.alive].any() or after.cap_mbps[:, ~after.alive].any())
    for name, ok in checks.items():
        if not ok:
            raise panel.ContractError("unsafe_patch", name)


def _attempt(model, propose, report, before, cfg, action, roles, y, calls, event):
    """A synchronous edit for t+1. Do not overwrite the published result at t."""
    event["report"] = report
    if propose is None:
        event["reason"] = "no_provider"
        return None
    calls["proposals"] += 1
    try:
        proposal = propose(model.modules.copy(), report)
    except ProposalRejected as exc:
        event.update(reason="proposal_rejected", error_type=type(exc).__name__)
        return None
    except Exception:
        # Stop the run on I/O, audit and infrastructure failures. Report no
        # untrusted material from backend exceptions.
        raise RuntimeError("Slow proposal infrastructure failure") from None
    try:
        child = candidates.Candidate(proposal)
        changed = [k for k in model.modules if model.modules[k] != child.modules[k]]
        event.update(child=digest(child.modules), changed=changed)
        if changed != ["step_comm"]:
            event["reason"] = "unchanged" if not changed else "wrong_target"
            return None
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            calls["replays"] += 1
            trial = _predict(child, before, cfg, action, roles, calls)
            _guard(trial, before, cfg, action)
            event["replay_mae"] = fsum(abs(_peak(x)-v) for x, v in zip(trial.full, y, strict=True))/len(y)
            if event["replay_mae"] >= event["original_mae"] - 1.e-12:
                event["reason"] = "no_improvement"
                return None
    except panel.ContractError as exc:
        event.update(reason=exc.category, field=exc.field)
        return None
    except (ArithmeticError, TypeError, ValueError, KeyError, IndexError, RuntimeError) as exc:
        event.update(reason="invalid_proposal", error_type=type(exc).__name__)
        return None
    event.update(reason="accepted", effective_at=before.step_t + 2)
    return child


def _plan_edit(supply, status, model, propose, injected, before, cfg, action, roles, calls):
    t, y = status["t"], status["y"]
    # No field-wise measurements from the scorer or simulation metadata.
    recent = supply.history[-4:]
    peaks = [max(x) for x in recent]
    disclosure = dict(through=t, units="local C2 peak divided by 20 Mbps",
                      mean_by_slot=[fsum(x)/len(x) for x in recent], peak_by_slot=peaks,
                      raw_mae=status["raw_mae"], deployed_mae=status["mae"],
                      cusum=status["cusum_stat"], peak_stat=status["peak_stat"])
    report = json.dumps(disclosure, allow_nan=False, sort_keys=True, separators=(",", ":"))
    event = dict(t=t, injected=injected, parent=digest(model.modules), original_mae=status["raw_mae"])
    start = perf_counter_ns()
    child = _attempt(model, propose, report, before, cfg, action, roles, y, calls, event)
    event["elapsed_ns"] = perf_counter_ns()-start
    return child, event


def _coverage(rows):
    """Settle existing immutable bands including those issued before a switch."""
    total = hit = empty = censored = selected = selected_hit = abstain = 0
    for row in rows:
        issue = row["c2"]["issued"]
        if issue is None:
            continue
        for node, (bands, safe) in enumerate(zip(issue["bands"], issue["safe"], strict=True)):
            abstain += safe is None
            for h, band in enumerate(bands, 1):
                target = issue["origin"] + h
                if target > len(rows):
                    censored += 1
                    continue
                y = rows[target-1]["c2"]["y"][node]
                good = not band[-1] and band[0] <= y <= band[1]
                total += 1
                empty += band[-1]
                hit += good
                if h == safe:
                    selected += 1
                    selected_hit += good
    return dict(due=total, hit=hit, empty=empty, right_censored=censored, abstentions=abstain,
                selected_due=selected, selected_hit=selected_hit)


def _summary(rows, enabled):
    settled = [row["c2"] for row in rows if row["c2"]["issued"] is not None]
    n = len(settled)
    supply = dict(scored_slots=n, forecast_nodes=sum(len(s["y"]) for s in settled),
                  fast_fits=sum(s["fit"] is not None for s in settled),
                  calibrated_mae=fsum(s["mae"] for s in settled)/n if n else None,
                  symbolic_mae=fsum(s["raw_mae"] for s in settled)/n if n else None,
                  coverage=_coverage(rows))
    return dict(state=assessment.summary(rows), packets=_packet_summary(rows, enabled), c2=supply)


def online(modules, scenario, seed, *, ss_ib: bool, slow_path: bool, propose, slots: int,
           dev_ticket_at: int | None = None, emit=None):
    """One synthetic development rollout. Slow editing blocks the offline clock.

    propose(parent_modules, aggregate_report) must externally audit and return
    a full four-source bundle or raise. A test ticket at a preselected slot
    exercises the same checks without being counted as a drift detection.
    """
    if (type(ss_ib) is not bool or type(slow_path) is not bool
            or type(seed) is not int or not 0 <= seed < 2**63
            or type(slots) is not int or not 1 <= slots <= min(50, scenario["horizon"])
            or propose is not None and not callable(propose)
            or dev_ticket_at is not None and (type(dev_ticket_at) is not int or not 2 <= dev_ticket_at < slots)):
        raise ValueError("Invalid online development configuration")
    old, cfg = panel.start(scenario, seed)
    env = AeroNetTruthEnv(scenario)
    env.reset(seed=seed)
    roles = assessment._pairing(env, cfg)
    before = GlobalState(step_t=0, **old)
    actions = [panel.action_at(cfg, t) for t in range(1, slots+1)]
    calls = dict(transitions=0, view_pairs=0, proposals=0, replays=0, switches=0)
    rows, events, totals = [], [], {}
    header = dict(requested=slots, ss_ib=ss_ib, slow_path=slow_path, dev_ticket_at=dev_ticket_at,
                  initial=panel.fingerprint(old, cfg), actions=panel.fingerprint(*actions))
    failure = None
    try:
        original = model = candidates.Candidate(modules)
        header["source"] = digest(model.modules)
    except (TypeError, ValueError, OverflowError) as exc:
        failure = dict(t=0, kind=getattr(exc, "category", "invalid_modules"), field="modules")
        return dict(**header, completed=False, failure=failure, calls=calls, events=[], rows=[],
                    **_summary([], ss_ib))
    supply = _Supply(Fast(seed=seed), cfg["n_nodes"], {"child": header["source"]}, seed)
    header["fast_parameters"] = supply.head.parameter_count
    for t, action in enumerate(actions, 1):
        start = perf_counter_ns()
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                try:
                    pred = _predict(model, before, cfg, action, roles, calls)
                    if model is not original:
                        _guard(pred, before, cfg, action)
                except panel.ContractError as exc:
                    if model is original:
                        raise
                    events.append(dict(t=t, reason="rollback", kind=exc.category, field=exc.field))
                    model = original
                    supply.reset(supply.nominal)
                    pred = _predict(model, before, cfg, action, roles, calls)
                packets = [_encode(o, ss_ib) for o in pred.full]
                issue = supply.forecast(t, [_peak(o) for o in pred.full])
                forecast = panel.fingerprint(pred.state)
                published = perf_counter_ns()
        except (ArithmeticError, TypeError, ValueError, KeyError, IndexError, RuntimeError) as exc:
            failure = dict(t=t, kind=getattr(exc, "category", type(exc).__name__),
                           field=getattr(exc, "field", "forecast"))
            break

        truth, measure = env.step(panel.joint(action))
        live = [env.get_local_obs(i) for i in range(cfg["n_nodes"])]
        frame = Frame(t, tuple(_receipt(o) for o in live))
        for m, o in zip(packets, live, strict=True):
            m["reference"] = ssib.proxy(o)
        actual = views.pack(truth, *roles, cfg["dt_s"])
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                local = assessment.compare_views(pred.payload, pred.masks, *actual)
                for k, entry in local.items():
                    totals[k] = np.add(totals.get(k, 0.), entry["absolute_sum"])
                raw, scaled = assessment.errors(pred.state, truth)
                violations = env.check_hard_invariants(before, pred.after)
                extra = assessment.extra_checks(before, pred.after, cfg, action)
        except FloatingPointError:
            failure = dict(t=t, kind="overflow", field="metrics")
            break

        status = supply.observe(frame)
        status["raw_mae"] = status.pop("frozen_mae")
        status.update(issued=issue, prior=[_peak(o) for o in pred.full])
        active = digest(model.modules)
        eligible = status["dispatch"]
        injected = t == dev_ticket_at
        dispatch = bool((eligible or injected) and slow_path and not events and t < slots)
        status.update(eligible=eligible, dispatch=dispatch, injected=injected,
                      slow_path_ticket_id=f"ticket-{t}" if dispatch else None)
        if eligible and not dispatch:
            status["drift_level"] = "fast_path_calibrated" if status["fit"] else "normal"
        if dispatch:
            supply.sent = t
            child, event = _plan_edit(supply, status, model, propose, injected, before, cfg, action,
                                      roles, calls)
            events.append(event)
            if child is not None:
                model = child
                calls["switches"] += 1
                status["switch"] = True
                supply.reset({"child": event["child"]})
        requested = action["slice_w_req"]
        competing = (requested.sum(axis=1) > 1.) & ((requested > 0).sum(axis=1) >= 2) & truth.alive
        rows.append(dict(t=t, version=active, forecast=forecast, outcome=panel.fingerprint(panel.state_dict(truth, cfg)),
                         transition_ns=pred.transition_ns, view_audit_ns=pred.view_audit_ns,
                         publish_ns=published-start, elapsed_ns=perf_counter_ns()-start,
                         obs=pred.audit, local=local, rmse=raw, scaled=scaled, cvr=violations,
                         reference_cvr=measure.cvr_violations, extra=extra, competing=int(competing.sum()),
                         visible_departures=int((~truth.alive).sum()), packets=packets, c2=status))
        if emit is not None:
            emit(rows[-1])
        before = pred.after
    return dict(**header, completed=len(rows) == slots, failure=failure, calls=calls, events=events,
                rows=rows, **_summary(rows, ss_ib))
