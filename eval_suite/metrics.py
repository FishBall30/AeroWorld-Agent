"""extraction for development, without formal ranking or imputation.

Counts refer to one run unless explicitly scoped to the independent B panel.
The caller binds the records to the same intervention, workload and model.
An absent record is different from a completed negative trial. Only a
negative Boolean attempt contributes a failed 0/1. All unavailable values
are JSON null. Never aggregate successful prefixes as complete trajectories.
"""
from __future__ import annotations

from math import fsum, isclose

import numpy as np

from eval_suite.panel import STATE


UNITS = dict(compile_rate="fraction", z3_pass_rate="fraction", cvr_pct="%",
             obs_leakage_pct="%", nrmse_10="dimensionless", nrmse_50="dimensionless",
             crps_50="Mb/s", causal_id_acc="fraction", probe_steps="queries/trial",
             ood_recovery_steps="slots", conformal_coverage="fraction", obs_bytes_ratio="ratio",
             token_cost_usd="USD", wall_time_s="s", sim_speedup_x="x")
METRICS = tuple(UNITS)


def _number(x, *, positive=False):
    if type(x) not in (float, int) or not 0 <= x < float("inf") or (positive and x == 0):
        raise ValueError("Expected a finite nonnegative measurement")
    return x


def _count(x, *, minimum=0):
    if type(x) is not int or x < minimum:
        raise ValueError("Invalid count")
    return x


def _item(key, status, value=None, **data):
    if value is not None:
        _number(value)
    return dict(status=status, value=value, unit=UNITS[key], **data)


def _attempt(key, passed, scope):
    if type(passed) is not bool:
        raise ValueError("An attempted check needs a Boolean outcome")
    return _item(key, "measured" if passed else "failed", float(passed),
                 n=int(passed), d=1, scope=scope)


def _ratio(key, n, d, scope, status="measured", **data):
    if _count(n) > _count(d) and key != "probe_steps":
        raise ValueError("Count exceeds denominator")
    if not d:
        return _item(key, "missing", n=n, d=0, scope=scope, **data)
    return _item(key, status, (100 if UNITS[key] == "%" else 1)*n/d,
                 n=n, d=d, scope=scope, **data)


def _causal(out, causal):
    n = _count(causal["n"], minimum=1)
    probes = _count(causal["total_probes"])
    correct = _count(causal["correct"])
    active = causal.get("active")
    if (active is not None and type(active) is not bool or active is False and probes
            or probes > 10*n):
        raise ValueError("Invalid diagnosis policy or probe budget")
    identified = _count(causal["identified"]) if "identified" in causal else None
    if identified is not None and not correct <= identified <= n:
        raise ValueError("Invalid identified count")
    for key, top in (("causal_id_acc", correct), ("probe_steps", probes)):
        if key in causal and not isclose(_number(causal[key]), top/n, rel_tol=1.e-12):
            raise ValueError("Conflicting diagnosis summary")
        out[key] = _ratio(key, top, n, "Independent B diagnosis including unresolved trials",
                          identified=identified, active=active)


def _rates(pair):
    """Exact CRPS of each point mass, averaged over flows at slot 50."""
    predicted, observed = (np.asarray(x) for x in pair)
    if (predicted.ndim != 1 or not len(predicted) or predicted.shape != observed.shape
            or any(x.dtype.kind not in "iuf" or not np.isfinite(x).all()
                   for x in (predicted, observed)) or (observed < 0).any()):
        raise ValueError("Expected aligned finite per-flow rates")
    d = len(predicted)
    value = fsum(abs(float(x)-float(y))/d for x, y in zip(predicted, observed, strict=True))
    return _item("crps_50", "measured", value, d=d, scope="Development slot 50 point mass per flow")


def _endpoints(out, state, slots, requested, status):
    for h in (10, 50):
        key = f"nrmse_{h}"
        if slots < h:
            if h <= requested:
                out[key] = _item(key, "failed", reached=slots, requested=requested)
            if h == 50:
                out["crps_50"] = _item("crps_50", out[key]["status"], reached=slots, requested=requested)
            continue
        values = state.get("scaled", {}).get(str(h), {})
        if set(values) != set(STATE):
            out[key] = _item(key, "missing", scope="All 22 fixed-scale field errors required")
        else:
            mean = fsum(_number(values[k])/len(STATE) for k in STATE)
            out[key] = _item(key, status, mean, d=len(STATE),
                             scope=f"Development slot {h}, equal mean of 22 fixed-scale RMSEs")
        if h == 50:
            out["crps_50"] = _item("crps_50", "missing", scope="Slot 50 per-flow rate pair required")


def _rollout(out, run):
    state = run.get("state", run)
    slots = _count(state["n"])
    requested = _count(run["requested"], minimum=1)
    failure = run.get("failure")
    if (type(run["completed"]) is not bool or slots > requested or run["completed"] != (slots == requested)
            or run["completed"] != (failure is None)):
        raise ValueError("Inconsistent trajectory length or failure status")
    status = "measured" if run["completed"] else "partial"
    _endpoints(out, state, slots, requested, status)
    if run.get("dev_ticket_at") is not None:
        out["ood_recovery_steps"] = _item("ood_recovery_steps", "not_applicable",
                                          scope="Scheduled development ticket")
    if not slots:
        keys = ["cvr_pct", "obs_leakage_pct"]
        if "packets" in run:
            keys.append("obs_bytes_ratio")
        if "c2" in run:
            keys.append("conformal_coverage")
        for key in keys:
            out[key] = _item(key, "failed", d=0, requested=requested)
        return
    out["cvr_pct"] = _ratio("cvr_pct", state["cvr_slots"], slots, "Completed slots with any hard violation",
                            status, requested=requested)
    obs = state["obs"]
    out["obs_leakage_pct"] = _ratio("obs_leakage_pct", obs["violating_viewers"], obs["viewers"],
                                    "Viewer-slots flagged by the paired visibility test", status,
                                    slots=slots, requested=requested)
    if failure and failure.get("kind") == "visibility":
        # The rejected observation is not in the prefix. Its violation count
        # is unavailable and a visible-value mismatch alone need not be a leak.
        out["obs_leakage_pct"] = _item("obs_leakage_pct", "failed", scope="Rejected view unscored",
                                      prefix_n=obs["violating_viewers"], prefix_d=obs["viewers"])
    if "packets" in run:
        p = run["packets"]
        d = _count(p["messages"])
        if d:
            sent, full = _count(p["bytes"], minimum=d), _count(p["full_bytes"], minimum=d)
            ratio = _number(p["mean_ratio"], positive=True)
            if sent > full or ratio > 1 or d != obs["viewers"]:
                raise ValueError("Inconsistent encoded packet accounting")
            out["obs_bytes_ratio"] = _item("obs_bytes_ratio", status, ratio, d=d,
                                            bytes=sent, full_bytes=full,
                                            scope="Mean per-message encoded/authorized byte ratio")
        else:
            out["obs_bytes_ratio"] = _item("obs_bytes_ratio", "missing", d=0)
    else:
        out["obs_bytes_ratio"] = _item("obs_bytes_ratio", "missing",
                                        scope="Encoded messages required, dense array memory excluded")
    if "c2" in run:
        c = run["c2"]["coverage"]
        due, hit = _count(c["due"]), _count(c["hit"])
        censored = _count(c["right_censored"])
        empty, selected, selected_hit = (_count(c[k]) for k in ("empty", "selected_due", "selected_hit"))
        if (selected_hit > min(selected, hit) or selected-selected_hit > due-hit-empty
                or "forecast_nodes" in run["c2"] and
                due+censored != _count(run["c2"].get("horizons", 15), minimum=1)*_count(run["c2"]["forecast_nodes"])):
            raise ValueError("Inconsistent matured interval counts")
        out["conformal_coverage"] = _ratio(
            "conformal_coverage", hit, due, "Pooled due C2 tickets across horizons, empty sets count as misses",
            status, empty=empty, right_censored=censored, selected_hit=selected_hit,
            selected_due=selected, selected_rate=selected_hit/selected if selected else None)


def extract(*, online_result: dict | None = None, formal_result: dict | None = None,
            compiled: bool | None = None, causal: dict | None = None,
            cost_usd: float | None = None, wall_time_s: float | None = None,
            rate_pair_50=None, paired_seconds=None, recovery=None, not_applicable=()) -> dict:
    """Return all 15 metrics. No model calls, time estimation or price lookup.

    online_result accepts panel_online.online or the direct assessment.run
    result. rate_pair_50 is (forecast, truth) for flow_rate_mbps at slot 50.
    paired_seconds is (reference, candidate) for matching simulation-only
    runs. Supply cost_usd only from explicit generation-cost evidence.
    recovery, if provided, needs a stated rule, onset and first confirmed
    slot, using one-based slot indices. An unconfirmed event has recovered_at
    set to None and is right-censored. A switch alone is not recovery.
    not_applicable contains explicitly excluded metric names for this arm.
    """
    out = {k: _item(k, "not_run") for k in METRICS}
    if compiled is not None:
        out["compile_rate"] = _attempt("compile_rate", compiled, "One compilation attempt")
    if formal_result is not None:
        f = formal_result
        if "checks" in f:
            statuses = {k: v["status"] for k, v in f["checks"].items()}
            expected = {k: "proved" for k in ("C1", "C2", "mission", "C4", "hidden_zero")}
            if f["ok"] != (statuses == dict(expected, C3="checked")):
                raise ValueError("Inconsistent projected verdict")
        out["z3_pass_rate"] = _attempt("z3_pass_rate", f["ok"], "One bounded projected audit")
    if causal is not None:
        _causal(out, causal)
    if online_result is not None:
        _rollout(out, online_result)
    if rate_pair_50 is not None:
        if online_result is None or online_result.get("state", online_result)["n"] < 50:
            raise ValueError("Slot 50 was not reached")
        out["crps_50"] = _rates(rate_pair_50)
    if recovery is not None:
        if (online_result is None or online_result.get("dev_ticket_at") is not None
                or not isinstance(recovery["rule"], str) or not recovery["rule"].strip()):
            raise ValueError("Recovery requires a non-injected run and specified rule")
        onset = _count(recovery["onset"], minimum=1)
        end = recovery["recovered_at"]
        last = online_result.get("state", online_result)["n"]
        if onset > last or end is not None and _count(end, minimum=onset) > last:
            raise ValueError("Recovery outside observed trajectory")
        out["ood_recovery_steps"] = _item(
            "ood_recovery_steps", "failed" if end is None else "measured",
            None if end is None else end-onset+1, right_censored=end is None,
            onset=onset, last=last, scope=recovery["rule"])
    if cost_usd is not None:
        out["token_cost_usd"] = _item("token_cost_usd", "measured", _number(cost_usd),
                                      scope="Caller-supplied generation cost")
    if wall_time_s is not None:
        out["wall_time_s"] = _item("wall_time_s", "measured", _number(wall_time_s, positive=True))
    if paired_seconds is not None:
        reference, candidate = (_number(x, positive=True) for x in paired_seconds)
        out["sim_speedup_x"] = _item("sim_speedup_x", "measured", reference/candidate,
                                      reference_s=reference, candidate_s=candidate,
                                      scope="Paired simulation only")
    for k in not_applicable:
        if k not in out or out[k]["status"] not in {"not_run", "missing", "not_applicable"}:
            raise ValueError("Unexpected exclusion or attempt to suppress evidence")
        out[k] = _item(k, "not_applicable")
    return out
