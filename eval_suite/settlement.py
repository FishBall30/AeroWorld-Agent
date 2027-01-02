import numpy as np

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def count_active(mask):
    return int(np.count_nonzero(mask))

from math import isfinite

from eval_suite.metrics import UNITS

STATUS = ("measured", "failed", "partial", "missing", "not_run", "not_applicable")

ATTEMPT = {"compile_rate", "z3_pass_rate"}

DOWNSTREAM = {"nrmse_10", "nrmse_50", "crps_50", "cvr_pct", "obs_leakage_pct",
              "obs_bytes_ratio", "sim_speedup_x", "ood_recovery_steps", "conformal_coverage"}

B5_REASON = "B5 has no program generation stage"

def available(method, stage, metrics):
    """Require explicit terminal state. Failed grammar and failed trajectory are distinct."""
    check(type(metrics) is dict and set(metrics) == set(UNITS), "Need exactly 15 states")
    check(stage in ("not_run", "no_program", "rejected_program", "program", "no_generation"),
          "Unknown stage")
    if stage != "not_run":
        check((stage == "no_generation") == (method in ("B5", "B6")), "Inconsistent stage")
    usable, issues = set(), {}
    for name, unit in UNITS.items():
        row = metrics[name]
        check(type(row) is dict and row.get("unit") == unit and "value" in row
              and row.get("status") in STATUS, "Malformed item")
        status, value = row["status"], row["value"]
        if stage == "not_run":
            check(status == "not_run", "Data on an unstarted run")
        if value is not None:
            check(type(value) in (int, float) and value >= 0
                  and (type(value) is int or isfinite(value)), "Invalid value")
            if unit in ("ratio", "fraction", "%"):
                check(value <= (100 if unit == "%" else 1), "Out of range")
            check(not (stage in ("no_program", "rejected_program") and name in DOWNSTREAM),
                  "Trajectory absent")
        if name in ATTEMPT and status in ("measured", "failed") and value is not None:
            bit = int(status == "measured")
            check(type(row.get("n")) is int and type(row.get("d")) is int
                  and row["n"] == value == bit and row["d"] == 1, "Require a real 0/1 or 1/1 attempt")
        if stage == "no_generation" and name == "compile_rate":
            check(status in ("not_run", "not_applicable", "missing"), "No compile attempt")
        if status == "not_applicable":
            check(method == "B5" and name == "compile_rate" and value is None and
                  row.get("reason") == B5_REASON, "Unsupported exclusion")
            continue
        if status == "measured":
            check(value is not None and row.get("right_censored", False) is False,
                  "Missing or censored measurement")
            usable.add(name)
        elif status == "failed" and value is not None:
            check(name in ATTEMPT, "Invalid failure score")
            usable.add(name)
        else:
            check(value is None or status == "partial", "Unexpected imputation")
            issues[name] = status
    if stage == "no_program":
        check(metrics["compile_rate"]["status"] == "failed", "Generation failure masked")
    if stage == "rejected_program":
        check(metrics["compile_rate"]["status"] == "measured", "Unverified compilation")
    return usable, issues

from math import fsum, isclose, sqrt

from eval_suite import assessment

def delay_groups(pred_ms, ref_ms, rate_mbps, delivered):
    """Compare aligned flow delays. Membership comes solely from settled reference data."""
    check(all(isinstance(x, np.ndarray) and x.ndim == 1 and x.size and x.shape == pred_ms.shape
              for x in (pred_ms, ref_ms, rate_mbps, delivered)), "Unaligned flow vectors")
    check(delivered.dtype == bool and all(x.dtype.kind in "iuf" and np.isfinite(x).all()
          and (x >= 0).all() for x in (pred_ms, ref_ms, rate_mbps)), "Delay values or units")
    positive = rate_mbps > 0.
    check(not np.any(delivered & ~positive), "Delivery without service")
    masks = dict(all=np.ones_like(positive), zero_service=~positive, positive_service=positive,
                 delivered=delivered, positive_undelivered=positive & ~delivered)
    out = {}
    scale = assessment.SCALES["flow_delay_ms"]
    check(scale == 180., "Delay scale")
    try:
        with np.errstate(over="raise", invalid="raise", under="raise"):
            errors = np.abs(pred_ms.astype(float) - ref_ms.astype(float))
            squared = errors**2
        for name, mask in masks.items():
            n = count_active(mask)
            if not n:
                out[name] = dict(n=0, status="empty_denominator", sse_ms2=None,
                                 mae_ms=None, rmse_ms=None, normalized_rmse=None)
                continue
            total = fsum(squared[mask])
            rmse = sqrt(total/n)
            out[name] = dict(n=n, status="measured", sse_ms2=total,
                             mae_ms=fsum(errors[mask])/n, rmse_ms=rmse, normalized_rmse=rmse/scale)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("Delay outside numerical range") from exc
    for whole, a, b in (("all", "zero_service", "positive_service"),
                        ("positive_service", "delivered", "positive_undelivered")):
        children = [out[k] for k in (a, b) if out[k]["n"]]
        check(out[whole]["n"] == sum(s["n"] for s in children), "Flow counts")
        if children:
            check(isclose(out[whole]["sse_ms2"], fsum(s["sse_ms2"] for s in children),
                          rel_tol=1.e-14), "Squared errors")
    return out

from eval_suite import metrics

RECOVERY = "ood_recovery_steps"

RULE = "First five-slot mean at or after onset <= pre-onset mean + 0.05, confirm on fifth slot"

def settlements(run):
    n = run["nodes"]
    check(run["group"] == "C" and run["dev_ticket_at"] is None
          and all(e.get("injected") is False for e in run["events"]), "Require unforced C example")
    check(type(n) is int and 1 <= n <= 128 and type(run["requested"]) is int
          and run["requested"] == 50 and run["state"]["n"] == len(run["rows"]),
          "Registration or window drift")
    def valid(v):
        return type(v) in (int,float) and 0 <= v <= 1
    errors = {}
    for t,row in enumerate(run["rows"],1):
        rec = row["c2"]
        check(rec["injected"] is False and type(row["t"]) is type(rec["t"]) is int
              and row["t"] == rec["t"] == t, "Settlement clock")
        links = row["visible_c2_mbps"]
        check(len(links) == len(rec["y"]) == n
              and all(type(x) in (int,float) and 0 <= x <= 20 for v in links for x in v)
              and all(map(valid,rec["y"]))
              and rec["y"] == [max(v,default=0.)/20 for v in links], "Viewer-supply denominator")
        issue = rec["issued"]
        if t == 1:
            check(issue is rec["mae"] is None, "No first-slot settlement")
            continue
        check(type(issue) is dict and type(issue["origin"]) is int and issue["origin"] == t-1
              and len(issue["point"]) == n and all(map(valid,issue["point"])), "Publication clock")
        error = fsum(abs(p-y) for p,y in zip(issue["point"],rec["y"],strict=True))/n
        check(valid(rec["mae"]) and error == rec["mae"], "Settlement mismatch")
        errors[t] = error
    return errors

def recovery(run,d):
    check(type(d) is int and 3 <= d <= 50, "Invalid first affected slot")
    errors = settlements(run)
    last = len(run["rows"])
    trace = dict(onset=d, registered_nodes=run["nodes"], last=last, observed_slots=max(0,last-d+1),
                 gate4_assessed=False, errors={str(t):v for t,v in errors.items()})
    if last < 50:
        # A partial prefix must never be submitted to the old extractor as a completed recovery.
        original = metrics.extract(online_result=run)[RECOVERY]
        check(original["status"] == "not_run" and not run["completed"], "Unfinished run")
        missing = dict(original,status="missing",reason="interruption",right_censored=False)
        return dict(trace,metric=missing,blocked=True,confirmed=None,windows=[])
    pre = fsum(errors[t] for t in range(2,d))/(d-2)
    limit = pre+.05
    windows = []
    confirmed = None
    for first in range(d,47):
        value = fsum(errors[t] for t in range(first,first+5))/5
        windows.append(dict(first=first, end=first+4, mean=value))
        if value <= limit:
            confirmed = first+4
            break
    spec = dict(rule=RULE, onset=d,recovered_at=confirmed)
    values = metrics.extract(online_result=run,recovery=spec)
    item = values[RECOVERY]
    usable, missing = available("full","program",values)
    censored = confirmed is None
    check(item["status"] == ("failed" if censored else "measured")
          and item["value"] == (None if censored else confirmed-d+1)
          and item["right_censored"] is censored and (RECOVERY in missing) == censored
          and (RECOVERY in usable) != censored, "Recovery status drift")
    return dict(trace,baseline=pre, limit=limit, metric=item, blocked=censored,
                confirmed=confirmed,windows=windows)
