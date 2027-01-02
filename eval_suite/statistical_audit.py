from fractions import Fraction

import numpy as np

def signed_tests(pairs):
    """Enumerate the conditional signed-rank null using doubled midranks.

    Positive differences favor the focal arm. Omit exact zeros. An entirely
    tied contrast is retained with p=1, including in the Holm family size.
    """
    tests = {}
    for label, diffs in pairs.items():
        if not len(diffs) or not np.isfinite(diffs).all():
            raise ValueError(label)
        x = [float(v) for v in diffs if v]
        a = list(map(abs, x))
        ranks = [1 + 2*sum(y < v for y in a) + a.count(v) for v in a]
        observed = abs(sum(r if v > 0 else -r for r, v in zip(ranks, x, strict=True)))
        sums = {0: 1}
        for r in ranks:
            nxt = {}
            for s, count in sums.items():
                for t in (s-r, s+r):
                    nxt[t] = nxt.get(t, 0) + count
            sums = nxt
        p = Fraction(sum(n for s, n in sums.items() if abs(s) >= observed), 2**len(x))
        tests[label] = dict(win=sum(v > 0 for v in x), loss=sum(v < 0 for v in x),
                            tie=len(diffs)-len(x), exact=str(p), p=float(p),
                            delta=list(map(float, diffs)), absolute_rank_sum_x2=observed)
    running = Fraction()
    for i, row in enumerate(sorted(tests.values(), key=lambda c: c["p"])):
        running = max(running, min(Fraction(1), Fraction(row["exact"])*(len(tests)-i)))
        row.update(holm=float(running), holm_exact=str(running))
    return tests

from eval_suite import panel

from truth_bench.env import DEFAULT_LINK_SPECS

from truth_bench.links import flow_groups, project_simplex_slice_weights

SIZE = ("n_nodes", "n_subnets", "n_flows")

DIAGNOSTICS = ("nrmse_10", "nrmse_50", "crps_50", "cvr_pct")

def _require(test, message):
    if not test:
        raise ValueError(message)

def project_b5(predicted, cfg):
    """Pointwise postprocessing of one raw B5 output. No recurrent feedback.

    Predicted service is desired service here. No true capacity, delivery draw,
    traffic or subsequent observation enters this diagnostic. Queues, delays,
    SLA, AoI and DAG predictions remain those of the raw model.
    """
    out = panel.checked(predicted, panel.shapes(cfg), panel.FLAGS)
    n, m, f = (int(cfg[k]) for k in SIZE)
    src, dst, sub = (np.asarray(cfg[k]) for k in ("src_node", "dst_node", "subnet_id"))
    for ids, limit in ((src, n), (dst, n), (sub, m)):
        _require(ids.shape == (f,) and ids.dtype.kind in "iu" and ((0 <= ids) & (ids < limit)).all(),
                 "Invalid flow incidence")
    priority = np.asarray(cfg["priority_weight"], dtype=float)
    _require(priority.shape == (f,) and np.isfinite(priority).all() and (priority > 0).all(),
             "Invalid flow weights")
    raw = out["slice_w"]
    out["slice_w"] = project_simplex_slice_weights(raw)
    valid = out["alive"][:, None] & out["alive"][None, :]
    np.fill_diagonal(valid, False)
    cap = out["cap_mbps"]
    for k, spec in enumerate(DEFAULT_LINK_SPECS):
        gamma = np.maximum(0., out["sinr_linear"][:, :, k])
        usable = valid & (gamma >= 10**(spec.min_sinr_db/10))
        if not spec.rho_nlos:
            usable &= out["los_mat"]
        ceiling = (spec.bw_nom_hz*1.e-6 * np.clip(out["bw_scale"], .15, 1.)
                   * np.minimum(spec.mcs_max_bps_hz, np.log2(1.+gamma)))
        cap[:, :, k] = np.where(usable, np.clip(cap[:, :, k], 0., ceiling), 0.)
    band = out["flow_band"]
    sl, link = flow_groups(src, dst, band, sub, n, m)
    demand = np.maximum(0., out["flow_rate_mbps"])
    weighted = demand * priority
    capacity = cap[src, dst, band]
    quota = capacity * out["slice_w"][src, sub]
    # Frozen §2.2: a node overload also switches the denominator to the whole link.
    over_node = np.maximum(0., raw).sum(axis=1) > 1.+1.e-12
    over_link = (np.bincount(link, weights=demand)[link] > capacity) | over_node[src]
    over_slice = np.bincount(sl, weights=demand)[sl] > quota
    denominator = np.where(over_link, np.bincount(link, weights=weighted)[link],
                           np.bincount(sl, weights=weighted)[sl])
    service = np.where(over_link | over_slice,
                       np.minimum(demand, weighted/np.maximum(denominator, 1.e-12)*quota), demand)
    out["flow_rate_mbps"] = service
    out["flow_delivered"] &= service > 0.
    return out
