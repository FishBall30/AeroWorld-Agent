"""Evaluator-side two-hop extension of the frozen synthetic network.

The route action is separate from JointAction. Both hops use the requested
band and share airtime with direct flows in the same directed link/slice.
One additional bounded FIFO per flow resides at its selected relay. All
queues are in Mbit, all allocations in Mbit/s and path delays in ms.
"""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import replace
from math import fsum

import numpy as np

from truth_bench import AeroNetTruthEnv, GlobalState, JointAction, StepMetrics
from truth_bench.links import SPEED_OF_LIGHT_MPS, flow_groups
from truth_bench.mission_dag import step_mission
from truth_bench.truth_perceptor import record_reports


def allocate_hops(src, dst, band, subnet, demand, priority, capacity, slice_req):
    """Priority allocation for an arbitrary list of physical hops.

    Inputs other than slice_req broadcast to [H] or [P,H]. P is the number
    of independent plans. capacity is the unsliced capacity gathered at each
    hop, equal for repeated uses of the same directed link in a plan.
    slice_req is the raw [N,M] or [P,N,M] request before projection.
    """
    i,j,k,sub,req,prio,cap = np.broadcast_arrays(src,dst,band,subnet,demand,priority,capacity)
    return prepare_hops(i,j,k,sub,prio,slice_req)(req,cap)


def prepare_hops(src, dst, band, subnet, priority, slice_req):
    """Build the public contention graph once while routes and quotas are held."""
    w = np.asarray(slice_req, dtype=float)
    if w.ndim not in (2, 3) or not np.isfinite(w).all():
        raise ValueError("Expected finite slice requests [N,M] or [P,N,M]")
    n, m = w.shape[-2:]
    arrays = np.broadcast_arrays(src, dst, band, subnet, priority)
    shape = arrays[0].shape
    if len(shape) not in (1, 2) or not n or not m:
        raise ValueError("Expected a list of hops or a batch of lists")
    if w.ndim == 3:
        shape = np.broadcast_shapes(shape, (len(w), 1))
    p = shape[0] if len(shape) == 2 else 1
    i, j, k, sub, prio = (np.broadcast_to(a, shape) for a in arrays)
    for index, limit in ((i, n), (j, n), (k, 3), (sub, m)):
        if index.dtype.kind not in "iu" or np.any(index >= limit) or np.any(index < 0):
            raise ValueError("Invalid hop or slice index")
    if not np.isfinite(prio).all() or np.any(prio <= 0):
        raise ValueError("Invalid priority")

    # A source index offset prevents any contention across candidates.
    i = i.astype(np.int64) + np.arange(p)[:, None] * n
    j, k, sub = (x.astype(np.int64, copy=False).ravel() for x in (j, k, sub))
    i = i.ravel()
    prio = prio.astype(float, copy=False).ravel()
    weights = np.maximum(0., np.broadcast_to(w, (p, n, m)).reshape(-1, m))
    total = weights.sum(axis=1)
    share = weights[i, sub] / np.maximum(1., total[i])
    over_node = total[i] > 1. + 1e-12
    sl, link = flow_groups(i, j, k, sub, n, m)

    def project(demand, capacity):
        req, cap = (np.broadcast_to(np.asarray(x,dtype=float),shape).ravel()
                    for x in (demand,capacity))
        if (not np.isfinite(req).all() or not np.isfinite(cap).all()
                or np.any(req < 0) or np.any(cap < 0)):
            raise ValueError("Invalid demand or capacity")
        budget = cap * share
        weighted = req * prio
        over_link = (np.bincount(link, weights=req)[link] > cap) | over_node
        over_slice = np.bincount(sl, weights=req)[sl] > budget
        denom = np.where(over_link, np.bincount(link, weights=weighted)[link],
                         np.bincount(sl, weights=weighted)[sl])
        rate = weighted / np.maximum(denom, 1e-12) * budget
        return np.where(over_link | over_slice, np.minimum(req, rate), req).reshape(shape)

    return project


def serve_fifo(batches, tick, dt, arrival, sent, retained, delay_ms, success):
    """Advance immutable (Mb, slot, first-hop ms, success) batches by one service.

    Truncate the unserved tail to the retained volume. The incoming batch
    can be served immediately, but an older batch always departs first.
    Immutable tuples also let MPC candidates share the pre-decision state.
    """
    if arrival > 0.:
        batches = (*batches, (arrival, tick, delay_ms, success))
    served, latency, reliability, kept = [], [], [], []
    take, keep = sent, retained
    for amount, born, delay, probability in batches:
        if take > 0.:
            used = min(take, amount)
            served.append(used)
            latency.append(used * (delay + (tick - born) * 1000. * dt))
            reliability.append(used * probability)
            amount -= used
            take -= used
        if amount > 0. and keep > 0.:
            saved = min(amount, keep)
            kept.append((saved, born, delay, probability))
            keep -= saved
        if take <= 0. and keep <= 0.:
            break
    if take > 1.e-9 or keep > 1.e-9:
        raise ArithmeticError("Relay batch underflow")
    if keep > 0. and batches:  # Sub-bit rounding in the scalar balance.
        if kept:
            kept[-1] = (kept[-1][0] + keep, *kept[-1][1:])
        else:
            kept.append((keep, *batches[-1][1:]))
    if served:
        total = fsum(served)
        delay_ms, success = fsum(latency) / total, fsum(reliability) / total
    return tuple(kept), delay_ms, success


class RelayPlant:
    """Own the relay FIFOs and advance the wrapped environment exactly once.

    None selects the bitwise native transaction, leaving the separate relay
    FIFO unserved. Use an explicit -1 vector to drain and switch to direct.
    A route change drains any old relay first, without injecting more bits
    into it. New arrivals wait at the source until the next decision. A dead
    relay loses its contents, recorded as overflow-equivalent drops. Only
    the evaluator may inspect the environment, never the controller.
    """

    def __init__(self, env: AeroNetTruthEnv):
        self.env = env
        self._clear()

    def _clear(self):
        f = self.env.n_flows
        self._debt = np.zeros(f)
        self._node = np.full(f, -1, dtype=np.int64)
        self._batches = [()] * f

    @property
    def relay_debt_mb(self):
        return self._debt.copy()

    @property
    def relay_node(self):
        return self._node.copy()

    def reset(self, *args, **kwargs):
        initial = self.env.reset(*args, **kwargs)
        self._clear()
        return initial

    def _routes(self, requested, visible):
        env = self.env
        if requested is None:
            return np.full(env.n_flows, -1, dtype=np.int64)
        r = np.asarray(requested)
        if (r.shape != (env.n_flows,) or r.dtype.kind not in "iu"
                or np.any(r < -1) or np.any(r >= env.n_nodes)):
            raise ValueError("Expected one valid integer relay or -1 per flow")
        r = r.astype(np.int64)
        route = r >= 0
        if route.any():
            seen = np.asarray(visible)
            if seen.shape != (env.n_nodes, env.n_nodes) or seen.dtype != bool:
                raise ValueError("A Boolean [N,N] C2 visibility receipt is required")
            i, j = (env._flow_cache[k][route] for k in ("src", "dst"))
            nodes = r[route]
            if np.any((i == nodes) | (j == nodes)):
                raise ValueError("An endpoint cannot be its own relay")
            if (env.state.step_t == 0 or not seen[i, nodes].all()
                    or not (env.state.cap_mbps[i, nodes, 0] > 0.).all()):
                raise ValueError("Relay is not visible in the settled local C2 receipt")
        return r

    def step(self, action: JointAction | None = None, flow_relay_node=None, *,
             visible=None) -> tuple[GlobalState, StepMetrics]:
        env, cur = self.env, self.env.state
        if cur is None:
            raise RuntimeError("Call reset() before step()")
        if flow_relay_node is None:
            return env.step(action)  # Stored ticks account for elapsed native slots.
        request = self._routes(flow_relay_node, visible)
        route = np.where(self._debt > 0., self._node, request)
        routed = route >= 0
        if not routed.any():
            return env.step(action)
        act = env.default_action() if action is None else action

        # The native transaction supplies the paired physics, failure draw,
        # projected slices and radio tensors. Keep its mutable caches isolated
        # until all replacement service, report and workflow fields are valid.
        trial = copy(env)
        trial.rng, trial._rays = deepcopy(env.rng), deepcopy(env._rays)
        nxt, native = trial.step(act)
        cache, dt = env._flow_cache, env.dt_s
        src, dst, sub, band = cache["src"], cache["dst"], cache["sub"], nxt.flow_band
        idx = np.flatnonzero(routed)
        first_dst = np.where(routed, route, dst)
        drain = route != request
        req = cur.queue_mb / dt + cache["arr_rate"]
        if act.flow_rate_req is not None:
            req = np.minimum(req, act.flow_rate_req)
        req[drain] = 0.

        # Reserve both hops in one contention graph. A downstream reservation
        # cannot forward more than its old stock and admitted upstream input.
        ids = np.r_[np.arange(env.n_flows), idx]
        i, j = np.r_[src, route[idx]], np.r_[first_dst, dst[idx]]
        k, m = band[ids], sub[ids]
        cap = nxt.cap_mbps[i, j, k]
        onward = req[idx] + self._debt[idx] / dt
        if act.flow_rate_req is not None:
            onward = np.minimum(onward, act.flow_rate_req[idx])
        demand = np.r_[req, onward]
        service = allocate_hops(i, j, k, m, demand, cache["prio_w"][ids], cap, act.slice_w_req)
        first = service[:env.n_flows]
        stock = self._debt + first * dt
        service[env.n_flows:] = np.minimum(service[env.n_flows:], stock[idx] / dt)
        rate = first.copy()
        rate[idx] = service[env.n_flows:]
        left = np.maximum(0., stock - rate * dt)
        lost = routed & ~nxt.alive[first_dst]
        debt = np.where(lost, 0., np.minimum(left, env.max_queue_mb))
        relay_drop = left - debt
        source = np.maximum(0., cur.queue_mb + (cache["arr_rate"] - first) * dt)
        queue = np.minimum(source, env.max_queue_mb)
        drop = source - queue + relay_drop

        # FIFO service. Retain first-hop quality and elapsed time for the
        # unsent volume. An old-only departure never fabricates a fresh sample.
        old_sent = np.minimum(self._debt, rate * dt)
        new_sent = rate * dt - old_sent
        distance = np.maximum(np.linalg.norm(nxt.pos[i] - nxt.pos[j], axis=1), 10.)
        prop = distance / SPEED_OF_LIGHT_MPS * 1000.
        success = 1. - .05 * np.exp(-.35 * np.maximum(nxt.sinr_linear[i, j, k], 0.))
        hop_delay = prop[:env.n_flows] + 1000. * queue / np.maximum(first, 1e-6)
        hop_ok = success[:env.n_flows]
        delay, phy_ok = hop_delay.copy(), hop_ok.copy()
        batches = self._batches.copy()
        for flow in np.flatnonzero((self._debt > 0.) | (debt > 0.)):
            batches[flow], delay[flow], phy_ok[flow] = serve_fifo(
                batches[flow], nxt.step_t, dt, first[flow] * dt, rate[flow] * dt,
                debt[flow], hop_delay[flow], hop_ok[flow])
        delay[idx] += prop[env.n_flows:] + 1000. * debt[idx] / np.maximum(rate[idx], 1e-6)
        phy_ok[idx] *= success[env.n_flows:]
        if env.extra_delay:
            delay[env.target_flow] += env.extra_delay
        queue_loss = np.clip(drop / np.maximum(cache["arr_rate"] * dt, 1e-9), 0., 1.)
        plr = np.where(rate > 0., np.clip(1. - (1. - queue_loss) * phy_ok, 0., 1.), 1.)
        draw = np.random.default_rng([env._report_seed, nxt.step_t, 0x414f49]).random(env.n_flows)
        delivered = (rate > 0.) & (new_sent > 0.) & (draw >= plr)
        age = np.where(delivered, delay * 1e-3 + dt, cur.flow_aoi_s + dt)
        sla = ((rate >= cache["min_rate"] - 1e-9) & (delay <= cache["max_delay"] + 1e-9)
               & (plr <= cache["max_plr"] + 1e-9))
        nxt.queue_mb, nxt.drop_mb, nxt.flow_rate_mbps = queue, drop, rate
        nxt.flow_delay_ms, nxt.flow_plr, nxt.flow_aoi_s = delay, plr, age
        nxt.flow_sla_ok, nxt.flow_delivered = sla, delivered
        if env._history_slots:
            reports = record_reports(cur, dt, band, delay, delivered)
            nxt.report_history = (*cur.report_history, reports)[-env._history_slots:]
        nxt.dag_progress, nxt.subnet_closed, nxt.subnet_lct_s = step_mission(
            cur.dag_progress, cur.subnet_closed, cur.subnet_lct_s, sla & delivered, age,
            env.subnets, env.flows, nxt.step_t, dt, env.aoi_max_s, env._mission_plan)

        # Audit physical hops jointly. The native C2d check assumes one direct
        # hop per flow, so its endpoint roster cannot be used for relay rates.
        sl, link = flow_groups(i, j, k, m, env.n_nodes, env.n_subnets)
        budget = cap * nxt.slice_w[i, m]
        residual = cur.queue_mb + self._debt + cache["arr_rate"] * dt - (queue + debt + drop + rate * dt)
        balance = float(np.max(np.abs(residual)))
        if (not np.isfinite([queue, debt, drop, rate, delay, plr, age, residual]).all()
                or balance > 1e-9 or (service < 0.).any() or (delivered & (rate <= 0.)).any()
                or (np.bincount(link, weights=service)[link] > cap + 1e-9).any()
                or (np.bincount(sl, weights=service)[sl] > budget + 1e-9).any()):
            raise ArithmeticError("Relay queue conservation or hop capacity violated")
        crit = cache["crit"]
        metrics = replace(
            native, msr_all=float(sla.mean()), msr_critical=float(sla[crit].mean() if crit.any() else sla.mean()),
            total_throughput_mbps=float(rate.sum()), active_dedicated_channels=int(sla.sum()),
            avg_delay_ms=float(delay.mean()), avg_aoi_s=float(age.mean()),
            mean_dag_progress=float(nxt.dag_progress.mean()), subnets_closed=int(nxt.subnet_closed.sum()),
            extra=dict(relayed_flows=int(idx.size), draining_flows=int(drain.sum()),
                       relay_debt_mb=float(debt.sum()), relay_drop_mb=float(relay_drop.sum()),
                       balance_error_mb=balance))
        self._batches = batches
        self._debt, self._node = debt, np.where(debt > 0., route, -1)
        env.state, env.rng, env._rays = nxt, trial.rng, trial._rays
        return nxt.clone(), metrics
