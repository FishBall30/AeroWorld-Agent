"""Recompute relay service from logged decisions with independent FIFO deques.

The radio state is read after each replayed transition. Group demands, hop
allocations, inventories, path metrics and SLA outcomes are recomputed without
calling the relay plant's allocator or cohort implementation.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import json
from math import fsum
from statistics import mean

import numpy as np
from scipy.spatial.distance import cdist

from truth_bench.links import SPEED_OF_LIGHT_MPS
from truth_bench.mission_dag import step_mission


EPS = 1.e-8

def check(ok, message):
    if not ok:
        raise ValueError(message)
DELAY_TOL_MS = 1.e-8
PROB_TOL = 1.e-12


@dataclass
class Cohort:
    mb: float
    tick: int
    delay_ms: float
    success: float


class Inventory:
    """A flow occupies one relay until its old stock has drained or is lost."""

    def __init__(self):
        self.batches = deque()

    def volume(self):
        return fsum(b.mb for b in self.batches)

    def step(self, tick, prior, arrival, outflow, retained, delay_ms, success):
        """All volumes are Mbit. The plant has exactly one second per slot."""
        q = self.batches
        check(min(prior, arrival, outflow, retained, delay_ms, success) >= 0.
              and success <= 1. and abs(self.volume() - prior) <= EPS
              and outflow + retained <= prior + arrival + EPS, "FIFO volume mismatch")
        check(not q or q[-1].tick < tick, "FIFO clock")
        if arrival > 0.:
            q.append(Cohort(arrival, tick, delay_ms, success))
        # Only served cohorts contribute path attributes. An older sample
        # gains a full slot of age at every tick, including its service tick.
        remaining = outflow
        delay_terms, success_terms, portions = [], [], []
        latest = q[-1] if q else None
        while q and remaining > 0.:
            head = q[0]
            take = min(remaining, head.mb)
            portions.append(take)
            delay_terms.append(take * (head.delay_ms + 1000. * (tick - head.tick)))
            success_terms.append(take * head.success)
            remaining -= take
            head.mb -= take
            if head.mb == 0.:
                q.popleft()
        check(remaining <= EPS, "FIFO underflow")
        # On overflow, discard newest arrivals first. A failed relay loses
        # its entire remaining stock as specified by the physical transition.
        if retained == 0.:
            q.clear()
        else:
            # Reserve the oldest prefix. Remove the youngest suffix including
            # a possible fractional tail. Reconcile only sub-nanobit residue.
            space = retained
            for index, batch in enumerate(q):
                if batch.mb >= space:
                    batch.mb = space
                    while len(q) > index + 1:
                        q.pop()
                    space = 0.
                    break
                space -= batch.mb
            check(space <= 1.e-9, "FIFO retention underflow")
            if space > 0.:
                if q:
                    q[-1].mb += space
                else:
                    check(latest is not None, "Missing FIFO metadata")
                    latest.mb = space
                    q.append(latest)
        check(abs(self.volume() - retained) <= EPS, "FIFO closing volume mismatch")
        if outflow == 0.:
            return delay_ms, success
        used = fsum(portions)
        check(used > 0., "No recorded cohort for service")
        return fsum(delay_terms) / used, fsum(success_terms) / used


def _allocate(src, dst, band, sub, demand, prio, cap, quota):
    """Independent single-plan §2.2 allocation using per-key accumulators."""
    weights = np.maximum(0., quota)
    total = weights.sum(axis=1)
    budget = cap * (weights[src, sub] / np.maximum(1., total[src]))
    weighted = prio * demand
    link = (src * len(weights) + dst) * 3 + band

    def sums(keys):
        _, ix = np.unique(keys, return_inverse=True)
        amounts = np.zeros((len(ix), 2))
        np.add.at(amounts[:, 0], ix, demand)
        np.add.at(amounts[:, 1], ix, weighted)
        return amounts[ix].T

    link_load, link_weight = sums(link)
    slice_load, slice_weight = sums(link * weights.shape[-1] + sub)
    over = (link_load > cap) | (total[src] > 1. + 1.e-12)
    denominator = np.where(over, link_weight, slice_weight)
    projected = np.minimum(demand, weighted / np.maximum(denominator, 1.e-12) * budget)
    return np.where(over | (slice_load > budget), projected, demand)


def routed_inputs(env, before, state, action, request, prior, owner, debt):
    """Reconstruct both reserved hops and direct flows independently."""
    f = env.n_flows
    cache = env._flow_cache
    src, dst = cache["src"], cache["dst"]
    via = np.where(prior > 0., owner, request)
    idx = np.flatnonzero(via >= 0)
    check(env.dt_s == 1. and not env.extra_delay, "Incompatible relay fixture")
    limit = action.flow_rate_req
    desired = np.minimum(before.queue_mb + cache["arr_rate"], limit)
    desired[via != request] = 0.
    demand = np.r_[desired, np.minimum(desired[idx] + prior[idx], limit[idx])]
    i = np.r_[src, via[idx]]
    j = np.r_[np.where(via >= 0, via, dst), dst[idx]]
    ids = np.r_[np.arange(f), idx]
    k = state.flow_band[ids]
    rates = _allocate(i, j, k, cache["sub"][ids], demand, cache["prio_w"][ids],
                      state.cap_mbps[i, j, k], action.slice_w_req)
    first = rates[:f]
    expected = first.copy()
    expected[idx] = np.minimum(rates[f:], first[idx] + prior[idx])
    check(np.array_equal(expected, state.flow_rate_mbps), "Rebuilt service mismatch")
    unsettled = np.maximum(0., before.queue_mb + (cache["arr_rate"] - first))
    source = np.minimum(unsettled, env.max_queue_mb)
    stock = np.maximum(0., prior + first - expected)
    kept = np.minimum(stock, env.max_queue_mb)
    kept[idx[~state.alive[via[idx]]]] = 0.
    drop = unsettled - source + (stock - kept)
    check(np.array_equal(source, state.queue_mb) and np.array_equal(kept, debt)
          and np.array_equal(drop, state.drop_mb), "Rebuilt source or relay balance")
    distance = (np.linalg.norm(state.pos[i] - state.pos[j], axis=1) if len(idx)
                else cdist(state.pos, state.pos)[i, j])
    distance = np.maximum(distance, 10.)
    prop = distance / SPEED_OF_LIGHT_MPS * 1000.
    success = 1. - .05 * np.exp(-.35 * np.maximum(state.sinr_linear[i, j, k], 0.))
    hop_delay = prop[:f] + 1000. * source / np.maximum(first, 1.e-6)
    return idx, first, hop_delay, success[:f], prop[f:], success[f:]


class FixedActionFIFO:
    def __init__(self, row):
        self.row = row
        self.queues = [Inventory() for _ in range(row["requests"])]
        self.counts = Counter()
        self.channels, self.capacity, self.active = [], [], []
        self.max_delay_change, self.max_plr_change = 0., 0.
        self.example = None
        self.changes = []
        self.age = self.mission = None

    def observe(self, env, before, state, action, request, prior, owner, debt):
        t, cache = state.step_t, env._flow_cache
        if t == 1:
            self.age = before.flow_aoi_s
            self.mission = before.dag_progress, before.subnet_closed, before.subnet_lct_s
        rate = state.flow_rate_mbps
        idx, first, delay, success, dt2, p2 = routed_inputs(
            env, before, state, action, request, prior, owner, debt)
        for j in idx:
            # A slot without old or retained stock serves the current cohort
            # directly. This avoids manufacturing a divide/multiply roundoff.
            if prior[j] > 0. or debt[j] > 0.:
                delay[j], success[j] = self.queues[j].step(
                    t, prior[j], first[j], rate[j], debt[j], delay[j], success[j])
        delay[idx] += dt2 + 1000. * debt[idx] / np.maximum(rate[idx], 1.e-6)
        success[idx] *= p2
        loss = np.clip(state.drop_mb / np.maximum(cache["arr_rate"], 1.e-9), 0., 1.)
        plr = np.where(rate > 0., np.clip(1. - (1. - loss) * success, 0., 1.), 1.)
        check(all(abs(q.volume() - d) <= EPS for q, d in zip(self.queues, debt, strict=True)),
              "Lost FIFO inventory")
        d_err, p_err = np.abs(delay - state.flow_delay_ms), np.abs(plr - state.flow_plr)
        for j in np.flatnonzero((d_err > DELAY_TOL_MS) | (p_err > PROB_TOL)):
            self.changes.append(dict(trace=self.row["trace"], t=t, zero_based_flow=int(j),
                                     original_ms=float(state.flow_delay_ms[j]), fifo_ms=float(delay[j]),
                                     original_plr=float(state.flow_plr[j]), fifo_plr=float(plr[j])))
        if d_err.max() > self.max_delay_change:
            self.max_delay_change = float(d_err.max())
            j = int(d_err.argmax())
            self.example = dict(trace=self.row["trace"], t=t, zero_based_flow=j,
                                original_ms=float(state.flow_delay_ms[j]), fifo_ms=float(delay[j]))
        self.max_plr_change = max(self.max_plr_change, float(p_err.max()))
        draw = np.random.default_rng([env._report_seed, t, 0x414f49]).random(env.n_flows)
        delivered = (rate > np.minimum(rate, prior)) & (draw >= plr)
        self.age = np.where(delivered, delay * 1.e-3 + 1., self.age + 1.)
        sla = ((rate >= cache["min_rate"] - 1.e-9) & (delay <= cache["max_delay"] + 1.e-9)
               & (plr <= cache["max_plr"] + 1.e-9))
        self.mission = step_mission(*self.mission, sla & delivered, self.age, env.subnets, env.flows,
                                    t, 1., env.aoi_max_s, env._mission_plan)
        all_same = all(np.array_equal(a, b) for a, b in zip(
            self.mission, (state.dag_progress, state.subnet_closed, state.subnet_lct_s), strict=True))
        self.counts.update(dict(slots=1, flow_slots=env.n_flows, relayed_flow_slots=len(idx),
                                old_debt_departures=int(np.sum((prior > 0.) & (rate > 0.))),
                                delay_exact_differences=int(np.count_nonzero(d_err)),
                                plr_exact_differences=int(np.count_nonzero(p_err)),
                                aoi_exact_differences=int(np.count_nonzero(self.age != state.flow_aoi_s)),
                                delay_changed=int((d_err > DELAY_TOL_MS).sum()),
                                plr_changed=int((p_err > PROB_TOL).sum()),
                                sla_changed=int(np.count_nonzero(sla != state.flow_sla_ok)),
                                deliveries_changed=int(np.count_nonzero(delivered != state.flow_delivered)),
                                aoi_changed=int((np.abs(self.age - state.flow_aoi_s) > 1.e-11).sum()),
                                dag_slots_changed=int(not all_same)))
        self.channels.append(int(sla.sum()))
        self.capacity.append(fsum(rate[sla]))
        if state.bw_scale < .30:
            self.active.append(self.channels[-1])

    def replace(self, frozen):
        check(len(self.channels) == 50, "Incomplete cohort replay")
        active = self.active or self.channels
        return dict(frozen, channels=self.channels, active=active,
                    capacity=mean(self.capacity), msr=mean(active) / self.row["requests"])

MISMATCHES = ("delay_exact_differences", "plr_exact_differences", "aoi_exact_differences",
              "delay_changed", "plr_changed", "sla_changed", "deliveries_changed", "aoi_changed",
              "dag_slots_changed")
