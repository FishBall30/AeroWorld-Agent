"""Evaluator bridge to the offline TruthBench simulator.

Only a node's Receipt is an actor input. Frame is an ordered delivery batch.
The World, schedule, simulation snapshots and competition log stay evaluator-side.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import fsum
from pathlib import Path

import numpy as np

from truth_bench import AeroNetTruthEnv, GlobalState, LinkType, LocalObservation
from truth_bench.env import DEFAULT_LINK_SPECS

_C2 = DEFAULT_LINK_SPECS[LinkType.C2]
C2_MAX_MBPS = _C2.bw_nom_hz * _C2.mcs_max_bps_hz * 1e-6


@dataclass(frozen=True, slots=True)
class Receipt:
    node: int
    alive: bool
    cap: float
    sla: float | None
    queue_mb: float
    quota: float


@dataclass(frozen=True, slots=True)
class Frame:
    t: int
    receipts: tuple[Receipt, ...]


def _receipt(obs: LocalObservation) -> Receipt:
    """Local peak C2 supply and equal-weight incident-subnet SLA.

    The initial geometry has no completed service. Empty C2 supply is zero.
    Incoming and outgoing flows both count in the local task summaries.
    """
    if not obs.self_state["alive"]:
        return Receipt(obs.node_id, False, 0., None, 0., 0.)
    cap = max((obs.link_summaries[j].get("cap_c2", 0.)
               for j in obs.visible_link_neighbors), default=0.)
    tasks = [obs.subnet_summaries[m] for m in obs.authorized_subnets]
    scores = [x["local_sla"] for x in tasks if x["local_sla"] is not None]
    sla = fsum(scores) / len(scores) if obs.step_t and scores else None
    queue = fsum(x["local_queue_mb"] for x in tasks)
    quota = fsum(obs.self_state["slice_w"])
    if (not 0 <= cap <= C2_MAX_MBPS or not 0 <= queue < float("inf")
            or not 0 <= quota <= 1. + 1e-12 or (sla is not None and not 0 <= sla <= 1)):
        raise ValueError("Invalid local receipt")
    return Receipt(obs.node_id, True, cap, sla, queue, quota)


def _observe(env: AeroNetTruthEnv, t: int) -> tuple[Frame, np.ndarray]:
    """Each currently allocated local subnet requests one unit next slot."""
    requests = np.zeros((env.n_nodes, env.n_subnets))
    receipts = []
    for node in range(env.n_nodes):
        obs = env.get_local_obs(node)
        if obs.node_id != node or obs.step_t != t:
            raise ValueError("Mismatched observation clock or node")
        receipt = _receipt(obs)
        receipts.append(receipt)
        if receipt.alive:
            for m, w in zip(obs.authorized_subnets, obs.self_state["slice_w"], strict=True):
                if w > 0.:
                    requests[node, m] = 1.
    return Frame(t, tuple(receipts)), requests


def _audit(env: AeroNetTruthEnv, requests: np.ndarray, nxt: GlobalState, violations: int) -> dict:
    """Score the actual joint transition against its pre-slot snapshot."""
    totals = requests.sum(axis=1)
    contested = totals > 1.
    expected = requests / np.maximum(totals[:, None], 1.)
    if not np.allclose(nxt.slice_w, expected, rtol=0., atol=1e-12):
        raise ValueError("Unexpected slice projection")
    # Count only concurrent demand on a positive-capacity directed band.
    # A contested source is served if two distinct subnets obtain service.
    prior = env.get_global_state()
    served = np.zeros_like(requests, dtype=bool)
    links = {}
    for f in env.flows:
        k, i, j = f.flow_id, f.src_node, f.dst_node
        if nxt.flow_rate_mbps[k] > 0.:
            served[i, f.subnet_id] = True
        link = (i, j, int(nxt.flow_band[k]))
        demand = prior.queue_mb[k] / env.dt_s + f.arrival_rate_mbps
        if demand > 0. and nxt.cap_mbps[link] > 0.:
            links.setdefault(link, []).append(demand)
    shared = {link: ds for link, ds in links.items() if len(ds) > 1}
    return dict(t=nxt.step_t, nodes=env.n_nodes, subnets=env.n_subnets, flows=env.n_flows,
                requesting_nodes=int(np.count_nonzero(totals)), requests=int(totals.sum()),
                contested_nodes=int(contested.sum()),
                served_contested_nodes=int(np.count_nonzero(contested & (served.sum(axis=1) > 1))),
                shared_links=len(shared),
                overloaded_links=sum(fsum(ds) > float(nxt.cap_mbps[key]) for key, ds in shared.items()),
                cvr_violations=int(violations))


def _advance(env: AeroNetTruthEnv, requests: np.ndarray):
    """Keep the previous simulator and RNG untouched for same-slot probes."""
    branch = deepcopy(env)
    action = branch.default_action()
    action.slice_w_req = requests.copy()
    state, metrics = branch.step(action)
    return branch, state, metrics


class World:
    def __init__(self, path: Path, seed: int):
        if seed is None:
            raise ValueError("An explicit trial seed is required")
        self._env = AeroNetTruthEnv.from_yaml(path)
        spec = self._env.link_specs[LinkType.C2]
        if spec.bw_nom_hz * spec.mcs_max_bps_hz * 1e-6 != C2_MAX_MBPS:
            raise ValueError("Non-reference C2 capacity scale")
        self._env.reset(seed=seed)
        self._frame, self._requests = _observe(self._env, 0)
        self._previous = self._audit = None

    def observe(self) -> Frame:
        return self._frame

    def step(self) -> Frame:
        if self._frame.t >= self._env.horizon:
            raise RuntimeError("Episode complete")
        branch, state, metrics = _advance(self._env, self._requests)
        audit = _audit(self._env, self._requests, state, metrics.cvr_violations)
        frame, requests = _observe(branch, self._frame.t + 1)
        self._previous = self._env, self._requests
        self._env, self._requests = branch, requests
        self._frame, self._audit = frame, audit
        return frame

    def competition(self) -> dict:
        """Evaluator only. Detached counters for the last completed slot."""
        if self._audit is None:
            raise RuntimeError("No completed slot")
        return self._audit.copy()

    def probe(self, t: int, node: int, scale: float) -> Receipt:
        """Replay only the just-completed slot, scaling this node's requests.

        With k unit requests the projected total is min(1, k * scale).
        Zero cancels all outgoing slices, one repeats the factual transition.
        Incoming traffic and physical C2 supply are outside this intervention.
        """
        if (self._previous is None or type(t) is not int or t != self._frame.t
                or type(node) is not int or not 0 <= node < len(self._frame.receipts)
                or type(scale) not in (int, float) or not 0. <= scale <= 1.):
            raise ValueError("Invalid same-slot quota probe")
        env, original = self._previous
        requests = original.copy()
        requests[node] *= scale
        branch, state, metrics = _advance(env, requests)
        obs = branch.get_local_obs(node)
        if state.step_t != t or obs.step_t != t or obs.node_id != node or metrics.cvr_violations:
            raise ValueError("Invalid probe transition")
        return _receipt(obs)
