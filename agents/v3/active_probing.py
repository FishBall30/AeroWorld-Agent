"""Cost-aware inference on frozen Group B service receipts.

Actions are isolated TruthBench branches. A policy sees only anonymous model
predictions and noisy receipts. The scoring label never enters its input.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from math import fsum
from statistics import mean

import numpy as np

from agents import agent4_causal_prober as legacy
from agents.online_drift import CUSUM
from agents.records import ROOT

from scripts.audit_identifiability import _same
from eval_suite.receipts import CATALOG, _bit, _workload, configs
from truth_bench import AeroNetTruthEnv

FLIP = .10
C0 = .05
LIMIT = 10
CONFIDENCE = .90
CALIBRATION = range(36101, 36111)
PAIRED = range(36201, 36213)
ONLINE = range(36301, 36313)

# The physical transition computes both LoS geometry and relay survival.
# The communication transition accounts for channel, quota and virtual delay.
TARGETS = {"terrain_los_occlusion": "step_physics", "relay_cascade": "step_physics",
           "multichannel_noise": "step_comm", "slice_quota_congestion": "step_comm",
           "delay_stall": "step_comm"}


def _catalog():
    # Preserve the ordinal price (0.1 + 0.9 * normalized magnitude).
    geometry, band, quota = CATALOG[:3]
    extra = [replace(spec, value=value, action_cost=round(.1 + .9*value/spec.value, 12))
             for spec, values in ((geometry, (350., 625., 800.)), (quota, (.025, .075, .25)))
             for value in values]
    extra.extend((replace(band, target_flow_id=-1), replace(band, value=0.)))
    return (*CATALOG, *(replace(p, probe_id=f"probe_{j:02d}") for j, p in enumerate(extra, 13)))


ACTIONS = _catalog()
COSTS = np.array([p.action_cost for p in ACTIONS])
CODES = tuple(f"{i:03b}" for i in range(8))


def _channel(p):
    """Exact binary symmetric channel on each of the three returned bits."""
    if not 0 < p < .5:
        raise ValueError("Expected a positive bit flip rate below one half")
    distance = np.array([[(i ^ j).bit_count() for j in range(8)] for i in range(8)])
    return p**distance * (1-p)**(3-distance)


def _noise(bits, seed, *context):
    # Same seed, same action, same returned bits in both arms regardless of query order.
    rng = np.random.default_rng([seed, *context])
    return "".join(str(int(b) ^ int(u < FLIP)) for b, u in zip(bits, rng.random(len(bits)), strict=True))


def information(likelihood, posterior):
    """Mutual information for each 8-category response, in bits."""
    q = np.asarray(likelihood, dtype=float)
    w = np.asarray(posterior, dtype=float)
    if (q.ndim != 3 or w.shape != (len(q),) or not np.isfinite(q).all() or (q <= 0).any()
            or (w < 0).any() or not np.isclose(w.sum(), 1.) or not np.allclose(q.sum(axis=-1), 1.)):
        raise ValueError("Invalid response law")
    mixture = np.einsum("k,kay->ay", w, q)
    return np.maximum(0., np.einsum("k,kay->a", w, q*np.log2(q/mixture)))


def infer(bank, ask, *, policy, seed):
    """Pick from the same posterior-informative set in both arms, without replacement."""
    if policy not in {"jsd_per_cost", "informative_random", "passive"}:
        raise ValueError("Unknown probing policy")
    keys = sorted(bank)
    likelihood = np.array([bank[k] for k in keys])
    if likelihood.shape != (5, len(ACTIONS), len(CODES)):
        raise ValueError("Malformed response bank")
    rng = np.random.default_rng([seed, 600])
    weights = np.full(len(keys), 1/len(keys))
    turns = []
    unused = np.ones(len(ACTIONS), dtype=bool)

    def finish(reason, winner=None):
        return dict(status=reason, policy=policy, identified_candidate=winner, turns=turns,
                    posterior=dict(zip(keys, weights.tolist(), strict=True)),
                    calls=len(turns), cost=fsum(turn["cost"] for turn in turns))

    if policy == "passive":
        return finish("passive")
    while True:
        if weights.max() >= CONFIDENCE:
            return finish("identified", keys[int(weights.argmax())])
        if len(turns) == LIMIT:
            return finish("budget")
        gain = information(likelihood, weights)
        pool = np.flatnonzero(unused & (gain > 1.e-12))
        if not len(pool):
            return finish("no_disagreement")
        score = gain / (COSTS + C0)
        index = int(pool[score[pool].argmax()] if policy == "jsd_per_cost" else rng.choice(pool))
        unused[index] = False
        turn = dict(probe=ACTIONS[index].probe_id, cost=float(COSTS[index]), jsd=float(gain[index]),
                    jsd_per_cost=float(score[index]), eligible=pool.tolist(),
                    prior=weights.tolist(), jsd_by_action=gain.tolist())
        turns.append(turn)  # Charge before requesting a receipt, even if it fails.
        bits = ask(index)
        if bits is None:
            return finish("observation_error")
        if bits not in CODES:
            raise ValueError("Invalid three-slot observation")
        probabilities = likelihood[:, index, int(bits, 2)]
        weights = weights * probabilities
        weights /= weights.sum()
        turn.update(receipt=bits, likelihood=probabilities.tolist(), posterior=weights.tolist())


class _Experiment:
    """Scorer only. Each query branches off the same settled evaluator slot."""

    def __init__(self, case, seed):
        self.seed = seed
        self.env = AeroNetTruthEnv(_workload(case))
        self.env.reset(seed=seed)
        self.t = 0
        self.tape = {}

    def step(self):
        if self.tape:
            raise ValueError("Snapshot already queried")
        self.t += 1
        return _bit(self.env, *self.env.step(), self.t)

    def query(self, j):
        if type(j) is not int or not 0 <= j < len(ACTIONS) or self.t < 4:
            raise ValueError("Invalid synthetic query")
        spec = ACTIONS[j]
        key = spec.probe_id
        if key in self.tape or len(self.tape) >= LIMIT:
            raise ValueError("Duplicate or excess intervention")
        self.tape[key] = None
        snapshot = self.env.get_global_state()
        rng = deepcopy(self.env.rng.bit_generator.state)
        response = self.env.intervene(do_action=spec, horizon=3)
        if (response.probe_id != key or response.intervention_type != spec.intervention_type
                or len(response.trajectory) != 3 or not _same(snapshot, self.env.get_global_state())
                or rng != self.env.rng.bit_generator.state):
            raise RuntimeError("Synthetic intervention escaped its snapshot")
        clean = "".join(_bit(self.env, s, m, t) for t, (s, m) in enumerate(
            zip(response.trajectory, response.metrics, strict=True), self.t+1))
        noisy = _noise(clean, self.seed, 601, self.t, j)
        self.tape[key] = dict(clean=clean, noisy=noisy)
        return noisy


class SlowPath:
    """Agent 5 residual alarm -> Agent 4 evidence -> one target for a patch provider."""

    def __init__(self):
        self.watch = CUSUM()
        self.window = deque(maxlen=32)
        self.trained = False
        self.streak = 0
        self.sent = False

    def observe(self, nominal, receipt):
        if nominal not in (0, 1) or receipt not in (0, 1, None):
            raise ValueError("Expected binary service feedback")
        # Scalar fast residual fit on already available labels; bound matches FastCalibrator.
        offset = min(.15, max(-.15, mean(self.window))) if self.trained else 0.
        prediction = min(1., max(0., nominal + offset))
        error = None if receipt is None else abs(receipt - prediction)
        stat = self.watch.update(error)
        self.streak = self.streak+1 if self.trained and error is not None and self.watch.structural else 0
        if error is not None:
            self.window.append(receipt - nominal)
            self.trained |= self.watch.light
        trigger = self.streak >= 3 and not self.sent
        self.sent |= trigger
        return dict(prediction=prediction, receipt=receipt, cusum=stat, streak=self.streak, trigger=trigger)


def dispatch(bank, ask, seed, targets, *, policy="jsd_per_cost"):
    """No actual mechanism or evaluator label is provided at dispatch."""
    diagnosis = infer(bank, ask, policy=policy, seed=seed)
    return dict(faulty_function=targets.get(diagnosis["identified_candidate"]), diagnosis=diagnosis)
