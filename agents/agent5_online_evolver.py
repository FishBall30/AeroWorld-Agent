"""Agent 5 for a single synthetic service slot. Predictions precede their labels.

The stream is single-writer. Each successful step retires old tickets,
then publishes a new immutable forecast including its symbolic version.
An offline revision blocks this clock. It is never a deployment deadline.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import Field, model_validator

from agents import runtime_guard as guard
from agents.fast_residual import FastCalibrator, FastResidualHead
from agents.online_conformal import Band, OnlineConformal
from agents.online_drift import CUSUM, SCALE, observed_rate
from agents.online_patch import DriftCausalSummary, QUOTAS, Rule, revise
from agents.records import Strict, digest

__all__ = ["FastResidualHead", "FastCalibrator", "OnlineEvolver", "OnlineEvolutionStatus"]
_CONTEXT = guard.GuardContext(previous_energy_j=1000., alive=True, terrain_m=0.,
                              link="Sens", los=True, gamma=15., eta=1.)


class OnlineEvolutionStatus(Strict):
    step_t: int = Field(ge=1)
    receipt: Literal["fresh", "stale", "missing"]
    observed: float | None = Field(ge=0, le=1)
    residual_norm: float | None = Field(ge=0, le=1)
    symbolic_error: float | None = Field(ge=0, le=1)
    cusum_stat: float = Field(ge=0)
    drift_level: Literal["unscored", "normal", "elevated", "fast_path_calibrated",
                         "structural_slow_path_triggered"]
    fast_path_mse_after_calib: float | None = Field(ge=0, le=1)
    conformal_alpha_t: float
    safe_foresight_horizon: int | None = Field(ge=1, le=15)
    slow_path_ticket_id: str | None
    version: str
    next_symbolic: float = Field(ge=0, le=1)
    bands: tuple[Band, ...] = Field(min_length=15, max_length=15)
    projected_changes: int = Field(ge=0, le=15)
    violations: Literal[0] = 0

    @model_validator(mode="after")
    def consistent(self):
        scored = self.receipt == "fresh" and self.step_t > 1
        ticket = self.drift_level == "structural_slow_path_triggered"
        if ((self.observed is None) != (self.receipt != "fresh")
                or (self.residual_norm is not None) != scored
                or (self.symbolic_error is not None) != scored
                or (self.drift_level != "unscored") != scored
                or (self.slow_path_ticket_id is not None) != ticket
                or (self.fast_path_mse_after_calib is not None) !=
                (ticket or self.drift_level == "fast_path_calibrated")
                or self.conformal_alpha_t != self.bands[0].alpha):
            raise ValueError("Inconsistent online status")
        return self


def _guarded(points, plan, queue, cap):
    rates = []
    changes = 0
    for p, d in zip(points, plan, strict=True):
        rate = min(d, max(0., p*SCALE))
        queue = min(20., max(0., queue+d-rate))
        raw = guard.RuntimeState(velocity_mps=(0.,0.,0.), altitude_m=1000., energy_j=1000.,
                                 queue_mb=queue, capacity_mbps=cap, rate_mbps=rate,
                                 slice_w=(1.,0.,0.,0.,0.,0.))
        result = guard.project(_CONTEXT, raw)
        if guard.check(_CONTEXT, result.after) or result.after.rate_mbps != rate:
            raise ArithmeticError("Projection or slot specialization inconsistent")
        changes += int(bool(result.triggered))
        rates.append(result.after.rate_mbps/SCALE)
    return rates, changes


class OnlineEvolver:
    def __init__(self, parent: Rule, head: FastCalibrator | None = None,
                 skills: Path | None = None):
        if skills is not None and head is None:
            raise ValueError("Structural updates require a fast head")
        self.rule = parent
        self.head, self.skills = head, skills
        self.events = []
        self.timings = []
        self._aci = OnlineConformal()
        self._watch = CUSUM()
        self._samples = deque(maxlen=32)
        self._trained = False
        self._streak = 0
        self._last = None
        self._queue = 0.
        self._due = None
        self._plan = ()
        self._t = 0

    def _repair(self, t, ask):
        last = list(self._samples)[-4:]
        summary = DriftCausalSummary(step_t=t, parent=self.rule.identity, cusum_stat=self._watch.stat,
                                     recent_mbps=tuple(y*SCALE for _,_,y in last),
                                     quotas=tuple(d for d,_,_ in last))
        ticket = "drift-"+digest(summary.model_dump())
        start = perf_counter()
        outcome = revise(summary, self.rule, ask, self.skills)
        if outcome.rule is not None:
            self.head.reset()
            self.rule = outcome.rule
            self._samples.clear()
            self._trained = False
            self._watch = CUSUM()
        self.timings.append(dict(t=t, kind="slow", ms=(perf_counter()-start)*1000))
        self.events.append(outcome.record | dict(ticket=ticket))
        self._streak = 0
        return ticket

    def step(self, t, stamp, mbps, plan, ask=None):
        """Consume a current, stale or absent receipt and the public next 15 quotas.

        The callable ask(d, threshold) supplies three isolated same-time bits.
        No simulator, hidden law, change time or stream key is part of this API.
        """
        y = observed_rate(t, stamp, mbps)
        if (t != self._t+1 or type(plan) is not tuple or len(plan) != 15
                or any(type(d) not in (int, float) or d not in QUOTAS for d in plan)
                or self._plan and self._plan[1:] != plan[:-1]
                or self._plan and y is not None and mbps > self._plan[0]):
            raise ValueError("Out of order or outside published schedule")
        receipt = "missing" if stamp is None else "fresh" if y is not None else "stale"
        scores = self._aci.observe(t, y)
        e = scores[0].score if scores else None
        symbolic = abs(y-self._due[3]) if scores else None
        stat = self._watch.update(e)
        ticket = mse = None
        level = "unscored"
        if y is not None:
            self._last = y
        if scores:
            d = self._plan[0]
            self._queue = min(20., max(0., self._queue+d-mbps))
            if self._due[0] is not None:
                self._samples.append((d, self._due, y))
            level = "elevated" if self._watch.light else "normal"
        # Only count predictions made after at least one actual fit.
        qualifies = bool(scores and self._trained and self._watch.structural)
        self._streak = self._streak+1 if qualifies else 0
        if scores and self.head is not None and self._watch.light and len(self._samples) == 32:
            _, features, labels = zip(*self._samples)
            fit = self.head.fit_window(features, labels)
            self.timings.append(dict(t=t, kind="fast", ms=fit.elapsed_ms))
            mse = fit.mse_after
            self._trained = True
            level = "fast_path_calibrated"
            if self.skills is not None and self._streak == 3:
                ticket = self._repair(t, ask)
                level = "structural_slow_path_triggered"
        # Direct multi-horizon predictors use the same last visible rate.
        features = [(self._last, d/SCALE, min(1., self.rule.ceiling/SCALE),
                     self.rule.rates[QUOTAS.index(d)]/SCALE) for d in plan]
        points = self.head.predict(features) if self._trained else [row[3] for row in features]
        checked, changes = _guarded(points, plan, self._queue, self.rule.ceiling)
        forecast = self._aci.issue(t, checked)
        self._due, self._t, self._plan = features[0], t, plan
        return OnlineEvolutionStatus(
            step_t=t, receipt=receipt, observed=y, residual_norm=e, symbolic_error=symbolic,
            cusum_stat=stat, drift_level=level, fast_path_mse_after_calib=mse,
            conformal_alpha_t=forecast.bands[0].alpha, safe_foresight_horizon=forecast.safe_horizon,
            slow_path_ticket_id=ticket, version=self.rule.identity, next_symbolic=self._due[3],
            bands=forecast.bands, projected_changes=changes)
