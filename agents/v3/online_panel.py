"""Agent 5 on a synchronized panel. There is no event schedule in this module."""
from collections import deque
from math import fsum
from time import perf_counter

from agents.fast_residual import FastCalibrator
from agents.online_conformal import OnlineConformal
from agents.online_drift import CUSUM
from agents.records import digest


class PanelFast(FastCalibrator):
    """One AdamW update sequence per time, with equal weight per registered node."""

    def fit(self, history):
        self._sync()
        start = perf_counter()
        n = len(history[-1][0])
        if not 0 < len(history) <= 32 or not 0 < n <= 128:
            raise ValueError("Invalid training shape")
        x = self._tensor([a for a, _ in history]).view(len(history)*n, 4)
        targets = self._tensor([b for _, b in history]).view(-1)
        if not (x.isfinite().all() and targets.isfinite().all()):
            raise ValueError("Nonfinite training record")
        weights = self._weights[-len(history):]
        weights = weights / weights.sum()
        residual = targets - x[:, 3]
        for _ in range(5):
            self._optimizer.zero_grad(set_to_none=True)
            loss = (self._head(x)-residual).square().view(-1, n).mean(1).dot(weights)
            loss.backward()
            self._optimizer.step()
        rows = tuple(item for batch, _ in history for item in batch)
        scored = self._project(rows, x)
        mse = fsum((p-y)**2 for p,y in zip(scored, (y for _, ys in history for y in ys),
                                          strict=True))/len(rows)
        self._sync()
        return dict(steps=len(history), mse=mse, ms=(perf_counter()-start)*1000)

    def apply(self, rows):
        return list(self._project(rows, self._tensor(rows)))


def estimate(history):
    if len(history) != 4:
        raise ValueError("Four settled frames required")
    return min(1., max(.15, round(max(history), 6)))


def features(y, peak):
    if not (0 < peak <= 1. and all(0. <= value <= 1. for value in y)):
        raise ValueError("Invalid observed supply or rule table")
    return [(value, 1., peak, peak) if value > 0. else (0., 0., 0., 0.) for value in y]


def error(y, previous):
    if previous is None:
        return None
    return fsum(abs(a-b) for a,b in zip(y, previous, strict=True))/len(y)


class Panel:
    def __init__(self, head, n, nominal):
        self.head = head
        self.nominal = nominal
        self.aci = [OnlineConformal() for _ in range(n)]
        self.due = self.frozen = self.sent = None
        self.recent = deque(maxlen=4)
        self.reset(nominal)

    def reset(self, program):
        self.watch = CUSUM()
        self.streak = 0
        self.trained = False
        self.window = deque(maxlen=32)
        self.active = program
        self.head.reset()

    def observe(self, frame):
        t = frame.t
        y = [r.cap/20. for r in frame.receipts]
        self.recent.append(max(y))
        for stream, value in zip(self.aci, y, strict=True):
            stream.observe(t, value)
        mae = error(y,self.due)
        stat = self.watch.update(mae)
        if self.due is not None:
            self.window.append((self.rows,y))
        self.streak = self.streak+1 if self.watch.structural and self.trained else 0
        fit = None
        if self.watch.light:
            fit = self.head.fit(self.window)
            self.trained = True
        dispatch = self.streak == 3 and self.sent is None
        if dispatch:
            self.sent = t
        level = ("structural_slow_path_triggered" if dispatch else "fast_path_calibrated" if fit
                 else "unscored" if mae is None else "normal")
        return dict(t=t, y=y, mae=mae, frozen_mae=error(y,self.frozen), fit=fit, switch=False,
                    dispatch=dispatch, step_t=t, residual_norm=mae, cusum_stat=stat, drift_level=level,
                    fast_path_mse_after_calib=fit["mse"] if fit else None,
                    slow_path_ticket_id=f"ticket-{t}" if dispatch else None)

    def issue(self, row, revision=None):
        if revision is not None:
            if (not self.sent or row["t"] != self.sent+3 or not revision["child"]
                    or revision["child"] == self.active["child"]):
                raise ValueError("Invalid version change")
            row["switch"] = True
            self.reset(revision)
        self.rows = features(row["y"], self.active["peak"])
        self.frozen = [x[-1] for x in features(row["y"], self.nominal["peak"])]
        self.due = self.head.apply(self.rows)
        forecasts = [stream.issue(row["t"], [point]*15)
                     for stream, point in zip(self.aci, self.due, strict=True)]
        bands = [[(b.lo,b.hi,b.alpha,b.q,b.count,b.empty) for b in f.bands] for f in forecasts]
        safe = [f.safe_horizon for f in forecasts]
        row.update(point=self.due, frozen=self.frozen, version=self.active["child"],
                   safe=safe, safe_foresight_horizon=safe, bands_hash=digest(bands),
                   conformal_alpha_t=[f.bands[0].alpha for f in forecasts])
        return row
