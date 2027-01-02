"""Synchronized node panel. The update rule has no access to the event schedule."""
from collections import deque
from math import fsum

from agents.online_drift import CUSUM
from agents.records import digest
from agents.v3.online_panel import features, error
from agents.v3.online_intervals import Intervals


def local_reference(history, peak):
    """Choose a seasonal lag by one-step error over equal, recently settled pairs."""
    n = min(8,len(history)//2)
    if n<2:
        return 1, history[-1]
    def loss(lag):
        return fsum(abs(a-b) for i in range(-n,0)
                    for a,b in zip(history[i],history[i-lag],strict=True))
    lag = min(range(1,n+1),key=loss)
    last = history[-1]
    projected = [max(0.,peak-.15,min(peak,b)) if a>0 else 0.
                 for a,b in zip(last,history[-lag],strict=True)]
    return lag,projected


class Controller:
    def __init__(self, head, n, nominal, seed):
        self.head = head
        self.nominal = nominal
        self.intervals = Intervals(n,seed)
        self.due = self.frozen = self.sent = None
        self.recent = deque(maxlen=4)
        self.history = []
        self.reset(nominal)

    def reset(self, program):
        self.watch = CUSUM()
        self.peak_watch = CUSUM()
        self.streak = 0
        self.trained = False
        self.window = deque(maxlen=32)
        self.active = program
        self.head.reset()

    def observe(self, frame):
        t = frame.t
        y = [r.cap/20. for r in frame.receipts]
        self.recent.append(max(y))
        self.history.append(y)
        mae = error(y,self.due)
        stat = self.watch.update(mae)
        delta = None if self.due is None else abs(max(self.due)-max(y))
        extra = self.peak_watch.update(delta)
        if self.due is not None:
            self.window.append((self.rows,y))
        structural = self.watch.structural or self.peak_watch.structural
        self.streak = self.streak+1 if structural and self.trained else 0
        fit = None
        if self.watch.light or self.peak_watch.light:
            fit = self.head.fit(self.window)
            self.trained = True
        # A change of the bandwidth constant cannot explain a recovered
        # plateau or an absent experiment target. Keep the ticket available.
        dispatch = (self.streak >= 3 and self.sent is None and max(self.recent)<.85
                    and any(r.alive and r.cap>0 and r.quota>0 for r in frame.receipts))
        if dispatch:
            self.sent = t
        level = ("structural_slow_path_triggered" if dispatch else "fast_path_calibrated" if fit
                 else "unscored" if mae is None else "normal")
        return dict(t=t,y=y,mae=mae,frozen_mae=error(y,self.frozen),fit=fit,switch=False,
                    dispatch=dispatch,step_t=t,residual_norm=mae,cusum_stat=stat,drift_level=level,
                    peak_delta=delta,peak_stat=extra,fast_path_mse_after_calib=fit["mse"] if fit else None,
                    slow_path_ticket_id=f"ticket-{t}" if dispatch else None)

    def issue(self, row, revision=None):
        if revision is not None:
            if (not self.sent or row["t"] != self.sent+3 or not revision["child"]
                    or revision["child"] == self.active["child"]):
                raise ValueError("Invalid version change")
            row["switch"] = True
            self.reset(revision)
        peak = self.active["peak"]
        self.rows = features(row["y"],peak)
        self.frozen = [x[-1] for x in features(row["y"], self.nominal["peak"])]
        raw = self.head.apply(self.rows)
        self.due = raw
        lag = None
        if self.active is not self.nominal:
            lag,center = local_reference(self.history,peak)
            self.due = [min(a,b) if y>0 else 0.
                        for y,a,b in zip(row["y"],raw,center,strict=True)]
        bands,safe = self.intervals.publish(row["t"],row["y"],self.due,peak)
        row.update(point=self.due, raw=raw, lag=lag, peak=peak, frozen=self.frozen,
                   version=self.active["child"],safe=safe,safe_foresight_horizon=safe,
                   bands=bands,bands_hash=digest(bands),conformal_alpha_t=[b[0][2] for b in bands])
        return row
