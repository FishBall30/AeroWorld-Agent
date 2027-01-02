"""Batch the conformal fallback for a 50-slot, fully settled C2 panel."""
from fractions import Fraction
from math import lcm

import numpy as np

from agents.v3.conformal_pid import GAMMA_P, HORIZONS, MIN_COUNT, TARGET


class PeakACI:
    """Persistent point predictions and exact unweighted ACI ranks.

    With a complete panel the number of residuals at lag h is t-h on
    receipt t. At most 49 are needed, within the original 64-score window.
    Keep issued intervals at every origin, including issued but unsafe ones.
    All rational alpha updates use a single common denominator.
    """

    def __init__(self, n):
        shape = (50, HORIZONS, n)
        self.t = 0
        self.point = np.empty((50,n))
        self.lo, self.hi = np.empty(shape), np.empty(shape)
        self.residual = np.full((HORIZONS,n,50),np.inf)
        self.lags = np.arange(1,HORIZONS+1)
        step = GAMMA_P * TARGET
        self.den = lcm(TARGET.denominator,step.denominator,GAMMA_P.denominator)
        self.step = int(step*self.den)
        self.strike = int(GAMMA_P*self.den)
        self.alpha = np.full((HORIZONS,n),int(TARGET*self.den),dtype=np.int64)
        if not (0 < self.den < 10**10 and TARGET == Fraction(1,10)
                and GAMMA_P == Fraction(1,20) and HORIZONS == 10 and MIN_COUNT == 6):
            raise ValueError("Unexpected ACI protocol")

    def publish(self, step, y):
        points = np.asarray(y,dtype=float)
        if (type(step) is not int or step!=self.t+1 or step>50
                or points.shape!=self.point.shape[1:] or not ((points>=0.) & (points<=1.)).all()):
            raise ValueError("Require a complete settled panel in slot order")
        t = self.t
        self.point[t] = points
        due = min(t,HORIZONS)
        if due:
            origin = t-self.lags[:due]
            h = self.lags[:due]-1
            hit = (self.lo[origin,h]<=points) & (points<=self.hi[origin,h])
            self.alpha[:due] += self.step - self.strike*(~hit)
            self.residual[h,:,origin] = np.abs(points-self.point[origin])
        count = np.maximum(0,step-self.lags)[:,None]
        rank = ((count+1)*(self.den-self.alpha)+self.den-1)//self.den
        # Inf sorts after the scored prefix. Unsupported ranks are handled
        # explicitly, never used as observed residuals.
        sorted_scores = np.sort(self.residual[:,:,:max(1,t)],axis=-1)
        k = np.clip(rank-1,0,max(0,t-1))
        q = np.take_along_axis(sorted_scores,k[...,None],axis=-1)[...,0]
        lo,hi = self.lo[t],self.hi[t]
        lo[:] = np.maximum(0.,points-q)
        hi[:] = np.minimum(1.,points+q)
        lo[rank>count],hi[rank>count] = 0.,1.
        lo[rank<=0],hi[rank<=0] = np.inf,-np.inf
        valid = (count>=MIN_COUNT) & (rank>0) & (rank<=count) & (hi-lo<=.20)
        safe = np.logical_and.accumulate(valid,axis=0).sum(axis=0)
        self.t = step
        return np.where(self.lags[:,None]<=safe,lo,0.),safe
