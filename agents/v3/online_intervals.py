"""Delayed ACI with a discrete score, a shock prior and a smoothed rank.

The prior is a modelling assumption. Neither the prior nor this use of
adaptive data supplies an exchangeability or selection guarantee.
"""
import numpy as np


class Intervals:
    levels = np.array([1.e-7, .01, .05, .1, .25, .5, 1.])

    def __init__(self, nodes, seed):
        self.n = nodes
        self.units = np.full((nodes,15),20,dtype=int)
        self.count = np.zeros((nodes,15,len(self.levels)+1),dtype=int)
        self.issued = []
        self.rng = np.random.default_rng([seed, 701])
        self.next_t = 1
        self.changed = False
        self.history = []

    def publish(self, t, y, points, peak):
        if (t != self.next_t or not 1 <= t <= 50 or not .15-1.e-12 <= peak <= 1.
                or len(y) != self.n or len(points) != self.n):
            raise ValueError("Bad interval clock, scale or nodes")
        self.next_t += 1
        y, p = np.array(y, dtype=float), np.array(points,dtype=float)
        if not (((0 <= y) & (y <= 1) & (0 <= p) & (p <= peak)).all()):
            raise ValueError("Invalid supply")
        for i,(last,scale,lower,upper) in enumerate(reversed(self.issued[-15:])):
            hits = (lower[:,i]<=y) & (y<=upper[:,i])
            self.units[:,i] += np.where(hits,1,-9)
            score = np.searchsorted(self.levels,abs(y-last)/scale[:,i])
            self.count[np.arange(self.n),i,score] += 1
        self.changed |= bool(y.max() < .5)
        h = np.arange(1,16)
        n = np.maximum(t-h,0)
        risk = np.zeros(15) if self.changed else np.minimum(1.,h/max(1,50-t))
        # A common draw for all candidate labels of one forecast. Keep the
        # central bin even when a pure randomized set would be empty.
        u = self.rng.random((self.n,1,1))
        tail = self.count[...,1:]
        higher = np.cumsum(tail[...,::-1],axis=-1)[...,::-1]-tail
        ranks = (higher + u*(1+tail))/(n[:,None]+1)
        ranks = (1-risk[:,None])*ranks + risk[:,None]*u
        alpha = self.units/200
        idx = np.sum(ranks>alpha[...,None],axis=-1)
        # Estimate uncertainty at the current operating point from the
        # largest variation over a backward window of the requested length.
        self.history.append(y)
        scale = np.full((len(p),15),float(peak))
        if peak<1.:
            for i in range(min(t-1,15)):
                local = np.stack(self.history[-i-2:])
                scale[:,i] = np.maximum(peak*.05, np.amax(np.abs(local-p),axis=0))
        radii = np.where(idx==len(self.levels),1.,np.r_[self.levels,1.][idx]*scale)
        # Spread of a two-state exposure prior and adaptation uncertainty
        # when the current rule and receipt are in strong disagreement.
        # The two regime levels are 1 and the midpoint of [.15,.30].
        # Mean absolute deviation about the prior mean, on the MAE scale.
        radii = np.maximum(radii,2*.775*risk*(1-risk))
        if peak==1. and self.changed:
            radii = np.maximum(radii,np.minimum(np.abs(p-y)[:,None],h*.15))
        radii = np.where(alpha<=0,1.,radii)
        lo = np.maximum(0.,p[:,None]-radii)
        hi = np.minimum(1.,p[:,None]+radii)
        self.issued.append((p,scale,lo,hi))
        ready = (n>=16)&((hi-lo)<=.20)
        safe = [int(v) or None for v in np.cumprod(ready,axis=1).sum(axis=1)]
        bands = [[(float(a),float(b),float(u),float(q),int(k),False)
                  for a,b,u,q,k in zip(l,r,al,row,n,strict=True)]
                 for l,r,al,row in zip(lo,hi,alpha,radii,strict=True)]
        return bands,safe
