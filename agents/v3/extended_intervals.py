"""Online score inversion with explicit treatment of tied atoms.

Unmodified physical points. Candidate labels of a node share a draw across
all horizons. A rejected innermost score is a real empty statistical set,
never a zero-length interval. No physical action is derived from an empty set.
"""
import numpy as np

from agents.v3.online_intervals import Intervals as State


class Intervals(State):
    mode = "atom"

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
        if not self.changed and y.max() < .5:
            self.start = t-1
            self.changed = True
        h = np.arange(1,16)
        n = np.maximum(t-h,0)
        risk = np.zeros(15) if self.changed else np.minimum(1.,h/max(1,50-t))
        u = self.rng.random((self.n,1,1))
        tail = self.count
        higher = np.cumsum(tail[...,::-1],axis=-1)[...,::-1]-tail
        ranks = (higher + u*(1+tail))/(n[:,None]+1)
        ranks += risk[:,None]*(u-ranks)
        alpha = self.units/200
        accepted = ranks > alpha[...,None]
        idx = np.sum(accepted[...,1:],axis=-1)
        empty = (~accepted[...,0]) & (alpha>0.)
        if self.mode == "atom":
            empty &= (p[:,None] == 0.)
        elif self.mode == "closed":
            empty[:] = False
        elif self.mode != "smooth":
            raise ValueError("Unknown tie policy")
        # Estimate uncertainty at the current operating point from the
        # largest variation over a backward window of the requested length.
        self.history.append(y)
        scale = np.full((len(p),15),float(peak))
        if peak<1.:
            for i in range(min(t-1,15)):
                local = np.stack(self.history[-i-2:])
                scale[:,i] = np.maximum(peak*.05, np.amax(np.abs(local-p),axis=0))
        radii = np.where(idx==len(self.levels),1.,np.r_[self.levels,1.][idx]*scale)
        # Conditional RMS deviation from the issued nominal level (1),
        # assuming an unknown shock uniformly leaves [0,.30] observable.
        radii = np.maximum(radii,np.sqrt(.73*risk))
        if peak==1. and self.changed:
            radii = np.maximum(radii,np.minimum(np.abs(p-y)[:,None],h*.15))
        radii = np.where(alpha<=0,1.,radii)
        lo = np.maximum(0.,p[:,None]-radii)
        hi = np.minimum(1.,p[:,None]+radii)
        if self.changed:
            # Follow the observed supply envelope for intermittent links.
            local = np.stack(self.history[max(self.start,t-8):])
            intermittent = ((local.min(axis=0)==0.) & (local.max(axis=0)>0.))
            # Pool settled post-change observations as a one-sided 90%
            # bound at the zero atom until a link has its own range.
            upper = np.quantile(local, .90, method="higher")
            hi[p==0.] = np.maximum(hi[p==0.],upper)
            lo[intermittent] = 0.
            hi[intermittent] = np.maximum(hi[intermittent],local.max())
        # NaN is internal only. Either comparison must be false at settlement.
        lo[empty] = hi[empty] = np.nan
        self.issued.append((p,scale,lo,hi))
        ready = (~empty)&(n>=16)&((hi-lo)<=.20)
        safe = [int(v) or None for v in np.cumprod(ready,axis=1).sum(axis=1)]
        bands = [[(float(a),float(b),float(u),float(q),int(k),False) if not absent else
                  (None,None,float(u),None,int(k),True)
                  for a,b,u,q,k,absent in zip(l,r,al,row,n,mask,strict=True)]
                 for l,r,al,row,mask in zip(lo,hi,alpha,radii,empty,strict=True)]
        return bands,safe
