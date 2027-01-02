"""Matched, local-only risk MPC for two-hop relay scheduling.

Only the evaluator owns a plant. A planner receives a nominal public initial
condition, fixed traffic contracts, its own earlier actions and settled C2
link receipts. The topology and discrete dynamics are not read back from the
plant. Decision timers include assimilation, forecasting, search and fallback.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
from hashlib import sha256
from itertools import product
import json
import math
import os
import threading
from time import perf_counter_ns

import numpy as np
import psutil

from agents.records import ROOT, digest
from agents.v3.conformal_pid import ConformalPanel
from agents.v3.slot_worker import free_radio, motion_bounds, turn_velocity
from agents.v3.synthesis import _comm, _physics
from baselines.b1_zeroshot_llm import public_input
from baselines.b6_static_physics import B6
from downstream_mpc.peak_aci import PeakACI
from downstream_mpc.v3_relay_plant import RelayPlant, prepare_hops, serve_fifo
from eval_suite import panel, assessment
from llm_backend.local import RSS_LIMIT, VRAM_LIMIT
from truth_bench import AeroNetTruthEnv
from truth_bench.state_types import JointAction


def require(ok, reason):
    if not ok:
        raise ValueError(reason)

SEEDS = (42, 1024, 2026)
REGIMES = {"load30": .30, "load60": .60, "load80": .80, "extreme": .80}
REQUESTS = (110, 115, 120)
POLICIES = ("static", "B5", "B6", "full")
SLOTS = 50
# The mean age coefficient preserves the former scale at the middle load size.
COSTS = dict(sla=1., aoi=2.30, relay_debt=.10, switching=.015)
SERVICE_CLASS = ("URLLC", "mMTC", "eMBB")  # public SLA profiles indexed by original band


def _fixture(regime, count):
    """Evaluator-only schedule. The public twin has no events or event text."""
    scene = dict(scenario_id="network_load", group="A", context_text="Civil network traffic.",
                 n_nodes=32, n_subnets=7, n_flows=count, horizon=SLOTS, dt_s=1.,
                 terrain_peaks=[], bg_load_factor=REGIMES[regime])
    if regime == "extreme":
        scene.update(ood_start_t=20, bw_scale_ood=.25, node_churn_step=25, node_churn_ratio=.10,
                     jammers=[dict(jammer_id="shared_spectrum", pos=[15000.,15000.,1200.],
                                   power_w=20., target_bands=[1,2], active_start_t=20, active_end_t=SLOTS)])
    return scene


def _receipt(env, step):
    """Keep only explicitly visible local C2 links. Missing or stale packets fail."""
    links = np.zeros((env.n_nodes,env.n_nodes))
    for i in range(env.n_nodes):
        obs = env.get_local_obs(i)
        require((obs.step_t,obs.node_id)==(step,i), "Unsettled local observation")
        for j, report in obs.link_summaries.items():
            if "cap_c2" in report:
                rate = report["cap_c2"]
                require(j in obs.visible_link_neighbors and 0 < rate <= 20., "Invalid C2 link")
                links[i,j] = rate
    # Empty support has no eligible relay.
    links.setflags(write=False)
    return step, links


def _simplex(raw):
    return raw / np.maximum(raw.sum(axis=-1,keepdims=True),1.e-12)


def _switching(plans, previous, depth):
    """L1 distance per horizon slot, one-hot for categorical radio and route choices."""
    quota,bands,relays,limits=plans
    distance=np.abs(quota-previous[0]).sum(axis=(1,2))
    distance+=2*((bands!=previous[1]).sum(axis=1)+(relays!=previous[2]).sum(axis=1))
    distance+=np.abs(limits-previous[3]).sum(axis=1)
    return depth*COSTS["switching"]*distance


def _group_sum(ids, values):
    # Compress keys including candidate identity. Avoid dense [P,N,N,3,M] storage.
    _, group = np.unique(ids.ravel(),return_inverse=True)
    return np.bincount(group, weights=values.ravel())[group].reshape(values.shape)


def _dyadic(ratio):
    """Vectorized equivalent of the sealed 11-tier lower approximation."""
    _, exp = np.frexp(np.minimum(ratio,1.))
    return np.where(ratio >= 2.**-10, np.ldexp(1.,exp-1), 0.)


def _refined_rate(keys, request, share, capacity, service):
    joint = _group_sum(keys, request)
    budget = _dyadic(share)*capacity
    ratio = np.divide(budget,joint,out=np.zeros_like(budget),where=joint>0.)
    return service*_dyadic(ratio)*request


class Planner:
    """Vectorized action search with one shared exogenous channel path.

    In all three predictors the channel head is independent of quota and
    routing under fixed power and acceleration. Predict it once per horizon,
    then roll forward separate traffic queues for each held joint action.
    No candidate can write back into another candidate's memory.
    """
    def __init__(self, policy, initial, cfg, *, relay, source=None, neural=None, pid=False):
        require(policy in POLICIES and cfg["dt_s"]==1., "Unsupported policy or slot")
        panel.projection(cfg)
        self.policy, self.cfg, self.relay = policy,cfg,relay
        self.n,self.m,self.f = (cfg[k] for k in ("n_nodes","n_subnets","n_flows"))
        self.s,self.d,self.k,self.sub = (cfg[k] for k in ("src_node","dst_node","link_type","subnet_id"))
        self.prio,self.arr = cfg["priority_weight"],cfg["arrival_rate_mbps"]
        self.idx = np.arange(self.f)
        self.direct = np.full(self.f,-1,dtype=np.int64)
        self.base = _simplex(cfg["membership"].T.astype(float))
        self.initial, self.state = initial, initial
        self.cap_limit = self.arr + 20.
        self.last = self.base, self.k, self.direct, self.cap_limit
        self.accel, self.tx = np.zeros((self.n,3)), np.ones(self.n)
        self.t = 0
        self.queue = np.zeros(self.f)
        self.debt = np.zeros(self.f)
        self.batches = [()] * self.f
        self.owner = self.direct.copy()
        self.age = np.zeros(self.f)
        self.visible = np.zeros((self.n,self.n),dtype=bool)
        self.intervals = None
        self.model = None
        self.program = None
        if policy=="full":
            params = source["params"]
            # Select a certified parametric family. The downstream scheduler
            # extends its single-hop service to a shared two-hop projection.
            require(digest(source["modules"]) == source["selected"]
                    and source["modules"]["step_comm"]==_comm(params,refined=True,dynamic_radio=True)
                    and source["modules"]["step_physics"]==_physics(params["draw"],kinematic=True)
                    and params["eta_bw"]==1. and params["burst_alpha"]==0.
                    and params["buffer_cap"]==20., "Unsupported rule family")
            self.program = params
            self.intervals = ConformalPanel(self.n,enabled=True) if pid else PeakACI(self.n)
            self._nominal = []
        elif policy in ("B5","B6"):
            self.model = neural if policy=="B5" else B6()
            self.model.reset()

    def _observe(self, receipt):
        require((self.t==0)==(receipt is None),"Invalid receipt clock")
        if receipt is None:
            return None,None
        step,links = receipt
        require(step==self.t and links.shape==(self.n,self.n) and np.isfinite(links).all()
                and np.all((links>=0.) & (links<=20.)), "Stale or out-of-domain C2 report")
        self.visible = links>0.
        if self.intervals is None:
            return None,None
        peaks = links.max(axis=1)/20.
        # Use the prior settled spectrum as the point, never the next outcome.
        active = np.unique(self.s[peaks[self.s]>0.])
        if isinstance(self.intervals,PeakACI):
            lower,safe=self.intervals.publish(step,peaks)
            h=int(safe[active].min()) if len(active) else 0
            return (h,lower[:h]) if h else (None,None)
        bands,safe = self.intervals.publish(step,peaks,peaks,version="public-spectrum")
        h = min((safe[i] or 0 for i in active),default=0)
        if not h:
            return None,None
        return h,np.array([[bands[i][j][0] if safe[i] and safe[i]>j else 0.
                            for i in range(self.n)] for j in range(h)])

    def _channels(self, receipt, h, lower):
        if self.model is not None:
            import copy
            # Recurrent tensors are replaced, not modified, in B5.step.
            branch = copy.copy(self.model)
            state=self.state
            a=dict(accel=self.accel,tx_power_scale=self.tx,flow_rate_req=self.cap_limit,
                   slice_w_req=self.last[0])
            path=[]
            for j in range(h):
                state=branch.step(state,a,self.cfg)
                if j==0:
                    self.state=state
                    self.model=copy.copy(branch)
                path.append(state["cap_mbps"].copy())
            return np.stack(path)

        # Under fixed acceleration and transmit power, only the unobserved
        # nominal forecast is reusable. Compute new slots inside decide().
        # No RF receipt or quota is ever written into this path.
        bounds = motion_bounds()
        while len(self._nominal) < self.t + h:
            prev = self.state
            active = prev["alive"]
            energy = np.maximum(0., prev["energy"] - self.program["draw"] * active)
            live = active & (energy > 0.)
            velocity = np.where(active[:,None], turn_velocity(prev["vel"],self.accel), 0.)
            pos = np.where(active[:,None], np.clip(prev["pos"] + velocity,
                          bounds["pos_lo"], bounds["pos_hi"]), prev["pos"])
            los = prev["los_mat"]
            self.state = dict(pos=pos,vel=velocity,alive=live,energy=energy,los_mat=los)
            cap = free_radio(pos,live,los,self.tx,self.s,self.d,self.k)["free_cap"]
            cap[...,2] *= los
            self._nominal.append(cap)
        path = np.stack(self._nominal[self.t:self.t+h])
        if receipt is None:
            return path
        links=receipt[1]
        peaks=links.max(axis=1)/20.
        eta=float(np.clip(peaks.max(),.15,1.))
        sparse=peaks.mean()/max(peaks.max(),1.e-9)<.30
        path *= eta
        path[...,0] = np.minimum(path[...,0], links)
        if not sparse:
            path[...,1:] *= max(0.,eta-abs(1.-eta))/eta
        alive=peaks>0.
        path *= (alive[:,None] & alive[None,:])[...,None]
        if lower is not None:
            ratio=np.divide(lower,peaks,out=np.zeros_like(lower),where=alive)
            path *= np.minimum(1.,ratio)[:,:,None,None]
        return path

    def _paths(self, cap):
        direct = cap[self.s,self.d]
        fastest = direct.argmax(axis=1)
        # Minimize spectrum use for small packets while preserving headroom.
        enough = direct >= (self.arr+self.queue+1.e-9)[:,None]*2
        efficient = np.where(enough.any(axis=1),enough.argmax(axis=1),fastest)
        stable = np.where(direct[self.idx,self.k]>=self.arr+self.queue,self.k,fastest)
        if not self.relay:
            return np.stack([self.k,fastest,efficient,stable]),np.tile(self.direct,(4,1))
        first=cap[self.s]
        second=cap[:,self.d].transpose(1,0,2)
        bottleneck=np.minimum(first,second)*self.visible[self.s,:,None]
        bottleneck[self.idx,self.s]=0.
        bottleneck[self.idx,self.d]=0.
        best=bottleneck.reshape(self.f,-1).argmax(axis=1)
        r,band=best//3,best%3
        use=bottleneck[self.idx,r,band] > direct.max(axis=1) + .1*self.arr
        # Divert contending flows to a visible C2 path. Prefer a relay
        # already serving the tenant over opening a new slice on that relay.
        key = self.s*self.n + self.d
        busy = np.bincount(key, weights=(self.arr+self.queue)*(fastest == 0))[key]
        c2 = bottleneck[...,0]
        eligible = c2 >= (self.arr+self.queue)[:,None]
        merit = np.where(eligible, c2 * (1. + self.base[:,self.sub].T), 0.)
        alt = merit.argmax(axis=1)
        bypass = ((fastest == 0) & (busy > direct[:,0]) & eligible.any(axis=1))
        return (np.stack([fastest, efficient, np.where(use,band,fastest), fastest]),
                np.stack([self.direct, self.direct, np.where(use,r,-1), np.where(bypass,alt,-1)]))

    def _pack(self, cap, band, relay, *, by_priority):
        """Greedy multi-constraint packing of indivisible queue-clearing grants.

        Different directed links reuse the same node slice. The required
        quota for a tenant is the largest occupied fraction across its links.
        A two-hop item must fit at both transmitters. Rejected arrivals still
        enter their source queue: only a service request can be curtailed.
        """
        via = np.where(self.debt>0., self.owner, relay)
        routed = via >= 0
        first = np.where(routed,via,self.d)
        need = np.minimum(self.cap_limit, self.arr + self.queue)
        need = np.where(via == relay, need, 0.)
        onward = np.minimum(self.cap_limit, need + self.debt)
        c1,c2 = cap[self.s,first,band],cap[first,self.d,band]
        frac1 = np.divide(need,c1,out=np.full(self.f,np.inf),where=c1>0.)
        frac1[need==0.] = 0.
        frac2 = np.divide(onward,c2,out=np.full(self.f,np.inf),where=c2>0.)
        frac2[~routed] = 0.
        valid = (frac1<=1.) & (frac2<=1.)
        # Two orderings: weighted utility density and latency class followed
        # by cost. Stable input order resolves exact ties deterministically.
        cost = frac1 + frac2
        order = (np.argsort(cost/self.prio,kind="stable") if by_priority
                 else np.lexsort((cost,self.cfg["max_delay_ms"])))
        # Include band, endpoints and tenant in each per-hop reservation.
        a = ((self.s*self.n+first)*3+band)*self.m+self.sub
        b = ((first*self.n+self.d)*3+band)*self.m+self.sub
        booked = np.zeros(self.n*self.n*3*self.m)
        free = np.ones(self.n)
        quota = np.zeros_like(self.base)
        limits = np.zeros_like(self.arr)
        for i in order[valid[order]].tolist():
            src,mid,tenant = self.s[i],first[i],self.sub[i]
            x = booked[a[i]] + frac1[i]
            dx = max(0.,x-quota[src,tenant])
            if dx > free[src]:
                continue
            if routed[i]:
                y = booked[b[i]] + frac2[i]
                dy = max(0.,y-quota[mid,tenant])
                if dy > free[mid]:
                    continue
                booked[b[i]] = y
                quota[mid,tenant] += dy
                free[mid] -= dy
            booked[a[i]] = x
            quota[src,tenant] += dx
            free[src] -= dx
            limits[i] = self.cap_limit[i]
        # Unused quota is headroom for admitted tenants only.
        return _simplex(quota), limits

    def _routes(self, cap):
        bands,relays=self._paths(cap)
        # Keep any predicted outstanding debt at its original relay.
        valid_owner=(self.owner>=0) & self.visible[self.s,self.owner]
        relays=np.where(valid_owner,self.owner,relays)
        count = 16 if self.relay else 4
        choices = {}

        def add(w, k, via, limit):
            # Collapse floating-point noise as well as exact duplicates.
            key = _hash_fields(w.round(12), k, via, limit.round(12))
            choices.setdefault(key, (w, k, via, limit))

        need=self.arr+self.queue+self.debt
        seen=set()
        for k,via in zip(bands, relays, strict=True):
            signature = (k.tobytes(),via.tobytes())
            if signature in seen:
                continue
            seen.add(signature)
            for gain in (np.ones(self.f), need*self.prio):
                raw = np.zeros_like(self.base)
                np.add.at(raw,(self.s,self.sub),gain)
                active = via>=0
                np.add.at(raw,(via[active],self.sub[active]),gain[active])
                add(_simplex(raw), k, via, self.cap_limit)
            for priority in (False, True):
                quota, limit = self._pack(cap,k,via,by_priority=priority)
                add(quota,k,via,limit)
        # Collapsed routes (including a disconnected topology) need extra
        # controls. Sweep backlog clearance and relative priority on the
        # direct fastest route without changing arrivals or SLA thresholds.
        for j in range(count):
            if len(choices) >= count:
                break
            share = (j+1) / (count+1)
            raw = np.zeros_like(self.base)
            gain = share*self.prio + (1.-share)*need
            np.add.at(raw,(self.s,self.sub),gain)
            add(_simplex(raw), bands[0], self.direct, self.arr + share*(self.cap_limit-self.arr))
        require(len(choices)>=count, "Insufficient distinct joint actions")
        plans = tuple(np.stack(items) for items in zip(*list(choices.values())[:count],strict=True))
        require(np.all(plans[0].sum(-1)<=1+1.e-12),"Invalid candidate simplex")
        return plans

    def _conservative(self, cap):
        # Direct one-hop service. A C2-only receipt can restrict the choice
        # to supported bands without exposing high-band test capacities.
        direct=cap[self.s,self.d]
        bands=direct.argmax(axis=1)
        quota,limit = self._pack(cap,bands,self.direct,by_priority=False)
        return quota[None],bands[None],self.direct[None],limit[None]

    def _static(self):
        # Static uniform quotas and fixed assigned bands. Direct propagation
        # is always shortest by triangle inequality when the link exists.
        relay=self.direct.copy()
        if self.relay:
            cap=self.initial["cap_mbps"]
            pos=self.initial["pos"]
            dist=np.linalg.norm(pos[:,None]-pos[None,:],axis=-1)
            valid=(self.visible[self.s] & (cap[self.s,:,self.k]>0.)
                   & (cap[:,self.d,self.k].T>0.) & (self.base[:,self.sub].T>0.))
            alt=np.where(valid,dist[self.s]+dist[:,self.d].T,np.inf)
            relay=np.where((cap[self.s,self.d,self.k]==0.) & valid.any(1),alt.argmin(1),-1)
        return self.base,self.k,relay,self.cap_limit

    def _score(self, plans, caps):
        quota,bands,relays,limits=plans
        p=len(quota)
        score=_switching(plans,self.last,len(caps))
        queued,debt,age=(np.broadcast_to(x,(p,self.f)) for x in (self.queue,self.debt,self.age))
        inventory = [self.batches] * p
        owner=self.owner
        initial=None
        # The joint scheduler projects both hops for every model. The DSL
        # supplies full's service multiplier and delay/loss prediction heads.
        sub=np.tile(self.sub,2)
        priority=np.tile(self.prio,2)
        k=np.tile(bands,(1,2))
        previous_via = None
        for tick,cap in enumerate(caps, self.t+1):
            via=np.where(debt>0.,owner,relays)
            # A route change can take effect only after old stock drains.
            # Until then incidence, priorities and quotas remain identical.
            if previous_via is None or not np.array_equal(previous_via,via):
                routed=via>=0
                hop=np.where(routed,via,self.d)
                src=np.concatenate((np.broadcast_to(self.s,hop.shape),hop),axis=1)
                dst=np.concatenate((hop,np.broadcast_to(self.d,hop.shape)),axis=1)
                project = prepare_hops(src,dst,k,sub,priority,quota)
                previous_via = via
            request=np.where(via==relays,np.minimum(queued+self.arr,limits),0.)
            demand=np.concatenate((request,np.where(routed,np.minimum(request+debt,limits),0.)),axis=1)
            budget=cap[src,dst,k]
            rates=project(demand,budget)
            if self.program is not None:
                rates *= self.program["service"]
            first=rates[:,:self.f]
            delivered=np.where(routed,np.minimum(first+debt,rates[:,self.f:]),first)
            # A relay drains previously admitted bits first. Such bits have
            # spent at least one full slot in transit and carry no new sample.
            prior = debt
            fresh=delivered>prior
            q=np.maximum(0.,queued+self.arr-first)
            residual=np.maximum(0.,debt+first-delivered)
            queued=np.minimum(q,20.)
            debt=np.minimum(residual,20.)
            owner=np.where(debt>0,via,-1)
            if self.program is not None:
                params=self.program
                delay=params["prop"]+params["queue_cost"]*queued
                onward=routed*params["prop"]+params["queue_cost"]*debt
                loss_scale=params["loss"]
            else:
                delay=1000.*queued/np.maximum(first,1.e-6)
                onward=1000.*debt/np.maximum(delivered,1.e-6)
                loss_scale=1./self.arr
            ok1 = 1. - np.minimum(1.,loss_scale*(q-queued))
            ok2 = 1. - np.minimum(1.,loss_scale*(residual-debt))
            inventory = [flow_batches.copy() for flow_batches in inventory]
            for plan,flow in zip(*np.nonzero((prior>0.) | (debt>0.)),strict=True):
                batches = inventory[plan]
                batches[flow],delay[plan,flow],ok1[plan,flow] = serve_fifo(
                    batches[flow], tick, 1., first[plan,flow], delivered[plan,flow],
                    debt[plan,flow], delay[plan,flow], ok1[plan,flow])
            delay+=onward
            loss = np.where(delivered>0., np.clip(1.-ok1*ok2,0.,1.), 1.)
            success = loss<=self.program["delivery"] if self.program is not None else loss<1.
            age=np.where(success & fresh,1.+delay*.001,age+1.)
            good=((delivered>=self.cfg["min_rate_mbps"]-1.e-9)
                  & (delay<=self.cfg["max_delay_ms"]+1.e-9)
                  & (loss<=self.cfg["max_plr"]+1.e-9))
            score+= (COSTS["sla"]*((~good)*self.prio).sum(axis=1)
                    +COSTS["aoi"]*age.mean(axis=1)+COSTS["relay_debt"]*debt.sum(axis=1))
            if initial is None:
                initial=(queued,debt,age,owner,inventory)
        require(initial is not None and np.isfinite(score).all(),"Invalid MPC objective")
        j=int(np.argmin(score))
        self.queue,self.debt,self.age,self.owner,self.batches=(x[j].copy() for x in initial)
        return (quota[j],bands[j],relays[j],limits[j]),score.tolist(),j

    def decide(self,receipt):
        h,lower=self._observe(receipt)
        # Uncalibrated nominal operation uses a single-slot search. Fall
        # back only when settled C2 also shows severe bandwidth loss.
        fallback=bool(self.policy=="full" and h is None and receipt is not None
                      and receipt[1].max() < .30*20.)
        scores,keys=[],[]
        choice=None
        if self.policy=="static":
            self.last=self._static()
        else:
            depth=min(SLOTS-self.t, (h or 1) if self.program else 4)
            caps=self._channels(receipt,depth,lower[:depth] if lower is not None else None)
            plans=self._conservative(caps[0]) if fallback else self._routes(caps[0])
            keys=[_hash_fields(*action) for action in zip(*plans,strict=True)]
            require(len(set(keys)) == len(keys), "Duplicate plans")
            self.last,scores,choice=self._score(plans,caps)
        self.t+=1
        weights,band,relays,limits=self.last
        require(np.all(weights>=0.) and np.all(weights.sum(axis=-1)<=1.+1.e-12)
                and np.all((limits>=0.) & (limits<=self.cap_limit))
                and ((band>=0)&(band<3)).all(), "Invalid joint decision")
        used=relays>=0
        require(not used.any() or (self.relay and self.visible[self.s[used],relays[used]].all()),
                "Unauthorized relay")
        action=JointAction(self.accel,weights,self.tx,flow_link_override=band,flow_rate_req=limits)
        return action,relays if self.relay else None,dict(
            t=self.t,h_safe=h,fallback=fallback,candidate_costs=scores,selected=choice,
            candidate_sha256=keys,flow_rate_req=limits.tolist(),
            risk_lower=lower.tolist() if lower is not None else None,
            predicted_debt_mb=float(self.debt.sum()),relay_flows=int(used.sum()))


def _hash_fields(*arrays):
    h=sha256()
    for value in arrays:
        x=np.ascontiguousarray(value)
        h.update(str((x.dtype.str,x.shape)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def _episode(scene,seed,regime,policy,controller,env,path,peaks):
    """Write slot-level evidence before reducing it. Plant fields stay local."""
    plant=RelayPlant(env)
    receipt=None
    times,channels,throughput,success=[],[],[],[]
    fingerprints=[]
    fallback=relayed=0
    active=[]
    public=controller.cfg
    original=public["link_type"]
    names={label:np.where(original==k)[0] for k,label in enumerate(SERVICE_CLASS)}
    require(all(len(ids) for ids in names.values()),"Missing traffic profile")
    with gzip.open(path,"wt",encoding="utf8",compresslevel=1) as out:
        for t in range(1,SLOTS+1):
            start=perf_counter_ns()
            action,via,log=controller.decide(receipt)
            ms=(perf_counter_ns()-start)*1.e-6
            times.append(ms)
            state,metrics=plant.step(action,via,visible=controller.visible)
            require(state.step_t==t and metrics.step_t==t,"Mismatched plant clock")
            receipt=_receipt(env,t)
            count=int(np.sum(state.flow_sla_ok))
            require(count==metrics.active_dedicated_channels,"Channel count disagreement")
            channels.append(count)
            if state.bw_scale<.30:
                active.append(t)
            good=float(state.flow_rate_mbps[state.flow_sla_ok].sum())
            throughput.append(good)
            success.append(count/len(state.flow_sla_ok))
            fingerprints.append(_hash_fields(state.pos,state.alive,state.cap_mbps,state.bw_scale,
                                             state.jam_power_w,receipt[1]))
            fallback+=int(log["fallback"])
            relayed+=int(log["relay_flows"])
            log.update(decision_ms=ms,environment=fingerprints[-1],bandwidth=float(state.bw_scale),
                       jam_peak_w=float(np.max(state.jam_power_w)),
                       live_nodes=int(state.alive.sum()),sla_channels=count,capacity_mbps=good,
                       classes={label:int(state.flow_sla_ok[ids].sum()) for label,ids in names.items()},
                       relay_debt_mb=plant.relay_debt_mb.tolist(),slice_w=action.slice_w_req.tolist(),
                       band=action.flow_link_override.tolist(),route=via.tolist() if via is not None else None,
                       rate=state.flow_rate_mbps.tolist(),sla=state.flow_sla_ok.tolist(),
                       delay_ms=state.flow_delay_ms.tolist(),plr=state.flow_plr.tolist(),
                       aoi_s=state.flow_aoi_s.tolist(),delivered=state.flow_delivered.tolist(),
                       drop_mb=state.drop_mb.tolist(),source_queue_mb=state.queue_mb.tolist(),
                       arrival_mbps=public["arrival_rate_mbps"].tolist() if t==1 else None,
                       contracts={k:public[k].tolist() for k in
                                  ("min_rate_mbps","max_delay_ms","max_plr","link_type")} if t==1 else None,
                       outcome=_hash_fields(state.flow_delay_ms,state.flow_plr,state.flow_aoi_s,state.dag_progress))
            out.write(json.dumps(log,allow_nan=False,separators=(",",":"))+"\n")
    require(bool(active)==(regime=="extreme"),"Missing bandwidth regime")
    measured=[success[t-1] for t in active] if active else success
    return dict(policy=policy,regime=regime,seed=seed,requests=scene["n_flows"],relay=controller.relay,
                traffic={label:len(ids) for label,ids in names.items()},slots=SLOTS,
                observed_extreme=active,capacity_mbps=math.fsum(throughput)/SLOTS,
                msr=math.fsum(measured)/len(measured),msr_all=math.fsum(success)/SLOTS,
                max_channels=max(channels),slots_ge100=sum(c>=100 for c in channels),
                decision_ms=times,fallback_slots=fallback,
                relay_flow_slots=relayed,trace=path.name,trace_sha256=sha256(path.read_bytes()).hexdigest(),
                pair=digest([panel.fingerprint(controller.initial,public),fingerprints]),
                peak_rss_bytes=peaks["rss"],peak_vram_bytes=peaks["vram"])


def _summary(rows,policy):
    data=[r for r in rows if r["policy"]==policy]
    extreme=[r for r in data if r["regime"]=="extreme"]
    require(len(data)==36 and len(extreme)==9,"Incomplete policy")
    times=[v for r in data for v in r["decision_ms"]]
    return dict(capacity_mbps=math.fsum(r["capacity_mbps"] for r in data)/len(data),
                extreme_msr=math.fsum(r["msr"] for r in extreme)/len(extreme),
                max_channels=max(r["max_channels"] for r in data),
                episodes_ge100=sum(r["max_channels"]>=100 for r in data),
                slots_ge100=sum(r["slots_ge100"] for r in data),
                min_episode_peak=min(r["max_channels"] for r in data),
                median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                max_ms=max(times),fallback_slots=sum(r["fallback_slots"] for r in data),
                relay_flow_slots=sum(r["relay_flow_slots"] for r in data))


def adjudicate(rows):
    keys={(r["regime"],r["requests"],r["seed"],r["policy"]):r for r in rows}
    require(len(keys)==len(rows)==144 and set(keys)==set(product(REGIMES,REQUESTS,SEEDS,POLICIES)),
            "Incomplete or duplicate relay panel")
    for group in product(REGIMES,REQUESTS,SEEDS):
        require(len({keys[(*group,p)]["pair"] for p in POLICIES})==1,"Unpaired policy runs")
    summary={p:_summary(rows,p) for p in POLICIES}
    static,neural,full=(summary[p] for p in ("static","B5","full"))
    gains={}
    for k in ("capacity_mbps","extreme_msr"):
        require(static[k]>0.,"Undefined relative improvement")
        gains[k]=full[k]/static[k]-1.
    checks=dict(capacity=gains["capacity_mbps"]>=.10,extreme=gains["extreme_msr"]>=.15,
                channels=full["max_channels"]>=100,
                neural=all(full[k]>neural[k] for k in gains),latency=full["max_ms"]<50.)
    return dict(baseline_metrics=static,upgrade_metrics=full,policies=summary,delta=gains,checks=checks,
                decision="GO" if all(checks.values()) else "NO-GO",
                reason=[name for name,ok in checks.items() if not ok])
