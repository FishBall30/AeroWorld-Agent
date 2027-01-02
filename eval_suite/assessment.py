"""Closed-loop state prediction on common exogenous actions, no teacher forcing."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math
from time import perf_counter_ns

import numpy as np

from baselines.b6_static_physics import specs
from eval_suite.candidates import check_observation
from eval_suite.panel import (ContractError, FLAGS, STATE, action_at, checked,
                              fingerprint, joint, shapes, start, state_dict)
from eval_suite.views import pack
from truth_bench.env import AeroNetTruthEnv, DEFAULT_LINK_SPECS
from truth_bench.state_types import GlobalState
from truth_bench.truth_perceptor import record_reports


# Nominal reference units for development only. Not variances fitted on test data.
SCALES = dict(pos=30000.,vel=120.,energy=1.e6,sinr_linear=1.,jam_power_w=1.e-12,
              cap_mbps=(20.,120.,480.),queue_mb=20.,drop_mb=8.,flow_rate_mbps=8.,
              flow_delay_ms=180.,flow_aoi_s=12.,flow_band=2.,subnet_lct_s=50.)


def errors(prediction, truth):
    raw, scaled = {},{}
    for key in STATE:
        delta = prediction[key].astype(float)-np.asarray(getattr(truth,key),dtype=float)
        raw[key] = float(np.sqrt(np.mean(delta**2)))
        scaled[key] = float(np.sqrt(np.mean((delta/SCALES.get(key,1.))**2)))
    return raw,scaled


def compare_views(payload, masks, actual, actual_masks):
    """Score visibility and local values separately. Never mix physical units."""
    counts = {}
    for k,v in payload.items():
        a,b = masks[k],actual_masks[k]
        common = a & b
        counts[k] = dict(extra=int((a & ~b).sum()),missing=int((b & ~a).sum()),
                         common=int(common.sum()),
                         absolute_sum=float(np.abs(v[common]-actual[k][common]).sum()))
    return counts


def advance(previous, state, dt):
    report = record_reports(previous,dt,state["flow_band"],state["flow_delay_ms"],state["flow_delivered"])
    history = (*previous.report_history,report)[-int(12./dt):]
    return GlobalState(step_t=previous.step_t+1,report_history=history,**state)


def roles(cfg):
    flows,subnets = specs(cfg)
    # This is the static public assignment in the frozen five-stage generator.
    count = len(subnets)
    return flows,tuple(replace(s,authorized_peer_subnets=((i+1)%count,) if i%2==0 else ())
                       for i,s in enumerate(subnets))


def _pairing(env, cfg):
    flows,subnets = roles(cfg)
    if ([(f.src_node,f.dst_node,f.subnet_id,f.link_type,f.stage_idx) for f in env.flows]!=
            [(f.src_node,f.dst_node,f.subnet_id,f.link_type,f.stage_idx) for f in flows]):
        raise ContractError("unsupported","unmatched topology")
    for a,b in zip(subnets,env.subnets,strict=True):
        if (a.member_nodes!=b.member_nodes or set(a.edges)!=set(b.edges)
                or a.stage_step_rate!=b.stage_step_rate or a.authorized_peer_subnets!=b.authorized_peer_subnets):
            raise ContractError("unsupported","role policy")
    if env.link_specs!=DEFAULT_LINK_SPECS or (env.sensor_radius_m,env.aoi_max_s,env.aoi_decay_kappa)!=(12000.,12.,.15):
        raise ContractError("unsupported","observation policy")
    return flows,subnets


def extra_checks(prev, nxt, cfg, action):
    """Supplementary diagnostics. Do not silently add these to frozen CVR."""
    before = prev.dag_progress
    done = before>=1.
    eligible = np.all(~cfg["parents"] | done[:,None,:],axis=2)
    ok = nxt.flow_delivered & nxt.flow_sla_ok & (nxt.flow_aoi_s<=12.)
    eligible[cfg["subnet_id"][~ok],cfg["stage_idx"][~ok]] = False
    after = nxt.dag_progress
    expected = np.minimum(1., before+cfg["stage_step_rate"][:,None]*eligible)
    closure = np.all(after==1.,axis=1)
    lct = np.where(closure,np.where(prev.subnet_closed,prev.subnet_lct_s,nxt.step_t*cfg["dt_s"]),-1.)
    # This conservation check uses nominal arrivals. External load changes
    # must not be read from the evaluator to repair a forecast.
    supply = prev.queue_mb + cfg["arrival_rate_mbps"]*cfg["dt_s"]
    spent = nxt.queue_mb + nxt.drop_mb + nxt.flow_rate_mbps*cfg["dt_s"]
    return dict(exit=bool(np.any(~prev.alive & nxt.alive) or np.any(nxt.vel[~nxt.alive]!=0)),
                traffic=bool(np.any(np.abs(supply-spent)>1.e-6) or (nxt.drop_mb<0).any()
                             or np.any(nxt.flow_rate_mbps>action["flow_rate_req"]+1.e-6)),
                mission=bool(np.any(np.abs(expected-after)>1.e-6) or np.any(closure!=nxt.subnet_closed)
                             or np.any(np.abs(lct-nxt.subnet_lct_s)>1.e-6)),
                physical_range=bool(not .15<=nxt.bw_scale<=1. or np.any(nxt.sinr_linear<0.)
                                    or np.any(nxt.jam_power_w<0.) or np.any(nxt.flow_delay_ms<0.)
                                    or np.any(nxt.flow_aoi_s<0.) or np.any(nxt.flow_plr<0.)
                                    or np.any(nxt.flow_plr>1.)))


def run(predictor, scenario, seed, *, slots=50, emit=None):
    """Keep each failed attempt in the denominator. Exceptions in logging propagate."""
    old,cfg = start(scenario,seed)
    if type(slots) is not int or not 1<=slots<=cfg["horizon"]:
        raise ValueError("Invalid development duration")
    env = AeroNetTruthEnv(scenario)
    env.reset(seed=seed)
    flows,subs = _pairing(env,cfg)
    before = GlobalState(step_t=0,**old)
    schedule = [action_at(cfg,t) for t in range(1,slots+1)]
    header = dict(initial=fingerprint(old,cfg),actions=fingerprint(*schedule),requested=slots)
    try:
        predictor.reset()
    except Exception as exc:
        failure = dict(t=0,kind=type(exc).__name__,field="reset")
        if emit:
            emit(dict(failure=failure))
        return dict(header,**summary([]),failure=failure,completed=False)
    rows = []
    totals = {}
    failure = None
    for t,action in enumerate(schedule,1):
        try:
            with np.errstate(over="raise",invalid="raise",divide="raise"):
                # The model has no access to the scorer or mutable future inputs.
                begin = perf_counter_ns()
                proposal = predictor.step({k:v.copy() for k,v in old.items()},
                                          {k:v.copy() for k,v in action.items()},
                                          {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in cfg.items()})
                new = checked(proposal,shapes(cfg),FLAGS)
                transition_ns = perf_counter_ns()-begin
                after = advance(before,new,cfg["dt_s"])
                values,masks = pack(after,flows,subs,cfg["dt_s"])
                obs,payload = check_observation(predictor,values,masks,cfg,return_payload=True)
                audit_ns = perf_counter_ns()-begin-transition_ns
                violations = env.check_hard_invariants(before,after)
                extra = extra_checks(before,after,cfg,action)
                forecast = fingerprint(new)
        except ContractError as exc:
            failure = dict(t=t,kind=exc.category,field=exc.field)
        except Exception as exc:
            failure = dict(t=t,kind=type(exc).__name__,field="execution")
        if failure is not None:
            if emit:
                emit(dict(failure=failure))
            break
        truth,measure = env.step(joint(action))
        actual = pack(truth,flows,subs,cfg["dt_s"])
        try:
            with np.errstate(over="raise",invalid="raise",divide="raise"):
                local = compare_views(payload,masks,*actual)
                for k,entry in local.items():
                    totals[k] = np.add(totals.get(k,0.),entry["absolute_sum"])
                raw,scaled = errors(new,truth)
        except FloatingPointError:
            failure = dict(t=t,kind="overflow",field="metrics")
            if emit:
                emit(dict(failure=failure))
            break
        requested = action["slice_w_req"]
        competing = (requested.sum(axis=1)>1.) & ((requested>0).sum(axis=1)>=2) & truth.alive
        row = dict(t=t,forecast=forecast,outcome=fingerprint(state_dict(truth,cfg)),
                   transition_ns=transition_ns,view_audit_ns=audit_ns,obs=obs,local=local,
                   cvr=violations,reference_cvr=measure.cvr_violations,extra=extra,
                   rmse=raw,scaled=scaled,visible_departures=int((~truth.alive).sum()),
                   competing=int(competing.sum()))
        if emit:
            emit(row)
        rows.append(row)
        old,before = new,after
    return dict(header,**summary(rows),failure=failure,completed=len(rows)==slots)


def summary(rows):
    n = len(rows)
    extra = Counter()
    obs = Counter()
    local = {}
    for row in rows:
        extra.update(row["extra"])
        obs.update(row["obs"])
        for k,v in row["local"].items():
            local.setdefault(k,Counter()).update(v)
    return dict(n=n,obs=dict(obs),local=local,extra=dict(extra),cvr_slots=sum(r["cvr"]>0 for r in rows),
                cvr_events=sum(r["cvr"] for r in rows),
                reference_cvr_slots=sum(r["reference_cvr"]>0 for r in rows),
                endpoints={str(r["t"]):{k:r[k] for k in ("cvr","reference_cvr","extra","obs")}
                           for r in rows if r["t"] in (1,10,50)},
                reference_cvr=sum(r["reference_cvr"] for r in rows),
                active_competition=sum(r["competing"] for r in rows),
                exits=rows[-1]["visible_departures"] if rows else None,
                mean_step_ms=sum(r["transition_ns"] for r in rows)/1.e6/n if n else None,
                fields={str(r["t"]):r["rmse"] for r in rows if r["t"] in (1,10,50)},
                scaled={str(r["t"]):r["scaled"] for r in rows if r["t"] in (1,10,50)},
                mean_scaled={k:math.fsum(r["scaled"][k] for r in rows)/n for k in STATE} if n else {})
