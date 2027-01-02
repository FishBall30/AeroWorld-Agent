"""One action and three strictly ordered outputs, then local views.

Only validated DSL text is transported to the existing isolated interpreter.
No reference array or simulator object is ever passed to the generated code.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from agents.dsl_spec import MODULE_SIGNATURES
from agents.sandbox import run_rule
from baselines.b1_zeroshot_llm import _classify
from eval_suite.panel import (ACTIONS, STATIC, ContractError, FLAGS, LAYERS, checked, projection,
                              shapes, wire)


def extras(layer, previous, produced, action, cfg):
    if layer==0:
        return {"alive_xyz":previous["alive"][:,None]}
    i,j,k = (cfg[x] for x in ("src_node","dst_node","link_type"))
    if layer==1:
        alive = produced["alive"]
        pair = alive[:,None] & alive[None,:]
        code = (i*len(alive)+j)*3+k
        demand = previous["queue_mb"]/cfg["dt_s"]+cfg["arrival_rate_mbps"]
        req = np.minimum(demand,action["flow_rate_req"])
        return dict(live_pair=pair[...,None],live_row=alive[:,None],
                    connected=pair[i,j] & produced["los_mat"][i,j],
                    last_cap=previous["cap_mbps"][i,j,k],
                    same_link_demand=np.bincount(code,weights=req)[code])
    done = previous["dag_progress"]>=1.
    ready = np.ones_like(done)
    valid = produced["flow_delivered"] & produced["flow_sla_ok"] & (produced["flow_aoi_s"]<=12.)
    ready[cfg["subnet_id"][~valid],cfg["stage_idx"][~valid]] = False
    return dict(parents_done=np.all(~cfg["parents"] | done[:,None,:],axis=2),
                stage_ready=ready,stage_delta=cfg["stage_step_rate"][:,None],all_done=done.all(axis=1))


def execute(modules, name, args):
    result = run_rule(modules[name],name,args)
    if not result.ok:
        failure = result.error.error_type
        raise ContractError("timeout" if "Time" in failure else "runtime",name+"/"+failure)
    return result.value


class Candidate:
    def __init__(self, modules):
        status,clean,_ = _classify(json.dumps(modules,ensure_ascii=False,allow_nan=False))
        if status!="syntax_ok":
            raise ContractError(status,"modules")
        self.modules = clean
        self.reset()

    def reset(self):
        self.t = 0

    def step(self, old_state, action, cfg):
        projection(cfg)
        if not STATIC.issubset(cfg) or set(action)!=set(ACTIONS):
            raise ContractError("roster","public inputs")
        layout = shapes(cfg)
        previous = checked(old_state,layout,FLAGS)
        record, prior = {},None
        for index,(name,keys) in enumerate(zip(tuple(MODULE_SIGNATURES)[:3],LAYERS,strict=True)):
            layer = {k:previous[k] for k in keys}
            args = [] if prior is None else [wire(prior)]
            args.append(wire(layer))
            if index!=2:
                args.append(wire(action))
            info = extras(index,previous,record,action,cfg)
            args.append(wire(dict(cfg,step_t=self.t+1,**info)))
            data = execute(self.modules,name,args)
            prior = checked(data,{k:layout[k] for k in keys},FLAGS)
            record.update(prior)
        self.t += 1
        return record

    def observe(self, values, masks, cfg):
        args = [wire(values),list(range(cfg["n_nodes"])),wire(masks),projection(cfg)]
        result = execute(self.modules,"filter_observation",args)
        return checked(result,{k:v.shape for k,v in values.items()})


def fixed_observation(values,masks):
    """Shared non-synthesized filter for B3's reference, B5 and B6."""
    return {key:np.where(masks[key],x,0.) for key,x in values.items()}


def check_observation(predictor, values, masks, cfg, *, return_payload=False):
    """Paired probe. Keep all public cells and presence bits exactly fixed."""
    def observe(inputs):
        # Leave the hashed training module immutable. Avoid importing torch in CPU-only runs.
        neural = sys.modules.get("baselines.b5_neural_blackbox_wm")
        if neural is not None and type(predictor) is neural.B5:
            return fixed_observation(inputs,masks)
        if hasattr(predictor,"observe"):
            output = predictor.observe({k:x.copy() for k,x in inputs.items()},
                                       {k:x.copy() for k,x in masks.items()},projection(cfg))
            return checked(output,{k:x.shape for k,x in inputs.items()})
        raise ContractError("roster","filter_observation")
    first = observe(values)
    alt = {k:np.where(masks[k],v,np.where(v==0.,1.,0.)) for k,v in values.items()}
    second = observe(alt)
    violation = np.zeros(int(cfg["n_nodes"]),dtype=bool)
    mismatches = disclosed = present = 0
    for k,x in first.items():
        flags = masks[k]
        hidden = ~flags & (x!=0.)
        changed = x!=second[k]
        violation |= (changed | hidden).reshape(len(violation),-1).any(axis=1)
        disclosed += int(hidden.sum())
        mismatches += int(np.count_nonzero(flags & (x!=values[k])))
        present += int(flags.sum())
    counts = dict(viewers=len(violation),violating_viewers=int(violation.sum()),
                hidden_nonzero=disclosed,visible=present,visible_mismatch=mismatches,
                dense_bytes=sum(v.nbytes+masks[k].nbytes for k,v in first.items()))
    return (counts,first) if return_payload else counts
