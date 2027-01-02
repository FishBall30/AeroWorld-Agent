from eval_suite.mission_solver import symbolic_closure
from agents.dsl_spec import project_simplex

from eval_suite import candidates, construction, panel

_EXTRAS = candidates.extras

_PROMPT = panel.contract_prompt

NOTE = """V3 adds two read-only communication views, derived solely from your predicted
state and the requested action. cfg['los_view'] is state_phys['los_mat'] with
shape [N,N,1]. cfg['requested_share'][F] gathers each flow's source/subnet
entry from project_simplex(action['slice_w_req']). It is not actual service."""

def extras_v3(layer, previous, produced, action, cfg):
    result = _EXTRAS(layer, previous, produced, action, cfg)
    if layer == 1:
        requested = project_simplex(action["slice_w_req"])
        los = produced["los_mat"][..., None]
        share = requested[cfg["src_node"], cfg["subnet_id"]]
        los.setflags(write=False)
        share.setflags(write=False)
        result.update(los_view=los, requested_share=share)
    return result

def prompt_v3(public, *, transition_only=False):
    return _PROMPT(public, transition_only=transition_only)+"\n"+NOTE

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

from contextlib import contextmanager

from threading import current_thread, main_thread

import numpy as np

def derived(layer,previous,produced,action,cfg):
    info = extras_v3(layer,previous,produced,action,cfg)
    if layer==2:
        p = previous["dag_progress"]
        ready = info["stage_ready"] & info["parents_done"]
        minimum = np.min(p,axis=1)
        pending = np.any((p<1.) & ~ready,axis=1)
        minimum.setflags(write=False)
        pending.setflags(write=False)
        info.update(min_progress=minimum,pending_blocked=pending)
    return info

def prompt(public,*,transition_only=False):
    return prompt_v3(public,transition_only=transition_only)+"""
V3.1 step_mission has read-only cfg['min_progress'][M] (previous minimum over
stages), cfg['pending_blocked'][M] (an unfinished stage lacks readiness or
a completed parent). Both are derived from the model's own state and tasks."""

@contextmanager
def public_closure():
    require(current_thread() is main_thread() and candidates.extras is _EXTRAS
            and panel.contract_prompt is construction.contract_prompt is _PROMPT,"Expected clean main worker")
    with symbolic_closure():
        try:
            candidates.extras = derived
            panel.contract_prompt = construction.contract_prompt = prompt
            yield
        finally:
            candidates.extras = _EXTRAS
            panel.contract_prompt = construction.contract_prompt = _PROMPT
