"""A finite two-production DSL, independent of the archived program populations."""
from __future__ import annotations

import ast
from functools import lru_cache
from random import Random
from typing import Literal

from pydantic import Field

from agents.ast_patcher import replace_function
from agents.records import Strict, digest
from rlvr_gvpo.fixture import make_config

CODES = tuple(a+b for a in "AB" for b in "0123")


class Task(Strict):
    index: int = Field(ge=0,lt=400)
    split: Literal["train","validation"]
    family: Literal["synthesis","cti","perception","drift"]
    stage: Literal[1,2,3]
    eta: float = Field(ge=.15,le=1.)
    config_id: str
    slots: tuple[str,str]
    first: tuple[str,str]
    second: tuple[str,str,str,str]
    public: str


# Each alternative is a literal expression. Never interpolate model text.
_CHOICES = {
    "height": ("np.maximum(base, cfg['terrain'] + 30.)", "base"),
    "motion": ("np.where(state['alive'], state['velocity'], 0.)", "state['velocity']",
               "np.where(state['alive'], 130., state['velocity'])",
               "np.where(state['alive'], state['velocity'], 1.)"),
    "availability": ("action['los'] & (action['gamma'] >= cfg['min_gamma'])",
                     "action['gamma'] >= cfg['min_gamma']"),
    "band": ("scaled", "60. * efficiency", "0.5 * scaled", "2. * scaled"),
    "allocation": ("0.05 * cap", "0.5 * cap", "0.025 * cap", "cap"),
    "queue": ("np.clip(backlog, 0., 20.)", "backlog"),
    "trigger": ("state_comm['r'] >= cfg['threshold']", "state_comm['r'] < cfg['threshold']"),
    "update": ("np.minimum(1., candidate)", "candidate", "prev_miss['p']", "np.minimum(0.5, candidate)"),
    "show_rate": ("np.where(allowed, global_state['r'], 0.)", "global_state['r']"),
    "show_progress": ("np.where(allowed, global_state['p'], 0.)", "global_state['p']",
                      "np.where(allowed, 0., global_state['p'])", "np.where(allowed, 0., 0.)"),
}
_SYNTH = (("height","motion"), ("availability","allocation"), ("trigger","update"))
_PAIRS = (*_SYNTH, ("show_rate","show_progress"), ("queue","allocation"),
          ("queue","show_progress"), ("availability","band"))


def build():
    tasks = []
    for i in range(400):
        train = i<360
        j, n = (i,90) if train else (i-360,10)
        family = ("synthesis","perception","cti","drift")[j//n]
        position = j%n
        if family == "synthesis":
            stage, slots = 1,_SYNTH[position%3]
        elif family == "perception":
            stage, slots = 2,_PAIRS[3]
        elif family == "cti":
            stage = 1 if position < (n+2)//3 else 2
            slots = _PAIRS[3+stage]
        else:
            stage, slots = 3,_PAIRS[-1]
        eta = ((.15,.2,.25) if stage==3 else (.6,.8,1.))[position%3]
        cfg = make_config(i,eta)
        rng = Random(25_400_000+i)
        first, second = (list(_CHOICES[k]) for k in slots)
        rng.shuffle(first)
        rng.shuffle(second)
        public = (f"n={cfg['n_nodes']}, flows={cfg['n_flows']}, stages={cfg['stages_per_subnet']}, "
                  f"load={cfg['bg_load_factor']:.7f}, bw={60*eta:g} MHz")
        tasks.append(Task(index=i, split="train" if train else "validation", family=family, stage=stage,
                          eta=eta,config_id=digest(cfg),slots=slots,first=tuple(first),
                          second=tuple(second),public=public))
    return tuple(tasks)


def prompt(task: Task, witness: str = ""):
    """Only request information and the optional failed parent's observable CTI."""
    a,b = task.slots
    requirements = {
        "height":"base is clipped to [150,6500] m. Enforce terrain clearance of 30 m. Stop inactive motion.",
        "availability":"Require LoS and gamma at least min_gamma. Use current bandwidth times efficiency "
                       "(scaled), including after changes. Rate share is exactly 5%.",
        "trigger":"Advance p by 0.25 only on sufficient rate. candidate includes that increment. Saturate at 1.",
        "show_rate":"Publish current rate and progress only when allowed by visibility and age. Zero elsewhere.",
        "queue":"backlog is pending minus served. Keep queue in [0,20]. Allocate 5% of cap. "
                "Publish progress iff allowed, zero elsewhere.",
    }
    spec = requirements[a]
    left = "; ".join(f"{k}={v}" for k,v in zip("AB",task.first))
    right = "; ".join(f"{k}={v}" for k,v in zip("0123",task.second))
    return (f"Civil survey DSL {task.family}. {task.public}. {spec}\n{witness}\n"
            f"{a}: {left}\n{b}: {right}\nEmit only the two production symbols (letter then digit).")


@lru_cache(maxsize=256)
def _sources(validation, edits):
    terms = {key:values[0] for key,values in _CHOICES.items()}
    terms.update(dict(edits))
    # Disjoint source forms and workload dimensions. Operators and grammar are shared.
    base = "state['z'] + action['dz']" if not validation else "action['dz'] + state['z']"
    expression = "0."
    for bw in (9,12,15,21,36,48,60):
        expression = f"np.where(cfg['bw_mhz'] == {bw}., {bw}. * efficiency, {expression})"
    physics = f"""def step_physics(state, action, cfg):
    base = np.clip({base}, 150., 6500.)
    height = {terms['height']}
    motion = {terms['motion']}
    return {{'z': height, 'energy': state['energy'], 'velocity': motion}}
"""
    comm = f"""def step_comm(state_phys, prev_comm, action, cfg):
    efficiency = np.minimum(cfg['mcs'], log2_env(action['gamma']))
    enabled = {terms['availability']}
    scaled = {expression}
    cap = np.where(enabled, {terms['band']}, 0.)
    service = np.minimum({terms['allocation']}, action['d'])
    backlog = prev_comm['queue'] + action['d'] - service
    queued = {terms['queue']}
    return {{'r': service, 'capacity': cap, 'queue': queued, 'slice_w': action['slice_w']}}
"""
    mission = f"""def step_mission(state_comm, prev_miss, cfg):
    ok = {terms['trigger']}
    candidate = prev_miss['p'] + np.where(ok, 0.25, 0.)
    return {terms['update']}
"""
    observation = f"""def filter_observation(global_state, node_id, vis_mask, cfg):
    allowed = vis_mask & (global_state['aoi'] <= 12.)
    report_r = {terms['show_rate']}
    report_p = {terms['show_progress']}
    return {{'r': report_r, 'p': report_p}}
"""
    return (physics,comm,mission,observation)


_NAMES = ("step_physics","step_comm","step_mission","filter_observation")


def _modules(task, choices):
    edits = tuple(zip(task.slots,choices,strict=True))
    return dict(zip(_NAMES,_sources(task.split=="validation",edits),strict=True))


def faulty_parent(task):
    if task.family != "cti":
        raise ValueError("No counterexample requested")
    return _modules(task,[_CHOICES["queue"][1], _CHOICES[task.slots[1]][1]])


@lru_cache(maxsize=256)
def _splice(name,old,new):
    return replace_function(old,name,new)


def compile_patch(task: Task, code: str):
    if type(code) is not str or code not in CODES:
        raise ValueError("Unrecognized production")
    proposal = _modules(task,(task.first["AB".index(code[0])],task.second[int(code[1])]))
    if task.family == "cti":
        old = faulty_parent(task)
        for name in proposal:
            if proposal[name]!=old[name]:
                proposal[name] = _splice(name,old[name],proposal[name])
    return proposal


@lru_cache(maxsize=32)
def _scalar(source):
    # C4 accepts a single scalar field. Preserve all eager assignments.
    tree = ast.parse(source)
    ret = tree.body[0].body[-1]
    if not isinstance(ret,ast.Return) or not isinstance(ret.value,ast.Dict):
        raise ValueError("Expected two report fields")
    values = ret.value
    if [node.value for node in values.keys] != ["r","p"]:
        raise ValueError("Unexpected report interface")
    projections = []
    for val in values.values:
        ret.value = val
        projections.append(ast.unparse(tree)+"\n")
    return tuple(projections)


def split_fields(program):
    return tuple(program | {"filter_observation":source} for source in _scalar(program["filter_observation"]))
