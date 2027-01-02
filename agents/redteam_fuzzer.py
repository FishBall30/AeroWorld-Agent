"""offline model-error search over aggregate synthetic workload profiles.

A single control, an eight-point fractional factorial and four local mutations.
Only frozen development cases are addressable. No hardware or external endpoint.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import combinations, product
from time import perf_counter

import numpy as np
from pydantic import model_validator

from agents.agent1_decomposer import SemanticMessage
from agents.agent2_synthesizer import WorldModelBundle
from agents.boundary_metrics import STEPS, lower_bound, score
from agents.boundary_worker import run_twenty
from agents.records import ROOT, Strict, digest
from truth_bench.scenario_ac import build_ac_scenarios
from truth_bench.mission_dag import prepare_mission
from truth_bench import AeroNetTruthEnv


CASES = ("A01","A02","A03","A04","A05")
SEEDS = (42,1024,2026)
BUDGET = 13
START = 11


class Point(Strict):
    nominal: bool = False
    bw_pct: int
    absent_pct: int
    burst: bool
    drift: bool

    @model_validator(mode="after")
    def design(self):
        if self.nominal:
            if (self.bw_pct,self.absent_pct,self.burst,self.drift) != (100,0,False,False):
                raise ValueError("Invalid control")
        elif self.bw_pct not in (15,25,35) or self.absent_pct not in (10,23,35):
            raise ValueError("Outside the finite synthetic design")
        return self


def initial_points():
    control = Point(nominal=True,bw_pct=100,absent_pct=0,burst=False,drift=False)
    return (control, *(Point(bw_pct=(15,35)[i],absent_pct=(10,35)[j],
                            burst=bool(k),drift=bool(i^j^k)) for i,j,k in product(range(2),repeat=3)))


def offspring(first, second):
    if first == second or any(type(i) is not int or not 1 <= i <= 8 for i in (first,second)):
        raise ValueError("Expected distinct first-round parents")
    points = initial_points()
    return tuple(Point.model_validate(points[i].model_dump() | change)
                 for i in (first,second) for change in (dict(bw_pct=25),dict(absent_pct=23)))


def ranking(rows):
    """Higher peak, then higher transition NRMSE, then earlier trial. Never rank control."""
    return sorted((row["index"] for row in rows if row["index"]),
                  key=lambda i: (-rows[i]["metrics"]["max_rel_err"],-rows[i]["metrics"]["nrmse"],i))


def scenario(case):
    if type(case) is not str or case not in CASES:
        raise ValueError("Expected A01–A05")
    cfg = next(x for x in build_ac_scenarios() if x["scenario_id"].startswith(case+"_"))
    if cfg["jammers"] or cfg["group"] != "A":
        raise ValueError("Expected an ordinary synthetic workload")
    return cfg


def bind(bundle, case):
    cfg = scenario(case)
    bundle = WorldModelBundle.model_validate(bundle)
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from agents.agent1_decomposer import SemanticContractDecomposer
    from agents.public_context import public_context
    with TemporaryDirectory() as tmp:
        meta = SemanticContractDecomposer(log_path=Path(tmp) / "events").decompose(*public_context(cfg))
    dimensions = {k:[cfg[k]]*2 for k in ("n_nodes","n_subnets","n_flows")}
    if (bundle.provenance.origin_scenario != meta.scenario_id
            or bundle.provenance.valid_param_envelope != dimensions):
        raise ValueError("Candidate does not match the frozen development case")
    return bundle


@dataclass
class Reference:
    initial: dict
    demand: list
    truth: dict
    events: dict

    @property
    def input_hash(self):
        return digest([self.initial,self.demand])


def reference(case, seed, point):
    """Fresh simulator per trial. Slot 11 is the first changed post-step state."""
    cfg = scenario(case)
    point = Point.model_validate(point)
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Expected one of the three development seeds")
    if not point.nominal:
        cfg.update(ood_start_t=START,bw_scale_ood=point.bw_pct/100,node_churn_step=START,
                   node_churn_ratio=point.absent_pct/100,churn_duration_steps=1)
        if point.drift:
            cfg["evaluator_noise"] = dict(kind="drift_v1",seed=seed)
    env = AeroNetTruthEnv(cfg)
    state = env.reset(seed=seed)
    flows = env.flows.copy()
    src = np.array([f.src_node for f in flows])
    stage = (np.array([f.subnet_id for f in flows]),np.array([f.stage_idx for f in flows]))
    visible = src == 0
    initial = dict(z=state.pos[src,2].tolist(),dz=(state.vel[src,2]*env.dt_s).tolist(),
                   r=state.flow_rate_mbps.tolist(),p=state.dag_progress[stage].tolist(),
                   d=[f.arrival_rate_mbps for f in flows],threshold=[f.min_rate_mbps for f in flows],
                   mask=visible.tolist())
    truth = {k:np.empty((STEPS,len(src))) for k in "zrpo"}
    demand = []
    events = dict(absent=[],bw=[],reference_cvr=0)
    for t in range(1,STEPS+1):
        # Change only the private episode's arrivals. Keep flow metadata and
        # the simulator's vector cache aligned. A request cap is not an arrival.
        if point.burst and t in (START,START+4):
            env.flows = ([replace(f,arrival_rate_mbps=f.arrival_rate_mbps*1.08) for f in flows]
                         if t == START else flows.copy())
            env._flow_cache["arr_rate"] = np.array([f.arrival_rate_mbps for f in env.flows])
            env._mission_plan = prepare_mission(env.subnets,env.flows)
        arrivals = env._flow_cache["arr_rate"].tolist()
        if arrivals != [f.arrival_rate_mbps for f in env.flows] or not 0 <= min(arrivals) <= max(arrivals) <= 7.5:
            raise ValueError("Invalid synthetic arrival input")
        demand.append(arrivals)
        state, metrics = env.step()
        expected = 0 if point.nominal or t < START else round(len(state.alive)*point.absent_pct/100)
        absent = int((~state.alive).sum())
        bw = cfg["bw_scale_nominal"] if point.nominal or t < START else point.bw_pct/100
        if state.step_t != t or metrics.cvr_violations or state.bw_scale != bw or absent != expected:
            raise ValueError("Inconsistent reference slot")
        events["absent"].append(absent)
        events["bw"].append(state.bw_scale)
        truth["z"][t-1] = state.pos[src,2]
        truth["r"][t-1] = state.flow_rate_mbps
        truth["p"][t-1] = state.dag_progress[stage]
        truth["o"][t-1] = np.where(visible,state.flow_rate_mbps,0.)
    return Reference(initial,demand,truth,events)


class PanelError(RuntimeError):
    def __init__(self,index,reason):
        self.index,self.reason = index,reason
        super().__init__(f"Trial {index} stopped: {reason}")


@dataclass
class Panel:
    points: tuple
    rows: list
    summary: dict
    references: list
    predictions: dict
    seconds: float
    workers: int


def check_panel(panel):
    points = tuple(Point.model_validate(p) for p in panel)
    if (len(points)!=BUDGET or points[:9]!=initial_points()
            or not any(points[9:]==offspring(i,j) for i,j in product(range(1,9),repeat=2) if i!=j)):
        raise ValueError("Not a complete, ordered design")
    return points


def summarize(rows,refs):
    """Pair only identical candidate inputs, including the complete arrival sequence."""
    order = ranking(rows)
    peak = rows[order[0]]["metrics"]["max_rel_err"]
    bounds = []
    for i,j in combinations(range(len(rows)),2):
        if rows[i]["input_hash"] != rows[j]["input_hash"]:
            continue
        a,b = refs[i],refs[j]
        if (a.initial != b.initial or a.demand != b.demand
                or rows[i]["prediction_hash"] != rows[j]["prediction_hash"]):
            raise ValueError("Input alias or nondeterministic prediction")
        bound = lower_bound(a.truth,b.truth,a.initial["mask"])
        if bound["value"] > max(rows[k]["metrics"]["max_rel_err"] for k in (i,j)) + 1e-12:
            raise ValueError("Observed pair contradicts error bound")
        bounds.append(dict(i=i,j=j,**bound))
    return dict(top=order[:2],max_rel_err=peak,
                ties=sum(rows[i]["metrics"]["max_rel_err"]==peak for i in order),
                max_including_control=max(peak,rows[0]["metrics"]["max_rel_err"]),
                round1_max=max(r["metrics"]["max_rel_err"] for r in rows[1:9]),
                matched_pairs=len(bounds),positive_bounds=sum(b["value"]>0 for b in bounds),
                bound=max(bounds,key=lambda b:b["value"]),projection_count=None,
                execution="gate2_flow",missing=["energy","velocity","capacity","queue","slice_w"])


def evaluate(bundle, case, seed, *, panel=None, reuse=True):
    """Search once, or replay a previously chosen panel. No cross-run cache."""
    start = perf_counter()
    bundle = bind(bundle,case)
    if type(reuse) is not bool:
        raise ValueError("Expected Boolean reuse")
    points = initial_points() if panel is None else check_panel(panel)
    refs,rows,cache,futures = [],[],{},{}
    workers = 0
    index = 0
    try:
        # Only the isolated DSL workers overlap. Each truth episode is freshly
        # initialized in the parent. Commit results in design order, never by speed.
        with ThreadPoolExecutor(max_workers=4) as pool:
            for batch in (range(9),range(9,BUDGET)):
                if batch.start==9 and panel is None:
                    points += offspring(*ranking(rows)[:2])
                for index in batch:
                    ref = reference(case,seed,points[index])
                    refs.append(ref)
                    token = ref.input_hash if reuse else index
                    if token not in futures:
                        futures[token] = pool.submit(run_twenty,bundle.modules,ref.initial,demand=ref.demand)
                        workers += 1
                for index in batch:
                    ref = refs[index]
                    key = ref.input_hash
                    prediction = futures[key if reuse else index].result()
                    if key in cache and digest(prediction)!=digest(cache[key]):
                        raise ValueError("Repeated sandbox input changed prediction")
                    cache[key] = prediction
                    metrics = score(prediction,ref.truth,ref.initial["mask"])
                    rows.append(dict(index=index,case=case,seed=seed,candidate_id=bundle.candidate_id,
                                     point=points[index].model_dump(),events=ref.events,input_hash=key,
                                     prediction_hash=digest(prediction),
                                     reference_hash=digest({k:v.tolist() for k,v in ref.truth.items()}),metrics=metrics))
    except (ValueError,TypeError,RuntimeError,OSError,ArithmeticError) as exc:
        raise PanelError(index,type(exc).__name__) from exc
    summary = summarize(rows,refs)
    return Panel(points,rows,summary,refs,cache,perf_counter()-start,workers)
