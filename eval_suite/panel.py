"""common numerical boundary. Never pass an environment to a predictor."""
from __future__ import annotations

from dataclasses import fields
from hashlib import sha256
import json

import numpy as np

from agents.dsl_spec import MODULE_SIGNATURES, numeric_tensor
from baselines.b1_zeroshot_llm import _check, public_input
from truth_bench.env import AeroNetTruthEnv
from truth_bench.state_types import GlobalState, JointAction


STATE = tuple(f.name for f in fields(GlobalState) if f.name not in ("step_t","report_history"))
LAYERS = (STATE[:5],STATE[5:-3],STATE[-3:])
FLAGS = {"alive","los_mat","flow_sla_ok","flow_delivered","subnet_closed"}
FLOW = ("src_node","dst_node","subnet_id","link_type","arrival_rate_mbps","min_rate_mbps",
        "max_delay_ms","max_plr","priority_weight","stage_idx","is_critical")
STATIC = set(FLOW) | {"membership","parents","stage_step_rate"}
ACTIONS = ("accel","slice_w_req","tx_power_scale","flow_rate_req")


class ContractError(ValueError):
    """Typed failure without copying candidate content into external messages."""
    def __init__(self, category, field):
        self.category = category
        self.field = field
        super().__init__(f"{category} {field}")


def wire(block):
    return {k: np.asarray(v).tolist() for k,v in block.items()}


def fingerprint(*blocks):
    payload = json.dumps([wire(b) for b in blocks],sort_keys=True,allow_nan=False,separators=(",",":"))
    return sha256(payload.encode()).hexdigest()


def shapes(cfg):
    n,m,f = (int(cfg[k]) for k in ("n_nodes","n_subnets","n_flows"))
    return dict(pos=(n,3),vel=(n,3),energy=(n,),alive=(n,),los_mat=(n,n),
                sinr_linear=(n,n,3),cap_mbps=(n,n,3),jam_power_w=(n,n,3),
                bw_scale=(),slice_w=(n,m),**dict.fromkeys(STATE[10:-3],(f,)),
                dag_progress=(m,5),subnet_closed=(m,),subnet_lct_s=(m,))


def checked(block, layout, flags=()):
    if type(block) is not dict or block.keys()!=layout.keys():
        raise ContractError("roster","fields")
    result = {}
    for key,shape in layout.items():
        try:
            item = block[key]
            x = np.asarray(item)
        except (ValueError,TypeError,OverflowError) as e:
            raise ContractError("shape",key) from e
        if x.shape != shape:
            raise ContractError("shape",key)
        if x.dtype.kind not in ("b" if key in flags else "iuf"):
            raise ContractError("dtype",key)
        if not np.isfinite(x).all():
            raise ContractError("nonfinite",key)
        if type(item) is list or x.dtype.kind in "iu":
            try:
                numeric_tensor(item)
            except (ValueError,TypeError,OverflowError) as e:
                raise ContractError("dtype",key) from e
        if key=="flow_band":
            if not ((x==np.floor(x)) & (x>=0) & (x<3)).all():
                raise ContractError("band",key)
            x = x.astype(np.int64)
        elif key not in flags:
            x = x.astype(np.float64)
        result[key] = x.copy()
    return result


def state_dict(state, cfg):
    return checked({k:getattr(state,k) for k in STATE},shapes(cfg),FLAGS)


def task_graph(env):
    # Only called on a newly initialized, event-free nominal twin.
    graph = {k:np.asarray([getattr(f,k) for f in env.flows]) for k in FLOW}
    parents = np.zeros((env.n_subnets,5,5),bool)
    membership = np.zeros((env.n_subnets,env.n_nodes),bool)
    for m,sub in enumerate(env.subnets):
        if sub.n_stages != 5:
            raise ContractError("unsupported","n_stages")
        membership[m,list(sub.member_nodes)] = True
        for parent,child in sub.edges:
            parents[m,child,parent] = True
    return dict(graph,parents=parents,membership=membership,
                stage_step_rate=np.asarray([s.stage_step_rate for s in env.subnets]))


def start(scenario, seed):
    """Construct the public initial panel separately from the evaluator.

    For matched cases even release-time geometry and radio budgets are reset
    from the common nominal layout. No narrative is included in the payload.
    """
    public = public_input(scenario)
    nominal = dict(scenario_id="nominal",**{k:v for k,v in public.items() if k!="terrain_peaks"})
    if scenario["group"]=="B":
        nominal.update(matched_workload=True,target_flow_id=18,relay_node_id=1,
                       area_m=28000.,init_alt_m=2800.,bg_load_factor=.5)
    else:
        for key in ("area_m","init_alt_m","terrain_peaks","force_ridge_pair"):
            if key in scenario:
                nominal[key]=scenario[key]
    env = AeroNetTruthEnv(nominal)
    initial = env.reset(seed=seed)
    cfg = public | task_graph(env)
    return state_dict(initial,cfg),cfg


def action_at(cfg, t):
    """Fixed slot-based open-loop requests with no access to true survival."""
    if type(t) is not int or not 1<=t<=cfg["horizon"]:
        raise ContractError("clock","action")
    n,m,f = (cfg[k] for k in ("n_nodes","n_subnets","n_flows"))
    rng = np.random.default_rng([3709,n,m,f,t])
    return dict(accel=rng.uniform(-.6,.6,(n,3)),
                slice_w_req=cfg["membership"].T*rng.uniform(.4,1.4,(n,m)),
                tx_power_scale=rng.uniform(.7,1.3,n),
                flow_rate_req=cfg["arrival_rate_mbps"]*rng.uniform(.5,2.,f))


def joint(a):
    return JointAction(**{k:np.copy(a[k]) for k in ACTIONS})


def projection(cfg):
    meta = {k:v for k,v in cfg.items() if k not in STATIC}
    _check(meta)
    return meta


def contract_prompt(public, *, transition_only=False):
    """v2 prompt. Only schemas, static conventions and approved scalar metadata."""
    from eval_suite.views import DESIGN
    _check(public)
    names = tuple(MODULE_SIGNATURES)[:3 if transition_only else 4]
    task = """Predict one synthetic aerial network slot. Return only a JSON object mapping each
listed function name to one complete source string for that exact single function.
No prose, markdown, imports, annotations, decorators, side effects or helper functions.
Use finite scalar literals, literal dictionary keys, fresh local assignments and
one final return. Use +, -, multiplication by a scalar literal, division by a
nonzero literal, single comparisons, Boolean &, |, ~, np.minimum, np.maximum,
np.clip, np.where, project_simplex and log2_env only. No loops, array indexing
or mutation. Use same-rank Boolean masks. Embed dt_s as a numeric literal.

Predict physics then communications then mission. Return dictionaries with
exactly the following fields and shapes. Old input names correspond to each
layer. state_phys and state_comm supply the preceding new layer. N nodes, M
subnets, F flows, K=3 bands (C2, Coop, Sens). Boolean fields marked bool.
state: pos[N,3] m, vel[N,3] m/s, energy[N] J, alive[N] bool, los_mat[N,N] bool.
prev_comm: sinr_linear[N,N,K], cap_mbps[N,N,K], jam_power_w[N,N,K], bw_scale
scalar, slice_w[N,M], queue_mb[F] Mb, drop_mb[F] Mb, flow_rate_mbps[F],
flow_delay_ms[F], flow_plr[F], flow_aoi_s[F], flow_sla_ok[F] bool,
flow_delivered[F] bool, flow_band[F] integral 0..2.
prev_miss: dag_progress[M,5], subnet_closed[M] bool, subnet_lct_s[M] (-1 until closed).
action: accel[N,3] m/s^2, slice_w_req[N,M], tx_power_scale[N], flow_rate_req[F]
in Mbps (a service limit, not an arrival). Respect motion bounds, nonincreasing
energy, absorbing exits, bandwidth, nonnegative queues up to 20 Mb, row shares
at most 1, concurrent demand and monotone dependency-gated progress in [0,1].
cfg supplies public scalars, step_t (one-based end), membership[M,N] bool,
parents[M,child,parent] bool, stage_step_rate[M], and fields [F]: """ + ", ".join(FLOW)
    task += """
Derived read-only cfg views: in physics alive_xyz[N,1] bool. In communication
live_pair[N,N,1], live_row[N,1], connected[F] bool, last_cap[F] Mbps on
requested links, same_link_demand[F] Mbps. In mission parents_done[M,5],
stage_delta[M,1] (stage_step_rate reshaped), stage_ready[M,5] bool from
current delivered SLA and freshness, all_done[M]
bool from prior stages. No hidden schedule or next outcome is available."""
    if not transition_only:
        task += "\n"+DESIGN
    return "\n".join([task,*(f"def {k}({', '.join(MODULE_SIGNATURES[k])}):" for k in names),
                      json.dumps(public,sort_keys=True,allow_nan=False)])


def observation_source():
    from eval_suite.views import observation_source as source
    return source()
