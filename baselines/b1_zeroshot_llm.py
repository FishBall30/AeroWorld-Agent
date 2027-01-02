"""B1 offline generation boundary. No backend, retry, execution or evaluation here.

The caller injects exactly one completion function. A real run must separately
authorize and meter that function, including failed calls, and retain raw first
responses locally. A syntax result is never a deployment or scoring decision.
"""
from __future__ import annotations

import ast
from collections.abc import Callable
from hashlib import sha256
import json
import math
from time import perf_counter_ns

from agents.dsl_spec import MAX_SOURCE, MODULE_SIGNATURES, validate_dsl_source
from agents.public_context import public_meta

_CORE = {"n_nodes", "n_subnets", "n_flows", "dt_s", "horizon"}
_EXTENDED = _CORE | {"terrain_peaks", "bg_load_factor"}


def _check(public):
    if type(public) is not dict or public.keys() not in (_CORE, _EXTENDED):
        raise ValueError("Expected only the public panel metadata")
    if (any(type(public[k]) is not int or public[k] <= 0 for k in _CORE-{"dt_s"})
            or public["n_nodes"] not in (32,64,128)
            or not 6 <= public["n_subnets"] <= 10 or public["n_flows"] < 100
            or type(public["dt_s"]) not in (int,float) or public["dt_s"] not in (.5,1.)):
        raise ValueError("Invalid panel dimensions or time unit")
    if public.keys() == _EXTENDED:
        count,load = public["terrain_peaks"],public["bg_load_factor"]
        if (type(count) is not int or count < 0 or type(load) not in (int,float)
                or not 0 <= load <= 1 or not math.isfinite(load)):
            raise ValueError("Invalid public terrain or load summary")


def public_input(cfg: dict) -> dict:
    """Apply the existing blind projection and discard free text and shift hints."""
    data = public_meta(cfg)
    fields = _CORE if cfg["group"]=="B" else _EXTENDED
    if not fields <= data.keys():
        raise ValueError("Incomplete public scenario")
    out = {k:data[k] for k in sorted(fields)}
    _check(out)
    return out


# Proposed single-turn contract for local interface development. No solution
# expressions, future observations, event schedule or candidate edits.
_TASK = """Generate four complete functions for a synthetic aerial-network simulator.
Return exactly one JSON object with four function names as keys, each value the
source string of the corresponding single Python function. No prose, fences,
imports, annotations, auxiliary functions, decorators or default arguments.
Use each signature exactly as listed. Supply your own transition rules.

Predict a single slot in causal order, then derive one node's observation.
The three transitions each return a dictionary with the same keys and tensor
shapes as the corresponding previous layer. The next layer receives the new
output of the immediately preceding layer. Do not read any future observation.
N nodes, M subnets, F flows, three ordered link types C2, Coop, Sens.
state: pos[N,3] m, vel[N,3] m/s, energy[N] J, alive[N] bool, los_mat[N,N] bool.
action: accel[N,3] m/s^2, slice_w_req[N,M], tx_power_scale[N], flow_rate_req[F] Mbps.
prev_comm: sinr_linear[N,N,3], cap_mbps[N,N,3], jam_power_w[N,N,3],
bw_scale scalar, slice_w[N,M], queue_mb[F] Mb, drop_mb[F] Mb,
flow_rate_mbps[F], flow_delay_ms[F], flow_plr[F], flow_aoi_s[F],
flow_sla_ok[F] bool, flow_delivered[F] bool, flow_band[F] numeric codes.
prev_miss: dag_progress[M,5], subnet_closed[M] bool, subnet_lct_s[M] seconds
(-1 before closure). cfg contains only the public scalars below.
Use bounded motion, nonincreasing nonnegative energy and absorbing exits.
Respect physical visibility, nonnegative capacities, row shares at most one,
traffic conservation, task dependencies and progress in [0,1].
For observation, global_state is the flat union of layer outputs. node_id is
a scalar. vis_mask is a dictionary of field-specific Boolean masks of matching
shape. Return a same-shaped dictionary of pos, vel, energy, cap_mbps,
queue_mb and dag_progress. No hidden value may influence a returned element.
Encode unobservable entries as zero.

Use only finite scalar literals, arguments, literal string dictionary keys,
fresh local assignments, and one final return. Available operations are +,
-, multiplication by a scalar literal, division by a nonzero scalar literal,
single comparisons, Boolean &, | and ~, np.maximum, np.minimum, np.clip,
np.where, log2_env and project_simplex. No loops, slicing, integer indexing,
attribute access except the listed calls, or external state. Respect tensor
shapes. Encode the public time step as a literal when needed."""


def prompt(public: dict) -> str:
    _check(public)
    signatures = [f"def {k}({', '.join(v)}):" for k,v in MODULE_SIGNATURES.items()]
    return "\n".join([_TASK,*signatures,json.dumps(public,sort_keys=True,allow_nan=False)])


def _unique(pairs):
    data = dict(pairs)
    if len(data)!=len(pairs):
        raise ValueError("Duplicate response key")
    return data


def _invalid_constant(value):
    raise ValueError("Nonfinite JSON constant")


def _classify(raw):
    if len(raw)>24*MAX_SOURCE:
        return "invalid_modules",None,["response_too_large"]
    try:
        obj = json.loads(raw,object_pairs_hook=_unique,parse_constant=_invalid_constant)
    except (ValueError,OverflowError,RecursionError):
        return "invalid_json",None,["invalid_json"]
    if (type(obj) is not dict or obj.keys()!=MODULE_SIGNATURES.keys() or
            any(type(source) is not str for source in obj.values())):
        return "invalid_modules",None,["roster_or_source_type"]
    rejected = []
    for name,source in obj.items():
        check = validate_dsl_source(source,strict=True)
        if not check.valid or check.defined_functions!=(name,) or len(ast.parse(source).body)!=1:
            rejected.append(name)
    if rejected:
        return "invalid_dsl",None,sorted(rejected)
    return "syntax_ok",obj,[]


def once(public: dict, generate: Callable[[str],str], *, aligned=False) -> dict:
    """Return the first response, even when rejected. Never call a repair backend."""
    if aligned:
        from eval_suite.panel import contract_prompt
        request = contract_prompt(public)
    else:
        request = prompt(public)
    result = dict(prompt_sha256=sha256(request.encode()).hexdigest(),raw=None,
                  response_sha256=None,modules=None,status="backend_error",errors=[])
    start = perf_counter_ns()
    try:
        raw = generate(request)
    except Exception:
        # A provider exception can contain credentials. Do not serialize it.
        result["errors"] = ["backend_exception"]
        return result
    finally:
        result["elapsed_ns"] = perf_counter_ns()-start
    if type(raw) is not str:
        result["errors"] = ["nontext_response"]
        return result
    result["raw"] = raw
    try:
        result["response_sha256"] = sha256(raw.encode("utf8")).hexdigest()
    except UnicodeEncodeError:
        result.update(status="invalid_json",errors=["invalid_unicode"])
        return result
    status,modules,errors = _classify(raw)
    result.update(status=status,modules=modules,errors=errors)
    return result
