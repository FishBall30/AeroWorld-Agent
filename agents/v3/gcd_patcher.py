"""Single-slot DSL operator."""
import ast
import json
import statistics
import time
from pathlib import Path

from agents.ast_patcher import replace_function
from agents.audit_schema import MinimalCTI
from agents.dsl_spec import MODULE_SIGNATURES, validate_dsl_source
from agents.sandbox import run_rule
from agents.ssib import Measurements, pack, proxy
from agents.z3_verifier import verify
from llm_backend.v3_gcd import V3LocalBackend, header




def prompt(name, objective, source=None, cti=None):
    skeleton = json.dumps({name: header(name) + "\n    ..."}, separators=(",", ":"))
    request = (
        f"Return exactly one JSON object {skeleton} replacing ... with the function body. "
        "Use single quotes inside the Python code and JSON escaped newlines. "
        "No prose, fences or imports. AeroRule DSL: only single assignments, arithmetic, "
        "comparisons, constant string keys, np.where, np.clip, np.maximum, np.minimum, "
        "log2_env and one return. No if, loops, calls to other functions or mutations.\n"
        + objective)
    if source is not None:
        request += "\nParent:\n" + source
    if cti is not None:
        cti = MinimalCTI.model_validate(cti)
        if cti.faulty_function != name or not source or cti.faulty_line > len(source.splitlines()):
            raise ValueError("Mismatched counterexample")
        request += "\nMinimalCTI=" + cti.model_dump_json()
    return [dict(role="user", content=request)]


def patch(parent, name, raw):
    def unique(items):
        if len(items) != 1 or items[0][0] != name or type(items[0][1]) is not str:
            raise ValueError("Expected one unique target function")
        return dict(items)
    body = json.loads(raw, object_pairs_hook=unique)
    if type(body) != dict or name not in MODULE_SIGNATURES or "\x60" in raw:
        raise ValueError("Malformed patch")
    source = body[name]
    check = validate_dsl_source(source, strict=True)
    if not check.valid or check.defined_functions != (name,) or len(ast.parse(source).body) != 1:
        raise ValueError("Rejected AeroRule body")
    updated = replace_function(parent[name], name, source) if name in parent else source
    return {**parent, name: updated}


def compression(observations, width, eta):
    """Construction-only proxy, evaluated on already authorized reports."""
    from truth_bench.truth_perceptor import serialize_observation
    m = Measurements()
    for obs in observations:
        packet = pack(obs, width)
        before, after = proxy(obs), proxy(packet)
        m.add(before, after, len(serialize_observation(obs)), len(serialize_observation(packet)),
              packet.aoi_map.get(after))
    summary = m.finish(float(eta))
    return dict(summary, compression=1. - summary["bytes"] / summary["full_bytes"])


PH, CO, MI, OB = MODULE_SIGNATURES
PARENT = {
    PH: header(PH) + """
    v = np.where(state['alive'], state['velocity'], 0.)
    z = np.clip(state['z'] + action['dz'], np.maximum(150., cfg['terrain'] + 30.), 6500.)
    return {'velocity': v, 'z': z, 'energy': state['energy']}
""",
    CO: header(CO) + """
    eff = np.minimum(8., log2_env(action['gamma']))
    cap = np.where(action['los'] & (action['gamma'] >= cfg['min_gamma']), 60. * eff, 0.)
    rate = np.minimum(cap, action['d'])
    q = np.clip(prev_comm['queue'] + action['d'] - rate, 0., 20.)
    return {'r': rate, 'capacity': cap, 'slice_w': action['slice_w'], 'queue': q}
""",
    MI: header(MI) + """
    inc = np.where(state_comm['r'] >= cfg['threshold'], 0.125, 0.)
    return np.minimum(prev_miss['p'] + inc, 1.)
""",
    OB: header(OB) + """
    return np.where(vis_mask, global_state['r'], 0.)
""",
}
