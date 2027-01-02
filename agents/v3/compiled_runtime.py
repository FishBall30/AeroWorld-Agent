"""In-process NumPy lowering for certified v3.6 deployment templates.

No candidate bytecode is evaluated. Each validated assignment is lowered once
to a closure over a fixed NumPy operation, numeric constant or record access.
The structural check confines tensor broadcasting to the reviewed scaffolds.
Certification covers one local real slot and two finite stress fixtures.
"""
from __future__ import annotations

import ast
import json
from contextlib import nullcontext
from operator import itemgetter
from time import perf_counter_ns

import numpy as np

from agents import sandbox
from agents.dsl_spec import MODULE_SIGNATURES, numeric_tensor, operator_name
from agents.interpreter import OPERATORS
from agents.records import digest
from agents.v3 import synthesis as syn
from agents.v3.slot_worker import _endpoint_mask, free_radio, isolated, motion_bounds, turn_velocity
from eval_suite import candidates, panel, views
from eval_suite.bindings import derived
from eval_suite.sla import validate


def _expr(node):
    """Lower the numeric subset used by the four fixed scaffolds."""
    if isinstance(node, ast.Constant):
        value = numeric_tensor(node.value)
        return lambda env: value
    if isinstance(node, ast.Name):
        return itemgetter(node.id)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        record, key = node.value.id, node.slice.value
        return lambda env: env[record][key]
    if isinstance(node, ast.Dict):
        entries = tuple((key.value, _expr(value)) for key, value in zip(node.keys, node.values, strict=True))
        return lambda env: {k: f(env) for k, f in entries}
    if isinstance(node, ast.Call):
        op, args = OPERATORS[operator_name(node.func)], node.args
    elif isinstance(node, ast.UnaryOp):
        op, args = OPERATORS[type(node.op)], (node.operand,)
    elif isinstance(node, ast.BinOp):
        op, args = OPERATORS[type(node.op)], (node.left, node.right)
    elif isinstance(node, ast.Compare):
        op, args = OPERATORS[type(node.ops[0])], (node.left, node.comparators[0])
    else:
        raise ValueError("Unsupported deployment expression")
    x, *rest = map(_expr, args)
    if not rest:
        return lambda env: op(x(env))
    if len(rest) == 1:
        y, = rest
        return lambda env: op(x(env), y(env))
    y, z = rest
    return lambda env: op(x(env), y(env), z(env))


def _lower(name, source):
    fn, = ast.parse(source).body
    assignments = [(s.targets[0].id, _expr(s.value)) for s in fn.body[:-1]]
    output = _expr(fn.body[-1].value)
    parameters = MODULE_SIGNATURES[name]

    def apply(*args):
        env = dict(zip(parameters, args, strict=True))
        for field, run in assignments:
            env[field] = run(env)
        return output(env)

    return apply


def _verified(program):
    # Candidate enforces strict §4.2 validation, four exact signatures, one
    # function per source, no extra module statements, and detached plain text.
    modules = candidates.Candidate(program["modules"]).modules
    ident = digest(modules)
    if program.get("selected", ident) != ident:
        raise ValueError("Detached source selection")
    params = dict(program["params"])
    syn._validate(params, syn.PARAMS)
    expected = syn.compile_slots(json.dumps(params))["modules"]
    if (modules["step_mission"] != expected["step_mission"]
            or modules["filter_observation"] != expected["filter_observation"]
            or modules["step_physics"] != syn._physics(params["draw"], kinematic=True)
            or modules["step_comm"] not in [
                syn._comm(params, refined=True, dynamic_radio=True, sparse_c2=sparse)
                for sparse in (True, False)]):
        raise ValueError("Outside reviewed v3.6 deployment grammar")
    # Never accept caller-supplied ok flags, even if a source digest matches.
    with isolated() if candidates.run_rule is sandbox.run_rule else nullcontext():
        proof = syn.audit(modules)
    stress = proof["stress"]
    if not (proof["formal"]["ok"] and validate(proof["formal"], "single", ident)
            and stress["source_sha256"] == ident and stress["ok"]
            and [(r["seed"], r["status"]) for r in stress["checks"].values()] ==
            [(730301, "passed"), (730302, "passed")]):
        raise ValueError("Failed local contract or independent stress certification")
    return modules, proof


def _arrays(block, layout, flags=()):
    """Restrict the deployment ABI to the numeric, finite public panel."""
    if type(block) is not dict or block.keys() != layout.keys():
        raise ValueError("Unexpected panel roster")
    for k, expected in layout.items():
        x = block[k]
        if (type(x) is not np.ndarray or x.shape != expected
                or x.dtype.kind not in ("b" if k in flags else "iuf")
                or not np.isfinite(x).all()):
            raise ValueError(f"Invalid numeric panel field {k}")


class CompiledRuntime:
    """Use reset() for a fresh state stream. Clones share only the lowered code and constants."""

    def __init__(self, program):
        start = perf_counter_ns()
        modules, self.proof = _verified(program)
        self.certification_ns = perf_counter_ns() - start
        start = perf_counter_ns()
        self._physics, self._comm, self._mission, self._filter = (
            _lower(key, modules[key]) for key in MODULE_SIGNATURES)
        self._bounds = {k: np.asarray(v) for k, v in motion_bounds().items()}
        self.compile_ns = perf_counter_ns() - start
        self.reset()

    def reset(self):
        self.t = 0

    def step(self, old_state, action, cfg):
        """Same public panel and one-step-lagged support context as Candidate."""
        panel.projection(cfg)
        if not panel.STATIC.issubset(cfg) or action.keys() != set(panel.ACTIONS) or cfg["dt_s"] != 1.:
            raise ValueError("Expected the one-second public panel")
        n, m, f = (cfg[key] for key in ("n_nodes", "n_subnets", "n_flows"))
        layout = panel.shapes(cfg)
        action_shapes = dict(accel=(n, 3), slice_w_req=(n, m), flow_rate_req=(f,), tx_power_scale=(n,))
        _arrays(old_state, layout, panel.FLAGS)
        _arrays(action, action_shapes)
        fields = {k: (f,) for k in panel.FLOW}
        fields.update(membership=(m, n), parents=(m, 5, 5), stage_step_rate=(m,))
        _arrays({k: cfg[k] for k in fields}, fields, ("is_critical", "membership", "parents"))
        meta = dict(cfg, step_t=self.t + 1)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            ph = self._physics(old_state, action, dict(
                meta, **self._bounds, alive_xyz=old_state["alive"][:, None],
                turn_vel=turn_velocity(old_state["vel"], action["accel"])))
            src, dst, band = (cfg[k] for k in ("src_node", "dst_node", "link_type"))
            parts = derived(1, old_state, ph, action, cfg)
            live = parts["live_pair"][..., 0]
            mask = np.stack((live, live, live & ph["los_mat"]), axis=-1)
            parts.update(band_permitted=mask, flow_permitted=mask[src, dst, band],
                         c2_endpoints=np.asarray(_endpoint_mask(meta)))
            parts.update(free_radio(ph["pos"], ph["alive"], ph["los_mat"], action["tx_power_scale"],
                                    src, dst, band))
            comm = self._comm(ph, old_state, action, meta | parts)
            mission = self._mission(comm, old_state, meta | derived(2, old_state, comm, action, cfg))
        # These three unchanged fields are references in the generated AST.
        # Detach them to match the isolated interpreter's ownership semantics.
        ph["los_mat"] = ph["los_mat"].copy()
        comm["jam_power_w"] = comm["jam_power_w"].copy()
        comm["flow_band"] = np.array(comm["flow_band"], dtype=np.int64, copy=True)
        comm["bw_scale"] = np.asarray(comm["bw_scale"])
        self.t += 1
        return ph | comm | mission

    def observe(self, values, masks, cfg):
        if values.keys() != set(views.FIELDS) or masks.keys() != values.keys():
            raise ValueError("Unexpected observation roster")
        layout = {k: values[k].shape for k in views.FIELDS}
        _arrays(values, layout)
        _arrays(masks, layout, views.FIELDS)
        return self._filter(values, np.arange(cfg["n_nodes"]), masks, panel.projection(cfg))
