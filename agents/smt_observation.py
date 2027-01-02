"""C4 on independent real intervals with a shared symbolic visibility mask.

Each bit authorizes every field at one position. The fixed mask is an input
to the two executions. This does not verify how that mask is produced, the
utility of the observation, or its floating-point implementation.
"""
from __future__ import annotations

import ast
from collections.abc import Callable

import z3

from agents.smt_lift import lift


_ENTRY = "filter_observation"
_REDUCED = {"r": (0, 480)}
_FULL = {**_REDUCED, "queue": (0, 20), "z": (150, 6500), "energy": (0, 1_000_000),
         "p": (0, 1), "aoi": (0, 60)}


def _leaves(value):
    if isinstance(value, dict):
        for field in value.values():
            yield from _leaves(field)
    elif isinstance(value, tuple):
        yield from enumerate(value)
    else:
        yield None, value


def _difference(i, x, y, masks, first, second):
    """Split a vector leaf on one visibility bit under the paired domain.

    Substituting equal visible coordinates first lets Z3 eliminate identical
    piecewise envelopes without exploring every interval of both copies.
    No hidden coordinate is equated and other positions stay symbolic.
    """
    if i is None:
        return x != y
    equal = [(second[key][i], first[key][i]) for key in first]
    shown = z3.substitute(x != y, (masks[i], z3.BoolVal(True)), *equal)
    hidden = z3.substitute(x != y, (masks[i], z3.BoolVal(False)))
    return z3.simplify(z3.If(masks[i], shown, hidden))


def _exact(model, value):
    if isinstance(value, dict):
        return {k: _exact(model, v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_exact(model, v) for v in value]
    concrete = model.eval(value, model_completion=True)
    if z3.is_true(concrete) or z3.is_false(concrete):
        return z3.is_true(concrete)
    return str(concrete.as_fraction())


def _one_change(changes):
    """Exactly one differing scalar, using only propositional connectives.

    With independent interval bounds, any pair can be connected by replacing
    its differing hidden coordinates individually. If the (total) outputs at
    the endpoints differ, some adjacent pair must already distinguish them.
    This reduction requires the product domain and the same mask throughout.
    """
    seen = z3.BoolVal(False)
    exclusions = []
    for changed in changes:
        exclusions.append(z3.Not(z3.And(seen, changed)))
        seen = z3.Or(seen, changed)
    return z3.And(seen, *exclusions)


def check_observation(source: str, *, reduced: bool, node_id: int, width: int,
                      query: Callable[[z3.BoolRef], z3.ModelRef | None]) -> dict:
    """Check a rule at one public node ID. The driver owns deadlines and unknowns."""
    if (type(reduced) is not bool or type(node_id) is not int or not 0 <= node_id < 128
            or type(width) is not int or not 2 <= width <= 4):
        raise ValueError("Expected Boolean reduced, node_id 0..127, and width 2..4")
    intervals = _REDUCED if reduced else _FULL
    masks = tuple(z3.FreshBool("visible") for _ in range(width))
    shared = dict(node_id=z3.RealVal(node_id), vis_mask=masks, cfg={})
    first, second = {}, {}
    bounds, changes = [], []
    for field, (lo, hi) in intervals.items():
        first[field] = tuple(z3.FreshReal(field) for _ in masks)
        second[field] = tuple(z3.FreshReal(field) for _ in masks)
        for x, y, visible in zip(first[field], second[field], masks, strict=True):
            bounds.extend((lo <= x, x <= hi, lo <= y, y <= hi, z3.Implies(visible, x == y)))
            changes.append(x != y)
    inputs_l, inputs_r = dict(global_state=first, **shared), dict(global_state=second, **shared)
    left = lift(source, _ENTRY, inputs_l)
    right = lift(source, _ENTRY, inputs_r)
    entry_line = next(f.lineno for f in ast.parse(source).body
                      if isinstance(f, ast.FunctionDef) and f.name == _ENTRY)
    line = min(left.lines.values(), default=entry_line)
    domain = z3.And(*bounds)
    paired = z3.And(domain, _one_change(changes))
    if query(paired) is None:
        return dict(status="vacuous", reason="no_hidden_pair", line=line, state={})

    # Totality is a separate obligation on all masks, including fully visible.
    # In particular, never assume successful evaluation to prove C4.
    conditions = left.conditions + right.conditions
    if conditions:
        model = query(z3.And(domain, z3.Not(z3.And(*conditions))))
        if model is not None:
            state = dict(left=_exact(model, inputs_l), right=_exact(model, inputs_r),
                         conditions_left=_exact(model, left.conditions),
                         conditions_right=_exact(model, right.conditions))
            return dict(status="violated", reason="undefined_expression", line=entry_line, state=state)

    differences = [_difference(i, x, y, masks, first, second)
                   for (i, x), (_, y) in zip(_leaves(left.value), _leaves(right.value), strict=True)]
    if not differences:
        return dict(status="missing", reason="empty_output", line=line, state={})
    model = query(z3.And(paired, z3.Or(*differences)))
    if model is None:
        return dict(status="proved", reason="non_interference", line=line, state={})
    out_l, out_r = _exact(model, left.value), _exact(model, right.value)
    if isinstance(out_l, dict):
        line = next(left.lines[k] for k in out_l if out_l[k] != out_r[k])
    state = dict(left=_exact(model, inputs_l), right=_exact(model, inputs_r),
                 output_left=out_l, output_right=out_r)
    return dict(status="violated", reason="hidden_dependency", line=line, state=state)
