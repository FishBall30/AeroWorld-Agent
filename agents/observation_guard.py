"""Additional structural check for publishing one numeric observation.

After real-arithmetic C4, specialize a single position to vis_mask=False.
All global state values there are private. Numeric operations propagate
taint even when the real result simplifies to a constant. Only definite
Boolean choices discard an unselected dependency. This checks value flow
on successful evaluation, not finiteness, exception behavior or timing.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

from agents.dsl_spec import operator_name, validate_dsl_source


@dataclass(frozen=True)
class _Value:
    boolean: bool = False
    tainted: bool = False
    bit: bool | None = None


class _CrossCoordinate(ValueError):
    pass


def _apply(op, args):
    if op == "project_simplex":
        raise _CrossCoordinate
    if not all(isinstance(x, _Value) for x in args):
        raise ValueError
    hidden = any(x.tainted for x in args)
    if op == "where":
        selector, yes, no = args
        if not selector.boolean or yes.boolean != no.boolean:
            raise ValueError
        if selector.bit is not None:
            return yes if selector.bit else no
        return _Value(boolean=yes.boolean, tainted=hidden)
    if op in (ast.BitAnd, ast.BitOr, ast.Invert):
        if not all(x.boolean for x in args):
            raise ValueError
        if op is ast.Invert:
            if args[0].bit is not None:
                return _Value(boolean=True, bit=not args[0].bit)
        else:
            # False absorbs AND and True absorbs OR, even for a private sibling.
            absorbing = op is ast.BitOr
            if any(x.bit is absorbing for x in args):
                return _Value(boolean=True, bit=absorbing)
            if all(x.bit is not None for x in args):
                return _Value(boolean=True, bit=not absorbing)
        return _Value(boolean=True, tainted=hidden)
    if op in (ast.Eq, ast.NotEq) and all(x.boolean for x in args):
        if all(x.bit is not None for x in args):
            equal = args[0].bit == args[1].bit
            return _Value(boolean=True, bit=equal if op is ast.Eq else not equal)
        return _Value(boolean=True, tainted=hidden)
    if any(x.boolean for x in args):
        raise ValueError
    if op in (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE):
        return _Value(boolean=True, tainted=hidden)
    if op in (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.UAdd, ast.USub,
              "maximum", "minimum", "clip", "log2_env"):
        return _Value(tainted=hidden)
    raise ValueError


def _expression(node, names):
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.Constant):
        return _Value(boolean=True, bit=node.value) if type(node.value) is bool else _Value()
    if isinstance(node, ast.Dict):
        return {k.value: _expression(v, names) for k, v in zip(node.keys, node.values, strict=True)}
    if isinstance(node, ast.Subscript):
        record = _expression(node.value, names)
        if not isinstance(record, dict):
            raise ValueError
        return record[node.slice.value]
    if isinstance(node, ast.Call):
        op, arguments = operator_name(node.func), node.args
    elif isinstance(node, ast.Compare):
        op, arguments = type(node.ops[0]), [node.left, node.comparators[0]]
    elif isinstance(node, ast.BinOp):
        op, arguments = type(node.op), [node.left, node.right]
    elif isinstance(node, ast.UnaryOp):
        op, arguments = type(node.op), [node.operand]
    else:
        raise ValueError
    # Match eager evaluation. Even dead code must use the scalar interface.
    return _apply(op, [_expression(child, names) for child in arguments])


def guard_observation(source: str, *, reduced: bool) -> str | None:
    """Return None for an admissible numeric scalar, otherwise a refusal reason."""
    validation = validate_dsl_source(source, strict=True)
    if (type(reduced) is not bool or not validation.valid
            or validation.defined_functions != ("filter_observation",)):
        return "observation_unsupported"
    fields = ("r",) if reduced else ("r", "queue", "z", "energy", "p", "aoi")
    names = dict(global_state={k: _Value(tainted=True) for k in fields}, node_id=_Value(),
                 vis_mask=_Value(boolean=True, bit=False), cfg={})
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef))
    try:
        for stmt in fn.body[:-1]:
            names[stmt.targets[0].id] = _expression(stmt.value, names)
        result = _expression(fn.body[-1].value, names)
    except _CrossCoordinate:
        return "observation_cross_coordinate"
    except (KeyError, ValueError):
        return "observation_unsupported"
    if not isinstance(result, _Value) or result.boolean:
        return "observation_not_numeric_scalar"
    return "observation_hidden_taint" if result.tainted else None
