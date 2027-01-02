"""Translate strict AeroRule expressions to the real, quantifier-free linear fragment.

Literal coefficients follow the decimal wire convention of agents.contracts.
This represents real arithmetic, not IEEE-754 error or overflow. The caller has
to discharge every returned domain obligation separately, including those in
unused assignments and unselected branches of eager array operations.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import operator

import z3

from agents.dsl_spec import MODULE_SIGNATURES, operator_name, validate_dsl_source
from agents.envelope import KNOTS, SECANTS
from agents.interpreter import MAX_TENSOR, TOTAL


class UnboundField(ValueError):
    def __init__(self, path: str, line: int):
        self.path, self.line = path, line
        super().__init__(f"Unbound field {path} at line {line}")


@dataclass(frozen=True)
class Lifted:
    value: z3.ExprRef | tuple | dict
    reads: list[tuple[str, int]]
    lines: dict[str, int]
    conditions: list[z3.BoolRef]


@dataclass
class _Record:
    fields: dict
    path: str | None  # None means a constructed record, not a binding.
    lines: dict[str, int]


_LINEAR = {
    z3.Z3_OP_ADD, z3.Z3_OP_SUB, z3.Z3_OP_UMINUS, z3.Z3_OP_MUL, z3.Z3_OP_DIV,
    z3.Z3_OP_ITE, z3.Z3_OP_LT, z3.Z3_OP_LE, z3.Z3_OP_GE, z3.Z3_OP_GT,
    z3.Z3_OP_EQ, z3.Z3_OP_DISTINCT, z3.Z3_OP_IFF, z3.Z3_OP_NOT, z3.Z3_OP_AND,
    z3.Z3_OP_OR, z3.Z3_OP_XOR, z3.Z3_OP_IMPLIES,
}


def _real(value):
    return z3.RealVal(str(value))


def _scalar(value, checked):
    """Reject a nonlinear, integer-symbolic or quantified term hidden in an upstream binding."""
    if z3.is_int_value(value):
        return _real(value.as_long())
    pending = [value]
    while pending:
        node = pending.pop()
        if (not z3.is_app(node) or node.ctx != z3.main_ctx()
                or not (z3.is_real(node) or z3.is_bool(node))):
            raise ValueError("Expected a Z3 Real or Boolean scalar in the default context")
        if node.get_id() in checked:
            continue
        checked[node.get_id()] = node
        kind = node.decl().kind()
        if z3.is_const(node) and (z3.is_rational_value(node) or z3.is_true(node)
                                  or z3.is_false(node) or kind == z3.Z3_OP_UNINTERPRETED):
            continue
        if kind not in _LINEAR:
            raise ValueError("Binding outside QF_LRA")
        args = node.children()
        if kind == z3.Z3_OP_MUL and sum(not z3.is_rational_value(x) for x in args) > 1:
            raise ValueError("Nonlinear binding product")
        if kind == z3.Z3_OP_DIV and (not z3.is_rational_value(args[1]) or not args[1].as_fraction()):
            raise ValueError("Binding division requires a nonzero rational denominator")
        pending.extend(args)
    return value


def _minimum(a, b):
    return z3.If(a <= b, a, b)


def _maximum(a, b):
    return z3.If(a >= b, a, b)


@lru_cache(maxsize=1)
def _log_template():
    """Balanced interval selection. All slopes and intercepts are exact rationals."""
    x = z3.FreshReal("envelope_input")
    floor, ceiling = KNOTS[0].lo, KNOTS[-1].hi

    def build(first, end):
        if end - first == 1:
            a, b = KNOTS[first:first + 2]
            # Certify the redundant order/range guards below using only Fractions.
            # Each tangent minus the chord is affine, so the two endpoints suffice.
            # The right tangent is increasing and bounded above by b.hi.
            h = b.x - a.x
            if not (h > 0 and floor <= a.lo <= b.lo <= b.hi <= ceiling and a.lo <= a.hi
                    and SECANTS[first] * h == b.lo - a.lo and b.d_lo >= 0
                    and a.hi + a.d_hi * h >= b.lo and b.hi - b.d_lo * h >= a.lo):
                raise ValueError("Invalid rational segment in the logarithm envelope")
            dx = x - _real(a.x)
            chord = _real(a.lo) + _real(SECANTS[first]) * dx
            left = _real(a.hi) + _real(a.d_hi) * dx
            right = _real(b.hi) + _real(b.d_lo) * (x - _real(b.x))
            return chord, _minimum(left, right)
        mid = (first + end) // 2
        test = x < _real(KNOTS[mid].x)
        lhs, rhs = build(first, mid), build(mid, end)
        return tuple(z3.If(test, a, b) for a, b in zip(lhs, rhs, strict=True))

    # Equivalent throughout the domain by the per-segment certificate. These
    # guards let the solver prove global bounds without splitting on every knot.
    lower, upper = build(0, len(SECANTS))
    lo, hi = _real(floor), _real(ceiling)
    lower = z3.If(lower < lo, lo, z3.If(lower > hi, hi, lower))
    upper = z3.If(upper < lower, lower, z3.If(upper > hi, hi, upper))
    return x, (lower, upper)


def log_bounds(x) -> tuple[z3.ArithRef, z3.ArithRef]:
    """Lower chord and upper tangent envelope for log2(1+x), valid only for 0 <= x <= 1023."""
    value = _scalar(x, {})
    if not z3.is_real(value):
        raise ValueError("Expected real input for log_bounds")
    variable, (lo, hi) = _log_template()
    return z3.substitute(lo, (variable, value)), z3.substitute(hi, (variable, value))


def _project(weights):
    if type(weights) is not tuple or not all(z3.is_real(x) for x in weights):
        raise ValueError("project_simplex requires a real vector")
    positive = tuple(_maximum(x, _real(0)) for x in weights)
    scale = z3.simplify(_maximum(z3.Sum(*positive), _real(1)))
    if not z3.is_rational_value(scale):
        raise ValueError("project_simplex with variable normalization is outside QF_LRA")
    reciprocal = _real(1 / scale.as_fraction())
    return tuple(x * reciprocal for x in positive)


_OPS = {
    ast.UAdd: lambda x: x, ast.USub: lambda x: z3.simplify(-x) if z3.is_rational_value(x) else -x,
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.BitAnd: z3.And, ast.BitOr: z3.Or, ast.Invert: z3.Not,
    "minimum": _minimum, "maximum": _maximum, "where": z3.If,
}


class _Translation:
    def __init__(self, bindings):
        self.bindings = bindings
        self.names = {}
        self.reads = []
        self.conditions = []
        self.checked = {}
        self.remaining = TOTAL

    def read(self, path, value, line):
        if isinstance(value, dict):
            return _Record(value, path, {})
        self.reads.append((path, line))
        if type(value) is tuple:
            if not 0 < len(value) <= MAX_TENSOR:
                raise ValueError("Expected a nonempty one-dimensional binding")
            vector = tuple(_scalar(x, self.checked) for x in value)
            if any(z3.is_bool(x) != z3.is_bool(vector[0]) for x in vector):
                raise ValueError("Mixed Boolean and real vector")
            return vector
        return _scalar(value, self.checked)

    def field(self, record, key, line, *, explicit=False):
        if not isinstance(record, _Record):
            raise ValueError("Only record fields may be selected")
        try:
            item = record.fields[key]  # Allow lazy field creation by the caller.
        except KeyError:
            if record.path is None:
                raise ValueError(f"Missing local field {key} at line {line}") from None
            raise UnboundField(f"{record.path}.{key}", line) from None
        if record.path is None:
            return item
        path = f"{record.path}.{key}"
        if explicit and isinstance(item, dict):
            self.reads.append((path, line))
        return self.read(path, item, line)

    def element(self, op, args):
        flags = [z3.is_bool(x) for x in args]
        if op in (ast.BitAnd, ast.BitOr, ast.Invert):
            if not all(flags):
                raise ValueError("Expected Boolean masks")
        elif op == "where":
            if not flags[0] or flags[1] != flags[2]:
                raise ValueError("Expected Boolean selector and two branches of the same sort")
        elif any(flags) and not (op in (ast.Eq, ast.NotEq) and all(flags)):
            raise ValueError("Arithmetic requires real values")
        if op == "clip":
            x, lo, hi = args
            self.conditions.append(lo <= hi)
            return _minimum(_maximum(x, lo), hi)
        if op == "log2_env":
            x, = args
            self.conditions.append(z3.And(x >= 0, x <= 1023))
            return log_bounds(x)[0]
        if op is ast.Div:
            x, divisor = args
            if not z3.is_rational_value(divisor) or divisor.as_fraction() == 0:
                raise ValueError("Expected a nonzero rational divisor")
            return x * _real(1 / divisor.as_fraction())
        if op not in _OPS:
            raise ValueError("Unsupported operator")
        return _OPS[op](*args)

    def apply(self, op, args):
        if any(isinstance(v, _Record) for v in args):
            raise ValueError("A record cannot be an arithmetic input")
        if op == "project_simplex":
            return _project(args[0])
        lengths = {len(v) for v in args if type(v) is tuple}
        if not lengths:
            return self.element(op, args)
        width = max(lengths)
        if lengths - {1, width}:
            raise ValueError("Incompatible vector shapes")
        return tuple(self.element(op, [v[i if len(v) > 1 else 0] if type(v) is tuple else v for v in args])
                     for i in range(width))

    def expression(self, node):
        if isinstance(node, ast.Constant):
            if type(node.value) is bool:
                return z3.BoolVal(node.value)
            return _real(Fraction(str(node.value)))
        if isinstance(node, ast.Name):
            if node.id in self.names:
                return self.names[node.id]
            try:
                value = self.bindings[node.id]
            except KeyError:
                raise UnboundField(node.id, node.lineno) from None
            return self.read(node.id, value, node.lineno)
        if isinstance(node, ast.Subscript):
            return self.field(self.expression(node.value), node.slice.value, node.lineno, explicit=True)
        if isinstance(node, ast.Dict):
            pairs = list(zip(node.keys, node.values, strict=True))
            return _Record({k.value: self.expression(v) for k, v in pairs}, None,
                           {k.value: v.lineno for k, v in pairs})
        if isinstance(node, ast.UnaryOp):
            return self.apply(type(node.op), [self.expression(node.operand)])
        if isinstance(node, ast.BinOp):
            return self.apply(type(node.op), [self.expression(node.left), self.expression(node.right)])
        if isinstance(node, ast.Compare):
            return self.apply(type(node.ops[0]), [self.expression(node.left), self.expression(node.comparators[0])])
        if isinstance(node, ast.Call):
            return self.apply(operator_name(node.func), [self.expression(a) for a in node.args])
        raise ValueError("Unsupported rule expression")

    def export(self, value, line, depth=0):
        self.remaining -= len(value) if type(value) is tuple else 1
        if depth > 16 or self.remaining < 0:
            raise ValueError("Output exceeds interpreter limits")
        if not isinstance(value, _Record):
            return value
        out = {}
        for key in value.fields:
            if type(key) is not str or not key.isidentifier() or key.startswith("_"):
                raise ValueError("Invalid output field")
            at = value.lines.get(key, line)
            out[key] = self.export(self.field(value, key, at), at, depth + 1)
        return out


def lift(source: str, function: str, bindings: dict) -> Lifted:
    """Translate one entry point. The driver owns its isolated process and solver deadline."""
    validation = validate_dsl_source(source, strict=True)
    if not validation.valid:
        raise ValueError(validation.errors[0])
    if type(function) is not str or function not in validation.defined_functions or not isinstance(bindings, dict):
        raise ValueError("Unknown rule or invalid bindings")
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == function)
    params = MODULE_SIGNATURES[function]
    if set(bindings).difference(params):
        raise ValueError("Unexpected argument binding")
    run = _Translation(bindings)
    try:
        for stmt in fn.body[:-1]:
            run.names[stmt.targets[0].id] = run.expression(stmt.value)
        output = fn.body[-1].value
        result = run.expression(output)
        for name in params:
            if name not in bindings:
                raise UnboundField(name, fn.lineno)
        value = run.export(result, output.lineno)
        lines = ({k: result.lines.get(k, output.lineno) for k in value}
                 if isinstance(result, _Record) else {"value": output.lineno})
        return Lifted(value, run.reads, lines, run.conditions)
    except (z3.Z3Exception, RecursionError) as exc:
        raise ValueError("Unable to lift this expression into QF_LRA") from exc
