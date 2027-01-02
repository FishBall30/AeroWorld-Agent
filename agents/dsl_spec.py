"""Static grammar for numeric candidate rules. No candidate module is imported.

Only strict validation authorizes interpretation. The compatibility check for
older standalone formula snippets does not authorize running those snippets.
Membership in this syntax is independent of any later proof of a contract.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import math

import numpy as np

from agents.envelope import log2_env, log2_env_upper

MODULE_SIGNATURES = {
    "step_physics": ("state", "action", "cfg"),
    "step_comm": ("state_phys", "prev_comm", "action", "cfg"),
    "step_mission": ("state_comm", "prev_miss", "cfg"),
    "filter_observation": ("global_state", "node_id", "vis_mask", "cfg"),
}
ARITY = {"maximum": 2, "minimum": 2, "where": 3, "clip": 3,
         "log2_env": 1, "project_simplex": 1}
PRIMITIVES = {"log2_env", "project_simplex"}
RESERVED = PRIMITIVES | {"np", "numpy"} | MODULE_SIGNATURES.keys()
MAX_SOURCE = 65536


@dataclass(frozen=True)
class DSLValidationResult:
    valid: bool
    errors: tuple[str, ...]
    defined_functions: tuple[str, ...]

    @property
    def rule_line(self):
        for error in self.errors:
            if error.startswith("Line "):
                return int(error.split(":")[0].split()[1])
        return None


def numeric_tensor(value):
    """Keep masks separate and reject lossy conversion before NumPy type promotion."""
    if type(value) is list:
        boolean = None

        def check(item, depth):
            nonlocal boolean
            if type(item) is list:
                if depth >= 4 or not item:
                    raise ValueError("Expected nonempty tensors of rank at most four")
                for child in item:
                    check(child, depth + 1)
                return
            if type(item) not in (bool, int, float) or (type(item) is int and abs(item) > 2**53):
                raise ValueError("Invalid numeric component")
            if boolean is None:
                boolean = type(item) is bool
            if boolean != (type(item) is bool):
                raise ValueError("Mixed Boolean and numeric tensor")

        check(value, 0)
    raw = np.asarray(value)
    if (raw.dtype.kind not in "biuf" or raw.dtype.itemsize > 8 or raw.size == 0
            or not np.isfinite(raw).all()):
        raise ValueError("Invalid numeric tensor")
    if raw.dtype.kind in "iu" and (np.any(raw > 2**53) or np.any(raw < -(2**53))):
        raise ValueError("Integer exceeds exact range")
    return raw if raw.dtype.kind == "b" else raw.astype(float, copy=False)


def project_simplex(w: np.ndarray) -> np.ndarray:
    """Normalize positive parts by max(1, row sum), as prescribed in §2.2."""
    weights = numeric_tensor(w)
    if weights.ndim not in (1, 2) or weights.dtype.kind != "f":
        raise ValueError("Expected a finite vector or matrix")
    positive = np.maximum(0., weights)
    with np.errstate(over="raise", invalid="raise"):
        return positive / np.maximum(1., positive.sum(axis=-1, keepdims=True))


def _scalar(node):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and type(node.value) in (int, float)


def _safe_key(node):
    return (isinstance(node, ast.Constant) and isinstance(node.value, str)
            and node.value.isidentifier() and not node.value.startswith("_"))


def operator_name(func):
    if isinstance(func, ast.Name) and func.id in PRIMITIVES:
        return func.id
    if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
            and func.value.id in ("np", "numpy") and func.attr not in PRIMITIVES):
        return func.attr
    return None


class _Grammar:
    def __init__(self, strict):
        self.strict = strict
        self.errors = []
        self.names = set()

    def error(self, node, reason):
        self.errors.append(f"Line {node.lineno}: {reason}")

    def expression(self, node):
        if isinstance(node, ast.Constant):
            v = node.value
            if (type(v) is bool or (type(v) is int and abs(v) <= 2**53)
                    or (type(v) is float and math.isfinite(v))):
                return
        elif isinstance(node, ast.Name) and node.id in self.names:
            return
        elif isinstance(node, ast.Subscript) and _safe_key(node.slice):
            return self.expression(node.value)
        elif isinstance(node, ast.Dict):
            if all(_safe_key(k) for k in node.keys) and len({k.value for k in node.keys}) == len(node.keys):
                for item in node.values:
                    self.expression(item)
                return
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Invert)):
            return self.expression(node.operand)
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Mult, ast.Div)) and self.strict:
                literal = _scalar(node.right)
                if isinstance(node.op, ast.Mult):
                    literal |= _scalar(node.left)
                elif literal:
                    divisor = node.right if isinstance(node.right, ast.Constant) else node.right.operand
                    literal = divisor.value != 0
                if not literal:
                    return self.error(node, "Products need a scalar literal and divisors a nonzero literal")
            if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.BitAnd, ast.BitOr)):
                self.expression(node.left)
                return self.expression(node.right)
        elif (isinstance(node, ast.Compare) and len(node.ops) == 1
              and isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq))):
            self.expression(node.left)
            return self.expression(node.comparators[0])
        elif isinstance(node, ast.Call):
            name = operator_name(node.func)
            arity = 1 if name == "log2" and not self.strict else ARITY.get(name)
            if len(node.args) == arity and not node.keywords:
                for arg in node.args:
                    self.expression(arg)
                return
        self.error(node, f"Unsupported expression or unknown name ({type(node).__name__})")

    def function(self, fn):
        args = fn.args
        names = tuple(a.arg for a in args.args)
        if (fn.decorator_list or fn.type_params or args.defaults or args.posonlyargs or args.kwonlyargs
                or args.vararg or args.kwarg or len(set(names)) != len(names)
                or any(name.startswith("_") or name in RESERVED for name in names)
                or (self.strict and names != MODULE_SIGNATURES.get(fn.name))):
            self.error(fn, "Invalid rule name or signature")
        for annotation in [fn.returns, *(a.annotation for a in args.args)]:
            if annotation is not None and not (
                isinstance(annotation, ast.Name) and annotation.id in {"dict", "int", "float", "bool"}
            ):
                self.error(fn, "Only simple type annotations are supported")
        self.names = set(names)
        for stmt in fn.body[:-1]:
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)):
                key = stmt.targets[0].id
                if key not in self.names | RESERVED and not key.startswith("_"):
                    self.expression(stmt.value)
                    self.names.add(key)
                    continue
            self.error(stmt, "Expected a fresh, single-assignment variable")
        last = fn.body[-1]
        if isinstance(last, ast.Return) and last.value is not None:
            self.expression(last.value)
        else:
            self.error(last, "Expected a final return value")


def validate_dsl_source(source: str, *, strict: bool = False) -> DSLValidationResult:
    """Check §4.2 rules strictly. Standalone legacy snippets only support static review."""
    try:
        if not isinstance(source, str) or len(source.encode("utf-8")) > MAX_SOURCE:
            raise ValueError("Expected a string up to 64 KiB")
        tree = ast.parse(source)
        pending = [(tree, 0)]
        count = 0
        while pending:
            node, depth = pending.pop()
            count += 1
            if depth > 48 or count > 2048:
                raise ValueError("AST exceeds depth or size limit")
            pending.extend((c, depth + 1) for c in ast.iter_child_nodes(node))
    except SyntaxError as exc:
        return DSLValidationResult(False, (f"Line {exc.lineno or 1}: {exc.msg}",), ())
    except (ValueError, RecursionError, OverflowError) as exc:
        return DSLValidationResult(False, (str(exc),), ())
    names = tuple(n.name for n in tree.body if isinstance(n, ast.FunctionDef))
    grammar = _Grammar(strict or bool(set(names) & MODULE_SIGNATURES.keys()))
    if not names or len(set(names)) != len(names):
        grammar.errors.append("Expected one or more uniquely named rules")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            grammar.function(node)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name != "numpy" or alias.asname not in (None, "np"):
                    grammar.error(node, f"forbidden import '{alias.name}'")
        elif (isinstance(node, ast.ImportFrom) and not node.level and node.module == "dsl_ops"
              and all(a.name in PRIMITIVES and not a.asname for a in node.names)):
            continue
        else:
            grammar.error(node, "Unsupported module statement")
    for node in ast.walk(tree):
        if isinstance(node, ast.While):
            grammar.error(node, "unbounded 'while' loop forbidden")
    return DSLValidationResult(not grammar.errors, tuple(grammar.errors), names)
