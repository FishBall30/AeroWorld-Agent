"""Bounded numeric interpretation of validated rule expressions in the worker.

No Python builtins, attribute lookup, imports or candidate bytecode are exposed.
Input records are JSON data. Only literal record keys can be read.
"""
from __future__ import annotations

import ast
import math

import numpy as np

from agents.dsl_spec import (
    MODULE_SIGNATURES, log2_env, numeric_tensor, operator_name, project_simplex, validate_dsl_source,
)

MAX_TENSOR = 262144
TOTAL = 4_194_304
OPERATORS = {
    ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide,
    ast.UAdd: np.positive, ast.USub: np.negative, ast.BitAnd: np.logical_and,
    ast.BitOr: np.logical_or, ast.Invert: np.logical_not, ast.Eq: np.equal,
    ast.NotEq: np.not_equal, ast.Lt: np.less, ast.LtE: np.less_equal,
    ast.Gt: np.greater, ast.GtE: np.greater_equal,
    "maximum": np.maximum, "minimum": np.minimum, "clip": np.clip, "where": np.where,
    "log2_env": log2_env, "project_simplex": project_simplex,
}


class RuleError(ValueError):
    def __init__(self, message, line=None):
        super().__init__(message)
        self.rule_line = line


class _Run:
    def __init__(self):
        self.remaining = TOTAL
        self.names = {}
        self.line = None

    def debit(self, shape):
        count = math.prod(shape)
        if len(shape) > 4 or max(shape, default=0) > MAX_TENSOR or count > MAX_TENSOR:
            raise ValueError("Tensor exceeds size limit")
        self.remaining -= max(1, count)
        if self.remaining < 0:
            raise ValueError("Evaluation exceeds element budget")

    def read(self, v, depth=0):
        if depth > 16:
            raise ValueError("Input records too deep")
        if type(v) is dict:
            self.debit(())
            return {k: self.read(x, depth + 1) for k, x in v.items()}
        if type(v) not in (bool, float, int, list):
            raise TypeError("Expected numeric data")
        a = numeric_tensor(v)
        self.debit(a.shape)
        return a

    def apply(self, op, args):
        if any(isinstance(v, dict) for v in args):
            raise TypeError("Select a named numeric field before arithmetic")
        shape = np.broadcast_shapes(*(np.shape(v) for v in args))
        self.debit(shape)
        flags = [np.asarray(v).dtype.kind == "b" for v in args]
        if op in (ast.BitAnd, ast.BitOr, ast.Invert):
            if not all(flags):
                raise TypeError("Expected a Boolean mask")
        elif op == "where":
            if not flags[0] or flags[1] != flags[2]:
                raise TypeError("Expected a Boolean mask and two branches of the same kind")
            if np.ndim(args[0]) not in (0, len(shape)):
                raise ValueError("Supply explicit singleton axes for a lower-rank mask")
        elif any(flags) and not (op in (ast.Eq, ast.NotEq) and all(flags)):
            raise TypeError("Arithmetic requires numeric inputs")
        if op == "clip" and np.any(np.greater(args[1], args[2])):
            raise ValueError("Reversed clip limits")
        out = OPERATORS[op](*args)
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite value")
        return out

    def expression(self, node):
        if isinstance(node, ast.Constant):
            return self.read(node.value)
        if isinstance(node, ast.Name):
            return self.names[node.id]
        if isinstance(node, ast.Dict):
            return {k.value: self.expression(v) for k, v in zip(node.keys, node.values, strict=True)}
        if isinstance(node, ast.Subscript):
            record = self.expression(node.value)
            if type(record) is not dict:
                raise TypeError("Only record fields may be indexed")
            return record[node.slice.value]
        if isinstance(node, ast.UnaryOp):
            return self.apply(type(node.op), [self.expression(node.operand)])
        if isinstance(node, ast.BinOp):
            return self.apply(type(node.op), [self.expression(node.left), self.expression(node.right)])
        if isinstance(node, ast.Compare):
            return self.apply(type(node.ops[0]), [self.expression(node.left), self.expression(node.comparators[0])])
        if isinstance(node, ast.Call):
            return self.apply(operator_name(node.func), [self.expression(a) for a in node.args])
        raise TypeError("Unknown expression")

    def export(self, value, depth=0):
        if depth > 16:
            raise ValueError("Result too deep")
        if type(value) is dict:
            self.debit(())
            return {k: self.export(v, depth + 1) for k, v in value.items()}
        self.debit(np.shape(value))
        return np.asarray(value).tolist()


def evaluate_rule(source: str, function: str, args: list):
    """Interpret exactly one §4.2 rule. Call sandbox.run_rule from the parent."""
    check = validate_dsl_source(source, strict=True)
    if not check.valid:
        raise RuleError(check.errors[0], check.rule_line)
    if function not in check.defined_functions or type(args) is not list:
        raise RuleError("Unknown rule or invalid arguments")
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == function)
    if len(args) != len(MODULE_SIGNATURES[function]):
        raise RuleError("Wrong argument count", fn.lineno)
    run = _Run()
    try:
        run.line = fn.lineno
        run.names = {k: run.read(v) for k, v in zip(MODULE_SIGNATURES[function], args, strict=True)}
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for stmt in fn.body:
                run.line = stmt.lineno
                if isinstance(stmt, ast.Return):
                    return run.export(run.expression(stmt.value))
                run.names[stmt.targets[0].id] = run.expression(stmt.value)
    except (ArithmeticError, KeyError, ValueError, TypeError, RecursionError) as exc:
        raise RuleError(f"{type(exc).__name__} at rule line {run.line}", run.line) from exc
    raise RuleError("Missing return", fn.lineno)
