"""Closed-loop numeric rollout for the isolated rule worker."""
from __future__ import annotations

import math
import time


STEPS = 50
_FIELDS = {"z", "dz", "r", "d", "p", "threshold", "mask"}
_TRACES = ("z", "r", "p", "o")


def _number(value):
    return ((type(value) is int and abs(value) <= 2**53)
            or (type(value) is float and math.isfinite(value)))


def _vector(value, width):
    return type(value) is list and len(value) == width and all(map(_number, value))


def check_initial(initial: dict) -> int:
    if type(initial) is not dict or initial.keys() != _FIELDS:
        raise ValueError("Expected exactly z, dz, r, d, p, threshold and mask")
    mask = initial["mask"]
    if type(mask) is not list or not mask or any(type(x) is not bool for x in mask):
        raise ValueError("Expected a nonempty Boolean mask")
    width = len(mask)
    if not all(_vector(initial[k], width) for k in _FIELDS - {"mask"}):
        raise ValueError("Expected equally sized, finite numeric vectors")
    return width


def check_result(value: dict, width: int) -> None:
    if type(value) is not dict or value.keys() != {*_TRACES, "elapsed_ms"}:
        raise ValueError("Invalid rollout fields")
    elapsed = value["elapsed_ms"]
    if type(elapsed) is not float or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid worker elapsed time")
    for key in _TRACES:
        rows = value[key]
        if type(rows) is not list or len(rows) != STEPS or not all(_vector(r, width) for r in rows):
            raise ValueError(f"Invalid shape or values for rollout {key}")


def _evaluate_rollout(modules: dict[str, str], initial: dict, width: int) -> dict:
    """Worker only. The timer includes all 200 interpreted calls and output checks."""
    from agents.dsl_spec import validate_dsl_source
    from agents.interpreter import RuleError, evaluate_rule

    for name, source in modules.items():
        check = validate_dsl_source(source, strict=True)
        if not check.valid or check.defined_functions != (name,):
            message = check.errors[0] if check.errors else "Expected one matching rule per module"
            error = RuleError(message, check.rule_line)
            error.rule_function = name
            raise error

    def apply(name, *args):
        try:
            result = evaluate_rule(modules[name], name, list(args))
            if _number(result):
                return [result] * width
            if not _vector(result, width):
                raise RuleError("Expected a numeric scalar or a vector matching the rollout width")
            return result
        except RuleError as error:
            error.rule_function = name
            raise

    z, r, p = initial["z"], initial["r"], initial["p"]
    dz, d, threshold = {"dz": initial["dz"]}, {"d": initial["d"]}, {"threshold": initial["threshold"]}
    traces = {key: [] for key in _TRACES}
    start = time.perf_counter()
    for _ in range(STEPS):
        z = apply("step_physics", {"z": z}, dz, {})
        r = apply("step_comm", {"z": z}, {"r": r}, d, {})
        p = apply("step_mission", {"r": r}, {"p": p}, threshold)
        o = apply("filter_observation", {"r": r}, 0, initial["mask"], {})
        for key, row in zip(_TRACES, (z, r, p, o), strict=True):
            traces[key].append(row)
    return {**traces, "elapsed_ms": (time.perf_counter() - start) * 1000.}
