"""Reduced 50-step development score on the frozen synthetic A cases.

Every column represents one flow. Sources and stages therefore receive weight
in proportion to the flows referring to them. No future state enters a rollout.
The mask check covers zeroed slots in this trace only. It cannot establish C4
or rule out dependence of an authorized value on a hidden input.
"""
from __future__ import annotations

import math
from typing import Annotated

import numpy as np
from pydantic import Field

from agents import sandbox
from agents.records import Strict, digest
from agents.rollout import STEPS
from truth_bench import AeroNetTruthEnv, build_all_scenarios


_A_INPUTS = frozenset(digest(c) for c in build_all_scenarios() if c["group"] == "A")
_LAYERS = {"z": "physics", "r": "comm", "p": "mission", "o": "perceptor"}
_FUNCTIONS = {"step_physics": "physics", "step_comm": "comm",
              "step_mission": "mission", "filter_observation": "perceptor"}
# Fixed across cases: altitude span, highest nominal arrival at load factor
# one (4.5 + 3.0 Mbps), and full stage progress. Queue release may exceed 7.5.
Z_SCALE_M = 6500. - 150.
RATE_SCALE_MBPS = 7.5
PROGRESS_SCALE = 1.
Nonnegative = Annotated[float, Field(ge=0)]


class EvaluationError(ValueError):
    def __init__(self, message: str, layer: str = "unknown"):
        super().__init__(message)
        self.layer = layer


class Score(Strict):
    z_nrmse: Nonnegative
    r_nrmse: Nonnegative
    p_nrmse: Nonnegative
    o_nrmse: Nonnegative
    nrmse: Nonnegative
    latency_ms: float = Field(gt=0)
    compression: float = Field(ge=0, le=1)
    fitness: float = Field(ge=0, le=1)
    encoded_bytes: int = Field(gt=0)
    dense_bytes: int = Field(gt=0)


def encode_receipt(values: np.ndarray) -> bytes:
    """Encode one authorized vector. Both endpoints already know its width and flow order.

    Tag 0 precedes little-endian doubles. Tag 1 adds a little-endian occupancy
    bitmap followed by the selected doubles. Preserve negative zero bitwise.
    """
    data = np.asarray(values, dtype="<f8")
    if data.ndim != 1 or not data.size or not np.isfinite(data).all():
        raise ValueError("Expected one finite nonempty receipt vector")
    present = data.view("<u8") != 0
    bitmap = np.packbits(present, bitorder="little").tobytes()
    sparse = bitmap + data[present].tobytes()
    return b"\x01" + sparse if len(sparse) < data.nbytes else b"\x00" + data.tobytes()


def _trace(rows, key, width):
    if (type(rows) is not list or len(rows) != STEPS
            or any(type(row) is not list or len(row) != width for row in rows)):
        raise EvaluationError(f"Expected {key} as a numeric [{STEPS},{width}] trace", _LAYERS[key])
    if any(type(x) is not float and not (type(x) is int and abs(x) <= 2**53)
           for row in rows for x in row):
        raise EvaluationError(f"Invalid numeric type in {key}", _LAYERS[key])
    values = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(values).all():
        raise EvaluationError(f"Nonfinite {key} prediction", _LAYERS[key])
    return values


def _nrmse(predicted: np.ndarray, target: np.ndarray, scale: float) -> float:
    # Scale before squaring to handle large finite predictions without clipping.
    delta = predicted - target
    peak = float(np.abs(delta).max())
    return 0. if peak == 0. else (peak / scale) * math.sqrt(float(np.mean((delta / peak)**2)))


class Phase2Evaluator:
    def __init__(self, cfg: dict, seed: int = 42):
        if type(seed) is not int or seed < 0:
            raise EvaluationError("Expected a nonnegative integer seed")
        if type(cfg) is not dict or digest(cfg) not in _A_INPUTS:
            raise EvaluationError("Expected an unmodified primary Group A scenario")
        env = AeroNetTruthEnv(cfg)
        start = env.reset(seed=seed)
        self._bounds = env.alt_bounds_m
        src = np.array([f.src_node for f in env.flows])
        stage = (np.array([f.subnet_id for f in env.flows]), np.array([f.stage_idx for f in env.flows]))
        self._mask = src == 0
        if not self._mask.any() or self._mask.all():
            raise EvaluationError("Expected both authorized and hidden flows")
        self._initial = {
            "z": start.pos[src, 2].tolist(), "dz": (start.vel[src, 2] * env.dt_s).tolist(),
            "r": start.flow_rate_mbps.tolist(), "d": [f.arrival_rate_mbps for f in env.flows],
            "p": start.dag_progress[stage].tolist(), "threshold": [f.min_rate_mbps for f in env.flows],
            "mask": self._mask.tolist(),
        }
        self._truth = {key: np.empty((STEPS, len(src))) for key in _LAYERS}
        for t in range(STEPS):
            state, metrics = env.step()
            if state.step_t != t + 1 or metrics.cvr_violations:
                raise EvaluationError("Invalid reference transition")
            self._truth["z"][t] = state.pos[src, 2]
            self._truth["r"][t] = state.flow_rate_mbps
            self._truth["p"][t] = state.dag_progress[stage]
            self._truth["o"][t] = np.where(self._mask, state.flow_rate_mbps, 0.)

    @property
    def initial(self) -> dict[str, list]:
        """Detached reset-time values and constants. Reuse exactly these inputs for every candidate."""
        return {k: v.copy() for k, v in self._initial.items()}

    def evaluate(self, modules: dict[str, str]) -> Score:
        try:
            result = sandbox.run_rollout(modules, self.initial)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            raise EvaluationError("Rollout request failed") from exc
        if not isinstance(result, sandbox.RuleResult) or type(result.ok) is not bool:
            raise EvaluationError("Invalid worker response")
        if not result.ok:
            error = result.error
            layer = _FUNCTIONS.get(error.function, "unknown") if error else "unknown"
            raise EvaluationError(error.message if error else "Worker failed", layer)
        value = result.value
        if result.error is not None or type(value) is not dict or value.keys() != {*_LAYERS, "elapsed_ms"}:
            raise EvaluationError("Invalid rollout fields")
        elapsed = value["elapsed_ms"]
        if type(elapsed) is not float or not 0. < elapsed / STEPS < math.inf:
            raise EvaluationError("Expected positive finite elapsed milliseconds")
        traces = {k: _trace(value[k], k, len(self._mask)) for k in _LAYERS}
        low, high = self._bounds
        if traces["z"].min() < low or traces["z"].max() > high:
            raise EvaluationError("Source height outside the altitude bounds", "physics")
        if traces["r"].min() < 0:
            raise EvaluationError("Negative flow rate", "comm")
        if traces["p"].min() < 0 or traces["p"].max() > 1:
            raise EvaluationError("Stage progress outside [0, 1]", "mission")
        if traces["o"].min() < 0 or (traces["o"][:, ~self._mask] != 0.).any():
            raise EvaluationError("Negative receipt or nonzero hidden slot", "perceptor")

        observed = traces["o"][:, self._mask]
        z = _nrmse(traces["z"], self._truth["z"], Z_SCALE_M)
        r = _nrmse(traces["r"], self._truth["r"], RATE_SCALE_MBPS)
        p = _nrmse(traces["p"], self._truth["p"], PROGRESS_SCALE)
        o = _nrmse(observed, self._truth["o"][:, self._mask], RATE_SCALE_MBPS)
        encoded = sum(len(encode_receipt(row)) for row in observed)
        dense = STEPS * (1 + observed.shape[1] * 8)
        # Equal weight per target. Latency and compression are separate archive axes.
        return Score(z_nrmse=z, r_nrmse=r, p_nrmse=p, o_nrmse=o, nrmse=(z + r + p) / 3,
                     latency_ms=elapsed / STEPS, compression=1. - encoded / dense,
                     fitness=math.exp(-(z + r + p + o) / 4), encoded_bytes=encoded, dense_bytes=dense)
