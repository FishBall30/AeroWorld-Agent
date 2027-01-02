"""Bounded fast correction for a single synthetic service stream.

The caller owns the clock and supplies only revealed, ordered rows from
the same symbolic version. All four features and targets use the same
public rate scale. The wider world-state guard remains a caller obligation.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from time import perf_counter

import torch
from torch import nn


Row = tuple[float, float, float, float]
_LIMIT = .15
_WINDOW = 32
_STEPS = 5


@dataclass(frozen=True)
class FitResult:
    """Unweighted in-window MSE after projection and synchronized wall time."""
    mse_after: float
    elapsed_ms: float


def _unit(value: object) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Expected a finite normalized scalar in [0,1]")
    return float(value)


def _rows(features: Sequence[Row], *, training: bool) -> tuple[Row, ...]:
    if not isinstance(features, Sequence) or not (
            len(features) == _WINDOW if training else 1 <= len(features) <= 15):
        raise ValueError("Expected 32 rows to fit or 1 to 15 rows to predict")
    checked = []
    for row in features:
        if not isinstance(row, Sequence) or len(row) != 4:
            raise ValueError("Expected (previous rate, demand, capacity, symbolic rate)")
        previous, demand, capacity, symbolic = row
        checked.append((_unit(previous), _unit(demand), _unit(capacity), _unit(symbolic)))
    return tuple(checked)


class FastResidualHead(nn.Module):
    """Map a float32 batch of normalized service rows to scalar corrections."""

    def __init__(self, seed: int = 42):
        super().__init__()
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Expected a nonnegative 63-bit seed")
        # Construct without consuming the host's global RNG or seeding CUDA.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.layers = nn.Sequential(
            nn.Linear(4, 1024, device="meta", dtype=torch.float32), nn.Tanh(),
            nn.Linear(1024, 1024, device="meta", dtype=torch.float32), nn.Tanh(),
            nn.Linear(1024, 1, device="meta", dtype=torch.float32),
        ).to_empty(device="cpu")
        for layer in (self.layers[0], self.layers[2]):
            bound = 1 / math.sqrt(layer.in_features)
            nn.init.uniform_(layer.weight, -bound, bound, generator=generator)
            nn.init.uniform_(layer.bias, -bound, bound, generator=generator)
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        return _LIMIT * torch.tanh(self.layers(rows).squeeze(-1) / 4.)


class FastCalibrator:
    """One single-owner AdamW stream. Keep optimizer moments until reset."""

    def __init__(self, device: str = "cpu", seed: int = 42):
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Expected a CPU or CUDA device")
        self._seed = seed
        weights = [2. ** ((i - _WINDOW + 1) / 2.) for i in range(_WINDOW)]
        self._weights = self._tensor([w / sum(weights) for w in weights])
        self.reset()

    def _tensor(self, data) -> torch.Tensor:
        return torch.tensor(data, dtype=torch.float32, device=self.device)

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self._head.parameters() if p.requires_grad)

    def reset(self) -> None:
        """Drop both learned corrections and optimizer state at a rule switch."""
        self._head = FastResidualHead(seed=self._seed).to(self.device)
        self._optimizer = torch.optim.AdamW(
            self._head.parameters(), lr=.001, weight_decay=.01, fused=self.device.type == "cuda")

    def warmup(self) -> None:
        """Exercise initialization, inference and AdamW on a disposable model."""
        trial = FastCalibrator(device=str(self.device), seed=self._seed)
        row = (.8, .8, 1., .8)
        trial.predict([row])
        trial.predict([row] * 15)
        for _ in range(3):
            trial.fit_window([row] * _WINDOW, [.7] * _WINDOW)

    @torch.no_grad()
    def _project(self, rows: tuple[Row, ...], x: torch.Tensor) -> tuple[float, ...]:
        # Apply the scalar feasibility constraints at the caller's precision.
        result = []
        for (_, demand, cap, base), delta in zip(rows, self._head(x).tolist(), strict=True):
            if not math.isfinite(delta):
                raise ArithmeticError("Nonfinite fast residual")
            corrected = base + max(-_LIMIT, min(delta, _LIMIT))
            result.append(min(demand, cap, max(0., corrected)))
        return tuple(result)

    def predict(self, features: Sequence[Row]) -> tuple[float, ...]:
        """Return projected normalized rates for the next 1 to 15 slots."""
        rows = _rows(features, training=False)
        return self._project(rows, self._tensor(rows))

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def fit_window(self, features: Sequence[Row], targets: Sequence[float]) -> FitResult:
        """Fit five steps on the last 32 revealed rows, oldest first.

        Train on residuals before projection to preserve the gradient when
        the symbolic rate already hits a resource limit. Weight half-life
        is two slots. Time includes validation, transfers and rescoring.
        """
        self._sync()
        start = perf_counter()
        rows = _rows(features, training=True)
        if not isinstance(targets, Sequence) or len(targets) != _WINDOW:
            raise ValueError("Expected 32 revealed targets")
        actual = tuple(map(_unit, targets))
        x = self._tensor(rows)
        residual = self._tensor(actual) - x[:, 3]
        for _ in range(_STEPS):
            self._optimizer.zero_grad(set_to_none=True)
            loss = ((self._head(x) - residual).square() * self._weights).sum()
            loss.backward()
            self._optimizer.step()
        fitted = self._project(rows, x)
        mse = sum((p-y)**2 for p, y in zip(fitted, actual, strict=True)) / _WINDOW
        self._sync()
        return FitResult(mse_after=mse, elapsed_ms=1_000 * (perf_counter() - start))
