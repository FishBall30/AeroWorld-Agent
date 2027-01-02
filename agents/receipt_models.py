"""Anonymous empirical predictors for the 12 by 12 receipt panel.

Rows preserve which three-slot outcomes came from the same calibration
episode. Filling two missing cells per column is a modeling assumption.
Only measured cells contribute to the leave-one-out score.
"""
from __future__ import annotations

from collections import Counter
from typing import Annotated

from pydantic import Field, model_validator

from agents.records import Strict


_N = 12
_RATE = Annotated[float, Field(ge=0., le=1.)]
_PathRow = Annotated[tuple[str, ...], Field(min_length=_N, max_length=_N)]


def _bits(raw: str, width: int) -> str:
    if type(raw) is not str or len(raw) != width or any(x not in "01" for x in raw):
        raise ValueError("Expected a fixed-width binary receipt")
    return raw


def majority(raw: str) -> int:
    """One service success bit for a branch, with at least two successes in three slots."""
    return int(_bits(raw, 3).count("1") >= 2)


def _complete(rows, missing):
    """Return completed paths and exact integer counts for validation and Brier scoring."""
    paths = [list(row) for row in rows]
    squared_numerators = disputed = 0
    for j in range(_N):
        observed = [row[j] for row, holes in zip(rows, missing, strict=True) if j not in holes]
        if len(observed) != 10:
            raise ValueError("Expected ten measured branches per column")
        votes = [majority(raw) for raw in observed]
        positives = sum(votes)
        if positives == 5:
            raise ValueError("Tied majority classes cannot be imputed")
        disputed += int(0 < positives < 10)
        # The held-out binary outcome v has predicted probability (positives-v)/9.
        squared_numerators += sum((positives - 10 * v)**2 for v in votes)
        counts = Counter(raw for raw, v in zip(observed, votes, strict=True) if v == int(positives > 5))
        mode = min(counts, key=lambda raw: (-counts[raw], raw))
        for i, holes in enumerate(missing):
            if j in holes:
                paths[i][j] = mode
    loss = squared_numerators / (_N * 10 * 9**2)
    return tuple(map(tuple, paths)), loss, disputed


class ReceiptModel(Strict):
    """One frozen anonymous predictor. Column and missing-cell indices are zero based."""
    candidate_id: str = Field(pattern=r"^hyp-[0-9a-f]{16}$", min_length=20, max_length=20)
    history_rates: tuple[_RATE, _RATE, _RATE, _RATE]
    paths: tuple[_PathRow, ...] = Field(min_length=_N, max_length=_N)
    missing_by_row: tuple[tuple[int, int], ...] = Field(min_length=_N, max_length=_N)
    cv_loss: _RATE
    disputed_columns: int = Field(ge=0, le=_N)

    @model_validator(mode="after")
    def _check(self):
        if any(not 0 <= a < b < _N for a, b in self.missing_by_row):
            raise ValueError("Expected two distinct ordered omission indices per row")
        if any(p != round(p * _N) / _N for p in self.history_rates):
            raise ValueError("History rates must be empirical frequencies over twelve rows")
        if _complete(self.paths, self.missing_by_row) != (self.paths, self.cv_loss, self.disputed_columns):
            raise ValueError("Inconsistent imputation or calibration scores")
        return self

    def history_error(self, history: str) -> float:
        observed = _bits(history, 4)
        return sum((int(x) - p)**2 for x, p in zip(observed, self.history_rates, strict=True)) / 4.

    def codes(self) -> tuple[str, ...]:
        return tuple("".join(str(majority(raw)) for raw in row) for row in self.paths)


def fit(candidate_id: str, histories: list[str], responses: list[list[str | None]]) -> ReceiptModel:
    """Fit from anonymous observations only. Preserve the caller's episode and action order."""
    if (type(histories) is not list or len(histories) != _N
            or type(responses) is not list or len(responses) != _N
            or any(type(row) is not list or len(row) != _N for row in responses)):
        raise ValueError("Expected twelve histories and twelve aligned rows of twelve branches")
    for history in histories:
        _bits(history, 4)
    rates = tuple(sum(int(h[t]) for h in histories) / _N for t in range(4))
    missing = tuple(tuple(j for j, raw in enumerate(row) if raw is None) for row in responses)
    if any(len(indices) != 2 for indices in missing):
        raise ValueError("Expected exactly two unmeasured branches per row")
    paths, loss, disputed = _complete(responses, missing)
    return ReceiptModel(candidate_id=candidate_id, history_rates=rates, paths=paths,
                        missing_by_row=missing, cv_loss=loss, disputed_columns=disputed)
