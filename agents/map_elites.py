"""Quality-diversity archive for candidate rules.

The caller supplies fitness and measurements from a common evaluation protocol.
Latency is milliseconds per simulation step. Compression is one minus the byte
ratio between compressed and full authorized observations. Admission checks DSL
syntax only. It conveys no certification of execution, accuracy or Z3 contracts.
"""
from __future__ import annotations

from bisect import bisect_right
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from agents.dsl_spec import MODULE_SIGNATURES, validate_dsl_source
from agents.records import Strict, digest


# Fixed development thresholds, independent of the observed population.
NRMSE = (.05, .10, .20, .50)
LATENCY_MS = (.1, 1., 10.)
COMPRESSION = (.25, .50, .75)
CandidateID = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9-]*$")]
Cell = tuple[int, int, int]


def _bounds() -> dict[str, list[float]]:
    return dict(nrmse=list(NRMSE), latency_ms=list(LATENCY_MS), compression=list(COMPRESSION))


class Elite(Strict):
    """A measured §4.2 module set, including candidates retained only in the lineage."""
    candidate_id: CandidateID
    parent_ids: list[CandidateID] = Field(max_length=2)
    modules: dict[str, str]
    nrmse: float = Field(ge=0)
    latency_ms: float = Field(gt=0)
    compression: float = Field(ge=0, le=1)
    fitness: float
    phase: Literal["phase2_development"] = "phase2_development"

    @model_validator(mode="after")
    def check_candidate(self):
        if len(set(self.parent_ids)) != len(self.parent_ids) or self.candidate_id in self.parent_ids:
            raise ValueError("Parents must be distinct from one another and from their child")
        return self

    @field_validator("modules")
    @classmethod
    def check_modules(cls, modules: dict[str, str]) -> dict[str, str]:
        if modules.keys() != MODULE_SIGNATURES.keys():
            raise ValueError("Expected the four §4.2 rule modules")
        for name, source in modules.items():
            result = validate_dsl_source(source, strict=True)
            if not result.valid or result.defined_functions != (name,):
                raise ValueError(f"Expected one strict definition of {name}")
        # Parent selection and crossover must see the same order after JSON round trips.
        return {name: modules[name] for name in MODULE_SIGNATURES}

    @property
    def cell(self) -> Cell:
        """Zero-based indices. Exact threshold values belong to the bin on the right."""
        return (bisect_right(NRMSE, self.nrmse), bisect_right(LATENCY_MS, self.latency_ms),
                bisect_right(COMPRESSION, self.compression))


class _Decision(Strict):
    candidate: Elite
    admitted: bool
    incumbent_id: CandidateID | None


class _Snapshot(Strict):
    version: Literal["map-elites-phase2-v1"]
    bounds: dict[str, list[float]]
    history: list[_Decision]
    elite_ids: list[CandidateID]
    sha256: str


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate archive field")
    return obj


class MapElites:
    """Single-writer 5 × 4 × 4 grid. Preserve all evaluated candidates in offer order."""

    def __init__(self):
        self._cells: dict[Cell, Elite] = {}
        self._history: dict[str, _Decision] = {}

    def __len__(self) -> int:
        return len(self._cells)

    @property
    def lineage(self) -> tuple[Elite, ...]:
        return tuple(event.candidate.model_copy(deep=True) for event in self._history.values())

    @property
    def elites(self) -> tuple[Elite, ...]:
        return tuple(self._cells[c].model_copy(deep=True) for c in sorted(self._cells))

    def was_admitted(self, candidate_id: str) -> bool:
        """Return the original decision even if a later candidate displaced this one."""
        return self._history[candidate_id].admitted

    def offer(
        self, *, candidate_id: str, parent_ids: list[str], modules: dict[str, str],
        nrmse: float, latency_ms: float, compression: float, fitness: float,
    ) -> bool:
        candidate = Elite(candidate_id=candidate_id, parent_ids=parent_ids, modules=modules,
                          nrmse=nrmse, latency_ms=latency_ms, compression=compression, fitness=fitness)
        return self._record(candidate).admitted

    def _record(self, candidate: Elite) -> _Decision:
        if candidate.candidate_id in self._history:
            raise ValueError("Candidate ID already used")
        if any(parent not in self._history for parent in candidate.parent_ids):
            raise ValueError("Parents must have been evaluated before the child")
        current = self._cells.get(candidate.cell)
        # A tie keeps the first arrival. Only strict improvements change the grid.
        decision = _Decision(candidate=candidate, admitted=current is None or candidate.fitness > current.fitness,
                             incumbent_id=current.candidate_id if current is not None else None)
        self._history[candidate.candidate_id] = decision
        if decision.admitted:
            self._cells[candidate.cell] = decision.candidate
        return decision

    def sample(self, k: int, seed: int) -> list[Elite]:
        """Sample up to k distinct occupied cells uniformly with an isolated seeded RNG."""
        if type(k) is not int or type(seed) is not int or min(k, seed) < 0:
            raise ValueError("Expected nonnegative integer sample size and seed")
        cells = random.Random(seed).sample(sorted(self._cells), min(k, len(self)))
        return [self._cells[c].model_copy(deep=True) for c in cells]

    def _elite_ids(self) -> list[str]:
        return [self._cells[c].candidate_id for c in sorted(self._cells)]

    def save(self, path: str | Path) -> None:
        """Replace one complete JSON snapshot. The digest detects accidental corruption."""
        target = Path(path)
        data = dict(version="map-elites-phase2-v1", bounds=_bounds(), elite_ids=self._elite_ids(),
                    history=[d.model_dump(mode="json") for d in self._history.values()])
        data["sha256"] = digest(data)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = NamedTemporaryFile(dir=target.parent, delete=False)
        try:
            with temporary as out:
                raw = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False)
                out.write(raw.encode("utf-8") + b"\n")
                out.flush()
                os.fsync(out.fileno())
            os.replace(temporary.name, target)
        finally:
            Path(temporary.name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> MapElites:
        """Validate the version, descriptors, ancestry and all admission decisions by replay."""
        data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
        snapshot = _Snapshot.model_validate(data)
        # Hash the supplied fields before model defaults or numeric coercions can mask damage.
        data.pop("sha256")
        if snapshot.bounds != _bounds() or snapshot.sha256 != digest(data):
            raise ValueError("Archive thresholds or digest mismatch")
        archive = cls()
        for event in snapshot.history:
            if archive._record(event.candidate) != event:
                raise ValueError("Archive selection history mismatch")
        if archive._elite_ids() != snapshot.elite_ids:
            raise ValueError("Archived elite IDs disagree with replay")
        return archive
