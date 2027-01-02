"""Finite, deterministic response heads for offline three-slot receipt diagnosis.

Each action family has one fixed target and a scalar setting. Synthesize a
piecewise-constant rule from the measured triplets at those settings. The
runtime consumes only the public catalog. No labels, scenario, simulator,
seed, calibration row or imputed outcomes enter its instruction set.

The certificate covers the 12 public settings and three slots. It checks
agreement with calibration and equivalence across hidden calibration rows.
It makes no claim about a full transition model, the origin of receipts,
intermediate settings, or unobserved outcomes.
"""
from __future__ import annotations

from bisect import bisect_right
from time import monotonic
from typing import Annotated, Literal

from pydantic import Field, model_validator
import z3

from agents.agent4_causal_prober import Action
from agents.receipt_models import ReceiptModel
from agents.records import Strict, digest

_SHA = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_Triplet = Annotated[str, Field(pattern=r"^[01]{3}$", min_length=3, max_length=3)]
_Family = Literal["alt_delta_m", "slice_quota_boost", "freq_hop_band", "direct_path"]


def _catalog(rows):
    if type(rows) is not list or len(rows) != 12 or any(type(a) is not dict for a in rows):
        raise ValueError("Expected a 12-entry public catalog")
    actions = sorted((Action.model_validate(a) for a in rows), key=lambda a: a.probe_id)
    if [a.probe_id for a in actions] != [f"probe_{i:02d}" for i in range(1, 13)]:
        raise ValueError("Public column IDs must be unique and contiguous")
    grouped = {}
    for a in actions:
        grouped.setdefault(a.intervention_type, []).append(a)
    if len(grouped) != 4:
        raise ValueError("Expected all four public operation families")
    for group in grouped.values():
        if (len({(a.target_node_id, a.target_flow_id, a.target_subnet_id) for a in group}) != 1
                or len({a.value for a in group}) != len(group)):
            raise ValueError("Each family requires one fixed target and distinct settings")
    return actions, digest([a.model_dump() for a in actions])


class SegmentRule(Strict):
    family: _Family
    lower: tuple[float, ...] = Field(min_length=1, max_length=12)
    outputs: tuple[_Triplet, ...] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def canonical(self):
        if (len(self.lower) != len(self.outputs)
                or any(a >= b for a, b in zip(self.lower, self.lower[1:]))
                or any(a == b for a, b in zip(self.outputs, self.outputs[1:]))):
            raise ValueError("Expected strictly ordered, nonredundant segments")
        return self


class BranchProgram(Strict):
    catalog_sha256: _SHA
    rules: tuple[SegmentRule, ...] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def canonical(self):
        families = [r.family for r in self.rules]
        if families != sorted(set(families)):
            raise ValueError("Missing or duplicate family")
        return self

    def run(self, catalog: list[dict]) -> tuple[str, ...]:
        """Roll out slots 1, 2 and 3 from a common reset for each public action."""
        actions, tag = _catalog(catalog)
        program = BranchProgram.model_validate(self)
        if tag != program.catalog_sha256:
            raise ValueError("Unrecognized catalog")
        rules = {r.family: r for r in program.rules}
        paths = []
        for a in actions:
            rule = rules[a.intervention_type]
            j = bisect_right(rule.lower, a.value) - 1
            if j < 0:
                raise ValueError("Undefined setting")
            paths.append("".join(rule.outputs[j][slot] for slot in range(3)))
        return tuple(paths)


class BranchCertificate(Strict):
    kind: Literal["finite_receipt_head"] = "finite_receipt_head"
    calibration_sha256: _SHA
    program_sha256: _SHA
    forecast_sha256: _SHA
    measured_cells: Literal[120] = 120
    checked_slots: Literal[36] = 36
    segment_count: int = Field(ge=4, le=12)
    solver_calls: Literal[4] = 4
    z3_version: str
    passed: Literal[True] = True


def _synthesize(model, catalog):
    model = ReceiptModel.model_validate(model)
    actions, tag = _catalog(catalog)
    families = {}
    for j, a in enumerate(actions):
        measured = {row[j] for row, missing in zip(model.paths, model.missing_by_row, strict=True)
                    if j not in missing}
        if len(measured) != 1:
            raise ValueError("A deterministic head cannot fit conflicting measured triplets")
        families.setdefault(a.intervention_type, []).append((a.value, measured.pop()))
    rules = []
    for family, group in sorted(families.items()):
        # Each adjacent change requires at least one cut. Place it at the
        # first measured value of the new run, never extrapolate off-catalog.
        lower, outputs = [], []
        for x, bits in sorted(group):
            if not outputs or outputs[-1] != bits:
                lower.append(x)
                outputs.append(bits)
        rules.append(SegmentRule(family=family, lower=tuple(lower), outputs=tuple(outputs)))
    return model, actions, BranchProgram(catalog_sha256=tag, rules=tuple(rules))


def _number(x):
    # Match the ordering used by binary64 bisect, including close settings.
    return z3.Q(*x.as_integer_ratio())


def _prove(model, actions, program, paths):
    """Independent symbolic lowering of the threshold rules on the finite domain.

    Calibration row is private. The rules have no row operand, so independence
    is structural. The paired obligation additionally checks that the measured
    data themselves admit this abstraction on overlaps between distinct rows.
    """
    deadline = monotonic() + 2.
    family, slot, row = z3.Ints("family slot row")
    value = z3.Real("value")
    other = z3.Int("other_row")

    def solve(formula, expected):
        remaining_ms = int((deadline - monotonic()) * 1000)
        if remaining_ms < 1:
            raise ValueError("Receipt proof timed out")
        solver = z3.Solver()
        solver.set(timeout=remaining_ms)
        solver.add(formula)
        if solver.check() != expected or monotonic() > deadline:
            raise ValueError("Inconclusive or failed receipt proof")

    def bit(triplet):
        return z3.If(slot == 0, int(triplet[0]), z3.If(slot == 1, int(triplet[1]), int(triplet[2])))

    symbolic = z3.IntVal(-1)
    numbers = {}
    for k, rule in enumerate(program.rules):
        numbers[rule.family] = k
        for lower, bits in zip(rule.lower, rule.outputs, strict=True):
            symbolic = z3.If(z3.And(family == k, value >= _number(lower)), bit(bits), symbolic)
    public, mismatches, measurements = [], [], []
    for j, (action, result) in enumerate(zip(actions, paths, strict=True)):
        selected = z3.And(family == numbers[action.intervention_type], value == _number(action.value))
        public.append(selected)
        mismatches.append(z3.And(selected, symbolic != bit(result)))
        groups = {}
        for r, missing in enumerate(model.missing_by_row):
            if j not in missing:
                groups.setdefault(model.paths[r][j], []).append(r)
        for bits, rows in groups.items():
            measurements.append((z3.And(selected, z3.Or(*(row == r for r in rows))), bit(bits)))

    domain = z3.And(slot >= 0, slot < 3, z3.Or(*public))
    measured = z3.IntVal(-1)
    for guard, outcome in measurements:
        measured = z3.If(guard, outcome, measured)
    paired = z3.substitute(measured, (row, other))
    overlap = z3.And(domain, row != other, measured >= 0, paired >= 0)
    solve(overlap, z3.sat)
    solve(z3.And(domain, z3.Or(symbolic < 0, symbolic > 1, *mismatches)), z3.unsat)
    solve(z3.And(domain, measured >= 0, symbolic != measured), z3.unsat)
    solve(z3.And(overlap, measured != paired), z3.unsat)


def _certify(model, actions, catalog, program):
    paths = program.run(catalog)
    _prove(model, actions, program, paths)
    cert = BranchCertificate(calibration_sha256=digest(model.model_dump()),
                             program_sha256=digest(program.model_dump()), forecast_sha256=digest(paths),
                             segment_count=sum(len(r.lower) for r in program.rules),
                             z3_version=z3.get_version_string())
    return paths, cert


def verify_program(model: ReceiptModel, catalog: list[dict], program: BranchProgram) -> BranchCertificate:
    """Reconstruct canonical rules from measured cells and repeat every proof."""
    model, actions, expected = _synthesize(model, catalog)
    if BranchProgram.model_validate(program) != expected:
        raise ValueError("Program differs from the canonical measured fit")
    return _certify(model, actions, catalog, expected)[1]


def compile_model(model: ReceiptModel, catalog: list[dict]) -> tuple[BranchProgram, ReceiptModel, BranchCertificate]:
    """Fit, prove and execute one anonymous deterministic response head.

    Repeat its generated row for the legacy empirical-kernel interface. The
    repeated rows are identical predictions, never additional observations.
    """
    model, actions, program = _synthesize(model, catalog)
    paths, certificate = _certify(model, actions, catalog, program)
    generated = ReceiptModel(candidate_id=model.candidate_id, history_rates=model.history_rates,
                             paths=(paths,)*12, missing_by_row=model.missing_by_row,
                             cv_loss=model.cv_loss, disputed_columns=model.disputed_columns)
    return program, generated, certificate
