"""Offline branch-program synthesis from anonymous calibration observations."""
from dataclasses import asdict

import pytest
import z3

from agents import branch_program as bp
from agents.receipt_models import fit
from eval_suite.receipts import CATALOG

ACTIONS = [asdict(a) for a in CATALOG]


def _observed(a):
    # Deliberately non-monotone and different in each slot.
    if a["intervention_type"] != "alt_delta_m":
        return "011"
    x = a["value"]
    return "".join(str(int(b)) for b in (x < 500, x == 500, x >= 250))


def _calibration(fn=_observed, order=range(12), histories=None, change=None):
    rows = [[None if j in (i, (i+1) % 12) else fn(a) for j, a in enumerate(ACTIONS)]
            for i in range(12)]
    if change:
        change(rows)
    return fit("hyp-2eeaebe23df69403", histories or ["0101"]*12, [rows[i] for i in order])


def test_offline_public_catalog_only():
    model = _calibration()
    program, generated, cert = bp.compile_model(model, ACTIONS)
    assert program.run(ACTIONS) == tuple(map(_observed, ACTIONS))
    assert generated == model and generated is not model
    assert bp.verify_program(model, ACTIONS, program) == cert
    assert bp.BranchProgram.model_validate_json(program.model_dump_json()) == program
    assert bp.BranchCertificate.model_validate_json(cert.model_dump_json()) == cert
    assert cert.measured_cells == 120 and cert.checked_slots == 36
    # 100, 101, 011, 001, 001 form four runs plus three constant families.
    assert cert.segment_count == 7
    assert cert.passed and cert.solver_calls >= 2
    assert "paths" not in program.model_dump_json()


@pytest.mark.parametrize("bits", [format(i, "03b") for i in range(8)])
def test_uniform_responses_require_one_segment_per_family(bits):
    program, generated, cert = bp.compile_model(_calibration(lambda _: bits), ACTIONS)
    assert cert.segment_count == 4
    assert program.run(ACTIONS) == (bits,)*12
    assert generated.codes()[0] == str(int(bits.count("1") >= 2))*12


def test_column_order_is_explicit_and_row_order_is_not_a_predictor():
    m = _calibration()
    p, _, c = bp.compile_model(m, ACTIONS)
    assert bp.compile_model(m, ACTIONS[::-1]) == (p, m, c)
    assert p.run(ACTIONS[4:]+ACTIONS[:4]) == p.run(ACTIONS)
    moved = _calibration(order=reversed(range(12)))
    other, _, c1 = bp.compile_model(moved, ACTIONS)
    assert other == p
    assert c1.calibration_sha256 != c.calibration_sha256


def test_renaming_does_not_change_program():
    m = _calibration()
    renamed = m.model_copy(update={"candidate_id": "hyp-1111111111111111"})
    p, _, c = bp.compile_model(m, ACTIONS)
    q, output, d = bp.compile_model(renamed, ACTIONS)
    assert q == p
    assert output.candidate_id == renamed.candidate_id
    assert c.program_sha256 == d.program_sha256
    assert c.calibration_sha256 != d.calibration_sha256


@pytest.mark.parametrize("different", ["001", "111"])
def test_conflicting_repeated_triplets_rejected_even_if_majority_agrees(different):
    m = _calibration(lambda _: "000", change=lambda rows: rows[3].__setitem__(0, different))
    with pytest.raises(ValueError):
        bp.compile_model(m, ACTIONS)


@pytest.mark.parametrize("change", [
    lambda rows: rows.pop(),
    lambda rows: rows.append(ACTIONS[0]),
    lambda rows: rows[0].update(probe_id="probe_11"),
    lambda rows: rows[0].update(probe_id="probe_00"),
    lambda rows: rows[0].update(value=ACTIONS[4]["value"]),
    lambda rows: rows[0].update(target_node_id=7),
    lambda rows: rows[0].update(value=float("nan")),
    lambda rows: rows[0].update(value=True),
    lambda rows: rows[0].update(unknown_field=1),
])
def test_public_input_rejected(change):
    actions = [dict(a) for a in ACTIONS]
    change(actions)
    with pytest.raises(ValueError):
        bp.compile_model(_calibration(), actions)


def test_program_reuse_rejected_for_another_catalog():
    program, _, _ = bp.compile_model(_calibration(), ACTIONS)
    altered = [dict(a) for a in ACTIONS]
    altered[0]["value"] += .01
    with pytest.raises(ValueError):
        program.run(altered)


def test_different_program_cannot_be_substituted():
    p, _, _ = bp.compile_model(_calibration(lambda _: "011"), ACTIONS)
    with pytest.raises(ValueError):
        bp.verify_program(_calibration(), ACTIONS, p)


def test_solver_unknown_rejected(monkeypatch):
    monkeypatch.setattr(z3.Solver, "check", lambda *_: z3.unknown)
    with pytest.raises(ValueError):
        bp.compile_model(_calibration(), ACTIONS)


def test_runtime_disagreement_rejected(monkeypatch):
    monkeypatch.setattr(bp.BranchProgram, "run", lambda *_: ("000",)*12)
    with pytest.raises(ValueError):
        bp.compile_model(_calibration(), ACTIONS)


def test_invalid_model_copy_rejected():
    bad = _calibration().model_copy(update={"disputed_columns": 5})
    with pytest.raises(ValueError):
        bp.compile_model(bad, ACTIONS)


def test_history_frequencies_not_forced_to_deterministic():
    m = _calibration(histories=["0011", "1010"]*6)
    _, generated, _ = bp.compile_model(m, ACTIONS)
    assert generated.history_rates == (.5, 0., 1., .5)


def test_adjacent_binary64_settings_remain_distinguishable():
    import math

    actions = [dict(a) for a in ACTIONS]
    actions[4]["value"] = math.nextafter(actions[5]["value"], -math.inf)
    p, _, _ = bp.compile_model(_calibration(), actions)
    assert p.run(actions)[4:6] == ("100", "101")


def test_invalid_filled_cell_is_not_a_training_example():
    m = _calibration()
    paths = [list(row) for row in m.paths]
    paths[0][0] = "111"
    with pytest.raises(ValueError):
        bp.compile_model(m.model_copy(update={"paths": tuple(map(tuple, paths))}), ACTIONS)


@pytest.mark.parametrize("key", ["lower", "outputs"])
def test_altered_program_structure_is_rejected(key):
    m = _calibration()
    p, _, _ = bp.compile_model(m, ACTIONS)
    bad = p.rules[0].model_copy(update={key: ()})
    with pytest.raises(ValueError):
        bp.verify_program(m, ACTIONS, p.model_copy(update={"rules": (bad, *p.rules[1:])}))
