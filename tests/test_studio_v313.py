"""Local desktop invariants also exercised on the standalone source checkout."""
import ast
from pathlib import Path

import pytest

from agents.verification_examples import examples
from desktop_app import engine_rules as rules
from desktop_app.experiments import Arena
from desktop_app.engine_worker import _interpreter


@pytest.mark.parametrize("fault", ["", *rules._FAULTS])
def test_editor_width_and_semantics(fault):
    reference = examples()["control"]
    if fault:
        name, old, new = rules._FAULTS[fault]
        reference[name] = reference[name].replace(old, new)
    text = rules.program(fault)
    assert max(map(len, text.splitlines())) <= 76
    assert ast.dump(ast.parse(text)) == ast.dump(ast.parse(rules._join(reference)))


def test_restricted_window_ranking_inputs_are_not_reordered():
    history = [dict(rows=[dict(method=method, checked=t, ms=52-t,
                                **dict.fromkeys(("msr", "urllc", "mmtc", "embb"), t + offset))
                          for method, offset in (("Static", 0), ("Full", 1))]) for t in range(1, 51)]
    rows = Arena.aggregate(type("Run", (), {"history": history})())
    assert [r["msr"] for r in rows] == [35, 36]
    assert [r["ms"] for r in rows] == [51, 51]
    assert history[-1]["rows"][0]["msr"] == 50


def test_worker_interpreter_exists_and_does_not_change_parent():
    import os
    before = os.environ.get("__PYVENV_LAUNCHER__")
    params = {}
    assert Path(_interpreter(params)).is_file()
    assert os.environ.get("__PYVENV_LAUNCHER__") == before
