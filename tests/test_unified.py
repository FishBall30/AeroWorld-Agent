"""CPU-only checks for residual grants, token boundaries and sealed evidence."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from downstream_mpc.qos import UnifiedParetoPlanner
from llm_backend.v3_gcd import DSLJsonLogitsProcessor, _scan_body


def _allowed(prefix, *candidates, strict=True, limit=32):
    class Tok:
        eos_token_id = 0
        def __init__(self):
            self._aero_body = {i: text for i, text in enumerate([prefix, *candidates], 5)}
        def encode(self, text, **kw):
            return [{"\\": 1, "n": 2, '"}': 3}.get(text, 4)]
    processor = DSLJsonLogitsProcessor(Tok(), "step_comm", 1, limit, strict_dsl_tokens=strict)
    mask = processor(torch.tensor([[0, 4, 5]]), torch.zeros(1, 6 + len(candidates)))
    return mask[0].isfinite().tolist()


@pytest.mark.parametrize("word", ["if", "else", "for", "while", "lambda", "raise", "try", "import"])
def test_lexical_boundaries(word):
    assert not _allowed("return x ", word)[6]
    assert not _allowed("return x " + word[:1], word[1:] + " ")[6]
    assert _allowed("return {'", word + "': 1}")[6]
    assert _allowed("return my", word + "name")[6]


def test_close_mask_and_compatibility():
    assert _allowed("return {'x': x}", "}", "}}", strict=False)[6:] == [True, True]
    assert _allowed("return {'x': x}", "}", "}}")[6:] == [False, False]
    assert _allowed("return {'x': x}", "}")[3]
    assert _allowed("return {'x': x", "}", "}}")[6:] == [True, False]
    assert not _allowed("return (x", ")", limit=4)[3]
    assert not _allowed("x = 'return x'", "x")[3]
    assert not _allowed("x = 2", "return ")[3]
    assert not _allowed("return 'a", "x")[3]
    assert _allowed("x = 1\\n    return np.clip(x, 0, 1)", "x")[3]
    assert not _allowed("return {'n':[x", "}]")[6]
    assert _scan_body("return {'}[]': (a[0])}")[0] == ""


def _plan(air):
    obj = object.__new__(UnifiedParetoPlanner)
    obj.airtime, obj.nominal = air, False
    obj.geometry = [np.full((5, 5), 4200.)]
    obj.visible = np.zeros((5, 5), dtype=bool)
    obj.p = SimpleNamespace(n=5, m=2, t=0, idx=np.arange(4), base=np.full((5, 2), .5),
        s=np.zeros(4, int), d=np.arange(1, 5), k=np.array([0, 1, 1, 2]),
        arr=np.array([.5, 3., 3., 6.]), queue=np.zeros(4), debt=np.zeros(4),
        sub=np.array([0, 0, 0, 1]), cap_limit=np.array([20.5, 23., 23., 26.]),
        prio=np.ones(4), direct=np.full(4, -1))
    cap = np.zeros((5, 5, 3))
    cap[0, 1:4, 0] = 5.
    cap[0, 4, 2] = 11.
    return obj._candidates(cap)


@pytest.mark.parametrize("shared", [False, True])
def test_airtime_is_not_a_global_band_budget(shared):
    w, bands, _, limits = _plan(shared)
    assert np.all(w[:, 0, 1] > 0.) and np.all(w.sum(2) <= 1. + 1e-12)
    assert np.all(limits[:, 3] == 26.) and np.all(bands[:, 3] == 2)
    assert np.all(limits[:, 0] == .5)
    assert np.all((limits[:, 1:3] > 0).sum(1) == (1 if shared else 2))
