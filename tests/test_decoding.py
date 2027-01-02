"""Offline parser, decoding, measurement and pairing checks. No inference."""
import json

import pytest

from agents.v3.gcd_patcher import MI, PH, PARENT, patch, prompt
from llm_backend.v3_gcd import DSLJsonLogitsProcessor, header


def test_single_patch_and_cti():
    donor = PARENT[MI].replace("0.125", "0.25")
    child = patch(PARENT, MI, json.dumps({MI: donor}))
    assert child[MI] == donor and PARENT[MI] != donor
    assert {k for k in PARENT if PARENT[k] != child[k]} == {MI}
    cti = dict(faulty_function=MI, faulty_line=2, contract_id="progress",
               counterexample_state={"p": 1.12}, diagnostic_hint="upper bound")
    text = prompt(MI, "clip", donor, cti)[0]["content"]
    assert all(s in text for s in (MI, '"faulty_line":2', '1.12'))
    with pytest.raises(ValueError):
        prompt(PH, "clip", donor, cti)


@pytest.mark.parametrize("bad", [
    json.dumps({MI: PARENT[PH]}), json.dumps({MI: PARENT[MI] + PARENT[PH]}),
    json.dumps({MI: "import os\n" + PARENT[MI]}), json.dumps({MI: PARENT[MI], PH: PARENT[PH]}),
    '{"step_mission":"x","step_mission":' + json.dumps(PARENT[MI]) + '}',
    "[]", "\x60\x60\x60json\n{}\n\x60\x60\x60",
])
def test_rejection(bad):
    with pytest.raises(ValueError):
        patch(PARENT, MI, bad)


def test_decoder_masks_split_import_closes_and_stops():
    import torch
    class Tok:
        eos_token_id = 0
        vocab = {s: i for i, s in enumerate(("", "\\", "n", '"}', "im", "port", "import",
                                               "\x60", "\n", "return", "x", '"', "\\u"))}
        def encode(self, text, **kwargs):
            if text.startswith("{"):
                assert text.startswith('{"step_mission":"' + header(MI))
                return [10]
            return [self.vocab[text]]
        def get_vocab(self):
            return self.vocab
    proc = DSLJsonLogitsProcessor(Tok(), MI, 1, 5)
    def allowed(*ids):
        logits = proc(torch.tensor([[0, *ids]]), torch.zeros((1, 13)))
        return set(torch.where(logits[0].isfinite())[0].tolist())
    assert allowed() == {10}
    assert not allowed(10, 4).intersection({0, 5, 6, 7, 8, 11, 12})
    assert allowed(10, 1) == {2}
    assert allowed(10, 3) == {0}
    assert 1 not in allowed(10, 9, 10)
    assert allowed(10, 9, 10, 10) == {3}


def test_structured_production_and_repair():
    from agents.v3.synthesis import compile_slots
    values = dict(draw=73, capacity=.98, service=.93, prop=2, queue_cost=38,
                  loss=.05, delivery=.8, invert_mask=1)
    root = compile_slots(json.dumps(values))
    for key in ("draw", "invert_mask"):
        del values[key]
    values["capacity"] = .25
    child = compile_slots(json.dumps(values), parent=root)
    changed = [k for k, s in root["modules"].items() if child["modules"][k] != s]
    assert changed == ["step_comm"]
    with pytest.raises(ValueError):
        compile_slots(json.dumps(dict(values, capacity=2.)), parent=root)
