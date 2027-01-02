"""CPU-only certification and differential tests on an independent fixture."""
from copy import deepcopy
import json

import numpy as np
import pytest

from agents.v3 import synthesis as syn
from agents.v3.compiled_runtime import CompiledRuntime
from agents.v3.slot_worker import allocation_receipt, isolated
from eval_suite import assessment, candidates, feedback, panel, views


def _program(**changes):
    slots = dict(draw=82, eta_bw=1., service=.93, prop=3, queue_cost=38, loss=.05,
                 delivery=.7, buffer_cap=20., burst_alpha=0., stale_weight=0.)
    slots.update(changes)
    draft = syn.compile_slots(json.dumps(slots))
    repair = {k: slots[k] for k in syn.fields(repair=True)}
    return syn.compile_slots(json.dumps(repair), parent=draft, draw=85.,
                             sparse_c2=slots["eta_bw"] < 1.)


@pytest.mark.parametrize("eta", [1., .25])
def test_all_fields_and_masks_match_isolation(eta):
    from truth_bench.state_types import GlobalState

    program = _program(eta_bw=eta)
    old, cfg = panel.start(feedback._case(), 670001)
    old["vel"][0] = [.1, 0., 0.]
    old["pos"][0] = [38_000., 500., 500.]
    with isolated():
        runtime = CompiledRuntime(program)
        interpreter = candidates.Candidate(program["modules"])
        program["modules"]["step_physics"] = "invalid after certification"
        for t in (1, 2):
            action = panel.action_at(cfg, t)
            action["accel"][0] = [0., .5, 0.]
            previous = None if t == 1 else (t - 1, [0., *([eta] * 31)])
            initial = deepcopy(old)
            with allocation_receipt(previous):
                result = runtime.step(old, action, cfg)
                expected = interpreter.step(old, action, cfg)
            assert result.keys() == expected.keys() == set(panel.STATE)
            for key in panel.STATE:
                np.testing.assert_array_equal(old[key], initial[key])
                assert not np.shares_memory(old[key], result[key])
                np.testing.assert_allclose(result[key], expected[key], atol=1.e-12, rtol=0.)
            state = GlobalState(step_t=t, **result)
            values, masks = views.pack(state, *assessment.roles(cfg), cfg["dt_s"])
            observed = runtime.observe(values, masks, cfg)
            oracle = interpreter.observe(values, masks, cfg)
            for key in views.FIELDS:
                np.testing.assert_array_equal(observed[key], oracle[key])
            old = result
        with pytest.raises(ValueError, match="Stale"), allocation_receipt((1, [eta] * 32)):
            runtime.step(old, action, cfg)
        assert runtime.t == 2
        runtime.reset()
        assert runtime.t == 0


def test_invalid_or_detached_source_is_not_compiled():
    program = _program()
    with pytest.raises(ValueError, match="Detached"):
        CompiledRuntime(dict(program, selected="0" * 64))
    with pytest.raises(ValueError, match="grammar"):
        CompiledRuntime(dict(program, params=dict(program["params"], draw=42)))
    program["modules"]["step_physics"] = "import os"
    with pytest.raises(ValueError):
        CompiledRuntime(program)


@pytest.mark.parametrize("changes", [dict(stale_weight=.1), dict(buffer_cap=24.), dict(burst_alpha=.2)])
def test_proof_or_stress_failure_cannot_be_overridden(changes):
    program = _program(**changes)
    program["proof"] = {"formal": {"ok": True}, "stress": {"ok": True}}
    with pytest.raises(ValueError, match="certification"):
        CompiledRuntime(program)
