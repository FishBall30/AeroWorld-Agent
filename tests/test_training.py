from itertools import product

import math

import pytest

import torch

from rlvr_gvpo.v3.dapo_train import _schedule, objective, preference_loss

from rlvr_gvpo.v3.lex_reward import reward, scan

def test_global_order():
    rows = []
    for a, b, c in product((0., .5, .999, 1.), repeat=3):
        r = reward(a, b, c, 0., 0., 0.)
        proof = a == b == c == 1.
        assert (-1 <= r["r_total"] <= .30) if not proof else r["r_total"] == 1.
        rows.append(dict(reward=r, proof=proof))
    assert scan(rows) == dict(candidates=64, proved=1, cross_pairs=63, inversions=0, ranges_ok=True)
    rows[-1]["reward"]["r_total"] = -2.
    assert scan(rows)["inversions"] == 63 and not scan(rows)["ranges_ok"]
    assert reward(1., 1., 1., None, None, 1.)["r_total"] == .50
    with pytest.raises(ValueError):
        reward(1., math.nan, 0., None, None, 0.)

def test_weighted_token_normalization_and_clip_higher():
    logp = torch.tensor([[math.log(1.3), math.log(1.25), 0.], [math.log(.6), 0., 0.]],
                        dtype=torch.float64, requires_grad=True)
    old = torch.zeros_like(logp)
    valid = torch.tensor([[True, True, False], [True, False, False]])
    fault = torch.tensor([[False, True, True], [False, False, False]])
    loss = objective(logp, old, logp.detach(), [1., -1.], valid, fault)
    assert loss.item() == pytest.approx(-(1.28+2*1.25-.80)/4/1.000001)
    loss.backward()
    assert logp.grad[0, 1].item() < 0
    assert torch.count_nonzero(logp.grad) == 1
    grpo = objective(logp, old, logp.detach(), [1., -1.], valid, fault, grpo=True)
    assert grpo.item() == pytest.approx(-(.20/1.000001))
    assert objective(logp, old, old, [.9, .9001], valid, fault) is None

def test_rft_dpo_prefers_chosen():
    x = torch.tensor([[-.8, -.7], [-.3, -.5]], requires_grad=True)
    preference_loss(x, x.detach(), torch.ones_like(x, dtype=torch.bool)).backward()
    assert (x.grad[0] < 0).all() and (x.grad[1] > 0).all()

def test_curriculum_covers_full_set():
    rows = [{"index": j} for j in range(360)]
    for method in ("dapo", "grpo"):
        schedule = list(_schedule(rows, method))
        assert [k for k, _ in schedule] == [1]*80 + [2]*90 + [3]*80
        assert sorted(r["index"] for _, group in schedule for r in group) == list(range(360))
    rft = list(_schedule(rows, "rft_dpo"))
    assert [k for k, _ in rft] == [1]*16 + [2]*16
    assert len({r["index"] for _, group in rft for r in group}) == 32
