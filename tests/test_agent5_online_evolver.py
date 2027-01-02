from types import SimpleNamespace

import pytest

from agents import agent5_online_evolver as ev
from agents.online_patch import load_parent
from eval_suite.traffic import service, quota


@pytest.fixture(scope="module")
def parent():
    return load_parent()


class Frozen:
    def fit_window(self, x, y):
        assert len(x) == len(y) == 32
        return SimpleNamespace(mse_after=0., elapsed_ms=1.)

    def predict(self, features):
        return [r[-1] for r in features]

    def reset(self):
        pass


def step(agent, t, y, stamp=None, branch=None):
    return agent.step(t, t if y is not None and stamp is None else stamp, y,
                      tuple(quota(t+h) for h in range(1,16)), branch)


def test_receipt_deadlines_and_zero(parent):
    agent = ev.OnlineEvolver(parent)
    assert step(agent, 1, 6.).residual_norm is None
    stale = step(agent, 2, 0., 1)
    assert stale.observed is None and stale.receipt == "stale"
    missing = step(agent, 3, None)
    assert missing.receipt == "missing" and missing.bands[0].count == 0
    zero = step(agent, 4, 0.)
    assert zero.residual_norm == .8 and zero.bands[0].count == 1
    assert ev.OnlineEvolutionStatus.model_validate_json(zero.model_dump_json()) == zero
    with pytest.raises(ValueError):
        step(agent, 4, 6.)


def test_first_switch_requires_three_post_fit_exceedances(parent, tmp_path):
    agent = ev.OnlineEvolver(parent, Frozen(), tmp_path/"skills.json")
    rows = []
    def ask(d, threshold):
        return str(int(1.2+.25*(d-6.) >= threshold))*3
    for t in range(1,76):
        rows.append(step(agent, t, service("s25",42,t,quota(t)), branch=ask))
    tickets = [r.step_t for r in rows if r.slow_path_ticket_id]
    assert tickets == [72]
    assert rows[71].drift_level == "structural_slow_path_triggered"
    assert rows[71].version != parent.identity
    assert rows[71].residual_norm > .60 and rows[72].residual_norm < .003
    assert rows[72].bands[14].count == 58
    assert rows[72].cusum_stat == 0


def test_first_missing_lag_is_not_zero_training_data(parent):
    agent = ev.OnlineEvolver(parent, Frozen())
    step(agent, 1, None)
    for t in range(2, 34):
        row = step(agent,t,1.2)
        assert row.residual_norm > .6
        assert row.fast_path_mse_after_calib is None
    assert step(agent, 34, 1.2).fast_path_mse_after_calib == 0.


def test_failed_branch_keeps_parent_and_break_in_streak(parent, tmp_path):
    agent = ev.OnlineEvolver(parent, Frozen(), tmp_path/"skills.json")
    for t in range(1,76):
        row = step(agent,t,None if t==71 else service("s0",42,t,6.),branch=lambda *_:"-")
        assert row.version == parent.identity
        assert (row.slow_path_ticket_id is not None) == (t == 74)
    assert agent.events[0]["status"] == "observation_error"


def test_no_side_effect_on_invalid_schedule_or_receipt(parent):
    agent = ev.OnlineEvolver(parent)
    for q in ((6.,)*14, (5.,)*15):
        with pytest.raises(ValueError):
            agent.step(1, 1, 6., q, None)
    with pytest.raises(ValueError):
        step(agent, 1, 6., 2)
    step(agent, 1, 6.)
    with pytest.raises(ValueError):
        step(agent, 2, 7.)
    assert step(agent, 2, 6.).residual_norm == 0
