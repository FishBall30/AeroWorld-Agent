"""SS-IB should influence selection without using the reporting seeds."""
from copy import deepcopy

import pytest

from agents import phase3_population as p
from agents.ssib import WIDTHS
from agents.verification_examples import examples
from agents.z3_verifier import verify
from agents.audit_schema import AuditDomain


def test_ranking_uses_seed_42_only_and_drops_failures():
    modules = examples()["control"]
    domain = AuditDomain()
    verdict = verify(modules)
    pool = [p.Entry("parent-a", modules, domain, verdict, .4),
            p.Entry("parent-b", modules, domain, verdict, .8),
            p.Entry("unproved", modules, domain, None, .99)]
    train = {str(w): dict(ssib=.5 if w == 8 else .3) for w in WIDTHS}
    tests = {str(w): dict(ssib=.9 if w == 1 else .2) for w in WIDTHS}
    decision = p.select(pool, train, tests)
    assert decision["parent"] == "parent-b" and decision["width"] == 8
    assert decision["held"]["ssib"] == .2
    assert decision["joint"] == pytest.approx(.65)
    assert len(decision["ranking"]) == 15
    assert all(x["joint"] == -1 for x in decision["ranking"] if x["parent"] == "unproved")
    assert p.select(pool, train, deepcopy(train))["width"] == 8
    with pytest.raises(ValueError):
        p.select([pool[-1]], train, tests)
    with pytest.raises(ValueError):
        p.select(pool, {}, tests)


def test_panel_row_independent_reduction():
    rows = [[42, "A01", 1, 0, 100, 1, [[50, 1, 2.] for _ in WIDTHS[1:]], .9],
            [42, "A01", 2, 0, 100, None, [[40, None, None] for _ in WIDTHS[1:]], .8]]
    result = p.reduce_rows(rows, .2)
    assert result["0"]["ssib"] == .5
    assert result["1"]["mean_ratio"] == .45
    assert result["2"]["nonempty_agreement"] == 1.
    assert result["32"]["empty"] == 1
    assert result["8"]["reference_msr"] == pytest.approx(.85)
    with pytest.raises(ValueError):
        p.reduce_rows(rows+rows, .2)
    bad = deepcopy(rows)
    bad[1][-2].pop()
    with pytest.raises(ValueError):
        p.reduce_rows(bad, .2)


def test_no_empty_inflation():
    result = p.reduce_rows([[42, "A01", 2, 0, 100, None, [[40, None, None] for _ in WIDTHS[1:]], .8]], .2)
    assert result["1"]["nonempty_agreement"] is None
