"""B7 simulation boundary. Every database is new and every price is synthetic."""
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import sqlite3
from unittest.mock import Mock

import pytest

from baselines import b1_zeroshot_llm as b1
from baselines import b2_reflexion as b2
from baselines.b7_cloud_frontier_only import Caps, Frontier, FrontierBlocked, Reply, Request


START = datetime(2026, 1, 1, 6, tzinfo=timezone.utc)
MODEL = "fixture-flagship"
OUTPUT = Reply(MODEL, "bad JSON\n保留原文", 5, 3, 1)
PUBLIC = dict(n_nodes=32, n_subnets=6, n_flows=108, dt_s=1., horizon=50)
A = b1.prompt(PUBLIC)
B = "Second public fixture"
TOP = 158  # 10 * 9 + 4 * 17
COST = 89  # (5 - 1) * 9 + 1 * 2 + 3 * 17


def key(text):
    return sha256(text.encode()).hexdigest()


def router(tmp_path, **changes):
    defaults = dict(
        batch="one", model=MODEL, input_limit=10, output_limit=4,
        allowed=frozenset({("build", key(A)), ("build", key(B)), ("review", key(B))}),
        caps=Caps(TOP, 500, 800, 1000), busy=(9, 2, 17), off_peak=(4, 1, 8),
        simulate=Mock(return_value=OUTPUT), clock=lambda: START,
    )
    return Frontier(tmp_path / "meter.sqlite", **(defaults | changes))


def attempts(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute("""SELECT state,reserved_nano,cost_nano,receipt
                             FROM attempts ORDER BY id""").fetchall()


def test_reservation_visible_before_dispatch_and_receipt_before_b1_parsing(tmp_path, monkeypatch):
    def transport(request):
        assert request == Request("build", MODEL, A, 10, 4)
        assert attempts(front.ledger) == [("reserved", TOP, None, None)]
        return OUTPUT

    classify = b1._classify

    def parser(raw):
        state, reserved, charge, saved = attempts(front.ledger)[0]
        assert (state, reserved, charge) == ("observed", TOP, COST)
        receipt = json.loads(saved)
        assert receipt["raw"] == raw == OUTPUT.raw
        assert receipt["tier"] == 2 and receipt["simulated"] is True
        assert receipt["standard_nano"] == 96 and receipt["response_sha256"] == key(raw)
        return classify(raw)

    monkeypatch.setattr(b1, "_classify", parser)
    front = router(tmp_path, simulate=Mock(side_effect=transport))
    for _ in range(2):
        result = b1.once(PUBLIC, front.for_stage("build"))
        assert result["status"] == "invalid_json" and result["raw"] == OUTPUT.raw
    assert front.simulate.call_count == 1
    assert len(attempts(front.ledger)) == 1


def test_cache_separates_incremental_cost_provider_hits_batch_and_stage(tmp_path):
    front = router(tmp_path)
    paid = front.route("build", B)
    replay = replace(front, batch="two").route("build", B)
    other = front.route("review", B)
    assert (paid["source"], paid["incremental_nano"], paid["cached_tokens"]) == ("new", COST, 1)
    assert (replay["source"], replay["incremental_nano"], replay["cost_nano"]) == ("cache", 0, COST)
    assert replay["batch"] == "two" and replay["origin_batch"] == "one"
    assert paid["attempt"] == replay["attempt"] != other["attempt"]
    assert paid["elapsed_ns"] == replay["elapsed_ns"] <= paid["wall_ns"]
    assert replay["wall_ns"] > 0
    assert other["stage"] == "review" and other["source"] == "new"
    assert front.simulate.call_count == 2
    with closing(sqlite3.connect(front.ledger)) as db:
        assert db.execute("SELECT attempt,batch FROM replays").fetchall() == [(1, "two")]
        spec = json.loads(db.execute("SELECT specification FROM policy").fetchone()[0])
        assert spec["busy_nano"] == [9, 2, 17] and spec["caps_nano"]["request"] == TOP
        manifest = json.loads(db.execute("SELECT manifest FROM batches WHERE batch='two'").fetchone()[0])
        assert ["review", key(B)] in manifest and A not in json.dumps(manifest)


@pytest.mark.parametrize("stage,prompt", [("review", A), ("build", A + " "), ("other", B)])
def test_preapproved_stage_and_exact_text_before_any_lookup(tmp_path, stage, prompt):
    front = router(tmp_path)
    with pytest.raises(FrontierBlocked):
        front.route(stage, prompt)
    front.simulate.assert_not_called()
    assert attempts(front.ledger) == []


def test_approval_of_one_actor_prompt_cannot_authorize_dynamic_followups(tmp_path):
    first = Mock(return_value=OUTPUT.raw)
    b2.run(A, first, Mock(), rounds=1)
    allowed = frozenset({("actor", key(first.call_args.args[0]))})
    front = router(tmp_path, allowed=allowed)
    feedback = Mock()
    failed = b2.run(A, front.for_stage("actor"), feedback, rounds=2)
    assert failed["status"] == "backend_error"
    assert [c["status"] for c in failed["calls"]] == ["invalid_json", "backend_error"]
    assert front.simulate.call_count == len(attempts(front.ledger)) == 1
    feedback.assert_not_called()


@pytest.mark.parametrize("name", ["request", "batch", "daily", "project"])
def test_all_four_caps_bind_before_dispatch_and_no_relaxation(tmp_path, name):
    limit = TOP - 1 if name == "request" else COST + TOP - 1
    caps = replace(Caps(500, 500, 500, 500), **{name: limit})
    front = router(tmp_path, caps=caps)
    if name != "request":
        front.route("build", A)
    with pytest.raises(FrontierBlocked, match="budget"):
        front.route("build", B)
    assert front.simulate.call_count == int(name != "request")
    with pytest.raises(FrontierBlocked):
        replace(front, batch="new", caps=replace(caps, **{name: limit + 1}))


def test_daily_and_batch_caps_have_distinct_scopes(tmp_path):
    front = router(tmp_path, caps=Caps(TOP, TOP, TOP, COST + TOP))
    front.route("build", A)
    second = replace(front, batch="two")
    with pytest.raises(FrontierBlocked):
        second.route("build", B)  # new batch, same UTC day
    tomorrow = lambda: START + timedelta(days=1)
    with pytest.raises(FrontierBlocked):
        replace(front, clock=tomorrow).route("build", B)  # same batch, new UTC day
    assert replace(second, clock=tomorrow).route("build", B)["source"] == "new"
    with pytest.raises(FrontierBlocked):
        replace(front, batch="three", clock=lambda: tomorrow() + timedelta(days=1)).route("review", B)
    assert front.simulate.call_count == 2


@pytest.mark.parametrize("override", [
    dict(model="other"), dict(input_limit=11), dict(output_limit=3), dict(busy=(7, 1, 5)),
    dict(allowed=frozenset({("other", key(B))})),
])
def test_changed_policy_or_batch_cannot_reuse_ledger(tmp_path, override):
    front = router(tmp_path)
    with pytest.raises(FrontierBlocked):
        replace(front, **override)
    front.simulate.assert_not_called()


@pytest.mark.parametrize("finish,status", [("length", "truncated"), ("content_filter", "refused")])
def test_known_failure_retained_and_ineligible_even_after_restart(tmp_path, finish, status):
    front = router(tmp_path, simulate=Mock(return_value=replace(OUTPUT, finish=finish)))
    result = front.route("build", A)
    assert result["status"] == status and result["raw"] == OUTPUT.raw
    assert result["incremental_nano"] == COST
    restart = router(tmp_path)
    with pytest.raises(FrontierBlocked):
        restart.for_stage("build")(A)
    assert restart.route("build", A)["status"] == status
    restart.simulate.assert_not_called()
    assert len(attempts(front.ledger)) == 1


@pytest.mark.parametrize("change", [
    dict(model="local-fallback"), dict(prompt_tokens=11), dict(completion_tokens=5),
    dict(cached_tokens=6), dict(completion_tokens=True), dict(finish="tool_calls"),
    dict(cached_tokens=-1), dict(prompt_tokens=0), dict(completion_tokens=0),
])
def test_unverifiable_reply_keeps_raw_and_blocks_project(tmp_path, change):
    front = router(tmp_path, simulate=Mock(return_value=replace(OUTPUT, **change)))
    with pytest.raises(FrontierBlocked):
        front.route("build", A)
    state, held, settled, saved = attempts(front.ledger)[0]
    assert (state, held, settled) == ("unknown", TOP, None)
    assert json.loads(saved)["raw"] == OUTPUT.raw
    with pytest.raises(FrontierBlocked):
        replace(front, batch="fresh").route("build", B)
    assert front.simulate.call_count == 1


def test_exception_sanitized_and_no_resend(tmp_path):
    front = router(tmp_path, simulate=Mock(side_effect=TimeoutError("private-value")))
    for prompt in (A, A, B):
        with pytest.raises(FrontierBlocked) as info:
            front.route("build", prompt)
        assert "private-value" not in str(info.value)
    assert "private-value" not in str(attempts(front.ledger))
    assert front.simulate.call_count == 1


def test_interrupted_process_leaves_durable_hold(tmp_path):
    front = router(tmp_path, simulate=Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        front.route("build", A)
    assert attempts(front.ledger) == [("reserved", TOP, None, None)]
    other = router(tmp_path)
    with pytest.raises(FrontierBlocked):
        other.route("build", B)
    other.simulate.assert_not_called()


def test_single_flight_across_independent_connections(tmp_path):
    peer = router(tmp_path)
    blocked = []

    def simulate(request):
        with pytest.raises(FrontierBlocked):
            peer.route(request.stage, request.prompt)
        blocked.append(True)
        return OUTPUT

    assert router(tmp_path, simulate=simulate).route("build", A)["source"] == "new"
    assert blocked == [True] and peer.route("build", A)["source"] == "cache"
    peer.simulate.assert_not_called()


def test_tariff_at_synthetic_completion_and_time_uncertainty(tmp_path):
    # 13:59:59 UTC to 14:00 UTC crosses the Beijing off-peak boundary.
    end = START.replace(hour=14)
    now = Mock(side_effect=[end - timedelta(seconds=1), end])
    front = router(tmp_path, clock=now)
    record = front.route("build", A)
    assert record["price_band"] == "off_peak" and record["cost_nano"] == 41
    assert record["reserved_nano"] == TOP and record["standard_nano"] == 96
    midnight = START.replace(day=2, hour=0)
    late = replace(front, clock=Mock(side_effect=[midnight - timedelta(seconds=1), midnight]))
    with pytest.raises(FrontierBlocked):
        late.route("build", B)
    assert attempts(front.ledger)[1][0] == "unknown"


@pytest.mark.parametrize("invalid", [
    dict(allowed=frozenset()), dict(allowed=frozenset({("build", "bad")})),
    dict(input_limit=True), dict(output_limit=0), dict(caps=Caps(1., 2, 3, 4)),
    dict(busy=(9, 11, 12)), dict(off_peak=(1, 0, -1)), dict(model=""),
])
def test_invalid_offline_configuration_never_opens_ledger(tmp_path, invalid):
    with pytest.raises(ValueError):
        router(tmp_path, **invalid)
    assert not (tmp_path / "meter.sqlite").exists()


def test_foreign_database_and_corrupted_cache_never_trigger_regeneration(tmp_path):
    folder = tmp_path / "other"
    folder.mkdir()
    with closing(sqlite3.connect(folder / "meter.sqlite")) as db, db:
        db.execute("CREATE TABLE existing(id INTEGER)")
    with pytest.raises(FrontierBlocked):
        router(folder)
    front = router(tmp_path)
    front.route("build", A)
    with closing(sqlite3.connect(front.ledger)) as db, db:
        db.execute("UPDATE attempts SET receipt='{}'")
    with pytest.raises(FrontierBlocked):
        front.route("build", A)
    assert front.simulate.call_count == 1
