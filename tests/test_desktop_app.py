"""End-to-end checks for Studio's offline adapters and Windows GUI."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Event

import numpy as np
import pytest

from desktop_app import engine
from desktop_app.overview import comparable, export_csv, selected_rows
from desktop_app.studio import PAGES, dispatch
from desktop_app.twin import timeline

ROOT = Path(__file__).resolve().parents[1]


def background(fn, *args):
    # Exercise the actual worker-thread contract, including the isolated
    # interpreter that cannot run its validators from a GUI callback.
    with ThreadPoolExecutor(max_workers=1) as worker:
        return worker.submit(fn, *args).result(timeout=150)


def test_entry_points():
    assert len(PAGES) == 6
    assert len(engine.SCENARIOS) == len(set(engine.SCENARIOS)) == 20
    assert engine.SCENARIOS[0] == "A01" and engine.SCENARIOS[-1] == "C05"
    assert not (ROOT / "Launch_AeroWorld_Studio.vbs").exists()
    raw = (ROOT / "Launch_AeroWorld_Studio.bat").read_bytes()
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    script = raw.decode("ascii")
    assert ".venv\\Scripts\\python.exe" in script
    assert "-B -m desktop_app" in script
    assert "expandable_segments:True,max_split_size_mb:128" in script


def test_dispatch_stream_cancellation_and_error():
    queue, stop = Queue(), Event()
    dispatch(lambda: iter((1, 2)), True, queue, stop)
    assert [queue.get_nowait() for _ in range(3)] == [("data", 1), ("data", 2), ("end", None)]
    dispatch(lambda: int("bad"), False, queue, stop)
    kind, detail = queue.get_nowait()
    assert kind == "error" and "ValueError" in detail
    stop.set()
    dispatch(lambda: pytest.fail("cancelled work executed"), False, queue, stop)
    assert queue.empty()


def test_live_fallback_search_and_export(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "BENCH", tmp_path)
    assert engine.results() == []
    rows = background(engine.live_results, "A01", 42)
    assert len(rows) == 24
    group = selected_rows(rows, "即时评测", "a01 MAE")
    assert len(group) == 12
    assert {r["value"] for r in group if r["method"] == "TruthBench"} == {0.}
    filtered = comparable(rows, rows[0])
    assert {r["method"] for r in filtered} == {"TruthBench", "Compiled", "B6"}
    path = tmp_path / "measured.csv"
    export_csv(path, [*filtered, dict(filtered[0], detail="=1+1")])
    with path.open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == 4
    assert records[-1]["detail"] == "'=1+1"
    assert float(records[0]["value"]) == filtered[0]["value"]


def test_unverified_archive_is_rejected(tmp_path):
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"key": 1}), "utf-8")
    (tmp_path / "SHA256SUMS.txt").write_text("0" * 64 + "  sample.json\n", "utf-8")
    with pytest.raises(ValueError):
        engine._read_sealed(path)


def test_paired_twin_seek_and_snapshot_ownership():
    with closing(engine.Twin("C01", 42, .25, False)) as twin:
        _, first = background(timeline, twin, [], 1)
        _, frames = background(timeline, twin, first, 21)
        assert len(first) == 1
        assert [f["t"] for f in frames] == list(range(1, 22))
        frame = frames[-1]
        assert frame["pos"].shape == (len(frame["alive"]), 3)
        assert all(m.shape == frame["terrain"][0].shape for m in frame["terrain"])
        assert frame["links"] and all(k in {0, 1, 2} for _, _, k, _ in frame["links"])
        assert np.asarray(frame["truth"]).shape == np.asarray(frame["model"]).shape == (4,)
        assert np.isfinite([frame["truth"], frame["model"]]).all()


@pytest.mark.parametrize("fault,obligation", [("terrain", "C1"), ("queue", "C2"),
                                              ("oversell", "C2"), ("privacy", "C4")])
def test_z3_witness_and_verified_repair(fault, obligation):
    faulty = engine.program(fault)
    result = background(engine.verify, faulty)
    assert not result["passed"] and not result["checks"][obligation]
    assert "MinimalCTI" in result["report"] and 1 <= result["line"] <= len(faulty.splitlines())
    stream = background(lambda: list(engine.repair_trace(faulty)))
    assert len(stream) >= 4 and all("source" not in row for row in stream[:-1])
    assert all("trace" in row for row in stream)
    fixed = stream[-1]
    assert fixed["passed"] and all(fixed["checks"].values())
    assert fixed["source"] != faulty and "沙箱" in fixed["trace"]
    assert engine.verify(fixed["source"])["passed"]


@pytest.mark.parametrize("prefix", ["raise ValueError()", "import sys", "def bad(:"])
def test_guard_rejects_bad_input(prefix):
    source = prefix + "\n" + engine.program()
    assert not engine.verify(source)["passed"]
    outcome = engine.repair(source)
    assert not outcome["passed"] and outcome["source"] == source


@pytest.mark.parametrize("scenario", [f"B0{i}" for i in range(1, 6)])
def test_causal_posteriors(scenario):
    rows = background(lambda: list(engine.probe(scenario, 42)))
    assert rows
    for t, row in enumerate(rows, 1):
        assert row["t"] == t and row["probe"] and row["jsd"] >= -1e-12
        for key in ("posterior", "passive"):
            assert len(row[key]) == 5 and min(row[key]) >= 0.
            assert sum(row[key]) == pytest.approx(1.)


def test_online_drift_and_candidate_gate():
    rows = background(lambda: list(engine.evolve("C01", 42)))
    assert [r["t"] for r in rows] == list(range(1, 51))
    assert all(np.isfinite([r[k] for k in ("actual", "fast", "slow", "safe", "cusum")]).all()
               for r in rows)
    dispatches = {r["t"] for r in rows if r["dispatch"]}
    assert dispatches and any(r["alarm"] for r in rows)
    assert all(r["t"] - 3 in dispatches for r in rows if r["switch"])


@pytest.mark.parametrize("airtime,flows", [(False, 110), (True, 120)])
def test_full_race_transaction(airtime, flows):
    snapshots = background(lambda: list(engine.race(airtime, flows, 42)))
    assert len(snapshots) == 50
    for t, snapshot in enumerate(snapshots, 1):
        assert snapshot["t"] == t and len(snapshot["rows"]) == 8
        assert snapshot["rows"][-1]["method"] == "AW-QoS-Regime"
        for row in snapshot["rows"]:
            assert row["differences"] == 0 and row["checked"] == flows * t
            assert row["ms"] > 0 and 0 <= row["msr"] <= 100
            assert not airtime or row["theta"] <= 1 + 1e-9


def test_serverless_delay_filter_and_public_receipt_equivalence():
    from desktop_app.telemetry import public_c2, delivered
    from downstream_mpc.wm_mpc_controller import _receipt
    from truth_bench import SCENARIO_DIR, AeroNetTruthEnv
    from truth_bench.env import DEFAULT_LINK_SPECS

    example = dict(flow_rate_mbps=np.array([0., 1., 1.]),
                   flow_delivered=np.array([False, True, False]),
                   flow_delay_ms=np.array([1e9, 5., 99.]))
    assert delivered(example) == dict(blocked=1, delivered=1, flows=3, delay_ms=5.)
    example["flow_delivered"][:] = False
    assert delivered(example)["delay_ms"] is None
    env = AeroNetTruthEnv.from_yaml(next(SCENARIO_DIR.glob("C02_*.yaml")))
    env.reset(seed=42)
    for t in range(1, 28):
        state, _ = env.step()
        if t in {1, 20, 25, 27}:
            expected = _receipt(env, t)[1]
            np.testing.assert_array_equal(public_c2(state, DEFAULT_LINK_SPECS[0]), expected)


def test_controller_selection_and_isolated_rule_session():
    from desktop_app.engine_worker import Session
    workers = Session("desktop_app.rules_worker")
    try:
        for name, blocked in [("", None), ("energy", "C1"), ("timestamp", "C4"), ("oversell", "C2")]:
            verdict = workers.request("verify", source=engine.program(name))
            if blocked:
                assert not verdict["checks"][blocked] and "Witness" in verdict["report"]
            assert verdict["burst"] == (name != "oversell")
            assert verdict["passed"] == (blocked is None)
    finally:
        workers.close()
        workers.close()
    with pytest.raises(ValueError):
        next(engine.race(selected=[]))
    with closing(engine.race(selected=["regime", "static"])) as race:
        assert [r["method"] for r in next(race)["rows"]] == ["AW-QoS-Regime", "Static"]


def test_scope_equal_weights_skip_partial_methods():
    from desktop_app.overview import group_rows, SCOPES, display_row
    rows = [dict(method="full", scenario=f"C0{i}", value=i*1000., unit="dimensionless",
                 metric="nrmse_50", detail="") for i in range(1, 6)]
    result, = group_rows([display_row(row) for row in rows], next(iter(SCOPES)))
    assert result["value"] == 3.
    assert "完整模型" in result["method"] and result["unit"] == "无量纲"
    assert not group_rows(rows[:-1], next(iter(SCOPES)))


def test_prospective_panel_and_aci_settlement():
    from desktop_app.engine_controls import calibrated
    from desktop_app.scenarios import prospective_scenes
    from desktop_app.twin import SCENES
    assert len(SCENES) == 32 and list(prospective_scenes()) == list(SCENES[-12:])
    panel = calibrated("C01", 42, .1)
    assert len(panel["rows"]) == 50
    assert 0 <= panel["hits"] <= panel["due"] == 32*sum(range(40, 50))
    assert all(not np.isfinite(row["coverage"]) or 0 <= row["coverage"] <= 1 for row in panel["rows"])
    other = calibrated("C01", 42, .2)
    assert other["due"] == panel["due"] and other["alpha"] == .2


def test_gui_renders_all_views():
    completed = subprocess.run([sys.executable, "-B", "-m", "desktop_app", "--self-test"],
                               env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"),
                               timeout=240, capture_output=True, cwd=ROOT, encoding="utf-8")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout.count("/6]") == 6
    assert "Studio self-test OK" in completed.stdout
