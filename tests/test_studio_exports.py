"""Portable export regressions. All output stays in the fixture directory."""
import csv
from io import BytesIO
import math
from types import SimpleNamespace

from PIL import Image
import pytest

from desktop_app import exports
from desktop_app.engine_rules import program
from desktop_app.experiments import Arena, Diagnosis
from desktop_app.twin import Sandbox
from desktop_app.verification import Workbench


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_external_target_and_no_partial_output(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(exports, "ROOT", project)
    warnings = []
    page = SimpleNamespace(app=SimpleNamespace(info=lambda *args: warnings.append(args)))
    for name in ("", str(project / "data.csv"), str(tmp_path / "data.txt")):
        monkeypatch.setattr(exports.filedialog, "asksaveasfilename", lambda **kw: name)
        exports.export(page, "data.csv", lambda _: pytest.fail("Invalid path accepted"))
    assert len(warnings) == 2
    dest = tmp_path / "data.csv"
    dest.write_bytes(b"previous")

    def fail(path):
        path.write_bytes(b"incomplete")
        raise OSError("write interrupted")

    monkeypatch.setattr(exports.filedialog, "asksaveasfilename", lambda **kw: str(dest))
    exports.export(page, "data.csv", fail)
    assert dest.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {project, dest}


def test_diagnosis_csv_complete_prior_and_missing_slots(tmp_path):
    probes = [dict(t=1, probe="=A1", status="active", jsd=.4, posterior=[1, 0, 0, 0, 0],
                   passive=[.2]*5)]
    rows = [dict(t=i, point=math.nan if i == 1 else 7., lo=0., hi=20., actual=i/5,
                 safe=0 if i < 50 else math.nan, coverage=.95, dispatch=i == 23, switch=i == 24)
            for i in range(1, 51)]
    data = dict(rows=rows, origin="sample", onset=20, hits=19, due=20)
    path = tmp_path / "test.csv"
    exports.diagnosis_csv(path, ("B01", "C02", 37, .05, True), probes, data)
    prior, passive, active, reference, *history = read(path)
    assert float(prior["entropy_bit"]) == pytest.approx(math.log2(5))
    assert passive["step"] == "0" and passive["series"] == "passive"
    assert active["probe"] == "'=A1" and float(active["entropy_bit"]) == 0
    assert [float(active[f"B0{i}"]) for i in range(1, 6)] == probes[0]["posterior"]
    assert reference["entropy_bit"] == prior["entropy_bit"]
    assert [int(row["slot"]) for row in history] == list(range(1, 51))
    assert history[0]["point_mbps"] == history[-1]["horizon_slots"] == ""
    assert history[1]["horizon_slots"] == "0" and history[23]["switch"] == "True"
    assert history[23]["seed"] == "37" and history[23]["evolution"] == "C02"


def sample_mode():
    summary = [dict(method="Static", urllc=80., mmtc=70., embb=60., msr=70., checked=5500,
                    differences=0, ms=5.78)]
    history = [dict(t=t, rows=[dict(method="Static", msr=70., throughput=t)]) for t in range(1, 51)]
    return summary, history


@pytest.mark.parametrize("keys", [("airtime",), ("parallel", "airtime")])
def test_arena_complete_modes_and_periods(tmp_path, keys):
    modes = {k: sample_mode() for k in keys}
    path = tmp_path / "modes.csv"
    exports.arena_csv(path, "sample", modes)
    rows = read(path)
    assert len(rows) == 51 * len(keys)
    for key in keys:
        summary, *series = (r for r in rows if r["regime"] == key)
        assert summary["fifo_flow_slots"] == "5500" and summary["max_decision_ms"] == "5.78"
        assert float(summary["throughput_mbps"]) == 35.
        assert [int(r["slot"]) for r in series] == list(range(1, 51))
        assert [float(r["throughput_mbps"]) for r in series] == list(range(1, 51))


def test_arena_worker_encodes_dual_plot():
    from base64 import b64decode
    from desktop_app.engine_worker import request
    data = dict(origin="sample", modes={k: sample_mode() for k in ("parallel", "airtime")})
    png = b64decode(request("export_chart", chart="Arena", data=data), validate=True)
    with Image.open(BytesIO(png)) as image:
        assert image.format == "PNG" and image.info["dpi"][0] == pytest.approx(320, abs=.02)
        assert image.width > 3000 and image.height > 1850
        image.verify()


def test_block_stale_and_incomplete_exports():
    messages = []
    page = SimpleNamespace(app=SimpleNamespace(info=lambda *a: messages.append(a)), working=False,
                           modes={"parallel": sample_mode()}, expected={"parallel", "airtime"},
                           settled=((42,), {}), settings=lambda: (43,), read=lambda: "new",
                           verdict=("old", {}))
    Arena.save(page, "csv")
    page.expected = {"parallel"}
    page.modes["parallel"][1].pop()
    Arena.save(page, "png")
    assert not Diagnosis.ready(page)
    Workbench.save(page)
    assert len(messages) == 4


def test_report_keeps_proof_and_repair_trace_with_safe_fences():
    source = program() + "\n# ```"
    checks = dict.fromkeys(("C1", "C2", "C3", "C4", "Mission"), True)
    report = exports.verification_md(source, dict(checks=checks, burst=True, verification_ms=5.25,
        report="AST 通过", trace="MinimalCTI witness\n--- before\n+++ after\n-old\n+new"))
    assert source in report and "````python" in report
    assert report.count("| 通过 |") == 6 and "5.250 ms" in report
    assert "MinimalCTI witness" in report and "-old\n+new" in report


def test_reset_camera_retains_clock_and_current_frame():
    calls = []
    page = SimpleNamespace(heading=2., tilt=.4, zoom=2., selected=6, drag=(10, 11),
                           i=24, visual_time=24.5, playing=True, frames=[1],
                           reproject=lambda: calls.append("geometry"),
                           refresh=lambda: calls.append("readouts"))
    Sandbox.view_reset(page)
    assert (page.heading, page.tilt, page.zoom, page.selected, page.drag) == (-.78, .68, 1., 0, None)
    assert page.i == 24 and page.visual_time == 24.5 and page.playing
    assert calls == ["geometry", "readouts"]
