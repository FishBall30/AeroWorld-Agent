"""Offline checks of scheduling, rule selection, timing and composite exports."""
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

from desktop_app.affinity import lane_cpus
from desktop_app.scenarios import BANDWIDTH_PRESETS, bandwidth_grid
from desktop_app.studio import Studio
from desktop_app.twin import MODELS, curve_data
from desktop_app.widgets import RED, TEAL


def test_preload_requires_visible_loaded_overview():
    events = []
    app = Studio.__new__(Studio)
    app.testing = app.closing = False
    app.preload = None
    app.current = 0
    home = SimpleNamespace(loaded=False)
    app.pages = {0: home}
    app.root = SimpleNamespace(after=lambda *args: events.append(args) or "warm")
    app.schedule_preload()
    home.loaded = True
    app.current = 3
    app.schedule_preload()
    assert not events
    app.current = 0
    app.schedule_preload()
    app.schedule_preload()
    assert events == [(1500, app._prepare)]
    app.current = 3
    app._prepare()
    assert app.preload is None and 1 not in app.pages


def test_cancel_before_navigating():
    app = Studio.__new__(Studio)
    app.preload = "warm"
    app.current = 0
    events = []
    app.root = SimpleNamespace(after_cancel=events.append)

    def leave():
        assert app.preload is None and events == ["warm"]
        raise InterruptedError

    app.pages = {0: SimpleNamespace(leave=leave)}
    with pytest.raises(InterruptedError):
        app.show(3)


def test_partition_uses_caller_allowed_cpus_only():
    parts = ([0, 1, 6, 7], [8, 9, 18, 19], [2, 3, 4, 5])
    neural = set(lane_cpus("neural", parts))
    for lane in ("physical", "model", "patch"):
        assert neural.isdisjoint(lane_cpus(lane, parts))
        assert lane_cpus(lane, ([], [], [])) == []
    assert set(lane_cpus("patch", parts)) == set(parts[1]+parts[2])
    assert set(lane_cpus("model", parts)).isdisjoint(lane_cpus("physical", parts))
    with pytest.raises(ValueError):
        lane_cpus("invalid", parts)


def test_warmup_grid_has_no_trajectory_dependency(monkeypatch):
    from desktop_app import telemetry
    monkeypatch.setattr(telemetry, "trajectory", lambda **kw: pytest.fail("premature rollout"))
    values = bandwidth_grid()
    assert set(map(float, BANDWIDTH_PRESETS)) <= set(values)
    assert {.20, .22, .25, .28, .85, .90, .95, 1.} <= set(values)
    assert values == sorted(set(values)) and len(values) <= 32


def test_shared_curves_and_export(tmp_path):
    from desktop_app.exports import twin_png
    rows = [dict(t=t, truth=[t, 2.], model=[t+1., 2.], B6=[t+2., 3.], B5=[t+3., 4.],
                 truth_eta=1. if t < 18 else .22, model_eta=1. if t < 22 else .22,
                 revision=None if t < 21 else dict(effective=22),
                 alive=[True], pos=[[1, 2, 3]], vel=[[1, 1, 1]], peaks=[[1, 2, 3]],
                 energy=[42], clearance=[1.]) for t in range(1, 51)]
    panels, events = curve_data(rows, "AeroWorld", MODELS)
    assert events == {18: RED, 22: TEAL}
    assert [[set(v) for _, v in series] for _, series in panels] == [
        [{1.}, {2.}, {3.}], [{1., .22}, {1., .22}]]
    target = tmp_path / "snapshot.png"
    twin_png(target, Image.new("RGB", (1680, 820)), ("P10", 42, None, None),
             26., rows[25], 0, MODELS, "switch", "radio", panels, events)
    with Image.open(target) as image:
        assert image.info["dpi"][0] == pytest.approx(320, abs=.02)
        for i in range(2):
            region = image.crop((1234*i, 1220, 1234*(i+1), 1470))
            colors = {rgb: n for n, rgb in region.getcolors(500000)}
            for ink in (RED, TEAL):
                assert colors[tuple(bytes.fromhex(ink[1:]))] > 300
    with pytest.raises(ValueError):
        curve_data(rows[:-1], "AeroWorld", MODELS)
    for row in rows:
        del row["B5"]
        row.update(truth_eta=1., revision=None)
    panels, events = curve_data(rows, "AeroWorld", MODELS)
    assert len(panels[0][1]) == 2 and not events


def test_waitable_timer_fallback_and_relative_due_time(monkeypatch):
    if sys.platform != "win32":
        return
    from desktop_app import presenter
    delays, calls = [], []
    monkeypatch.setattr(presenter, "perf_counter", lambda: 0.)
    monkeypatch.setattr(presenter, "sleep", delays.append)
    presenter._wait_until(None, .008)
    monkeypatch.setattr(presenter, "set_timer",
                        lambda h, due, *args: calls.append((h, due._obj.value)) or False)
    presenter._wait_until(12, .008)
    presenter._wait_until(12, -.01)
    assert delays == [.008, .008] and len(calls) == 1
    assert calls[0][0] == 12 and abs(calls[0][1]+75500) <= 1
