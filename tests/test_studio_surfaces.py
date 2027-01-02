"""Display fidelity and native ownership checks without a running GUI."""
import pytest


def test_aci_gaps_are_not_interpolated():
    from desktop_app.diagnosis_plot import _runs

    rows = [{"t": i, "lo": 0, "hi": value}
            for i, value in enumerate([float("nan"), 2, 4, float("nan"), 3, 5])]
    assert list(_runs(rows, "lo", "hi")) == [rows[1:3], rows[4:6]]


def test_tk_surface_refuses_native_and_foreign_thread_writes():
    from concurrent.futures import ThreadPoolExecutor
    from desktop_app.replay_surface import ReplaySurface

    surface = ReplaySurface(object())
    with pytest.raises(RuntimeError, match="Tk canvas"):
        surface.present(1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="owner thread"):
            pool.submit(surface.present).result()


def test_camera_change_within_slot_repaints_entire_underlay():
    import numpy as np
    from PIL import Image
    from desktop_app.replay_surface import ReplaySurface

    surface = ReplaySurface(None)
    row = {"links": [(0, 1, 0, False)], "alive": [True, False]}
    projected = np.array([[[11.75, 90.125], [50.0, 80.0]], [[13.0, 45.75], [101.5, 60.25]]])
    for color in ("#000000", "#ABCDEF"):
        terrain = Image.new("RGB", (340, 190), color)
        surface.configure(terrain, [], 10000, 3.5)
        before = terrain.tobytes()
        surface.draw(terrain, row, projected[1], projected, 0, 2, 0.)
        assert surface.image.getpixel((1, 1)) == terrain.getpixel((1, 1))
        assert terrain.tobytes() == before
        assert surface.underlay.getpixel((50, 80)) == (145, 170, 187)
        projected = projected[:, ::-1]
