"""Independent checks of the Gaussian elevation and discrete LoS in spec 03 §2.1."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from truth_bench.state_types import TerrainPeak
from truth_bench.terrain import RayClearance, compute_los_matrix, terrain_height_xy


PEAK = TerrainPeak(x=8.0, y=0.0, height_m=1000.0, sigma_x=1.0, sigma_y=2.0)


def _height(x, y, peaks):
    return math.fsum(
        p.height_m * math.exp(-0.5 * (((x - p.x) / p.sigma_x) ** 2 + ((y - p.y) / p.sigma_y) ** 2))
        for p in peaks
    )


def _reference(pos, peaks, count):
    """Evaluate each interior sample directly, with no ray pruning or symmetry reuse."""
    expected = np.eye(len(pos), dtype=bool)
    for i, start in enumerate(pos):
        for j, end in enumerate(pos):
            if i == j:
                continue
            for k in range(1, count + 1):
                xyz = ((count + 1 - k) * start + k * end) / (count + 1)
                if xyz[2] <= _height(xyz[0], xyz[1], peaks):
                    break
            else:
                expected[i, j] = True
    return expected


def test_elevation_broadcasts_integer_grid_and_respects_peak_widths():
    peaks = [PEAK, TerrainPeak(9.0, -2.0, 15.0, 0.5, 3.0)]
    x = np.array([[7], [8], [9]])
    y = np.array([-2, 0])
    result = terrain_height_xy(x, y, peaks)
    expected = [[_height(xi, yi, peaks) for yi in y] for xi in x[:, 0]]
    np.testing.assert_allclose(result, expected, rtol=2e-15, atol=1e-13)
    np.testing.assert_array_equal(terrain_height_xy(x, y, []), np.zeros((3, 2)))


def test_all_sixteen_interior_samples_and_no_extra_samples():
    pos = np.array([[0.0, 0.0, 900.0], [17.0, 0.0, 900.0]])
    for k in range(18):
        # Nearest integer other than k is below 900 m. Endpoints must be ignored.
        los = compute_los_matrix(pos, [replace(PEAK, x=float(k))])
        assert bool(los[0, 1]) == (k in (0, 17))
    # The continuous segment intersects the summit but none of the 16 samples do.
    assert compute_los_matrix(pos, [replace(PEAK, x=8.5)])[0, 1]


@pytest.mark.parametrize("height", [1000.0, 6000.006])
@pytest.mark.parametrize("offset,visible", [(-1e-6, False), (0.0, False), (1e-6, True)])
def test_strict_clearance_at_a_summit(height, offset, visible):
    z = height + offset
    pos = np.array([[0.0, 0.0, z], [17.0, 0.0, z]])
    assert bool(compute_los_matrix(pos, [replace(PEAK, height_m=height)])[0, 1]) == visible


@pytest.mark.parametrize("count", [1, 7, 16])
def test_matrix_matches_scalar_oracle_including_vertical_and_overlapping_rays(count):
    rng = np.random.default_rng(2026)
    pos = rng.uniform([-10, -6, 100], [25, 6, 1700], (18, 3))
    pos[:4] = [[8, 0, 1200], [8, 0, 1600], [8, 0, 1600], [8 + 1e-12, 0, 1600]]
    peaks = [PEAK, TerrainPeak(9.0, 1.0, 650.0, 4.5, 2.5)]
    original = pos.copy()
    los = compute_los_matrix(pos, peaks, n_samples=count)
    assert los.dtype == np.bool_ and los.any() and not los.all()
    np.testing.assert_array_equal(los, _reference(pos, peaks, count))
    np.testing.assert_array_equal(los, los.T)
    np.testing.assert_array_equal(pos, original)


def test_flat_terrain_and_degenerate_shapes():
    assert compute_los_matrix(np.empty((0, 3)), [PEAK]).shape == (0, 0)
    assert compute_los_matrix(np.array([[0, 0, 300]]), [PEAK])[0, 0]
    pos = np.array([[0, 0, 10], [100, 0, 10], [100, 0, -20]])
    np.testing.assert_array_equal(compute_los_matrix(pos, []), _reference(pos, [], 16))


@pytest.mark.parametrize("count", [0, -1, True, 2.5])
def test_invalid_sample_count_fails_even_on_flat_terrain(count):
    with pytest.raises(ValueError, match="n_samples"):
        compute_los_matrix(np.ones((2, 3)), [], n_samples=count)


@pytest.mark.parametrize("pos", [np.ones((2, 2)), np.ones(3), [[1, 2, np.nan]], [[1, np.inf, 3]]])
def test_invalid_positions_rejected_before_shortcuts(pos):
    with pytest.raises(ValueError, match="pos"):
        compute_los_matrix(np.asarray(pos), [])


@pytest.mark.parametrize("change", [
    {"height_m": -1}, {"height_m": np.nan}, {"sigma_x": 0}, {"sigma_y": -1}, {"x": np.inf},
])
def test_invalid_peaks_rejected_by_both_entry_points(change):
    peaks = [replace(PEAK, **change)]
    with pytest.raises(ValueError):
        terrain_height_xy(np.ones(2), np.ones(2), peaks)
    with pytest.raises(ValueError):
        compute_los_matrix(np.ones((2, 3)), peaks)


def test_invalid_elevation_coordinates_rejected():
    with pytest.raises(ValueError):
        terrain_height_xy(np.array([np.nan]), np.array([0.0]), [])
    with pytest.raises(ValueError):
        terrain_height_xy(np.ones(2), np.ones(3), [])


@pytest.mark.parametrize("radius", [0.0, 0.125, 1.5, 4.0, 5.5])
def test_overlapping_peaks_at_radial_boundaries_and_in_the_tail(radius):
    # The height from both peaks blocks the lower ray, even for r > 4 sigma.
    peaks = [TerrainPeak(0, 0, 500, 2, 1), TerrainPeak(0, 0, 600, 2, 2)]
    x = radius * 2
    height = 1100 * math.exp(-0.5 * radius**2)
    for factor, visible in [(1 - 1e-10, False), (1 + 1e-10, True)]:
        pos = np.array([[x, 0.0, height * factor]] * 2)
        assert bool(compute_los_matrix(pos, peaks)[0, 1]) == visible


@pytest.mark.parametrize("origin", [0.0, 1e8])
def test_anisotropic_peaks_and_changed_scene_match_unpruned_reference(origin):
    rng = np.random.default_rng(782)
    pos = rng.uniform([-300, -300, 10], [300, 300, 2400], (20, 3))
    pos[:, :2] += origin
    peaks = [
        TerrainPeak(origin + 10, origin, 1700, 17.5, 100.0),
        TerrainPeak(origin - 70, origin + 50, 900, 110.0, 9.25),
        TerrainPeak(origin, origin - 85, 1400, 100.0, 100.0),
    ]
    for height in (1700, 0, 700):
        peaks[0] = replace(peaks[0], height_m=height)
        expected = _reference(pos, peaks, 16)
        np.testing.assert_array_equal(compute_los_matrix(pos, peaks), expected)
        np.testing.assert_array_equal(compute_los_matrix(pos[::-1], peaks), expected[::-1, ::-1])


def test_incremental_rays_track_small_motion_and_exact_summit_contact():
    rays = RayClearance([PEAK])
    pos = np.array([[0., 0., 1001.], [17., 0., 1001.], [5., 30., 1000.]])
    for z in [1001., 1000.7, 1000.4, 1000.1, np.nextafter(1000., np.inf),
              1000., 1000., np.nextafter(1000., -np.inf), 998., 1002.]:
        pos[:2, 2] = z
        result = rays.compute(pos)
        assert bool(result[0, 1]) == (z > 1000.)
        np.testing.assert_array_equal(result, compute_los_matrix(pos, [PEAK]))
        result[:] = False
    pos[0, 2] = 500.
    np.testing.assert_array_equal(rays.compute(pos), compute_los_matrix(pos, [PEAK]))


@pytest.mark.parametrize("origin", [0., 1.e8])
def test_incremental_rays_random_walk_permutations_and_jumps(origin):
    peaks = [
        TerrainPeak(origin + 900, origin, 1500, 900, 600),
        TerrainPeak(origin - 200, origin + 700, 1200, 1100, 950),
    ]
    rays = RayClearance(peaks)
    rng = np.random.default_rng(2026)
    pos = rng.uniform([-2600, -2600, 850], [2600, 2600, 1950], (32, 3))
    pos[:, :2] += origin
    first = rays.compute(pos)
    expected_first = first.copy()
    transitions = 0
    for step in range(50):
        pos += rng.normal(size=pos.shape) * [9., 9., 1.]
        if step == 16:
            pos[8, :] = [origin, origin, 10.]
        if step == 27:
            pos[:] = pos[::-1]
        if step == 40:
            pos[:, 2] += 3000.
        matrix = rays.compute(pos)
        np.testing.assert_array_equal(matrix, compute_los_matrix(pos, peaks))
        transitions += np.count_nonzero(matrix != first)
    assert transitions > 0
    np.testing.assert_array_equal(first, expected_first)


def test_incremental_rays_resize_and_recover_after_rejected_input():
    peaks = [PEAK]
    rays = RayClearance(peaks)
    peaks.clear()
    pos = np.array([[0., 0., 900.], [17., 0., 900.], [9., 2., 1150.]])
    for size in (2, 0, 1, 3, 2):
        np.testing.assert_array_equal(rays.compute(pos[:size]), compute_los_matrix(pos[:size], [PEAK]))
    for bad in [np.ones((3, 2)), np.full_like(pos, np.nan)]:
        with pytest.raises(ValueError, match="pos"):
            rays.compute(bad)
    np.testing.assert_array_equal(rays.compute(pos[:2]), compute_los_matrix(pos[:2], [PEAK]))
    with pytest.raises(ValueError):
        RayClearance([replace(PEAK, sigma_y=0.)])


def test_incremental_flat_terrain_still_requires_strict_clearance():
    rays = RayClearance([])
    for z in (1., 0., -1., 0.001):
        pos = np.array([[1., 3., z], [1., 3., z]])
        assert bool(rays.compute(pos)[0, 1]) == (z > 0.)


def test_incremental_multiple_batches_and_one_node_jump():
    peaks = [TerrainPeak(2200., 3000., 1200., 1300., 1800.)]
    rays = RayClearance(peaks)
    rng = np.random.default_rng(27)
    pos = rng.uniform([0., 0., 600.], [8000., 9000., 2000.], (128, 3))
    for batch in (pos, pos[::-1]):
        for node in (0, 8, 63, 127):
            batch[node, 2] += 1000.
            np.testing.assert_array_equal(rays.compute(batch), compute_los_matrix(batch, peaks))
