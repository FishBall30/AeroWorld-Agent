"""Analytic slot checks independent of the multi-slice denominator choice."""
from dataclasses import replace
import math

import numpy as np
import pytest

from truth_bench.env import AeroNetTruthEnv, DEFAULT_LINK_SPECS
from truth_bench.links import flow_groups, step_comm
from truth_bench.state_types import FlowSpec


def example():
    return dict(
        pos=np.array([[0., 0., 1000.], [600., 800., 1000.]]),
        alive=np.array([True, True]),
        los_mat=np.ones((2, 2), dtype=bool),
        prev_queue_mb=np.array([0.]), prev_aoi_s=np.array([60.]),
        slice_w_req=np.ones((2, 1)),
        flows=[FlowSpec(0, 0, 0, 1, 2, 6., 1., 100., 0.1, 1., 0)],
        link_specs=DEFAULT_LINK_SPECS, jammers=[], peaks=[], bw_scale=0.25, step_t=1,
        dt_s=0.5,
    )


@pytest.mark.parametrize("los", [True, False])
def test_link_budget_matches_scalar_reference(los):
    args = example()
    args["los_mat"][0, 1] = args["los_mat"][1, 0] = los
    # Include an unsaturated link to distinguish the logarithm from the MCS cap.
    args["link_specs"] = tuple(replace(s, sys_loss_db=35.) for s in DEFAULT_LINK_SPECS)
    gamma, cap, *_ = step_comm(**args)
    for k, spec in enumerate(args["link_specs"]):
        bw = spec.bw_nom_hz * 0.25
        gain = (299_792_458. / (4 * math.pi * spec.freq_hz * 1000.)) ** 2
        gain *= 10 ** (-3.5) * (1. if los else spec.rho_nlos)
        expected = spec.tx_power_w * gain / (4.e-21 * bw)
        assert gamma[0, 1, k] == pytest.approx(expected, rel=1e-12)
        rate = bw * min(spec.mcs_max_bps_hz, math.log2(1 + expected)) / 1e6
        if expected < 10 ** (spec.min_sinr_db / 10):
            rate = 0.
        assert cap[0, 1, k] == pytest.approx(rate, rel=1e-12)
        assert not cap[0, 0, k]
    if not los:
        assert cap[0, 1, 2] == 0.
        assert cap[0, 1, 0] > 0.


def test_half_second_queue_conservation_delay_and_freshness():
    args = example()
    args.update(prev_queue_mb=np.array([19.]), flow_rate_req=np.array([2.]))
    _, _, _, _, q, drop, rate, delay, _, age, _, delivered = step_comm(**args)
    assert delivered[0]
    assert (q[0], drop[0], rate[0]) == pytest.approx((20., 1., 2.))
    # Delay is in ms, age is in s. No unreported cap or constant latency.
    assert delay[0] == pytest.approx(1000 * (20 / 2 + 1000 / 299_792_458.))
    assert age[0] == pytest.approx(delay[0] / 1000 + 0.5)


def test_no_delivery_keeps_aging():
    args = example()
    args["alive"][1] = False
    result = step_comm(**args)
    assert not result[1].any() and result[6][0] == 0.
    assert result[9][0] == 60.5
    assert not result[10][0]


def test_loss_mask_distinguishes_service_statistics_from_delivery():
    args = example()
    args.update(prev_queue_mb=np.array([19.]), flow_rate_req=np.array([2.]))
    lost = step_comm(**args, delivery_draw=np.array([0.]))
    received = step_comm(**args, delivery_draw=np.array([0.99]))
    for k in (4, 5, 6, 7, 8, 10):
        np.testing.assert_array_equal(lost[k], received[k])
    assert 0 < lost[8][0] < 0.99
    assert not lost[11][0] and received[11][0]
    assert lost[9][0] == 60.5
    assert received[9][0] == pytest.approx(0.5 + received[7][0] / 1000)


@pytest.mark.parametrize("bad", [[-1.], [np.nan], [1.], [0., 0.]])
def test_bad_delivery_draw_denied(bad):
    with pytest.raises(ValueError):
        step_comm(**example(), delivery_draw=np.array(bad))


@pytest.mark.parametrize("bad", [
    {"bw_scale": 0.14}, {"bw_scale": 1.01}, {"bw_scale": np.nan},
    {"flow_link_override": np.array([-1])}, {"flow_link_override": np.array([1.5])},
    {"flow_rate_req": np.array([np.nan])}, {"slice_w_req": np.ones((1, 2))},
])
def test_malformed_actions_and_bandwidth_rejected(bad):
    with pytest.raises(ValueError):
        step_comm(**(example() | bad))


def test_band_override_preserves_other_parameters_and_accepts_explicit_values():
    env = AeroNetTruthEnv({"scenario_id": "unit", "links": {
        "C2": {"bw_nom_hz": 2.e6}, "Sens": {"sys_loss_db": 7., "max_range_m": 1234.},
    }})
    assert env.link_specs[0] == replace(DEFAULT_LINK_SPECS[0], bw_nom_hz=2.e6)
    assert env.link_specs[2] == replace(DEFAULT_LINK_SPECS[2], sys_loss_db=7., max_range_m=1234.)


@pytest.mark.parametrize("overrides", [
    {"C2": {"freq_hz": 0.}}, {"Coop": {"rho_nlos": np.nan}},
    {"Sens": {"max_range_m": -100.}}, {"Sens": {"bw_nom_hz": -3.}},
    {"Invalid": {}}, {"C2": {"typo": 1.}},
])
def test_invalid_link_config_is_rejected(overrides):
    with pytest.raises(ValueError):
        AeroNetTruthEnv({"scenario_id": "invalid", "links": overrides})


def test_capacity_checker_rejects_above_mcs_and_disconnected_nodes():
    env = AeroNetTruthEnv({"scenario_id": "unit"})
    before = env.reset()
    current, _ = env.step()
    current.cap_mbps[0, 1, 0] = 1e5
    assert env.check_hard_invariants(before, current) > 0
    current = env.get_global_state()
    current.alive[0] = False
    current.vel[0] = 0.
    current.cap_mbps[1, 0, 0] = 1.
    assert env.check_hard_invariants(before, current) > 0


def test_custom_interference_can_depend_on_both_endpoints():
    args = example()
    def power(pos, step):
        noise = np.zeros((2, 2, 3))
        noise[1, 0, 1] = 1.e-6
        return noise
    _, cap, *_ = step_comm(**args, custom_jam_fn=power)
    assert cap[0, 1, 1] > 0 and cap[1, 0, 1] == 0


@pytest.mark.parametrize("override", [None, np.array([0, 1, 2]), np.array([2, 2, 2])])
def test_static_groups_and_dynamic_regrouping_match_uncached(override):
    args = example()
    base = args["flows"][0]
    args.update(flows=[base, replace(base, flow_id=1, priority_weight=2.),
                       replace(base, flow_id=2, link_type=1)],
                prev_queue_mb=np.zeros(3), prev_aoi_s=np.zeros(3), flow_link_override=override,
                slice_w_req=np.full((2, 1), 0.05))
    cache = {
        "src": np.zeros(3, dtype=int), "dst": np.ones(3, dtype=int),
        "lnk": np.array([2, 2, 1]), "sub": np.zeros(3, dtype=int),
        "arr_rate": np.full(3, 6.), "min_rate": np.ones(3), "max_delay": np.full(3, 100.),
        "max_plr": np.full(3, 0.1), "prio_w": np.array([1., 2., 1.]),
    }
    cache["slice_group"], cache["link_group"] = flow_groups(
        cache["src"], cache["dst"], cache["lnk"], cache["sub"], 2, 1
    )
    expected = step_comm(**args)
    actual = step_comm(**args, flow_cache=cache)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    band = cache["lnk"] if override is None else override
    for k in range(3):
        assert actual[6][band == k].sum() <= actual[1][0, 1, k] * 0.05 + 1e-12


def test_fixed_input_comparison_distinguishes_link_and_slice_denominators():
    from scripts.audit_slice_scope import compare_overload

    request = np.array([12., 12.])
    weights = np.ones(2)
    shares = np.array([0.75, 0.25])
    ids = np.array([0, 1])
    link, sliced = compare_overload(request, weights, ids, shares, 12.)
    np.testing.assert_array_equal(link, [4.5, 1.5])
    np.testing.assert_array_equal(sliced, [9., 3.])
    args = example()
    base = replace(args["flows"][0], arrival_rate_mbps=12.)
    specs = list(args["link_specs"])
    specs[2] = replace(specs[2], bw_nom_hz=6e6, mcs_max_bps_hz=8.)
    args.update(flows=[base, replace(base, flow_id=1, subnet_id=1)], link_specs=specs,
                prev_queue_mb=np.zeros(2), prev_aoi_s=np.zeros(2),
                slice_w_req=np.stack([shares, shares]))
    result = step_comm(**args)
    assert result[1][0, 1, 2] == pytest.approx(12.)
    np.testing.assert_allclose(result[6], link, rtol=0, atol=1e-12)
    common, same = compare_overload(request, np.array([1., 2.]), np.zeros(2, int), shares, 12.)
    np.testing.assert_array_equal(common, [3., 6.])
    np.testing.assert_array_equal(common, same)
    with pytest.raises(ValueError):
        compare_overload(request, weights, ids, shares, 24.)


@pytest.mark.parametrize("demand,shares,expected", [
    ([1., 1.], [0.75, 0.25], [1., 1.]),
    ([1., 1.], [3., 1.], [1., 1.]),
    ([2., 4.], [3., 1.], [1.8, 2.4]),
    ([2., 8.], [0.75, 0.25], [2., 3.]),
    ([8., 8.], [0.75, 0.25], [3., 2.]),
    ([8., 8.], [3., 1.], [3., 2.]),
    ([8., 8.], [1., 0.], [4., 0.]),
    ([0., 0.], [0., 0.], [0., 0.]),
])
def test_link_wide_projection_and_slice_bounds(demand, shares, expected):
    args = example()
    specs = list(args["link_specs"])
    specs[2] = replace(specs[2], bw_nom_hz=6e6, mcs_max_bps_hz=8.)
    base = replace(args["flows"][0], arrival_rate_mbps=12.)
    args.update(flows=[base, replace(base, flow_id=1, subnet_id=1, priority_weight=2.)],
                link_specs=specs, flow_rate_req=np.array(demand), prev_queue_mb=np.zeros(2),
                prev_aoi_s=np.zeros(2), slice_w_req=np.array([shares, shares]))
    result = step_comm(**args)
    np.testing.assert_allclose(result[6], expected, atol=1e-12, rtol=0)
    assert np.all(result[6] <= 12 * result[3][0] + 1e-12)
    assert result[6].sum() <= 12. + 1e-12


@pytest.mark.parametrize("bad", [np.ones((2, 3)), np.full((2, 2, 3), np.nan)])
def test_custom_interference_cannot_broadcast_or_hide_nonfinite(bad):
    with pytest.raises(ValueError):
        step_comm(**example(), custom_jam_fn=lambda pos, slot: bad)


def test_equal_demand_saturated_slices_obey_capacity_slack_identity():
    # §2.2 line 56. With L active equal-share slices and one equal-weight
    # saturated flow each, aggregate utilization is 1/L, not full capacity.
    for count in range(1, 11):
        args = example()
        base = replace(args["flows"][0], arrival_rate_mbps=1000.)
        args.update(flows=[replace(base, flow_id=i, subnet_id=i) for i in range(count)],
                    prev_queue_mb=np.zeros(count), prev_aoi_s=np.zeros(count),
                    slice_w_req=np.full((2, count), 1 / count))
        result = step_comm(**args)
        capacity = result[1][0, 1, 2]
        assert 0 < capacity < base.arrival_rate_mbps
        assert result[6].sum() / capacity == pytest.approx(1 / count, abs=1e-12, rel=0)
