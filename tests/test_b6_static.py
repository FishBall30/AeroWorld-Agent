"""CPU-only checks for the static public-panel baseline."""
from copy import deepcopy
from dataclasses import fields

import numpy as np
import pytest

from baselines.b6_static_physics import B6, specs
from scripts.b5_data import episode
from truth_bench.state_types import GlobalState


def _case(n=32):
    states, actions, cfg = episode("validation", 0, nodes=n, slots=1)
    return ({k: v[0] for k, v in states.items()}, {k: v[0] for k, v in actions.items()}, cfg)


def _one_link():
    """All flows compete for a 20 Mbps C2 link. Every DAG has a diamond."""
    s, a, c = _case()
    c["dt_s"] = .5
    s["pos"][:] = [1000., 1000., 1000.]
    s["pos"][6, 0] += 100.
    s["vel"].fill(0.)
    s["energy"].fill(10000.)
    a["accel"].fill(0.)
    a["tx_power_scale"].fill(1.)
    a["slice_w_req"].fill(0.)
    a["slice_w_req"][:, 0] = 1.
    a["flow_rate_req"].fill(2.)
    for k, value in dict(src_node=0, dst_node=6, subnet_id=0, stage_idx=0, link_type=0,
                         arrival_rate_mbps=.05, min_rate_mbps=.01, priority_weight=1.,
                         max_delay_ms=100., max_plr=.2, stage_step_rate=1.).items():
        c[k].fill(value)
    return s, a, c


@pytest.mark.parametrize("n", [32, 64, 128])
def test_public_rollout_all_fields_and_no_input_mutation(n):
    s, a, c = _case(n)
    snapshot = deepcopy((s, a, c))
    model = B6()
    output = model.step(s, a, c)
    assert set(output) == {f.name for f in fields(GlobalState)} - {"step_t", "report_history"}
    assert len(output) == 22
    flags = {"alive", "los_mat", "flow_sla_ok", "flow_delivered", "subnet_closed"}
    for k, v in output.items():
        assert isinstance(v, np.ndarray) and v.shape == s[k].shape and np.isfinite(v).all()
        assert v.dtype.kind == ("b" if k in flags else "i" if k == "flow_band" else "f")
        assert not np.shares_memory(s[k], v)
    assert not np.shares_memory(c["link_type"], output["flow_band"])
    assert output["los_mat"].all() and not output["jam_power_w"].any()
    assert output["bw_scale"].item() == 1.
    again = model.step(output, a, c)
    assert np.all(again["energy"] <= output["energy"])
    for block, before in zip((s, a, c), snapshot):
        assert set(block) == set(before)
        for key in before:
            np.testing.assert_array_equal(block[key], before[key])
    model.reset()
    # Neither the optional prompt metadata nor the previous slot's link
    # strength may reconstruct hidden terrain, interference or a schedule.
    altered = s | dict(los_mat=~s["los_mat"], jam_power_w=s["jam_power_w"] + 2.,
                       cap_mbps=s["cap_mbps"] + 10., bw_scale=.15)
    replay = model.step(altered, a, c | dict(terrain_peaks=3, bg_load_factor=.9))
    for key in output:
        np.testing.assert_array_equal(output[key], replay[key])


def test_specs_parent_orientation_and_public_fields_only():
    _, _, c = _case()
    flows, subnets = specs(c)
    assert len(flows) == c["n_flows"] and len(subnets) == c["n_subnets"]
    for i, flow in enumerate(flows):
        assert flow.flow_id == i
        for key, value in vars(flow).items():
            if key != "flow_id":
                assert c[key][i] == value
    for i, sub in enumerate(subnets):
        assert sub.edges == ((0, 1), (0, 2), (1, 3), (2, 3), (3, 4))
        assert sub.member_nodes == tuple(np.flatnonzero(c["membership"][i]))
        assert not sub.authorized_peer_subnets and sub.stage_step_rate == c["stage_step_rate"][i]
    c["parents"].fill(False)
    c["arrival_rate_mbps"].fill(0.)
    assert subnets[0].edges and flows[0].arrival_rate_mbps > 0


def test_public_service_and_synchronous_completion_across_reset():
    first, a, c = _one_link()
    model = B6()
    for _ in range(2):
        model.reset()
        s = first
        for t, stages in enumerate(([1, 0, 0, 0, 0], [1, 1, 1, 0, 0],
                                    [1, 1, 1, 1, 0], [1] * 5, [1] * 5), 1):
            s = model.step(s, a, c)
            assert model.step_t == t
            assert s["flow_sla_ok"].all() and s["flow_delivered"].all()
            assert (s["dag_progress"] == stages).all()
            assert (s["subnet_closed"] == (t >= 4)).all()
            assert (s["subnet_lct_s"] == (2. if t >= 4 else -1.)).all()
            np.testing.assert_allclose(s["flow_rate_mbps"], .05)
            np.testing.assert_allclose(s["energy"], 10000. - t * .5 * (40. + 12. + 15. + 20.))


def test_contention_and_rate_cap_are_distinct_from_arrivals():
    s, a, c = _one_link()
    c["arrival_rate_mbps"].fill(1.)
    busy = B6().step(s, a, c)
    np.testing.assert_allclose(busy["flow_rate_mbps"], 20. / int(c["n_flows"]))
    assert busy["flow_delivered"].all() and not busy["flow_sla_ok"].any()
    assert not busy["dag_progress"][0].any()
    a["flow_rate_req"].fill(.1)
    limited = B6().step(s, a, c)
    np.testing.assert_allclose(limited["flow_rate_mbps"], .1)
    np.testing.assert_allclose(limited["queue_mb"], .45)


def test_dead_source_stays_offline_and_zero_service_ages_report():
    s, a, c = _one_link()
    s["energy"][0] = 1.
    s["flow_aoi_s"].fill(3.)
    model = B6()
    for t in range(1, 3):
        s = model.step(s, a, c)
        assert not s["alive"][0] and s["alive"][1:].all()
        assert not s["flow_delivered"].any() and not s["cap_mbps"][0].any()
        np.testing.assert_allclose(s["flow_aoi_s"], 3. + .5 * t)
        np.testing.assert_allclose(s["queue_mb"], .05 * .5 * t)


def test_nominal_bounds_and_climb_are_fixed():
    s, a, c = _one_link()
    s["pos"][5, 0] = 39999.
    s["vel"][5] = [20., 0., 17.]
    a["accel"][5, 2] = 18.
    result = B6().step(s, a, c)
    assert result["pos"][5, 0] == 40000.
    assert result["pos"][5, 2] == 1009.


@pytest.mark.parametrize("field", ["seed", "scenario_id", "step_t", "jammers", "area_m",
                                   "delivery_draw", "peaks", "node_churn_step", "flow_cache"])
def test_reject_private_fields_before_step(field):
    s, a, c = _case()
    model = B6()
    with pytest.raises(ValueError):
        specs(c | {field: 0})
    for i in range(3):
        blocks = [s, a, c]
        blocks[i] = blocks[i] | {field: 0}
        with pytest.raises(ValueError):
            model.step(*blocks)
        assert model.step_t == 0


def test_invalid_associations_shape_flags_and_cycles_do_not_advance_clock():
    s, a, c = _case()
    model = B6()
    for key, val in (("src_node", 32), ("dst_node", -1), ("link_type", 3),
                     ("stage_idx", 5), ("subnet_id", 6)):
        with pytest.raises(ValueError):
            model.step(s, a, c | {key: np.full_like(c[key], val)})
    cycle = c["parents"].copy()
    cycle[0, 0, 4] = True
    for blocks in (
        (s | dict(flow_band=s["flow_band"] + 3), a, c),
        (s | dict(alive=s["alive"].astype(float)), a, c),
        (s | dict(sinr_linear=s["sinr_linear"][:, :, :2]), a, c),
        (s | dict(energy=s["energy"] * np.nan), a, c),
        (s, a | dict(flow_rate_req=a["flow_rate_req"] * 0), c),
        (s, a | dict(accel=a["accel"][:-1]), c),
        (s, a, c | dict(terrain_peaks=[1, 2], bg_load_factor=.5)),
        (s, a, c | dict(terrain_peaks=2, bg_load_factor=1.2)),
        (s, a, c | dict(terrain_peaks=.2, bg_load_factor=.1)),
        (s, a, c | dict(min_rate_mbps=c["is_critical"])),
        (s, a, c | dict(stage_step_rate=c["stage_step_rate"] > 0)),
        (s, a, c | dict(parents=cycle)),
    ):
        with pytest.raises(ValueError):
            model.step(*blocks)
    assert model.step_t == 0
    model.step(s, a, c)
    assert model.step_t == 1
