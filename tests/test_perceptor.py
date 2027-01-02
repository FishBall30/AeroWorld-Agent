"""Observable boundaries on synthetic node states. No live network access."""
from dataclasses import fields
import json
import math

import numpy as np
import pytest

from truth_bench import AeroNetTruthEnv, InterventionSpec, SCENARIO_DIR
from truth_bench import truth_perceptor as view


def pair():
    env = AeroNetTruthEnv({"scenario_id": "pair", "sensor_radius_m": 0.})
    st = env.reset(seed=42)
    st.sinr_linear.fill(0.)
    st.cap_mbps.fill(0.)
    f = env.flows[0]
    j, i = f.src_node, f.dst_node
    st.sinr_linear[i, j, f.link_type] = 1e3
    st.cap_mbps[i, j, f.link_type] = 4.
    return env, st, i, j


def observe(env, st, i, level=0, **kwargs):
    return view.extract_local_observation(st, i, env.flows, env.subnets, env.link_specs,
                                          sensor_radius_m=0., compression_level=level, **kwargs)


def batch(env, st, delay=0.1, delivered=True, band=None):
    flags = np.zeros(len(env.flows), dtype=bool)
    flags[0] = delivered
    bands = np.array([f.link_type for f in env.flows])
    if band is not None:
        bands[0] = band
    return view.record_reports(st, env.dt_s, bands, np.full(len(flags), delay), flags)


def test_reset_is_not_a_hidden_slot():
    env = AeroNetTruthEnv.from_yaml(next(SCENARIO_DIR.glob("C05*.yaml")))
    s = env.reset(1024)
    for data in (s.queue_mb, s.drop_mb, s.flow_rate_mbps, s.flow_delay_ms, s.flow_aoi_s,
                 s.flow_sla_ok, s.flow_delivered, s.flow_plr):
        assert not data.any()
    assert not s.report_history and s.cap_mbps.any()


@pytest.mark.parametrize("level", [0, 1, 2])
def test_only_qualified_outgoing_bands_are_visible(level):
    env, st, i, j = pair()
    before = observe(env, st, i, level)
    assert before.visible_link_neighbors == (j,)
    assert j not in before.neighbor_states
    assert before.link_summaries[j] == {("cap_sens" if level < 2 else "cap_max"): 4.}
    st.cap_mbps[i, j, :2] = 80.
    st.cap_mbps[j, i, :] = 100.
    st.sinr_linear[j, i, :] = 500.
    assert observe(env, st, i, level) == before
    st.sinr_linear[i, j, :] = 0.
    assert observe(env, st, i, level).visible_link_neighbors == ()


def test_history_waits_for_arrival_keeps_youngest_and_expires():
    env, st, i, j = pair()
    st.pos[j] = [20., 42., 800.]
    # Sent at boundary 0. One service slot + 1001 ms makes it available at 3.
    first = batch(env, st, delay=1001.)
    st.step_t = 1
    st.pos[j, 0] = 77.
    dropped = batch(env, st, delivered=False)
    st.report_history = (first, dropped)
    st.step_t = 2
    assert j not in observe(env, st, i).neighbor_states
    st.step_t = 3
    obs = observe(env, st, i, aoi_max_s=3.)
    assert obs.neighbor_states[j]["pos"] == [20., 42., 800.]
    assert obs.neighbor_states[j]["sample_step"] == 0
    assert obs.aoi_map[j] == 3.
    assert obs.confidence_map[j] == pytest.approx(math.exp(-0.15 * 3.), abs=0.0005)
    st.vel[j] += 300.
    st.energy[j] = 0.25
    assert observe(env, st, i, aoi_max_s=3.) == obs
    assert j not in observe(env, st, i, aoi_max_s=2.99).neighbor_states
    st.step_t = 1
    newer = batch(env, st, delay=0.)
    st.step_t = 3
    st.report_history = (first, newer)
    assert observe(env, st, i).neighbor_states[j]["sample_step"] == 1


def test_authorization_and_actual_band_gate_delayed_reports():
    from dataclasses import replace
    env, st, i, j = pair()
    st.report_history = (batch(env, st, band=1),)
    st.step_t = 2
    assert j not in observe(env, st, i).neighbor_states
    st.sinr_linear[i, j, 1] = 1e3
    assert j in observe(env, st, i).neighbor_states
    env.subnets = [replace(s, member_nodes=(), authorized_peer_subnets=()) for s in env.subnets]
    assert j not in observe(env, st, i).neighbor_states


def test_hidden_queue_and_unobserved_band_do_not_change_wire():
    env, st, i, j = pair()
    obs = observe(env, st, i)
    wire = view.serialize_observation(obs)
    payload = json.loads(wire)
    assert len(wire) == obs.serialized_bytes
    assert payload["visible_link_neighbors"] == [j]
    assert payload["authorized_subnets"] == list(obs.authorized_subnets)
    assert payload["visible_phys_nodes"] == [i]
    hidden = [f.flow_id for f in env.flows if i not in (f.src_node, f.dst_node)]
    st.queue_mb[hidden] = 999.
    st.flow_sla_ok[hidden] = ~st.flow_sla_ok[hidden]
    assert view.serialize_observation(observe(env, st, i)) == wire
    st.cap_mbps[i, j, 2] = 3.
    assert view.serialize_observation(observe(env, st, i)) != wire


@pytest.mark.parametrize("key,value", [("node_id", -1), ("node_id", 32),
                                        ("node_id", True), ("compression_level", 3)])
def test_bad_requests_fail_closed(key, value):
    env, *_ = pair()
    with pytest.raises(ValueError):
        env.get_local_obs(**({"node_id": 0} | {key: value}))


def test_paired_draws_snapshot_and_reset_are_reproducible():
    env = AeroNetTruthEnv({"scenario_id": "sample", "dt_s": .5, "aoi_max_s": 1.5})
    env.reset(2026)
    ref = env.intervene(InterventionSpec("same", "noop"), horizon=5)
    for expected in ref.trajectory:
        env.get_local_obs(0)
        actual, _ = env.step()
        for field in fields(expected):
            np.testing.assert_array_equal(getattr(actual, field.name), getattr(expected, field.name))
        assert len(actual.report_history) <= 3
        assert not (actual.flow_delivered & (actual.flow_rate_mbps == 0.)).any()
    assert len(actual.report_history) == 3
    assert not env.reset(2026).report_history
    for expected in ref.trajectory:
        actual, _ = env.step()
        assert actual.report_history == expected.report_history


def test_slot_service_does_not_make_remote_telemetry_immediately_readable():
    env = AeroNetTruthEnv({"scenario_id": "timing", "sensor_radius_m": 0., "aoi_max_s": 1.5})
    env.reset(42)
    for _ in range(4):
        state, _ = env.step()
        assert state.flow_delivered.any()
        assert np.all(state.flow_delay_ms[state.flow_delivered] > 0.)
        assert all(not env.get_local_obs(i).neighbor_states for i in range(env.n_nodes))
    assert (state.dag_progress[:, 0] == 1.).any()
