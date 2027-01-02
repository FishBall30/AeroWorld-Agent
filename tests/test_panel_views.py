"""Compare every viewer with the frozen scalar policy on independent CPU streams."""
from dataclasses import fields, replace
import math

import numpy as np
import pytest

from agents.sandbox import run_rule
from eval_suite.views import DESIGN, FIELDS, observation_source, pack
from truth_bench.env import AeroNetTruthEnv, DEFAULT_LINK_SPECS
from truth_bench.truth_perceptor import extract_local_observation, record_reports


def reference(state, flows, subnets):
    """Densify the scalar oracle's emitted records, preserving missing entries."""
    n, m = len(state.pos), len(subnets)
    shapes = dict(pos=(n, n, 3), vel=(n, n, 3), energy=(n, n), alive=(n, n),
                  sample_step=(n, n), aoi_s=(n, n), confidence=(n, n), cap_mbps=(n, n, 3),
                  slice_w=(n, m), progress=(n, m), closed=(n, m), local_queue_mb=(n, m),
                  local_sla=(n, m))
    assert tuple(shapes) == FIELDS and all(key in DESIGN for key in FIELDS)
    expected = {k: np.zeros(shape) for k, shape in shapes.items()}
    masks = {k: np.zeros(shape, dtype=bool) for k, shape in shapes.items()}

    def add(key, at, value):
        expected[key][at] = value
        masks[key][at] = True

    for i in range(n):
        obs = extract_local_observation(state, i, flows, subnets, DEFAULT_LINK_SPECS)
        assert obs.node_id == i
        add("sample_step", (i, i), obs.step_t)
        for field in ("pos", "vel", "energy", "alive"):
            add(field, (i, i), obs.self_state[field])
        for j, entry in obs.neighbor_states.items():
            for field, value in entry.items():
                add(field, (i, j), value)
            add("aoi_s", (i, j), obs.aoi_map[j])
            add("confidence", (i, j), obs.confidence_map[j])
        for j, summary in obs.link_summaries.items():
            for name, value in summary.items():
                add("cap_mbps", (i, j, ("cap_c2", "cap_coop", "cap_sens").index(name)), value)
        for k, share in zip(obs.authorized_subnets, obs.self_state["slice_w"], strict=True):
            add("slice_w", (i, k), share)
            for field, value in obs.subnet_summaries[k].items():
                if value is not None:
                    add(field, (i, k), value)
        current = masks["sample_step"][i] & (expected["sample_step"][i] == obs.step_t)
        assert tuple(np.flatnonzero(current)) == obs.visible_phys_nodes
        assert tuple(np.flatnonzero(masks["cap_mbps"][i].any(axis=1))) == obs.visible_link_neighbors
    return expected, masks


def checked(state, env):
    values, masks = pack(state, env.flows, env.subnets, env.dt_s)
    expected, present = reference(state, env.flows, env.subnets)
    assert tuple(values) == tuple(masks) == FIELDS
    for key in FIELDS:
        assert values[key].dtype == np.float64 and masks[key].dtype == np.bool_
        np.testing.assert_array_equal(masks[key], present[key], err_msg=key)
        np.testing.assert_array_equal(np.where(masks[key], values[key], 0.), expected[key], err_msg=key)
    return values, masks, expected


def sandbox(values, masks):
    args = [{k: v.tolist() for k, v in values.items()}, list(range(len(values["pos"]))),
            {k: v.tolist() for k, v in masks.items()}, {}]
    result = run_rule(observation_source(), "filter_observation", args)
    assert result.ok, result.error
    assert set(result.value) == set(FIELDS)
    return result.value


@pytest.mark.parametrize("n,m,f,dt", [(32, 6, 108, 1.), (64, 8, 136, .5), (128, 10, 180, 1.)])
def test_all_viewers_on_independent_simulated_stream_and_full_sandbox(n, m, f, dt):
    env = AeroNetTruthEnv(dict(scenario_id="independent_views", n_nodes=n, n_subnets=m,
                               n_flows=f, dt_s=dt, node_churn_step=3, node_churn_ratio=.1))
    state = env.reset(9981)
    checked(state, env)
    for _ in range(4):
        state, _ = env.step()
    assert state.report_history and not state.alive.all()
    before = state.clone()
    values, masks, expected = checked(state, env)
    output = sandbox(values, masks)
    for key in FIELDS:
        np.testing.assert_array_equal(output[key], expected[key], err_msg=key)
    if n == 32:
        # Change only hidden inputs. Neither state nor any authorized payload
        # may be affected by operating on the detached, writable panel.
        assert values["energy"][~masks["energy"]].any()
        for k in FIELDS:
            values[k][~masks[k]] += 73.
        assert sandbox(values, masks) == output
    for field in fields(state):
        np.testing.assert_equal(getattr(state, field.name), getattr(before, field.name))


def pair():
    env = AeroNetTruthEnv(dict(scenario_id="independent_reports", dt_s=.5))
    state = env.reset(9719)
    flow = env.flows[0]
    i, j, m = flow.dst_node, flow.src_node, flow.subnet_id
    state.los_mat.fill(False)
    state.sinr_linear.fill(0.)
    state.sinr_linear[i, j, 1] = 10. ** (DEFAULT_LINK_SPECS[1].min_sinr_db / 10.)
    state.pos[i] = [0., 0., 800.]
    state.pos[j] = [12000., 0., 800.]
    return env, state, i, j, m


def report(env, state, delay, band=1):
    bands = np.full(len(env.flows), band)
    delivered = np.zeros(len(env.flows), dtype=bool)
    delivered[0] = True
    return record_reports(state, env.dt_s, bands, np.full(len(bands), float(delay)), delivered)


def test_delayed_actual_band_age_and_geometry_precedence():
    env, state, i, j, _ = pair()
    state.energy[j] = 200.
    first = report(env, state, 1000.)
    state.step_t = 1
    state.energy[j] = 100.
    state.vel[j] += 1.
    second = report(env, state, 501.)
    state.report_history = (first, second)
    state.energy[j] = 50.
    state.step_t = 2
    _, masks, _ = checked(state, env)
    assert masks["cap_mbps"][i, j].tolist() == [False, True, False]
    assert not masks["pos"][i, j].any()  # service slot plus delay has not elapsed
    state.step_t = 3
    values, masks, _ = checked(state, env)
    assert masks["energy"][i, j] and values["energy"][i, j] == 200.
    assert values["aoi_s"][i, j] == 1.5 and values["sample_step"][i, j] == 0
    assert values["confidence"][i, j] == math.exp(-.15 * 1.5)
    state.step_t = 4
    values, _, _ = checked(state, env)
    assert values["energy"][i, j] == 100. and values["sample_step"][i, j] == 1
    state.los_mat[i, j] = True
    values, masks, _ = checked(state, env)
    assert masks["pos"][i, j].all() and not masks["energy"][i, j]
    assert values["aoi_s"][i, j] == 0 and values["sample_step"][i, j] == 4
    state.los_mat[i, j] = False
    state.step_t = 25
    values, masks, _ = checked(state, env)
    assert masks["energy"][i, j] and values["aoi_s"][i, j] == 12.
    state.step_t = 26
    assert not checked(state, env)[1]["energy"][i, j]


def test_only_direct_roles_and_matching_outgoing_band_allow_reports():
    env, state, i, j, m = pair()
    owner, indirect = (m + 1) % len(env.subnets), (m + 2) % len(env.subnets)
    env.subnets = [replace(s, member_nodes=(), authorized_peer_subnets=()) for s in env.subnets]
    env.subnets[owner] = replace(env.subnets[owner], member_nodes=(i,), authorized_peer_subnets=(m,))
    env.subnets[m] = replace(env.subnets[m], authorized_peer_subnets=(indirect,))
    env.flows = [replace(f, subnet_id=m) for f in env.flows]
    state.report_history = (report(env, state, 0., band=0),)
    state.step_t = 1
    state.sinr_linear[j, i, 0] = 100.  # reverse direction cannot qualify this report
    _, masks, _ = checked(state, env)
    assert not masks["energy"][i, j] and not masks["slice_w"][i, indirect]
    assert masks["local_queue_mb"][i, owner] and not masks["local_sla"][i, owner]
    assert masks["local_sla"][i, m] and not state.flow_sla_ok.any()
    state.sinr_linear[i, j, 0] = 100.
    assert checked(state, env)[1]["energy"][i, j]
    env.subnets[owner] = replace(env.subnets[owner], authorized_peer_subnets=())
    assert not checked(state, env)[1]["energy"][i, j]
    state.alive[i] = False
    values, masks, _ = checked(state, env)
    assert masks["alive"][i, i] and values["alive"][i, i] == 0
    assert not masks["slice_w"][i].any() and not masks["cap_mbps"][i].any()


def test_inconsistent_slot_units_negative_indices_and_nonfinite_state_rejected():
    env, state, *_ = pair()
    state.report_history = (report(env, state, 0.),)
    with pytest.raises(ValueError):
        pack(state, env.flows, env.subnets, 1.)
    with pytest.raises(ValueError):
        pack(state, [replace(env.flows[0], dst_node=-1), *env.flows[1:]], env.subnets, env.dt_s)
    bad = state.clone()
    bad.sinr_linear[0, 1, 0] = np.nan
    with pytest.raises(ValueError):
        pack(bad, env.flows, env.subnets, env.dt_s)
    state.energy[0] = np.nan
    with pytest.raises(ValueError):
        pack(state, env.flows, env.subnets, env.dt_s)
