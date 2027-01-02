"""Small synthetic workflows with hand-computed slot boundaries."""
from dataclasses import replace

import numpy as np
import pytest

from truth_bench import mission_dag as dag
from truth_bench.state_types import FlowSpec, SubnetSpec


def _workflow(n=1, edges=(), rate=1.0, subnet=0):
    return SubnetSpec(subnet, n, edges, (0, 1), (), 1.0, rate)


def _flow(index, stage=0, subnet=0, critical=False):
    return FlowSpec(index, subnet, 0, 1, 0, 1.0, 0.5, 30.0, 0.1, 1.0, stage, critical)


@pytest.mark.parametrize("critical", [False, True])
@pytest.mark.parametrize("ok,age,expected", [
    (False, 0.0, 0.0),                # even a non-critical input can block the stage
    (True, np.nextafter(12., 13.), 0.0),
    (True, 12.0, 0.25),
])
def test_every_input_must_pass_sla_and_be_fresh(critical, ok, age, expected):
    flows = [_flow(0, critical=critical), _flow(1), _flow(2)]
    state = np.zeros((1, 1)), np.array([False]), np.array([-1.])
    progress, closed, lct = dag.step_mission(
        *state, np.array([True, True, ok]), np.array([1., 2., age]),
        [_workflow(rate=0.25)], flows, 1,
    )
    assert progress[0, 0] == expected
    assert not closed[0] and lct[0] == -1.
    assert state[0][0, 0] == 0.


def test_diamond_requires_all_previous_parents_and_measures_from_time_zero():
    # Numbering is deliberately non-topological. The terminal stage is 0.
    subnets = [_workflow(4, ((2, 1), (2, 3), (1, 0), (3, 0)), subnet=7)]
    flows = [_flow(0, 2, 7), _flow(1, 3, 7)]
    plan = dag.prepare_mission(subnets, flows)
    state = np.zeros((1, 4)), np.array([False]), np.array([-1.])
    expected = [
        [0, 0, 0, 0],  # root waiting for delivery
        [0, 0, 1, 0],
        [0, 1, 1, 0],  # second branch has stale data
        [0, 1, 1, 1],  # no within-step propagation
        [1, 1, 1, 1],
        [1, 1, 1, 1],  # closure time persists
    ]
    for t, row in enumerate(expected, 1):
        args = (*state, np.array([t != 1, True]), np.array([0., 13. if t == 3 else 0.]),
                subnets, flows, t, 0.5)
        reference = dag.step_mission(*args)
        previous = state
        state = dag.step_mission(*args, plan=plan)
        for old, direct, cached in zip(previous, reference, state):
            np.testing.assert_array_equal(direct, cached)
            assert not np.shares_memory(cached, old)
        np.testing.assert_array_equal(state[0], [row])
        assert state[1][0] == (t >= 5)
        assert state[2][0] == (2.5 if t >= 5 else -1.)


def test_empty_products_padding_and_multiple_sinks():
    # First subnet has no inputs. Second subnet has two independent terminal stages.
    subnets = [_workflow(rate=0.6, subnet=8), _workflow(2)]
    state = np.zeros((2, 2)), np.zeros(2, dtype=bool), np.full(2, -1.)
    state = dag.step_mission(*state, np.array([False]), np.array([0.]), subnets, [_flow(4)], 1)
    np.testing.assert_array_equal(state[0], [[0.6, 0.], [0., 1.]])
    assert not state[1].any()
    state = dag.step_mission(*state, np.array([True]), np.array([0.]), subnets, [_flow(4)], 2)
    np.testing.assert_array_equal(state[0], [[1., 0.], [1., 1.]])
    np.testing.assert_array_equal(state[2], [2., 2.])


def test_parent_just_below_one_does_not_unlock_child():
    state = np.array([[np.nextafter(1., 0.), 0.]]), np.array([False]), np.array([-1.])
    out = dag.step_mission(*state, np.empty(0, bool), np.empty(0), [_workflow(2, ((0, 1),))], [], 2)
    np.testing.assert_array_equal(out[0], [[1., 0.]])


@pytest.mark.parametrize("subnets,flows", [
    ([], []),
    ([_workflow(0)], []),
    ([_workflow(), _workflow()], []),
    ([_workflow(2, ((0, 1), (1, 0)))], []),
    ([_workflow(2, ((0, 0),))], []),
    ([_workflow(2, ((0, 2),))], []),
    ([_workflow(2, ((-1, 1),))], []),
    ([_workflow(2, ((0, 1), (0, 1)))], []),
    ([_workflow(rate=np.nan)], []),
    ([_workflow(rate=-0.1)], []),
    ([_workflow()], [_flow(0, subnet=2)]),
    ([_workflow()], [_flow(0, stage=-1)]),
    ([_workflow()], [_flow(0, stage=1)]),
    ([_workflow()], [_flow(0), _flow(0)]),
])
def test_reject_invalid_graph_or_flow_reference(subnets, flows):
    with pytest.raises(ValueError):
        dag.prepare_mission(subnets, flows)


@pytest.mark.parametrize("key,value", [
    ("step_t", 0), ("dt_s", 0.), ("aoi_max_s", np.inf),
    ("prev_progress", np.array([[np.nan]])), ("prev_progress", np.array([[1.1]])),
    ("prev_progress", np.zeros((1, 2))), ("prev_closed", np.array([True])),
    ("prev_lct_s", np.array([0.])), ("flow_sla_ok", np.array([1])),
    ("flow_aoi_s", np.empty(0)), ("flow_aoi_s", np.array([-0.1])),
    ("flow_aoi_s", np.array([np.nan])),
])
def test_reject_bad_dynamic_inputs(key, value):
    args = dict(prev_progress=np.zeros((1, 1)), prev_closed=np.array([False]),
                prev_lct_s=np.array([-1.]), flow_sla_ok=np.array([True]),
                flow_aoi_s=np.array([0.]), subnets=[_workflow()], flows=[_flow(0)], step_t=1)
    args[key] = value
    with pytest.raises(ValueError):
        dag.step_mission(**args)


@pytest.mark.parametrize("rows", [
    [[0., 0.1], [0., 0.]],  # padding
    [[0., 0.], [0.9, 0.1]],  # child ahead of its parent
])
def test_reject_inconsistent_progress(rows):
    subnets = [_workflow(subnet=5), _workflow(2, ((0, 1),))]
    with pytest.raises(ValueError):
        dag.step_mission(np.array(rows), np.zeros(2, bool), np.full(2, -1.),
                         np.empty(0, bool), np.empty(0), subnets, [], 2)


def test_cached_plan_rejects_replaced_flow_even_if_shapes_match():
    subnets, flows = [_workflow(2)], [_flow(0)]
    plan = dag.prepare_mission(subnets, flows)
    flows[0] = replace(flows[0], stage_idx=1)
    with pytest.raises(ValueError, match="plan"):
        dag.step_mission(np.zeros((1, 2)), np.array([False]), np.array([-1.]),
                         np.array([True]), np.array([0.]), subnets, flows, 1, plan=plan)
