"""Relay plant tests on independent, short synthetic fixtures."""
from copy import deepcopy
from dataclasses import fields
import json

import numpy as np
import pytest

from downstream_mpc.v3_relay_plant import RelayPlant, allocate_hops, serve_fifo
from eval_suite import feedback
from truth_bench import AeroNetTruthEnv
from truth_bench.links import SPEED_OF_LIGHT_MPS


@pytest.mark.parametrize("seed",[670001,670002,730301,730302])
def test_batch_aci_equals_reference_on_every_horizon_and_miss(seed):
    from agents.v3.conformal_pid import ConformalPanel
    from downstream_mpc.peak_aci import PeakACI
    rng=np.random.default_rng(seed)
    stream=rng.random((50,32))
    stream[:,0:4]=.4
    stream[22:32,:4]=.21
    stream[:,4:10]=rng.choice([0.,.2,.5,.99,1.],(50,6))
    stream[:,10:20]=np.round(stream[:,10:20]*.20,2)
    batch=PeakACI(32)
    ref=ConformalPanel(32,enabled=False)
    for t,row in enumerate(stream,1):
        bands,safe=ref.publish(t,row,row,version="public-spectrum")
        lo,depth=batch.publish(t,row)
        np.testing.assert_array_equal(depth,[s or 0 for s in safe])
        for i,values in enumerate(bands):
            for j,(l,u,alpha,q,count,empty) in enumerate(values):
                assert (batch.lo[t-1,j,i],batch.hi[t-1,j,i])==(
                    (np.inf,-np.inf) if empty else (l,u))
                assert batch.alpha[j,i]/batch.den==alpha
                assert lo[j,i]==(l if j<depth[i] else 0.)
    with pytest.raises(ValueError):
        batch.publish(51,row)


def _controller_inputs():
    from agents.records import digest
    from agents.v3 import synthesis as syn
    from eval_suite import panel
    initial,cfg = panel.start(dict(feedback._case(),horizon=50),670001)
    params = dict(draw=82, eta_bw=1., service=1., prop=3, queue_cost=38,
                  loss=.05, delivery=.7, buffer_cap=20., burst_alpha=0., stale_weight=0.)
    cold = syn.compile_slots(json.dumps(params))
    edit = {k: params[k] for k in syn.fields(repair=True)}
    source = syn.compile_slots(json.dumps(edit), parent=cold, draw=params["draw"])
    return initial,cfg,dict(source,selected=digest(source["modules"]))


def test_optimized_admission_matches_isolated_dsl_on_dev_fixture():
    from downstream_mpc.wm_mpc_controller import _refined_rate
    from agents.v3.slot_worker import isolated
    from agents.dsl_spec import project_simplex
    from eval_suite import panel,candidates
    old,cfg,source = _controller_inputs()
    model = candidates.Candidate(source["modules"])
    i,j,k,m=(cfg[key] for key in ("src_node","dst_node","link_type","subnet_id"))
    keys=((i*len(old["alive"])+j)*3+k)[None,:]
    with isolated():
        for t in range(1,4):
            act=panel.action_at(cfg,t)
            req=np.minimum(old["queue_mb"]+cfg["arrival_rate_mbps"],act["flow_rate_req"])
            share=project_simplex(act["slice_w_req"])[i,m]
            old=model.step(old,act,cfg)
            cap=old["cap_mbps"][i,j,k]
            predicted=_refined_rate(keys,req[None,:],share[None,:],cap[None,:],source["params"]["service"])
            np.testing.assert_array_equal(predicted[0],old["flow_rate_mbps"])


@pytest.mark.parametrize("relay,width",[(False,4),(True,16)])
def test_horizon_clock_and_visible_joint_actions(relay,width):
    from downstream_mpc.wm_mpc_controller import Planner
    old,cfg,source=_controller_inputs()
    planner=Planner("full",old,cfg,relay=relay,source=source)
    receipt=None
    c2=old["cap_mbps"][...,0].copy()
    c2[::2,1::2]=0.
    seen=[]
    for t in range(1,21):
        action,r,row=planner.decide(receipt)
        seen.append(row["h_safe"])
        assert not row["fallback"]
        assert len(row["candidate_costs"]) == (1 if row["fallback"] else width)
        assert len(set(row["candidate_sha256"])) == width
        np.testing.assert_array_equal(action.flow_rate_req,row["flow_rate_req"])
        assert np.all((action.flow_rate_req>=0.) & (action.flow_rate_req<=planner.cap_limit))
        assert np.all(action.slice_w_req.sum(axis=1)<=1.+1.e-12)
        if relay:
            hops=r>=0
            assert (c2[cfg["src_node"][hops],r[hops]]>0.).all()
        else:
            assert r is None
        receipt=(t,c2)
    assert seen[:6]==[None]*6 and max(x for x in seen if x is not None)>1
    with pytest.raises(ValueError):
        planner.decide((7,c2))


def test_planner_old_stock_does_not_create_an_aoi_update():
    from downstream_mpc.wm_mpc_controller import Planner
    old,cfg,source=_controller_inputs()
    planner=Planner("full",old,cfg,relay=True,source=source)
    planner.debt[0]=.01
    planner.batches[0]=((.01,0,3.,1.),)
    planner.age[0]=4.
    planner.owner[0]=next(i for i in range(planner.n) if i not in (planner.s[0],planner.d[0]))
    w=np.full_like(planner.base,1./planner.m)
    cap=np.full_like(old["cap_mbps"],20.)
    planner._score((w[None],planner.k[None],planner.direct[None],planner.cap_limit[None]),cap[None])
    assert planner.debt[0]==0. and planner.age[0]==5.
    assert planner.batches[0] == ()


def test_switch_cost_per_horizon_slot_is_invariant_to_node_labels():
    from downstream_mpc.wm_mpc_controller import _switching,COSTS
    old=(np.array([[.4,.6]]),np.array([0]),np.array([-1]),np.array([4.]))
    plans=(np.array([[[.2,.8]],[[.2,.8]]]),np.array([[1],[2]]),np.array([[2],[30]]),np.array([[2.],[6.]]))
    np.testing.assert_allclose(_switching(plans,old,7),np.full(2,7*COSTS["switching"]*(.4+2+2+2)))


@pytest.mark.parametrize("dt", [.5,1.])
def test_partial_service_uses_exact_cohorts_and_drops_newest(dt):
    batches = ((2.,1,5.,.6), (3.,2,12.,.9))
    retained, ms, ok = serve_fifo(batches,3,dt,4.,1.,5.,19.,.8)
    assert (ms,ok) == pytest.approx((5.+2000.*dt,.6))
    assert retained == ((1.,1,5.,.6), (3.,2,12.,.9), (1.,3,19.,.8))
    assert batches[0][0] == 2.
    kept, ms, ok = serve_fifo(retained,4,dt,0.,2.,3.,30.,1.)
    assert (ms,ok) == pytest.approx((8.5+2500.*dt,.75))
    assert kept == ((2.,2,12.,.9),(1.,3,19.,.8))
    assert serve_fifo(kept,5,dt,0.,0.,0.,25.,.7) == ((),25.,.7)


def test_severe_uncalibrated_link_falls_back_and_recovers_on_receipt():
    from downstream_mpc.wm_mpc_controller import Planner, _hash_fields
    old,cfg,source = _controller_inputs()
    planner=Planner("full",old,cfg,relay=True,source=source)
    c2=old["cap_mbps"][...,0]
    for receipt,fallback in ((None, False), ((1,.25*c2),True), ((2,c2),False)):
        action,via,row=planner.decide(receipt)
        assert row["h_safe"] is None and row["fallback"] is fallback
        assert len(row["candidate_sha256"]) == (1 if fallback else 16)
        assert row["candidate_sha256"][row["selected"]] == _hash_fields(
            action.slice_w_req,action.flow_link_override,via,action.flow_rate_req)


def test_joint_search_stays_distinct_when_all_routes_collapse():
    from downstream_mpc.wm_mpc_controller import Planner, _hash_fields
    old,cfg,source = _controller_inputs()
    planner=Planner("full",old,cfg,relay=True,source=source)
    plans=planner._routes(np.zeros_like(old["cap_mbps"]))
    assert len({_hash_fields(*row) for row in zip(*plans,strict=True)}) == 16
    assert all(np.all(row==-1) for row in plans[2])


def test_low_capacity_packing_shapes_service_but_keeps_all_arrivals():
    from downstream_mpc.wm_mpc_controller import Planner
    old,cfg,source = _controller_inputs()
    planner=Planner("full",old,cfg,relay=True,source=source)
    cap = np.zeros_like(old["cap_mbps"])
    cap[:,:,0] = 5.
    band = np.zeros_like(planner.k)
    quota,limits=planner._pack(cap,band,planner.direct,by_priority=False)
    assert np.all(limits[planner.arr > 5.] == 0.) and np.any(limits[planner.arr <= 5.] > 0.)
    assert np.all(quota.sum(axis=1)<=1.+1.e-12)
    plans = tuple(x[None] for x in (quota, band, planner.direct, limits))
    planner._score(plans,cap[None])
    np.testing.assert_allclose(planner.queue[limits==0.], planner.arr[limits==0.])
    np.testing.assert_allclose(planner.queue[limits>0.], 0., atol=1.e-10)


def test_model_path_advances_from_own_prediction_without_mutating_inputs():
    from downstream_mpc.wm_mpc_controller import Planner
    old,cfg,source = _controller_inputs()
    old["pos"][:2]=[[0.,0.,600.],[18002.,0.,600.]]
    old["vel"][:2]=[[0.,0.,0.],[-1.,0.,0.]]
    old["cap_mbps"].fill(0.)
    planner=Planner("full",old,cfg,relay=True,source=source)
    path=planner._channels(None,2,None)
    assert path[0,0,1,0]==0. and path[1,0,1,0]>0.
    assert old["pos"][1,0]==18002. and not old["cap_mbps"].any()
    assert planner.state["pos"][1,0]==18000.
    planner.t = 1
    links = path[1,:,:,0]
    lower = np.zeros((1,len(links)))
    assert not planner._channels((1,links),1,lower).any()
    np.testing.assert_array_equal(path[1],planner._nominal[1])



def test_u5_rejects_unpaired_or_slow_decision():
    from downstream_mpc.wm_mpc_controller import adjudicate,REGIMES,SEEDS,POLICIES,REQUESTS
    from itertools import product
    rows=[dict(regime=g,requests=n,seed=s,policy=p,pair=f"{g}/{n}/{s}",max_channels=105,
               msr=.7 if p=="full" else .5,capacity_mbps=120. if p=="full" else 100.,
               slots_ge100=1,decision_ms=[10.]*50,fallback_slots=10,relay_flow_slots=5)
          for g,n,s,p in product(REGIMES,REQUESTS,SEEDS,POLICIES)]
    assert adjudicate(rows)["decision"]=="GO"
    next(r for r in rows if r["policy"]=="full")["decision_ms"][10]=50.
    assert adjudicate(rows)["reason"]==["latency"]
    rows[0]["pair"]="unpaired"
    with pytest.raises(ValueError):
        adjudicate(rows)


def _env(**settings):
    scene = dict(feedback._case(), horizon=8, area_m=1800.)
    scene.update(settings)
    env = AeroNetTruthEnv(scene)
    env.reset(seed=670001)
    return env


def _same(left, right):
    for field in fields(left):
        a, b = getattr(left, field.name), getattr(right, field.name)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and a.shape == b.shape
            assert a.tobytes() == b.tobytes(), field.name
        else:
            assert a == b, field.name


def _action(env, relay=1, share=1.):
    """Isolate one high-rate flow on the low-frequency band."""
    act = env.default_action()
    f = env.flows[0]
    assert relay not in (f.src_node, f.dst_node)
    act.slice_w_req.fill(0.)
    act.slice_w_req[f.src_node, f.subnet_id] = 1.
    act.slice_w_req[relay, f.subnet_id] = share
    act.flow_link_override = np.zeros(env.n_flows, dtype=np.int64)
    act.flow_rate_req = np.zeros(env.n_flows)
    act.flow_rate_req[0] = 20.
    return act


def _route(env, relay=1):
    route = np.full(env.n_flows, -1, dtype=np.int64)
    route[0] = relay
    visible = np.zeros((env.n_nodes, env.n_nodes), dtype=bool)
    src = env.flows[0].src_node
    for j, row in env.get_local_obs(src).link_summaries.items():
        visible[src, j] = "cap_c2" in row
    return route, visible


def test_relay_absent_is_bitwise_native_through_churn_and_history():
    reference = _env(node_churn_ratio=.1, node_churn_step=3, churn_duration_steps=2,
                     bw_scale_ood=.25, ood_start_t=3)
    plant = RelayPlant(deepcopy(reference))
    for t in range(8):
        action = reference.default_action()
        action.flow_link_override = (np.arange(reference.n_flows) + t) % 3
        expected, metrics = reference.step(action)
        actual, received = plant.step(action, None)
        _same(expected, actual)
        assert metrics == received and not plant.relay_debt_mb.any()
        assert reference.rng.bit_generator.state == plant.env.rng.bit_generator.state
        actual.pos.fill(-1.)
        _same(reference.state, plant.env.state)


def test_hop_batches_contend_only_on_the_same_plan_directed_link_and_slice():
    # The first pair compete on an overloaded slice. The opposite direction
    # and the other band remain independent, as does a second candidate.
    src, dst, band, sub = [0, 0, 1, 0], [1, 1, 0, 1], [0, 0, 0, 1], [0] * 4
    demand, prio, cap = [4., 4., 2., 2.], [1., 3., 1., 1.], [10.] * 4
    weights = np.array([[[.4, .6], [1., 0.]], [[1., 0.], [1., 0.]]])
    rates = allocate_hops(src, dst, band, sub, demand, prio, cap, weights)
    np.testing.assert_allclose(rates, [[1., 3., 2., 2.], [4., 4., 2., 2.]])
    for p, w in enumerate(weights):
        np.testing.assert_array_equal(rates[p], allocate_hops(src, dst, band, sub, demand, prio, cap, w))
    # Node over-request uses the entire link denominator even across slices.
    rates = allocate_hops([0, 0], [1, 1], [0, 0], [0, 1], [4., 4.], [1., 1.],
                          [10., 10.], [[1., 1.], [0., 0.]])
    np.testing.assert_allclose(rates, [2.5, 2.5])


def test_invalid_or_unseen_relay_is_atomic_even_at_a_churn_boundary():
    env = _env(node_churn_ratio=.2, node_churn_step=2)
    plant = RelayPlant(env)
    act = _action(env)
    route, seen = _route(env)
    with pytest.raises(ValueError):
        plant.step(act, route, visible=seen)
    plant.step(act)
    before, rng = env.get_global_state(), deepcopy(env.rng.bit_generator.state)
    route, seen = _route(env)
    for bad in (route[:-1], route.astype(float), route.astype(bool), np.full_like(route, -2),
                np.full_like(route, env.n_nodes), np.full_like(route, env.flows[0].src_node),
                np.full_like(route, env.flows[0].dst_node)):
        with pytest.raises(ValueError):
            plant.step(act, bad, visible=seen)
    for wrong in (None, seen[0], seen.astype(int), np.zeros_like(seen)):
        with pytest.raises(ValueError):
            plant.step(act, route, visible=wrong)
    act.flow_rate_req[0] = -1.
    with pytest.raises(ValueError):
        plant.step(act, route, visible=seen)
    _same(before, env.state)
    assert rng == env.rng.bit_generator.state and not plant.relay_debt_mb.any()


@pytest.mark.parametrize("dt", [.5, 1.])
def test_bottleneck_two_propagation_delays_and_relay_fifo(dt):
    env = _env(dt_s=dt)
    plant = RelayPlant(env)
    prev, _ = plant.step(_action(env))
    route, seen = _route(env)
    state, metrics = plant.step(_action(env, share=.1), route, visible=seen)
    f = env.flows[0]
    i, j = f.src_node, f.dst_node
    first = min(f.arrival_rate_mbps + prev.queue_mb[0] / dt, state.cap_mbps[i, 1, 0])
    rate = min(first, state.cap_mbps[1, j, 0] * .1)
    assert 0. < rate < first
    assert state.flow_rate_mbps[0] == pytest.approx(rate)
    assert plant.relay_debt_mb[0] == pytest.approx((first - rate) * dt)
    meters = sum(max(10., np.linalg.norm(state.pos[u] - state.pos[v])) for u, v in ((i, 1), (1, j)))
    delay = 1000. * (meters / SPEED_OF_LIGHT_MPS + state.queue_mb[0] / first + plant.relay_debt_mb[0] / rate)
    assert state.flow_delay_ms[0] == pytest.approx(delay)
    assert metrics.active_dedicated_channels == int(state.flow_sla_ok.sum())
    assert metrics.cvr_violations == 0 and metrics.extra["balance_error_mb"] < 1e-9
    assert state.report_history[-1].sample_step == prev.step_t
    reported = np.frombuffer(state.report_history[-1].delay_ms, dtype=np.float64)
    np.testing.assert_array_equal(reported, np.where(state.flow_delivered, state.flow_delay_ms, -1.))


@pytest.mark.parametrize("dt", [.5,1.])
def test_partial_relay_drain_uses_the_oldest_first_hop_only(dt):
    env = _env(dt_s=dt)
    plant = RelayPlant(env)
    plant.step(_action(env))
    route, seen = _route(env)
    oldest, _ = plant.step(_action(env, share=0.), route, visible=seen)
    first_stock = plant.relay_debt_mb[0]
    route, seen = _route(env)
    plant.step(_action(env, share=0.), route, visible=seen)
    assert plant.relay_debt_mb[0] > first_stock > dt
    action = _action(env)
    action.flow_rate_req[0] = 1.
    after, _ = plant.step(action, np.full_like(route, -1))
    src, dst = env.flows[0].src_node, env.flows[0].dst_node
    metres = (max(10., np.linalg.norm(oldest.pos[src] - oldest.pos[1]))
              + max(10., np.linalg.norm(after.pos[1] - after.pos[dst])))
    assert after.flow_rate_mbps[0] == 1. and not after.flow_delivered[0]
    # This first hop has no source backlog. The entire transmitted volume
    # was at the relay two slots ago, despite an intervening newer arrival.
    assert oldest.queue_mb[0] == 0.
    expected = 1000. * (metres / SPEED_OF_LIGHT_MPS + 2.*dt + plant.relay_debt_mb[0])
    assert after.flow_delay_ms[0] == pytest.approx(expected, abs=1.e-8)


def test_switch_drains_old_relay_without_teleporting_or_refreshing_aoi():
    env = _env()
    plant = RelayPlant(env)
    plant.step(_action(env))
    route, seen = _route(env)
    old, _ = plant.step(_action(env, share=0.), route, visible=seen)
    debt = plant.relay_debt_mb
    assert debt[0] > 0. and plant.relay_node[0] == 1
    assert not old.flow_delivered[0] and old.flow_rate_mbps[0] == 0.
    plant.relay_debt_mb.fill(0.)
    assert plant.relay_debt_mb[0] == debt[0]
    # A None transaction stays bitwise native even with outstanding stock.
    reference = deepcopy(env)
    passthrough, meta = plant.step(_action(env))
    expected, native = reference.step(_action(reference))
    _same(passthrough, expected)
    assert meta == native and plant.relay_debt_mb[0] == debt[0]
    direct = np.full(env.n_flows, -1, dtype=np.int64)
    blocked, _ = plant.step(_action(env, share=0.), direct)
    assert blocked.flow_rate_mbps[0] == 0. and plant.relay_debt_mb[0] == debt[0]
    after, metrics = plant.step(_action(env), direct)
    assert metrics.extra["draining_flows"] == 1
    assert after.flow_rate_mbps[0] == pytest.approx(debt[0] / env.dt_s)
    assert not plant.relay_debt_mb.any() and plant.relay_node[0] == -1
    assert not after.flow_delivered[0] and after.flow_aoi_s[0] == blocked.flow_aoi_s[0] + env.dt_s
    np.testing.assert_allclose(blocked.queue_mb + debt + env._flow_cache["arr_rate"] * env.dt_s,
                               after.queue_mb + after.drop_mb + after.flow_rate_mbps * env.dt_s)
    native = deepcopy(env)
    _same(plant.step(_action(env))[0], native.step(_action(native))[0])


def test_relay_departure_charges_debt_as_loss_and_preserves_paired_draws():
    env = _env(relay_failure_step=3, relay_node_id=1)
    twin = deepcopy(env)
    plant = RelayPlant(env)
    plant.step(_action(env))
    twin.step(_action(twin))
    route, seen = _route(env)
    plant.step(_action(env, share=0.), route, visible=seen)
    twin.step(_action(twin, share=0.))
    debt = plant.relay_debt_mb[0]
    assert debt > 0.
    after, metrics = plant.step(_action(env), np.full_like(route, -1))
    paired, _ = twin.step(_action(twin))
    assert not after.alive[1] and after.drop_mb[0] == pytest.approx(debt)
    assert metrics.extra["relay_drop_mb"] == pytest.approx(debt)
    assert not plant.relay_debt_mb.any() and after.flow_plr[0] == 1.
    for name in ("alive", "pos", "vel", "energy", "sinr_linear", "cap_mbps", "jam_power_w"):
        np.testing.assert_array_equal(getattr(paired, name), getattr(after, name))


def test_relay_overflow_and_reset_record_all_arrivals():
    env = _env(max_queue_mb=1.)
    plant = RelayPlant(env)
    plant.step(_action(env))
    route, seen = _route(env)
    state, metrics = plant.step(_action(env, share=0.), route, visible=seen)
    assert plant.relay_debt_mb[0] == 1.
    assert state.drop_mb[0] == pytest.approx(env.flows[0].arrival_rate_mbps - 1.)
    assert metrics.extra["relay_drop_mb"] == pytest.approx(state.drop_mb[0])
    plant.reset(seed=670002)
    assert not plant.relay_debt_mb.any() and (plant.relay_node == -1).all()


def test_routed_replay_is_reproducible_with_a_partial_drain_and_rate_cap():
    a = RelayPlant(_env(node_churn_ratio=.1, node_churn_step=5))
    b = RelayPlant(_env(node_churn_ratio=.1, node_churn_step=5))
    for slot, share in enumerate((1., 0., 1., 1., 1.), 1):
        action = _action(a.env, share=share)
        route, seen = _route(a.env) if slot == 2 else (np.full(a.env.n_flows, -1), None)
        if slot == 3:
            action.flow_rate_req[0] = 1.
        actual, ma = a.step(action, route, visible=seen)
        replay, mb = b.step(deepcopy(action), deepcopy(route), visible=deepcopy(seen))
        _same(actual, replay)
        assert ma == mb
        np.testing.assert_array_equal(a.relay_debt_mb, b.relay_debt_mb)
        if slot == 3:
            assert actual.flow_rate_mbps[0] == pytest.approx(1.)
            assert a.relay_debt_mb[0] > 0.
