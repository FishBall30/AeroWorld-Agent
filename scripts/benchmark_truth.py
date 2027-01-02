"""Phase 1 Gate 1 comprehensive verification suite for AeroNet-TruthBench."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import psutil
import pytest
import yaml

from truth_bench import truth_perceptor
from truth_bench.env import AeroNetTruthEnv
from truth_bench.scenario_generator import SCENARIO_DIR, write_all_scenarios
from truth_bench.state_types import GlobalState, InterventionSpec, LinkType, LocalObservation


@pytest.fixture(scope="module", autouse=True)
def check_scenario_sources(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Compare generated YAML with the checked-in inputs without rewriting them."""
    generated = write_all_scenarios(tmp_path_factory.mktemp("scenarios"))
    checked_in = {p.name: p for p in SCENARIO_DIR.glob("*.yaml")}
    assert len(generated) == len(checked_in) == 20
    assert {p.name for p in generated} == set(checked_in)
    for path in generated:
        expected = yaml.safe_load(checked_in[path.name].read_text(encoding="utf-8"))
        assert yaml.safe_load(path.read_text(encoding="utf-8")) == expected, path.name


def test_all_20_scenarios_load_and_zero_cvr() -> None:
    yaml_files = sorted(SCENARIO_DIR.glob("*.yaml"))
    assert len(yaml_files) == 20
    for yf in yaml_files:
        env = AeroNetTruthEnv.from_yaml(yf)
        env.reset(seed=42)
        assert env.n_nodes >= 32
        assert env.n_subnets >= 6
        assert len(env.flows) >= 100
        # Run 10 steps on every scenario and verify 0 hard-constraint violations
        for _ in range(10):
            _, met = env.step()
            assert met.cvr_violations == 0, f"CVR violation in {env.scenario_id} at t={met.step_t}"


def _peak_rss_bytes() -> int:
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


_A07 = "A07_nominal_64uav_midload.yaml"
_C05 = "C05_extreme_128uav_scale_ood.yaml"


@pytest.mark.parametrize("filename,seed,flows", [(_A07, 42, 128), (_C05, 1024, 160)])
def test_original_workloads_and_churn(filename: str, seed: int, flows: int) -> None:
    env = AeroNetTruthEnv.from_yaml(SCENARIO_DIR / filename)
    env.reset(seed=seed)
    assert len(env.flows) == flows
    for step in range(1, 51):
        st, met = env.step()
        assert met.cvr_violations == 0
        assert st.flow_rate_mbps.shape == (flows,)
        if filename == _C05:
            assert (st.bw_scale < 0.30) == (step >= env.ood_start_t)
            assert (met.alive_ratio < 0.95) == (step >= env.node_churn_step)
    if filename == _C05:
        assert st.bw_scale < 0.30 and met.alive_ratio < 0.95


@pytest.mark.parametrize(
    "filename,nodes,seed,limit_ms",
    [(_A07, 64, 42, 50), (_C05, 128, 1024, 120)],
    ids=["64uav", "128uav"],
)
def test_50step_throughput_and_memory_gate(filename: str, nodes: int, seed: int, limit_ms: int) -> None:
    # changes only the flow count in memory. Time a single run of the public API.
    cfg = yaml.safe_load((SCENARIO_DIR / filename).read_text(encoding="utf-8"))
    env = AeroNetTruthEnv({**cfg, "n_flows": 100})
    env.reset(seed=seed)
    env.step()
    env.step()
    initial = env.reset(seed=seed)
    assert initial.step_t == 0 and env.n_nodes == nodes and len(env.flows) == 100

    start_ns = time.perf_counter_ns()
    for _ in range(50):
        st, met = env.step()
        assert met.cvr_violations == 0
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000
    peak_bytes = _peak_rss_bytes()
    print(f"\n[Gate 1] {nodes} nodes x 50 steps x 100 flows, seed={seed}, "
          f"{elapsed_ms:.3f} ms, peak RSS={peak_bytes} B")
    assert st.step_t == met.step_t == 50 and st.flow_rate_mbps.shape == (100,)
    assert peak_bytes < 1_000_000_000
    assert elapsed_ms < limit_ms


def test_strict_epistemic_non_interference_zero_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sample C4 at a fixed snapshot with unchanged visibility, without replaying dynamics."""
    env = AeroNetTruthEnv.from_yaml(SCENARIO_DIR / _A07)
    st = env.reset(seed=42)
    for _ in range(3):
        st, _ = env.step()

    # Capture the actual wire payload. Equal byte counts alone miss same-length changes.
    payloads: list[bytes] = []

    def capture_json(payload: dict, **kwargs) -> str:
        text = json.dumps(payload, **kwargs)
        payloads.append(text.encode("utf-8"))
        return text

    monkeypatch.setattr(truth_perceptor, "json", SimpleNamespace(dumps=capture_json))

    def observe(state: GlobalState, node_id: int, level: int) -> tuple[LocalObservation, bytes]:
        obs = truth_perceptor.extract_local_observation(
            state=state,
            node_id=node_id,
            flows=env.flows,
            subnets=env.subnets,
            link_specs=env.link_specs,
            sensor_radius_m=env.sensor_radius_m,
            aoi_max_s=env.aoi_max_s,
            compression_level=level,
        )
        assert len(payloads) == 1
        wire = payloads.pop()
        assert obs.serialized_bytes == len(wire)
        return obs, wire

    rng = np.random.default_rng(2026)
    checked_pairs = 0
    observers = []
    for node_id in range(0, 32, 4):
        visibility = truth_perceptor.compute_visibility_sets(
            st, node_id, env.subnets, env.link_specs, env.sensor_radius_m
        )
        phys, links, roles = visibility
        hidden_nodes = sorted(set(range(env.n_nodes)) - set(phys) - set(links) - {node_id})
        hidden_subnets = sorted(set(range(env.n_subnets)) - set(roles))
        if not hidden_nodes or not hidden_subnets:
            continue
        observers.append(node_id)
        baseline = [observe(st, node_id, level) for level in range(3)]
        control = st.clone()
        control.energy[node_id] *= 0.5
        assert observe(control, node_id, 0)[1] != baseline[0][1]

        for _ in range(100):
            pert = st.clone()
            pert.vel[hidden_nodes] *= rng.uniform(0.3, 0.9, (len(hidden_nodes), 1))
            pert.energy[hidden_nodes] *= rng.uniform(0.2, 0.8, len(hidden_nodes))
            # Synthetic hidden DAGs are either complete or progressing only at the root.
            closed = rng.random(len(hidden_subnets)) < 0.5
            pert.dag_progress[hidden_subnets] = closed[:, None]
            pert.dag_progress[hidden_subnets, 0] = np.where(closed, 1.0, rng.random(len(closed)))
            pert.subnet_closed[hidden_subnets] = closed
            pert.subnet_lct_s[hidden_subnets] = np.where(closed, st.step_t * env.dt_s, -1.0)
            assert not np.array_equal(pert.energy, st.energy)
            assert not np.array_equal(pert.dag_progress, st.dag_progress)
            assert truth_perceptor.compute_visibility_sets(
                pert, node_id, env.subnets, env.link_specs, env.sensor_radius_m
            ) == visibility
            for level, (original, original_wire) in enumerate(baseline):
                actual, wire = observe(pert, node_id, level)
                for field in fields(original):
                    assert getattr(actual, field.name) == getattr(original, field.name), field.name
                assert wire == original_wire
            checked_pairs += 1

    assert checked_pairs >= 100
    print(f"\n[C4] A07 t={st.step_t}, observers={observers}, state pairs={checked_pairs}, levels=0/1/2")


def test_ssib_compression_reduces_observation_bytes() -> None:
    env = AeroNetTruthEnv.from_yaml(SCENARIO_DIR / "C01_extreme_32uav_bw25_jam.yaml")
    env.reset(seed=42)
    env.step()
    obs_full = env.get_local_obs(node_id=0, compression_level=0)
    obs_mid = env.get_local_obs(node_id=0, compression_level=1)
    obs_low = env.get_local_obs(node_id=0, compression_level=2)
    assert obs_low.serialized_bytes <= obs_mid.serialized_bytes <= obs_full.serialized_bytes


def test_causal_intervention_zero_side_effect_and_discriminability() -> None:
    """Verify intervene() does not mutate live env state AND distinguishes terrain LoS vs jamming."""
    # Paired synthetic initial states, both using the actual monitored service.
    env_b01 = AeroNetTruthEnv.from_yaml(SCENARIO_DIR / "B01_causal_terrain_los_occlusion.yaml")
    st0 = env_b01.reset(seed=42)
    assert not bool(st0.los_mat[0, 1]), "Expected ridge occlusion between node 0 and 1 in B01"
    assert st0.cap_mbps[0, 1, LinkType.SENS] == 0.0, "Strict NLoS zero capacity violated on Sens link"

    snap_pos_before = env_b01.state.pos.copy()
    probe_alt = InterventionSpec(
        probe_id="p_alt",
        intervention_type="alt_delta_m",
        target_node_id=0,
        value=900.0,
    )
    res_alt = env_b01.intervene(probe_alt, horizon=2)
    # Zero side effect on live env
    assert np.array_equal(env_b01.state.pos, snap_pos_before)
    # Raising node 0 above ridge clears LoS and restores Sens link capacity!
    assert bool(res_alt.trajectory[0].los_mat[0, 1]) is True
    assert res_alt.trajectory[0].cap_mbps[0, 1, LinkType.SENS] > 0.0
    assert res_alt.trajectory[0].flow_sla_ok[18]

    # Require a strict difference on the matched edge. Equality cannot diagnose a cause.
    env_b02 = AeroNetTruthEnv.from_yaml(SCENARIO_DIR / "B02_causal_multichannel_noise.yaml")
    env_b02.reset(seed=42)
    fid = env_b02.cfg["target_flow_id"]
    assert (env_b02.flows[fid].src_node, env_b02.flows[fid].dst_node) == (0, 1)
    probe_hop = InterventionSpec(
        probe_id="p_hop",
        intervention_type="freq_hop_band",
        target_flow_id=fid,
        value=float(LinkType.COOP),
    )
    res_null = env_b02.intervene(InterventionSpec(probe_id="p_null", intervention_type="noop"), horizon=2)
    res_hop = env_b02.intervene(probe_hop, horizon=2)
    assert res_hop.trajectory[0].flow_rate_mbps[fid] > res_null.trajectory[0].flow_rate_mbps[fid]
    assert res_hop.trajectory[0].flow_sla_ok[fid] and not res_null.trajectory[0].flow_sla_ok[fid]
