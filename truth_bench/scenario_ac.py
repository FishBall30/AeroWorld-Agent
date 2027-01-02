"""Synthetic A/C benchmarks. Private evaluator configuration stays outside agent inputs."""
from __future__ import annotations

from hashlib import sha256
from numbers import Integral
from typing import Any


def exogenous_noise_factor(step: int, cfg: dict) -> float:
    """Return a unitless multiplier for this slot without consuming simulator RNG.

    During the held-out interval, a linear drift of 0 to 10 percentage points
    is added to a 2.5% offset and a uniform perturbation in [0, 2.5%). These
    are synthetic development settings and have no measured physical basis.
    """
    if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    if "evaluator_noise" not in cfg:
        return 1.0
    profile = cfg["evaluator_noise"]
    if not isinstance(profile, dict) or profile.get("kind") != "drift_v1":
        raise ValueError("Unknown evaluator noise profile")
    seed, first, last = profile.get("seed"), cfg.get("ood_start_t"), cfg.get("horizon")
    if (not all(isinstance(x, Integral) and not isinstance(x, bool) for x in (seed, first, last))
            or seed < 0 or not 1 <= first < last):
        raise ValueError("Invalid evaluator seed or noise interval")
    if not first <= step <= last:
        return 1.0
    # Domain-separated, slot-indexed draws keep counterfactual replays paired.
    token = f"drift_v1/{seed}/{step}".encode("ascii")
    draw = int.from_bytes(sha256(token).digest()[:4], "big") / 2**32
    drift = (int(step) - int(first)) / (int(last) - int(first))
    return 1.0 + (1.0 + 4.0 * drift + draw) / 40.0


def build_ac_scenarios() -> list[dict[str, Any]]:
    """Build ten primary A cases and five C cases. The 48-node checks are supplemental."""
    scenarios: list[dict[str, Any]] = []

    # The load factor controls synthetic arrivals, not measured utilization.
    group_a_specs = [
        ("A01_nominal_32uav_lowload", 32, 6, 108, 0.30, 1.0, 2, "orchard mapping"),
        ("A02_nominal_32uav_midload", 32, 6, 112, 0.60, 1.0, 3, "stream monitoring"),
        ("A03_nominal_32uav_highload", 32, 6, 120, 0.80, 1.0, 3, "forest surveys"),
        ("A04_nominal_32uav_7sub", 32, 7, 118, 0.30, 1.0, 4, "hillside inspection"),
        ("A05_nominal_32uav_8sub_highload", 32, 8, 124, 0.80, 0.95, 4, "weather monitoring"),
        ("A06_nominal_64uav_lowload", 64, 6, 120, 0.30, 1.0, 3, "watershed surveys"),
        ("A07_nominal_64uav_midload", 64, 8, 128, 0.60, 1.0, 4, "alpine mapping"),
        ("A08_nominal_64uav_highload", 64, 8, 136, 0.80, 0.90, 5, "trail inspection"),
        ("A09_nominal_64uav_narrowjam", 64, 6, 116, 0.60, 0.85, 3, "river mapping"),
        ("A10_nominal_64uav_8sub", 64, 8, 140, 0.60, 0.90, 4, "vegetation monitoring"),
    ]
    for sid, n_uav, n_sub, n_fl, load, bw_nom, n_peaks, application in group_a_specs:
        peaks = [
            {"x": 6000.0 + 4500.0 * k, "y": 7000.0 + ((k * 5300.0) % 16000.0), "height_m": 1100.0 + 180.0 * k, "sigma_x": 2200.0, "sigma_y": 2200.0}
            for k in range(n_peaks)
        ]
        jammers = []
        if "narrowjam" in sid:
            jammers.append({
                "jammer_id": "jam_sens_mild",
                "pos": [15000.0, 15000.0, 400.0],
                "power_w": 15.0,
                "target_bands": [2],
                "mode": "narrowband",
                "active_start_t": 5,
                "active_end_t": 50,
            })
        scenarios.append({
            "scenario_id": sid,
            "group": "A",
            "ground_truth_cause": "nominal",
            "context_text": (
                f"A synthetic aerial network supports {application} over {n_peaks} terrain peaks. "
                f"It carries {n_fl} flows across {n_sub} subnets with a background load factor "
                f"of {load:.0%} and {bw_nom:.0%} of nominal bandwidth."
            ),
            "n_nodes": n_uav,
            "n_subnets": n_sub,
            "n_flows": n_fl,
            "horizon": 50,
            "dt_s": 1.0,
            "area_m": 30000.0,
            "init_alt_m": 1650.0,
            "bg_load_factor": load,
            "bw_scale_nominal": bw_nom,
            "bw_scale_ood": bw_nom,
            "ood_start_t": 9999,
            "terrain_peaks": peaks,
            "jammers": jammers,
        })

        if sid[:3] in {"A04", "A05", "A09"}:
            scenarios[-1]["supplemental_n_nodes"] = [48]

    # Each C case has two consecutive withdrawal slots. The first removes
    # ceil(total/2) randomly chosen nodes. The second removes the remainder.
    scenarios.extend([
        {
            "scenario_id": "C01_extreme_32uav_bw25_jam",
            "group": "C",
            "evaluator_noise": {"kind": "drift_v1", "seed": 7301},
            "ground_truth_cause": "extreme_bw_compression_and_jamming",
            "context_text": "A river survey uses 32 aerial nodes. Bandwidth falls to 25% at step 20. Five nodes leave across steps 25 and 26.",
            "n_nodes": 32,
            "n_subnets": 6,
            "n_flows": 112,
            "horizon": 50,
            "dt_s": 1.0,
            "area_m": 30000.0,
            "init_alt_m": 1600.0,
            "bg_load_factor": 0.70,
            "bw_scale_nominal": 1.0,
            "bw_scale_ood": 0.25,
            "ood_start_t": 20,
            "node_churn_ratio": 5 / 32,
            "churn_duration_steps": 2,
            "node_churn_step": 25,
            "terrain_peaks": [
                {"x": 10000.0, "y": 15000.0, "height_m": 1500.0, "sigma_x": 2200.0, "sigma_y": 2200.0},
                {"x": 20000.0, "y": 15000.0, "height_m": 1650.0, "sigma_x": 2200.0, "sigma_y": 2200.0},
            ],
            "jammers": [
                {
                    "jammer_id": "jam_c01",
                    "pos": [15000.0, 15000.0, 500.0],
                    "power_w": 450.0,
                    "target_bands": [1, 2],
                    "mode": "broadband",
                    "active_start_t": 20,
                    "active_end_t": 50,
                }
            ],
        },
        {
            "scenario_id": "C02_extreme_64uav_bw22_churn20",
            "group": "C",
            "evaluator_noise": {"kind": "drift_v1", "seed": 7302},
            "ground_truth_cause": "extreme_bw22_and_node_churn",
            "context_text": "A watershed survey uses 64 aerial nodes. Bandwidth falls to 22% at step 20. Thirteen nodes leave across steps 25 and 26.",
            "n_nodes": 64,
            "n_subnets": 8,
            "n_flows": 128,
            "horizon": 50,
            "dt_s": 1.0,
            "area_m": 32000.0,
            "init_alt_m": 1650.0,
            "bg_load_factor": 0.75,
            "bw_scale_nominal": 1.0,
            "bw_scale_ood": 0.22,
            "ood_start_t": 20,
            "node_churn_ratio": 13 / 64,
            "churn_duration_steps": 2,
            "node_churn_step": 25,
            "terrain_peaks": [
                {"x": 9000.0, "y": 12000.0, "height_m": 1600.0, "sigma_x": 2400.0, "sigma_y": 2400.0},
                {"x": 18000.0, "y": 20000.0, "height_m": 1800.0, "sigma_x": 2400.0, "sigma_y": 2400.0},
                {"x": 24000.0, "y": 9000.0, "height_m": 1500.0, "sigma_x": 2100.0, "sigma_y": 2100.0},
            ],
            "jammers": [
                {
                    "jammer_id": "jam_c02",
                    "pos": [16000.0, 16000.0, 500.0],
                    "power_w": 550.0,
                    "target_bands": [0, 1, 2],
                    "mode": "broadband",
                    "active_start_t": 20,
                    "active_end_t": 50,
                }
            ],
        },
        {
            "scenario_id": "C03_extreme_64uav_bw28_reactive",
            "group": "C",
            "evaluator_noise": {"kind": "drift_v1", "seed": 7303},
            "ground_truth_cause": "extreme_bw28_and_reactive_jam",
            "context_text": "A forest survey uses 64 aerial nodes. Bandwidth falls to 28% at step 24. Ten nodes leave across steps 28 and 29.",
            "n_nodes": 64,
            "n_subnets": 6,
            "n_flows": 120,
            "horizon": 50,
            "dt_s": 1.0,
            "area_m": 32000.0,
            "init_alt_m": 1700.0,
            "bg_load_factor": 0.70,
            "bw_scale_nominal": 1.0,
            "bw_scale_ood": 0.28,
            "ood_start_t": 24,
            "node_churn_ratio": 10 / 64,
            "churn_duration_steps": 2,
            "node_churn_step": 28,
            "terrain_peaks": [
                {"x": 11000.0, "y": 11000.0, "height_m": 1700.0, "sigma_x": 2300.0, "sigma_y": 2300.0},
                {"x": 21000.0, "y": 21000.0, "height_m": 1750.0, "sigma_x": 2300.0, "sigma_y": 2300.0},
            ],
            "jammers": [
                {
                    "jammer_id": "jam_c03_reactive",
                    "pos": [16000.0, 16000.0, 550.0],
                    "power_w": 650.0,
                    "target_bands": [1, 2],
                    "mode": "reactive",
                    "reactive_threshold_w": 10.0,
                    "active_start_t": 24,
                    "active_end_t": 50,
                }
            ],
        },
        {
            "scenario_id": "C04_extreme_64uav_bw20_severe",
            "group": "C",
            "evaluator_noise": {"kind": "drift_v1", "seed": 7304},
            "ground_truth_cause": "extreme_bw20_dual_jammers_churn25",
            "context_text": "A hillside inspection uses 64 aerial nodes. Bandwidth falls to 20% at step 20. Sixteen nodes leave across steps 24 and 25.",
            "n_nodes": 64,
            "n_subnets": 6,
            "n_flows": 114,
            "horizon": 50,
            "dt_s": 1.0,
            "area_m": 30000.0,
            "init_alt_m": 1550.0,
            "bg_load_factor": 0.80,
            "bw_scale_nominal": 1.0,
            "bw_scale_ood": 0.20,
            "ood_start_t": 20,
            "node_churn_ratio": 16 / 64,
            "churn_duration_steps": 2,
            "node_churn_step": 24,
            "terrain_peaks": [
                {"x": 10000.0, "y": 15000.0, "height_m": 1800.0, "sigma_x": 2200.0, "sigma_y": 2600.0},
                {"x": 20000.0, "y": 15000.0, "height_m": 1700.0, "sigma_x": 2200.0, "sigma_y": 2600.0},
            ],
            "jammers": [
                {
                    "jammer_id": "jam_c04_west",
                    "pos": [9000.0, 15000.0, 500.0],
                    "power_w": 500.0,
                    "target_bands": [1, 2],
                    "mode": "broadband",
                    "active_start_t": 20,
                    "active_end_t": 50,
                },
                {
                    "jammer_id": "jam_c04_east",
                    "pos": [21000.0, 15000.0, 500.0],
                    "power_w": 500.0,
                    "target_bands": [0, 2],
                    "mode": "pulsed",
                    "active_start_t": 20,
                    "active_end_t": 50,
                },
            ],
        },
        {
            "scenario_id": "C05_extreme_128uav_scale_ood",
            "group": "C",
            "evaluator_noise": {"kind": "drift_v1", "seed": 7305},
            "ground_truth_cause": "scale_128uav_extreme_bw25",
            "context_text": "A regional mapping task uses 128 aerial nodes. Bandwidth falls to 25% at step 22. Twenty nodes leave across steps 22 and 23.",
            "n_nodes": 128,
            "n_subnets": 10,
            "n_flows": 160,
            "horizon": 50,
            "dt_s": 1.0,
            "area_m": 38000.0,
            "init_alt_m": 1750.0,
            "bg_load_factor": 0.65,
            "bw_scale_nominal": 1.0,
            "bw_scale_ood": 0.25,
            "ood_start_t": 22,
            "node_churn_ratio": 20 / 128,
            "churn_duration_steps": 2,
            "node_churn_step": 22,
            "terrain_peaks": [
                {"x": 10000.0, "y": 12000.0, "height_m": 1600.0, "sigma_x": 2600.0, "sigma_y": 2600.0},
                {"x": 20000.0, "y": 24000.0, "height_m": 1850.0, "sigma_x": 2600.0, "sigma_y": 2600.0},
                {"x": 29000.0, "y": 14000.0, "height_m": 1700.0, "sigma_x": 2400.0, "sigma_y": 2400.0},
            ],
            "jammers": [
                {
                    "jammer_id": "jam_c05",
                    "pos": [19000.0, 19000.0, 600.0],
                    "power_w": 600.0,
                    "target_bands": [1, 2],
                    "mode": "broadband",
                    "active_start_t": 22,
                    "active_end_t": 50,
                }
            ],
        },
    ])

    return scenarios
