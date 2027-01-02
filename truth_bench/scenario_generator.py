"""Canonical 20-case synthetic benchmark. Generate into a temporary directory for review."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from truth_bench.scenario_ac import build_ac_scenarios

SCENARIO_DIR = Path(__file__).resolve().parent / "scenarios"


def _matched_workload() -> dict[str, Any]:
    """An evaluator-only incident, with identical public context in all five cases."""
    return {
        "group": "B",
        "context_text": (
            "A civil survey network has missed four consecutive on-time telemetry updates. "
            "The source may request isolated tests of the affected service. Each test "
            "returns the status of the same stream for the next three slots."
        ),
        "n_nodes": 32, "n_subnets": 6, "n_flows": 108, "horizon": 50,
        "dt_s": 1., "area_m": 28000., "init_alt_m": 2800.,
        "bg_load_factor": .5, "bw_scale_nominal": 1., "bw_scale_ood": 1.,
        "ood_start_t": 9999, "terrain_peaks": [], "jammers": [],
        "matched_workload": True,
        "target_flow_id": 18, "relay_node_id": 1,
    }


def build_b_scenarios() -> list[dict[str, Any]]:
    """Keep each mechanism in configuration. The simulator never dispatches on a label."""
    cases = [
        ("B01_causal_terrain_los_occlusion", "terrain_los_occlusion", {
            "terrain_peaks": [dict(x=14000., y=14000., height_m=2400., sigma_x=1800., sigma_y=3200.)],
        }),
        ("B02_causal_multichannel_noise", "multichannel_noise", {
            "jammers": [dict(jammer_id="background", pos=[14000., 14000., 500.],
                             power_w=850., target_bands=[0, 2], mode="broadband",
                             active_start_t=0, active_end_t=50)],
        }),
        ("B03_causal_slice_congestion", "slice_quota_congestion", {
            "priority_reservation": .999,
        }),
        ("B04_causal_delay_stall", "delay_stall", {
            "virtual_delay_ms": 300.,
        }),
        ("B05_causal_relay_cascade", "relay_cascade", {
            "relay_failure_step": 1,
        }),
    ]
    return [dict(scenario_id=name, ground_truth_cause=label, **(_matched_workload() | change))
            for name, label, change in cases]


def build_all_scenarios() -> list[dict[str, Any]]:
    ac = build_ac_scenarios()
    return ac[:10] + build_b_scenarios() + ac[10:]


def write_all_scenarios(out_dir: Path = SCENARIO_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for sc in build_all_scenarios():
        p = out_dir / f"{sc['scenario_id']}.yaml"
        with open(p, "w", encoding="utf-8") as f:
            yaml.safe_dump(sc, f, sort_keys=False, allow_unicode=True)
        written.append(p)
    return written


if __name__ == "__main__":
    paths = write_all_scenarios()
    print(f"Generated {len(paths)} standardized scenarios in {SCENARIO_DIR}")
