"""Collect timing variability for development, separate from Gate 1."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import psutil
import scipy
import yaml

from truth_bench import SCENARIO_DIR, AeroNetTruthEnv

ROOT = Path(__file__).resolve().parents[1]
CASES = (("A07_nominal_64uav_midload", 42, 64, 50), ("C05_extreme_128uav_scale_ood", 1024, 128, 120))


def source_digest() -> str:
    """Bind the measurement to the simulator, both inputs and this timing script."""
    paths = [Path(__file__), *sorted(SCENARIO_DIR.parent.glob("*.py"))]
    paths.extend(SCENARIO_DIR / f"{case[0]}.yaml" for case in CASES)
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode() + b"\0" + path.read_text(encoding="utf-8").encode() + b"\0")
    return digest.hexdigest()


def measure(name: str, seed: int, nodes: int, limit_ms: int) -> dict:
    cfg = yaml.safe_load((SCENARIO_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    env = AeroNetTruthEnv({**cfg, "n_flows": 100})
    env.reset(seed)
    env.step()
    env.step()
    initial = env.reset(seed)
    if initial.step_t or env.n_nodes != nodes or len(env.flows) != 100:
        raise ValueError("Unexpected benchmark dimensions")
    start = perf_counter_ns()
    for _ in range(50):
        state, metrics = env.step()
        if metrics.cvr_violations:
            raise ValueError(f"{name} failed a runtime check at {state.step_t}")
    elapsed = (perf_counter_ns() - start) / 1e6
    if state.step_t != 50 or state.flow_rate_mbps.shape != (100,):
        raise ValueError("Incomplete rollout")
    peak = psutil.Process().memory_info().peak_wset
    return dict(scenario=name, seed=seed, nodes=nodes, flows=100, steps=50, warmup_steps=2,
                elapsed_ms=elapsed, limit_ms=limit_ms, peak_rss_bytes=peak,
                within_limits=elapsed < limit_ms and peak < 1_000_000_000)


def main() -> None:
    if sys.platform != "win32":
        raise RuntimeError("Run on Windows for peak working set measurements")
    log = ROOT / "results/benchmarks/phase1_timing.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    run = dict(utc=datetime.now(timezone.utc).isoformat(), source_sha256=source_digest(),
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               platform=platform.platform(), logical_cores=psutil.cpu_count())
    samples = {case[0]: [] for case in CASES}
    # Five pairs of AB/BA runs expose order effects. Keep misses in the log.
    with log.open("a", encoding="utf-8") as stream:
        for repeat in range(10):
            for case in (CASES if repeat % 2 == 0 else CASES[::-1]):
                record = run | {"repeat": repeat + 1} | measure(*case)
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
                samples[case[0]].append(record)
    for name, records in samples.items():
        times = [r["elapsed_ms"] for r in records]
        count = sum(r["within_limits"] for r in records)
        print(f"{name} min/median/max {min(times):.3f}/{np.median(times):.3f}/{max(times):.3f} ms, "
              f"within limits {count}/{len(records)}, peak {max(r['peak_rss_bytes'] for r in records)} B")


if __name__ == "__main__":
    main()
