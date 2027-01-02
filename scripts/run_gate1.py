"""Record one Windows Gate 1 pytest invocation and its complete combined log.

Run from the project root with the project's Python 3.12 interpreter.
Measurements are accepted at the displayed precision. No retries or averaging.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
TEST = "scripts/benchmark_truth.py"
LIMITS = {64: (42, 50), 128: (1024, 120)}
RSS_LIMIT = 1_000_000_000
TIMING = re.compile(
    r"\[Gate 1\] (\d{1,6}) nodes x (\d{1,6}) steps x (\d{1,6}) flows, seed=(\d{1,12}), "
    r"(\d{1,12}(?:\.\d{1,9})?) ms, peak RSS=(\d{1,20}) B"
)
C4 = re.compile(r"\[C4\] A07 t=3, observers=\[(\d{1,2}(?:, \d{1,2})*)\], state pairs=(\d{1,6}), levels=0/1/2")


def fingerprint() -> dict:
    """Hash sorted relative paths and UTF-8 text normalized to LF, including scenario inputs."""
    patterns = ("truth_bench/*.py", "truth_bench/scenarios/*.yaml", "tests/*.py",
                "scripts/*audit*.py", "scripts/profile_truth_bench.py", "scripts/run_gate1.py", TEST,
                "pyproject.toml")
    files = sorted({p.relative_to(ROOT).as_posix() for pat in patterns for p in ROOT.glob(pat)})
    source, inputs = hashlib.sha256(), hashlib.sha256()
    count = 0
    for name in files:
        data = (ROOT / name).read_text(encoding="utf-8").encode("utf-8")
        block = name.encode("utf-8") + b"\0" + data + b"\0"
        source.update(block)
        if name.endswith(".yaml"):
            inputs.update(block)
            count += 1
    return dict(source_sha256=source.hexdigest(), inputs_sha256=inputs.hexdigest(),
                scenario_count=count, files=files)


def parse_output(raw: bytes) -> dict:
    """Read only the test's diagnostic lines. Preserve the original bytes in the log."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", raw.decode("utf-8", errors="replace"))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    errors, timings = [], []
    for line in lines:
        if not line.startswith("[Gate 1]"):
            continue
        match = TIMING.fullmatch(line)
        if not match:
            errors.append("Malformed timing diagnostic")
            continue
        nodes, steps, flows, seed = map(int, match.groups()[:4])
        elapsed, peak = float(match[5]), int(match[6])
        expected_seed, limit = LIMITS.get(nodes, (None, None))
        if (steps, flows, seed) != (50, 100, expected_seed):
            errors.append(f"Unexpected workload for {nodes} nodes")
        if limit is None or not 0. < elapsed < limit:
            errors.append(f"Timing limit missed for {nodes} nodes")
        if not 0 < peak < RSS_LIMIT:
            errors.append(f"Peak working set limit missed for {nodes} nodes")
        timings.append(dict(nodes=nodes, steps=steps, flows=flows, seed=seed, elapsed_ms=elapsed,
                            limit_ms=limit, peak_rss_bytes=peak, rss_limit_bytes=RSS_LIMIT))
    if sorted(row["nodes"] for row in timings) != sorted(LIMITS):
        errors.append("Expected one timing each for 64 and 128 nodes")

    samples = [line for line in lines if line.startswith("[C4]")]
    check = C4.fullmatch(samples[0]) if len(samples) == 1 else None
    c4 = None
    if check:
        observers = list(map(int, check[1].split(", ")))
        pairs = int(check[2])
        c4 = dict(scenario="A07", step=3, observers=observers, state_pairs=pairs,
                  levels=[0, 1, 2], comparisons=3 * pairs)
        if (len(set(observers)) != len(observers) or not set(observers) <= set(range(0, 32, 4))
                or pairs < 100 or pairs != 100 * len(observers)):
            errors.append("Inconsistent C4 observer or sample counts")
    else:
        errors.append("Missing, duplicated or malformed C4 diagnostic")

    # Eight cases in the current test module, including its parametrizations.
    final = lines[-1].strip("= ") if lines else ""
    summary = re.fullmatch(r"\d+ passed(?:, \d+ warnings?)? in [0-9.]+s(?: \([0-9:]+\))?", final)
    count = re.search(r"\b(\d{1,6}) passed\b", final)
    passed = int(count[1]) if count else None
    if not summary or passed is None or passed < 8:
        errors.append("Missing full passing pytest summary")
    return dict(timings=timings, c4=c4, pytest_passed=passed, errors=errors)


def run_once() -> dict:
    folder = ROOT / "results/benchmarks/gate1"
    folder.mkdir(parents=True, exist_ok=True)
    start = datetime.now(timezone.utc)
    log = folder / f"{start:%Y%m%dT%H%M%S.%fZ}_{uuid4().hex}.log"
    command = [sys.executable, "-m", "pytest", TEST, "-q", "-s", "--tb=short"]
    record = dict(utc=start.isoformat(), executable=sys.executable, python=sys.version.split()[0],
                  platform=sys.platform, command=command, log=log.relative_to(ROOT).as_posix(),
                  exit_code=None, passed=False)
    errors = []
    with log.open("xb") as stream:
        try:
            record.update(fingerprint())
            record["versions"] = {pkg: importlib.metadata.version(pkg) for pkg in
                                  ("pytest", "numpy", "scipy", "networkx", "pyyaml", "psutil")}
            if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
                errors.append("Windows Python 3.12 required")
            else:
                record["windows_build"] = sys.getwindowsversion().build
                # Only pass local runtime settings. Exclude API keys and pytest selectors.
                allow = {"SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "PATH", "PATHEXT",
                         "USERPROFILE", "LOCALAPPDATA", "APPDATA", "NUMBER_OF_PROCESSORS",
                         "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"}
                env = {k: v for k, v in os.environ.items() if k.upper() in allow}
                result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                        env=env, check=False)
                record["exit_code"] = result.returncode
                if result.returncode != 0:
                    errors.append(f"pytest exited with {result.returncode}")
            if record["scenario_count"] != 20:
                errors.append("Expected 20 scenario inputs")
            if record["source_sha256"] != fingerprint()["source_sha256"]:
                errors.append("Source or input changed during the attempt")
        except (OSError, ValueError, importlib.metadata.PackageNotFoundError,
                subprocess.SubprocessError, KeyboardInterrupt) as exc:
            # Exceptions can include private environment values. Keep only the error type.
            errors.append(type(exc).__name__)

    raw = log.read_bytes()
    record["log_sha256"] = hashlib.sha256(raw).hexdigest()
    record.update(parse_output(raw))
    record["errors"].extend(errors)
    record["passed"] = record["exit_code"] == 0 and not record["errors"]
    with (folder / "attempts.jsonl").open("a", encoding="utf-8", newline="\n") as ledger:
        ledger.write(json.dumps(record, allow_nan=False) + "\n")
    return record


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    record = run_once()
    print(json.dumps(record, allow_nan=False))
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
