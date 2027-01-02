"""environment checks. Local 3B generation is a separate Gate 0 requirement."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path

import httpx
import psutil
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from llm_backend.cache import LLMDiskCache


class SmokeContract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    scenario_id: str = Field(min_length=1)
    n_nodes: int = Field(ge=32, le=128)
    bw_scale: float = Field(ge=0.15, le=1.0)


def check_python() -> None:
    ver = sys.version_info
    print(f"[1/6] Python: {sys.version.split()[0]} ({sys.executable})")
    if ver[:2] != (3, 12):
        raise RuntimeError(f"Expected Python 3.12.x, got {ver.major}.{ver.minor}")


def check_memory_and_cpu() -> None:
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    rss_mb = proc.memory_info().rss / (1024**2)
    print(
        f"[2/6] CPU/RAM: {os.cpu_count()} logical cores | "
        f"Total RAM={vm.total / 1024**3:.2f} GiB, Avail={vm.available / 1024**3:.2f} GiB | "
        f"Process RSS={rss_mb:.1f} MiB"
    )
    if vm.total < 14 * 1024**3:
        raise RuntimeError("Insufficient system RAM")


def check_torch_cuda() -> None:
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support required")
    free, total = torch.cuda.mem_get_info()
    print(
        f"[3/6] PyTorch {torch.__version__} | GPU={torch.cuda.get_device_name(0)} | "
        f"Free/total VRAM={free / 1024**3:.2f}/{total / 1024**3:.2f} GiB"
    )
    # An exact BF16 reference avoids mistaking a completed kernel for a correct result.
    torch.cuda.reset_peak_memory_stats()
    a = torch.arange(1024**2, device="cuda").remainder(17).reshape(1024, 1024).bfloat16()
    b = torch.eye(1024, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        c = a @ b
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if c.dtype != torch.bfloat16 or not torch.equal(a, c):
        raise RuntimeError("CUDA BF16 matmul failed A @ I == A")
    print(
        f"      20x BF16 1024^2 matmul={dt_ms:.2f} ms | "
        f"Peak allocated={torch.cuda.max_memory_allocated() / 1024**2:.1f} MiB"
    )


def check_z3_solver() -> None:
    import z3

    t0 = time.perf_counter_ns()
    s = z3.Solver()
    s.set("timeout", 50)
    x = z3.Int("x")
    s.add(2 * x > 8, x <= 5)
    result = s.check()
    if result != z3.sat:
        raise RuntimeError(f"Z3 expected sat, got {result}")
    value = s.model().eval(x).as_long()
    dt_ms = (time.perf_counter_ns() - t0) / 1e6
    print(f"[4/6] Z3 {z3.get_version_string()} | sat, x={value} ({dt_ms:.3f} ms)")
    if value != 5 or dt_ms >= 50:
        raise RuntimeError("Z3 must return x=5 in <50 ms including model extraction")


def check_pydantic_and_cache(path: Path = ROOT / "results/cache/llm_cache.sqlite") -> str:
    model = "mock/cache-v1"
    messages = [{"role": "user", "content": "A01_smoke: 64 nodes, bandwidth scale 0.25"}]
    schema = SmokeContract.model_json_schema()

    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["model"] != model or body["messages"] != messages:
            return httpx.Response(400)
        content = '{"scenario_id":"A01_smoke","n_nodes":64,"bw_scale":0.25}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    # The transport handles every request in-process. No keys or live API are used.
    with httpx.Client(transport=httpx.MockTransport(reply), trust_env=False) as client:
        response = client.post(
            "https://mock.invalid/v1/chat/completions",
            json={"model": model, "messages": messages, "temperature": 0.0},
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
    parsed = SmokeContract.model_validate_json(content)
    if (parsed.scenario_id, parsed.n_nodes, parsed.bw_scale) != ("A01_smoke", 64, 0.25):
        raise RuntimeError("Mock returned an unexpected scenario")
    cache = LLMDiskCache(path)
    tag = hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()
    key = cache.make_key(model, messages, temperature=0.0, schema_tag=tag)
    cache.put(key, model, 0.0, content)
    hit = cache.get(key)
    if not hit or not hit.from_cache or hit.response_text != content or hit.model != model:
        raise RuntimeError("SQLite cache round trip failed")
    print(f"[5/6] Mock API, strict Pydantic JSON and SQLite OK | {path.name} | SHA256={key}")
    return key


def check_core_packages() -> None:
    pkgs = [
        "numpy",
        "scipy",
        "networkx",
        "yaml",
        "z3",
        "pydantic",
        "openai",
        "httpx",
        "matplotlib",
        "seaborn",
        "pytest",
        "torch",
        "transformers",
        "peft",
        "bitsandbytes",
        "trl",
        "accelerate",
        "psutil",
        "tqdm",
        "datasets",
        "safetensors",
    ]
    status = {p: bool(importlib.util.find_spec(p)) for p in pkgs}
    missing = [k for k, v in status.items() if not v]
    print(f"[6/6] Package Readiness: {len(pkgs) - len(missing)}/{len(pkgs)} installed | Missing={missing}")
    if missing:
        raise RuntimeError(f"Missing dependencies: {', '.join(missing)}")


def main() -> None:
    print(f"=== AeroWorld-Agent Phase 0 Hardware & Environment Audit ({platform.platform()}) ===")
    checks = (
        check_python, check_memory_and_cpu, check_torch_cuda,
        check_z3_solver, check_pydantic_and_cache, check_core_packages,
    )
    failures = []
    for check in checks:
        try:
            check()
        except Exception as exc:
            failures.append(check.__name__)
            print(f"{check.__name__} FAILED: {exc}", file=sys.stderr)
    if failures:
        raise SystemExit(f"Environment audit failed: {', '.join(failures)}")
    print("=== Environment checks passed. Local 3B generation must be verified separately. ===")


if __name__ == "__main__":
    main()
