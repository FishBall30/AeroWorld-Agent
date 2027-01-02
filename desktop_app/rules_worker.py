"""Persistent bounded Z3 and six-flow interpreter worker, started by the workbench."""
import json
import sys
from time import perf_counter

from agents import sandbox


def _prove(modules):
    from agents.audit_schema import AuditDomain, AuditVerdict, Finding, summary
    from agents.records import digest
    from agents.z3_verifier import _verify_payload
    started = perf_counter()
    domain = AuditDomain()
    raw = _verify_payload(dict(modules=modules, domain=domain.model_dump(mode="json"), _remaining_ms=2000))
    checks = {k: Finding.model_validate(v) for k, v in raw["checks"].items()}
    elapsed = (perf_counter() - started)*1000
    if elapsed >= 2000:
        raise TimeoutError("证书超时")
    return AuditVerdict(candidate_id="studio-" + digest(modules), source_sha256=digest(modules),
                        domain=domain, timeout_ms=2000, z3_latency_ms=elapsed,
                        syntax_ok=raw["syntax_ok"], solver_calls=raw["solver_calls"],
                        checks=checks, **summary(checks))


def _burst(source):
    """Six flows share one saturated Sens link. Test the joint slice and rate budgets."""
    from agents.interpreter import evaluate_rule
    import numpy as np
    fractions = [1/8]*4 + [1/4]*2
    inputs = [{}, {"queue": [19.]*6},
              {"los": [True]*6, "gamma": [255.]*6, "d": [480*w for w in fractions],
               "slice_w": fractions},
              {"min_gamma": 10.**.8, "mcs": 8., "bw_mhz": 60.}]
    sandbox._check_request(source, "step_comm", inputs, False)
    out = evaluate_rule(source, "step_comm", inputs)
    share, rate, cap = (np.asarray(out[k]) for k in ("slice_w", "r", "capacity"))
    if any(v.shape != (6,) or not np.isfinite(v).all() or (v < 0.).any() for v in (share, rate, cap)):
        raise ValueError("切片、速率或容量的形状或取值无效")
    ok = (share.sum() <= 1.+1e-9 and (rate <= share*cap+1e-9).all()
          and rate.sum() <= cap.min()+1e-9 and cap.max() <= 480.+1e-9)
    message = (f"同链路 6 流并发沙箱 · {'通过' if ok else '拦截'}\n"
               f"权重合计 {share.sum():.4f} / 1.0000 · 总速率 {rate.sum():.2f} / {cap.min():.2f} Mb/s")
    return bool(ok), message


def verify(source):
    from .engine_rules import _inspect
    started = perf_counter()
    result, modules, _ = _inspect(source, verifier=_prove)
    ok, detail = False, "语法失败，跳过并发重放"
    if modules:
        try:
            ok, detail = _burst(modules["step_comm"])
        except Exception as exc:
            detail = f"并发沙箱拒绝 · {exc}"
    result["burst"] = ok
    result["passed"] &= ok
    result["report"] = detail + "\n\n" + result["report"]
    result["verification_ms"] = (perf_counter() - started) * 1000
    return result


def main():
    sandbox._restrict_worker()
    for line in iter(lambda: sys.stdin.buffer.readline(sandbox._MAX_BYTES+1), b""):
        if not line.endswith(b"\n"):
            raise ValueError("Truncated request")
        try:
            command, options = json.loads(line)
            if command != "verify":
                raise ValueError("仅允许验证请求")
            response = {"result": verify(**options)}
        except Exception as exc:
            response = {"error": f"{type(exc).__name__} · {exc}"}
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
