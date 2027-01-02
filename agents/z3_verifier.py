"""Agent 3A. Verify one bounded real-valued slot or the reduced Phase 2 profile.

Call verify() or verify_bundle(). Only the child process translates candidate
expressions. The deadline covers the worker, not subsequent evidence I/O.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

import z3

from agents.audit_schema import AuditDomain, AuditVerdict, CHECKS, Finding, summary
from agents.dsl_spec import MAX_SOURCE, MODULE_SIGNATURES, validate_dsl_source
from agents.records import append_message, digest
from agents.observation_guard import guard_observation
from agents.smt_dependencies import inspect_dependencies
from agents.smt_lift import UnboundField
from agents.smt_observation import check_observation
from agents.smt_process import run_worker
from agents.smt_transition import Slot

if TYPE_CHECKING:
    from agents.agent1_decomposer import TypedMetaModel
    from agents.agent2_synthesizer import WorldModelBundle


class Indeterminate(RuntimeError):
    pass


def _query(formula, deadline, *, nonlinear=False):
    solver = z3.SolverFor("QF_NRA" if nonlinear else "QF_LRA")
    solver.add(z3.simplify(formula))
    budget = (deadline - time.perf_counter_ns()) // 1_000_000
    if budget <= 0:
        raise TimeoutError
    solver.set(timeout=int(budget))
    answer = solver.check()
    if answer == z3.unsat:
        return None
    if answer == z3.sat:
        return solver.model()
    if solver.reason_unknown() in ("timeout", "canceled"):
        raise TimeoutError
    raise Indeterminate("Solver returned unknown")


def _none(status, reason, name="module", line=1):
    return dict(status=status, reason=reason, function=name, line=line, state={})


def _abort(status, reason, name="module", line=1):
    return dict(syntax_ok=False, solver_calls=0,
                checks={k:_none(status,reason,name,line) for k in CHECKS})


def _verify_payload(payload):
    """Trusted, isolated entry point. No imports from candidate modules."""
    budget = payload["_remaining_ms"]
    deadline = time.perf_counter_ns() + budget * 1_000_000
    modules, domain = payload["modules"], AuditDomain.model_validate(payload["domain"])
    if set(modules) != set(MODULE_SIGNATURES):
        return _abort("invalid","incomplete_module_roster")
    for name, source in modules.items():
        validation = validate_dsl_source(source, strict=True)
        if not validation.valid or validation.defined_functions != (name,):
            reason = validation.errors[0] if validation.errors else "unexpected_function"
            return _abort("invalid",reason,name,validation.rule_line or 1)
    calls = 0

    def query(formula, *, nonlinear=False):
        nonlocal calls
        calls += 1
        return _query(formula,deadline,nonlinear=nonlinear)

    slot = Slot(domain,query)
    checks = {"C3":inspect_dependencies(modules,reduced=slot.reduced)}
    for code,name in (("C1","step_physics"), ("C2","step_comm"), ("mission","step_mission"),
                      ("C4","filter_observation")):
        try:
            if code == "C4":
                result = check_observation(modules[name], reduced=slot.reduced, node_id=domain.node_id,
                                           width=domain.width, query=query)
                result["function"] = name
                if result["status"] == "proved":
                    result["discharged"] = ["real_non_interference"]
                    refusal = guard_observation(modules[name],reduced=slot.reduced)
                    if refusal is not None:
                        result.update(status="unsupported",reason=refusal)
                    else:
                        result["discharged"].append("scalar_mask_structure")
            else:
                result = slot.check(code,modules[name])
        except UnboundField as exc:
            result = _none("missing",f"unbound_input:{exc.path}",name,exc.line)
        except TimeoutError:
            raise
        except (Indeterminate, ArithmeticError, z3.Z3Exception) as exc:
            result = _none("unknown",type(exc).__name__,name)
        except ValueError as exc:
            result = _none("unsupported",str(exc)[:250] or "unsupported",name)
        checks[code] = result
    return dict(syntax_ok=True, solver_calls=calls, checks=checks)


def verify(modules: dict[str,str], *, domain: AuditDomain = AuditDomain(), timeout_ms: int = 2000,
           log_path=None, candidate_id: str | None = None) -> AuditVerdict:
    """Return a structured verdict. Reject malformed requests and never trust a late result."""
    start = time.perf_counter_ns()
    if type(timeout_ms) is not int or not 1 <= timeout_ms <= 2000:
        raise ValueError("Expected an integer deadline in [1,2000] ms")
    if (type(modules) is not dict or len(modules) > 4
            or any(type(k) is not str or len(k) > 64 or type(v) is not str or len(v) > MAX_SOURCE
                   for k,v in modules.items())):
        raise ValueError("Expected at most four bounded source strings")
    domain = AuditDomain.model_validate(domain)
    sources = modules.copy()
    fingerprint = digest(sources)
    request = dict(modules=sources, domain=domain.model_dump(mode="json"))
    remaining = timeout_ms - (time.perf_counter_ns()-start + 999_999)//1_000_000
    try:
        if remaining < 1:
            raise TimeoutError
        answer = run_worker(request,timeout_ms=remaining)
    except TimeoutError:
        answer = _abort("timeout","verification_deadline")
    except RuntimeError:
        answer = _abort("unknown","worker_failure")

    def verdict(data):
        checks = {key:Finding.model_validate(value) for key,value in data["checks"].items()}
        elapsed = (time.perf_counter_ns()-start)/1e6
        return AuditVerdict(candidate_id=candidate_id or "source-"+fingerprint,
                            source_sha256=fingerprint, domain=domain, timeout_ms=timeout_ms,
                            z3_latency_ms=elapsed, syntax_ok=data["syntax_ok"], solver_calls=data["solver_calls"],
                            checks=checks, **summary(checks))

    try:
        result = verdict(answer)
    except (ValueError, TypeError, AttributeError, KeyError):
        if time.perf_counter_ns()-start < timeout_ms*1_000_000:
            result = verdict(_abort("unknown","invalid_worker_message"))
        else:
            result = verdict(_abort("timeout","verification_deadline"))
    if result.status != "timeout" and time.perf_counter_ns()-start >= timeout_ms*1_000_000:
        result = verdict(_abort("timeout","verification_deadline"))
    if log_path is not None:
        append_message(log_path,result)
    return result


def verify_bundle(bundle: WorldModelBundle, meta: TypedMetaModel, *, timeout_ms=2000, log_path=None):
    """Bind the declaration to a real Phase 2 candidate without synthesizing absent state."""
    from agents.agent1_decomposer import TypedMetaModel
    from agents.agent2_synthesizer import WorldModelBundle

    bundle = WorldModelBundle.model_validate(bundle)
    meta = TypedMetaModel.model_validate(meta)
    spec = meta.formal_contracts
    d = meta.six_dim_spec
    point = dict(n_nodes=d.space.n_nodes, n_flows=d.capability.n_dedicated_flows, n_subnets=spec.n_subnets)
    if (bundle.provenance.origin_scenario != meta.scenario_id
            or bundle.provenance.valid_param_envelope != {k:[v,v] for k,v in point.items()}
            or spec.max_queue_mb != 20. or spec.alt_bounds_m != (150.,6500.) or spec.zero_nlos != ("Sens",)):
        raise ValueError("Candidate and contract profile mismatch")
    domain = AuditDomain(profile="gate2_flow", n_subnets=spec.n_subnets)
    return verify(bundle.modules,domain=domain,timeout_ms=timeout_ms,log_path=log_path,
                  candidate_id=bundle.candidate_id)
