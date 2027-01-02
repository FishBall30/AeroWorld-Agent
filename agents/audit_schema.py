"""proof scope and strictly validated verdict messages."""
from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from agents.records import Strict

Status = Literal["proved", "violated", "missing", "unsupported", "vacuous", "timeout", "unknown", "invalid"]
CHECKS = ("C1", "C2", "C3", "C4", "mission")
NAMES = dict(C1="C1_kinematics_energy", C2="C2_shannon_slice_queue",
             C3="C3_layer_acyclic", C4="C4_non_interference", mission="progress_range")
ORDER = ("violated", "invalid", "timeout", "unknown", "vacuous", "unsupported", "missing", "proved")


class AuditDomain(Strict):
    """One configuration at a time. A symbolic bandwidth times gamma's envelope is nonlinear."""
    profile: Literal["slot", "gate2_flow"] = "slot"
    link: Literal["C2", "Coop", "Sens"] = "Sens"
    eta: float = Field(default=1., ge=.15, le=1.)
    gamma_lo: float = Field(default=0., ge=0., le=1023.)
    gamma_hi: float = Field(default=1023., ge=0., le=1023.)
    n_subnets: int = Field(default=6, ge=6, le=10)
    node_id: int = Field(default=0, ge=0, lt=128)
    width: int = Field(default=2, ge=2, le=4)

    @model_validator(mode="after")
    def nonempty(self):
        if self.gamma_lo > self.gamma_hi:
            raise ValueError("Empty SINR interval")
        return self


class Finding(Strict):
    status: Status
    reason: str = Field(min_length=1)
    function: str
    line: int = Field(ge=1)
    state: dict
    reads: dict[str, list[str]] = Field(default_factory=dict)
    discharged: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_witness(self):
        if (self.status == "violated") != bool(self.state):
            raise ValueError("Only violations carry a witness")
        return self


class MinimalCTI(Strict):
    contract_id: str
    faulty_function: str
    faulty_line: int = Field(ge=1)
    counterexample_state: dict
    diagnostic_hint: str


def summary(checks):
    status = min((v.status for v in checks.values()), key=ORDER.index)
    all_proved = lambda keys: all(checks[k].status == "proved" for k in keys)
    cti = None
    for code in CHECKS:
        item = checks[code]
        if item.status == "violated":
            cti = MinimalCTI(contract_id=NAMES[code], faulty_function=item.function, faulty_line=item.line,
                             counterexample_state=item.state, diagnostic_hint=item.reason)
            break
    return dict(status=status, passed=status == "proved", minimal_cti=cti,
                z3_invariants_passed=all_proved(("C1", "C2", "C3")),
                z3_non_interference_passed=all_proved(("C4",)))


def proved_fields(code, domain):
    return {
        "C1": ["defined", "altitude.z", "energy.energy", "inactive_velocity.velocity", "speed.velocity"],
        "C2": ["defined", "queue.queue", "negative_slice.slice_w", "slice_sum.slice_w",
               "negative_capacity.capacity", "negative_rate.r",
               *(["blocked_service.r", "blocked_service.capacity"] if domain.link == "Sens" else []),
               "rate_capacity.r", "capacity_upper"],
        "C4": ["real_non_interference", "scalar_mask_structure"],
        "mission": ["defined", "progress.p"],
    }[code]


class AuditVerdict(Strict):
    kind: Literal["agent3a"] = "agent3a"
    candidate_id: str = Field(min_length=1)
    source_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    domain: AuditDomain
    syntax_ok: bool
    checks: dict[str, Finding]
    status: Status
    passed: bool
    minimal_cti: MinimalCTI | None
    z3_invariants_passed: bool
    z3_non_interference_passed: bool
    z3_latency_ms: float = Field(ge=0.)
    timeout_ms: int = Field(ge=1, le=2000)
    solver_calls: int = Field(ge=0)
    redteam_worst_case: None = None
    process_reward_vec: None = None

    @model_validator(mode="after")
    def consistent(self):
        if set(self.checks) != set(CHECKS) or any(
                getattr(self, k) != v for k, v in summary(self.checks).items()):
            raise ValueError("Verdict is inconsistent with obligations")
        if not self.syntax_ok and any(v.status not in ("invalid", "unknown", "timeout") for v in self.checks.values()):
            raise ValueError("A syntax check is required before evaluation")
        if self.z3_latency_ms >= self.timeout_ms and self.status != "timeout":
            raise ValueError("Late result")
        if self.domain.profile == "gate2_flow" and any(
                self.checks[k].status == "proved" for k in ("C1", "C2")):
            raise ValueError("The reduced interfaces lack mandatory outputs")
        names = {"C1":"step_physics", "C2":"step_comm", "mission":"step_mission", "C4":"filter_observation"}
        for code, name in names.items():
            item = self.checks[code]
            reason = "non_interference" if code == "C4" else "bounded_contract"
            if item.status == "proved" and (item.function != name or item.reason != reason
                                            or item.discharged != proved_fields(code,self.domain)):
                raise ValueError("Missing or mislabeled obligations")
        deps = self.checks["C3"]
        if deps.status == "proved" and (deps.function != "step_physics"
                                       or set(deps.reads) != {"step_physics","step_comm","step_mission"}):
            raise ValueError("Missing transition reads")
        if self.passed and self.solver_calls == 0:
            raise ValueError("Missing solver evidence")
        return self
