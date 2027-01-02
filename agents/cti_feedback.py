"""Controlled C4 diagnostic for the reduced Phase 2 rate receipt.

The injected rule is a manual test fixture. Tier-0 is the existing schema's
single-parent tag. The empty proposal list and source annotation distinguish
this edit from a generated candidate. Record the edit separately in the trial.
The proposed child still needs a fresh audit before drawing any conclusions.
"""
from __future__ import annotations

from fractions import Fraction
import re
from typing import Literal

from pydantic import Field

from agents.agent1_decomposer import TypedMetaModel
from agents.agent2_synthesizer import EvolutionarySynthesizer, WorldModelBundle
from agents.ast_patcher import replace_function
from agents.audit_schema import AuditDomain, AuditVerdict, NAMES
from agents.records import Strict, digest


_FN = "filter_observation"
_INJECTION = """def filter_observation(global_state, node_id, vis_mask, cfg):
    return global_state['r']  # Synthetic test injection, no model call
"""


def _canonical(source: str) -> bool:
    # Agent 2 includes the old function in its prompt. Reject unrelated text,
    # including comments outside the span handled by replace_function.
    return source.replace("\r\n", "\n").rstrip("\n") == _INJECTION.rstrip("\n")


def inject_hidden_rate(parent: WorldModelBundle) -> WorldModelBundle:
    """Expose the rate vector in a synthetic child, with no model calls or repairs."""
    parent = WorldModelBundle.model_validate(parent)
    changed = replace_function(parent.modules[_FN], _FN, _INJECTION)
    if not _canonical(changed) or changed == parent.modules[_FN]:
        raise ValueError("Expected a fresh, isolated synthetic change")
    provenance = parent.provenance.model_dump(mode="json") | dict(proposal_ids=[], repair_rounds=0)
    payload = dict(parent_ids=[parent.candidate_id], tier_used="Tier-0", used_skill_ids=[],
                   provenance=provenance, modules=parent.modules | {_FN: changed})
    return WorldModelBundle(candidate_id="bundle-" + digest(payload), **payload)


class _Input(Strict):
    node_id: Literal["0"]
    cfg: dict = Field(max_length=0)
    vis_mask: list[bool]
    global_state: dict[Literal["r"], list[str]] = Field(min_length=1, max_length=1)


class _Witness(Strict):
    left: _Input
    right: _Input
    output_left: list[str]
    output_right: list[str]


def _rate(text: str) -> Fraction:
    # Only the bounded canonical rational notation used by smt_observation.
    if len(text) > 128 or not re.fullmatch(r"[0-9]+(?:/[1-9][0-9]*)?", text):
        raise ValueError("Malformed exact rate")
    value = Fraction(text)
    if str(value) != text or not 0 <= value <= 480:
        raise ValueError("Noncanonical or out-of-domain rate")
    return value


def _index(w: _Witness, width: int) -> int:
    """Replay the exact identity rule on both executions without rounding."""
    a, b = w.left.global_state["r"], w.right.global_state["r"]
    mask = w.left.vis_mask
    if (mask != w.right.vis_mask or len(mask) != width or len(a) != width or len(b) != width
            or a != w.output_left or b != w.output_right):
        raise ValueError("Incompatible masks, shapes or identity outputs")
    changed = [i for i in range(width) if _rate(a[i]) != _rate(b[i])]
    if len(changed) != 1 or mask[changed[0]]:
        raise ValueError("Expected one differing hidden rate")
    return changed[0]


def repair_observation(synth: EvolutionarySynthesizer, meta: TypedMetaModel,
                       parent: WorldModelBundle, verdict: AuditVerdict) -> WorldModelBundle:
    """Replay a matching C4 witness and request one perceptor mutation."""
    meta = TypedMetaModel.model_validate(meta)
    parent = WorldModelBundle.model_validate(parent)
    verdict = AuditVerdict.model_validate(verdict)
    provenance = parent.provenance
    spec, dims = meta.formal_contracts, meta.six_dim_spec
    domain = AuditDomain(profile="gate2_flow", n_subnets=spec.n_subnets)
    point = dict(n_nodes=[dims.space.n_nodes]*2, n_subnets=[spec.n_subnets]*2,
                 n_flows=[dims.capability.n_dedicated_flows]*2)
    if (provenance.origin_scenario != meta.scenario_id or provenance.valid_param_envelope != point
            or spec.max_queue_mb != 20. or spec.alt_bounds_m != (150., 6500.) or spec.zero_nlos != ("Sens",)
            or not _canonical(parent.modules[_FN]) or len(parent.parent_ids) != 1
            or parent.used_skill_ids or provenance.repair_rounds or provenance.proposal_ids):
        raise ValueError("Expected the controlled injection for this public scenario")
    finding, cti = verdict.checks["C4"], verdict.minimal_cti
    if (verdict.candidate_id != parent.candidate_id or verdict.source_sha256 != digest(parent.modules)
            or verdict.domain != domain or not verdict.syntax_ok or verdict.solver_calls < 2
            or finding.status != "violated" or finding.reason != "hidden_dependency"
            or finding.function != _FN or finding.line != 2
            or cti is None or cti.contract_id != NAMES["C4"]):
        raise ValueError("Expected a matching reduced C4 counterexample")
    witness = _Witness.model_validate(finding.state)
    if _Witness.model_validate(cti.counterexample_state) != witness:
        raise ValueError("Inconsistent witness records")
    i = _index(witness, domain.width)
    feedback = (f"C4: changing hidden r[{i}] changed receipt [{i}] under the same mask. "
                "Report r. The wrapper applies the visibility mask.")
    # Keep the baseline detached from mutable module mappings in the proposal code.
    proposal = synth.mutate(meta, parent.model_copy(deep=True), layer="perceptor", feedback=feedback)
    child = WorldModelBundle.model_validate(proposal)
    if (child.parent_ids != [parent.candidate_id] or child.provenance.origin_scenario != meta.scenario_id
            or child.provenance.valid_param_envelope != point or child.modules[_FN] == parent.modules[_FN]
            or (child.modules | {_FN: parent.modules[_FN]}) != parent.modules):
        raise ValueError("Expected a local perceptor mutation from the injected parent")
    return child
