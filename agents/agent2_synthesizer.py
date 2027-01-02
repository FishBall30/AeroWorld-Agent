"""Constrained synthesis for the reduced Phase 2 service task.

The language model supplies expressions, never a trusted Python module. Only the
strictly checked four-function bundle crosses into the rollout worker.
"""
from __future__ import annotations

import ast
import json
import re
from typing import Literal

from pydantic import Field, model_validator

from agents.agent1_decomposer import TypedMetaModel
from agents.ast_patcher import crossover_modules, replace_function
from agents.contracts import CONTRACT_IDS
from agents.dsl_spec import validate_dsl_source
from agents.map_elites import MapElites
from agents.records import DEFAULT_LOG, Strict, append_message, digest
from agents.rule_expressions import FUNCTIONS, lower, structure
from agents.skill_library import SkillLibrary
from llm_backend.client import InvalidModelOutput, UnifiedLLMClient


class SynthesisError(RuntimeError):
    pass


def parse_expressions(text, requested):
    """Allow a single Markdown envelope around an otherwise exact JSON object."""
    fence = chr(96) * 3
    match = re.fullmatch(fence + r"(?:json)?\s*(\{.*\})\s*" + fence, text.strip(), re.S)

    def unique(pairs):
        data = dict(pairs)
        if len(pairs) != len(data):
            raise ValueError("Repeated field")
        return data

    obj = json.loads(match[1] if match else text, object_pairs_hook=unique)
    if (type(obj) is not dict or obj.keys() != set(requested)
            or any(type(v) is not str or not 0 < len(v) <= 512 for v in obj.values())):
        raise ValueError("Invalid expression fields")
    return obj


class Provenance(Strict):
    origin_scenario: str = Field(pattern=r"^public-[0-9a-f]{64}$")
    valid_param_envelope: dict[str, list[int]]
    z3_cert_sha256: None = None
    redteam_worst_err: None = None
    vv_credibility_level: Literal["unverified"] = "unverified"
    repair_rounds: int = Field(ge=0)
    proposal_ids: list[str]

    @model_validator(mode="after")
    def check_observed_domain(self):
        bounds = self.valid_param_envelope
        if set(bounds) != {"n_nodes", "n_subnets", "n_flows"} or any(
                len(v) != 2 or v[0] != v[1] or v[0] <= 0 for v in bounds.values()):
            raise ValueError("Expected observed point intervals")
        return self


class WorldModelBundle(Strict):
    candidate_id: str
    parent_ids: list[str] = Field(max_length=2)
    used_skill_ids: list[str]
    tier_used: Literal["Tier-0", "crossover"]
    provenance: Provenance
    modules: dict[str, str]

    @model_validator(mode="after")
    def verify(self):
        if (set(self.modules) != set(FUNCTIONS.values())
                or len(set(self.parent_ids)) != len(self.parent_ids)
                or len(self.parent_ids) != (2 if self.tier_used == "crossover" else min(1, len(self.parent_ids)))):
            raise ValueError("Invalid parent or module roster")
        for name, source in self.modules.items():
            result = validate_dsl_source(source, strict=True)
            if not result.valid or result.defined_functions != (name,) or len(ast.parse(source).body) != 1:
                raise ValueError("Invalid candidate function")
        payload = self.model_dump(mode="json", exclude={"candidate_id"})
        if self.candidate_id != "bundle-" + digest(payload):
            raise ValueError("Candidate fingerprint mismatch")
        return self


class Proposal(Strict):
    kind: Literal["proposal"] = "proposal"
    scenario: str
    hypothesis: str
    requested: list[str]
    prompt_sha256: str
    response: dict[str, str] | None
    cache_key: str | None
    model: str | None
    cache_hit: bool | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float | None
    latency_ms: float | None
    outcome: Literal["accepted", "invalid_json", "invalid_rule", "duplicate", "unchanged"]
    rejected_layers: list[str]
    choices: dict[str, str] = Field(default_factory=dict)
    choice_options: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_choices(self):
        if self.choice_options and self.choice_options != grammar(self.requested, self.hypothesis):
            raise ValueError("Unexpected repair grammar")
        for slot, letter in self.choices.items():
            if (slot not in self.choice_options or letter not in list("ABCD") or not self.response
                    or self.response.get(slot) != self.choice_options[slot]["ABCD".index(letter)]):
                raise ValueError("Inconsistent model selection")
        return self


class BundleMessage(Strict):
    kind: Literal["agent2"] = "agent2"
    output: WorldModelBundle


HYPOTHESES = (
    "For comm use addition and two decimal coefficients to combine r and d.",
    "For comm use minimum or maximum to combine r and d.",
    "For comm use where and a comparison on z. Use r or d for each branch.",
)
DESCRIPTIONS = {
    "physics": "predict altitude from z and dz (increment). Variables allowed: z, dz. Must use z.",
    "comm": "predict nonnegative rate from r (past), d (demand) and z (altitude). Must use r or d.",
    "mission": "predict progress. Use p (past progress), r (rate), threshold. Add a small constant to p conditionally using where.",
    "perceptor": "report the rate r. The ONLY variable is r. Do not mask it.",
}


def grammar(layers, strategy):
    """Finite repair search space, independent of truth trajectories and reference code."""
    blend = [f"{a}*r + {b}*d" for a, b in ((0.2,0.8),(0.4,0.6),(0.6,0.4),(0.8,0.2))]
    extrema = [f"{op}(r, {k}*d)" for op in ("minimum","maximum") for k in (0.5, 1.0)]
    switch = [f"where(z {op} {h}, r, d)" for op in (">=", "<") for h in (2000., 4000.)]
    patterns = dict(zip(HYPOTHESES, (blend, extrema, switch), strict=True))
    options = {
        "comm": patterns.get(strategy, [blend[0], extrema[1], extrema[3], switch[0]]),
        "physics": [f"z + {a}*dz" for a in (0., 0.5, 1., 1.5)],
        "perceptor": [f"{a}*r" for a in (0.8, 0.9, 1., 1.1)],
        "mission": [f"where(r {op} threshold, p + {a}, p)"
                    for op in (">", ">=") for a in (0.05, 0.1)],
    }
    return {k: options[k] for k in layers}


def _tags(meta):
    d = meta.six_dim_spec
    return ["survey", f"nodes{d.space.n_nodes}", f"subnets{d.security.n_subnets}",
            f"load{d.capability.bg_load_factor}"]


def _envelope(meta):
    d = meta.six_dim_spec
    return {"n_nodes": [d.space.n_nodes]*2, "n_subnets": [d.security.n_subnets]*2,
            "n_flows": [d.capability.n_dedicated_flows]*2}


class EvolutionarySynthesizer:
    def __init__(self, *, client: UnifiedLLMClient, library: SkillLibrary,
                 archive: MapElites, log_path=DEFAULT_LOG):
        self.client, self.library, self.archive = client, library, archive
        self.log_path = log_path

    def _bundle(self, meta, modules, parents, used, calls, repairs):
        if any(p.provenance.origin_scenario != meta.scenario_id for p in parents):
            raise ValueError("Parents must be evaluated on the same public case")
        origin = Provenance(origin_scenario=meta.scenario_id, valid_param_envelope=_envelope(meta),
                            repair_rounds=repairs, proposal_ids=calls)
        payload = dict(parent_ids=[p.candidate_id for p in parents], used_skill_ids=sorted(set(used)),
                       tier_used="crossover" if len(parents) == 2 else "Tier-0",
                       provenance=origin.model_dump(mode="json"), modules=modules)
        bundle = WorldModelBundle(candidate_id="bundle-" + digest(payload), **payload)
        append_message(self.log_path, BundleMessage(output=bundle))
        return bundle

    def _request(self, meta, layers, strategy, correction, parent):
        skills = [s for layer in layers for s in self.library.retrieve(layer, " ".join(_tags(meta)), k=3)]
        hints = [s.code_template for s in skills if not s.is_seed]
        d = meta.six_dim_spec
        prompt = ("Generate simple array expressions in JSON. Use only the named variables in each field. "
                  "Allowed: decimal numbers, +, -, comparison, where(condition, a, b), minimum(a,b), maximum(a,b). "
                  "Multiplication ONLY by decimal numbers. No division. Output one JSON object. "
                  "No nested objects, Python statements, explanations, or markdown.")
        task = (f"Synthetic survey of {d.space.n_nodes} nodes with {d.capability.n_dedicated_flows} flows. "
                f"Background demand factor {d.capability.bg_load_factor}, bandwidth ratio {d.spectrum.bw_scale_min}.\n")
        if hints:
            task += "Evaluated expression hints:\n" + "\n".join(hints)
        if parent is not None:
            task += "\nChange the following old rule using the short variable names below: " + parent.modules[FUNCTIONS[layers[0]]]
        if "comm" in layers or parent:
            task += "\n" + strategy
        if correction:
            task += "\n" + correction
        task += "\n" + "\n".join(f"{layer}: {DESCRIPTIONS[layer]}" for layer in layers)
        task += ("\nReplace the dots with short arithmetic expressions in this exact JSON format: "
                 + json.dumps({k:"..." for k in layers}))
        options = {}
        if correction:
            options = grammar(layers, strategy)
            prompt = ('Solve the multiple choice problem. Answer in JSON with just one key "choice" '
                      'and one uppercase letter as the value. Do not repeat any formula.')
            task = (f"Attempt {correction}. For {d.capability.n_dedicated_flows} survey flows, "
                    f"which program predicts plausible next values? {strategy}\n")
            for index, code in enumerate("ABCD"):
                task += code + ". " + ", ".join(f"{k}={v[index]}" for k,v in options.items()) + "\n"
            task += 'Select A, B, C or D. Output {"choice":"..."}'
        messages = [dict(role="system", content=prompt), dict(role="user", content=task)]
        try:
            reply = self.client.generate(0, messages)
        except InvalidModelOutput:
            reply = None
        return reply, digest(messages), [s.skill_id for s in skills if not s.is_seed], options

    def _propose(self, meta, strategy, seen, *, parent=None, layer=None):
        target = [layer] if parent else list(FUNCTIONS)
        request, correction = target, ""
        modules = {} if parent is None else parent.modules.copy()
        used, calls = [], []
        for turn in range(6):
            reply, key, ids, options = self._request(meta, request, strategy, correction, parent)
            calls.append(key)
            used.extend(ids)
            try:
                expressions = parse_expressions(reply.response_text, request) if reply else None
            except ValueError:
                expressions = None
                if options and reply:
                    try:
                        code = parse_expressions(reply.response_text, ["choice"])["choice"]
                        if code in list("ABCD"):
                            expressions = dict.fromkeys(request, code)
                    except (ValueError, RecursionError):
                        pass
            except RecursionError:
                expressions = None
            choices = {}
            if expressions and options:
                for slot, value in expressions.items():
                    if value in list("ABCD"):
                        choices[slot] = value
                        expressions[slot] = options[slot]["ABCD".index(value)]
            rejected = []
            if expressions is None:
                outcome = "invalid_json"
                rejected = request
            else:
                for slot in request:
                    try:
                        patch = lower(slot, expressions[slot])
                    except ValueError:
                        rejected.append(slot)
                        continue
                    name = FUNCTIONS[slot]
                    if parent:
                        patch = replace_function(parent.modules[name], name, patch)
                    modules[name] = patch
                if rejected:
                    outcome = "invalid_rule"
                elif parent and modules == parent.modules:
                    outcome, rejected = "unchanged", target
                elif structure(modules) in seen:
                    outcome, rejected = "duplicate", ["comm"]
                else:
                    outcome = "accepted"
            event = Proposal(scenario=meta.scenario_id, hypothesis=strategy, requested=request,
                             choices=choices, choice_options=options,
                             prompt_sha256=key, response=expressions, outcome=outcome,
                             cache_key=reply.cache_key if reply else None, model=reply.model if reply else None,
                             cache_hit=reply.from_cache if reply else None, rejected_layers=rejected,
                             prompt_tokens=reply.prompt_tokens if reply else None,
                             completion_tokens=reply.completion_tokens if reply else None,
                             latency_ms=reply.latency_ms if reply else None, cost_usd=reply.cost_usd if reply else None)
            append_message(self.log_path, event)
            if outcome == "accepted":
                return self._bundle(meta, modules, [parent] if parent else [], used, calls, turn)
            request = rejected
            correction = str(turn + 1)
        raise SynthesisError("Proposal budget exhausted")

    def synthesize_and_mutate(self, meta: TypedMetaModel) -> list[WorldModelBundle]:
        TypedMetaModel.model_validate(meta)
        seen, population = set(), []
        for strategy in HYPOTHESES:
            bundle = self._propose(meta, strategy, seen)
            population.append(bundle)
            seen.add(structure(bundle.modules))
        return population

    def mutate(self, meta, parent, *, layer, feedback):
        if layer not in FUNCTIONS or not isinstance(feedback, str) or not 0 < len(feedback) <= 512:
            raise ValueError("Expected one layer and a short diagnostic")
        WorldModelBundle.model_validate(parent)
        if parent.provenance.origin_scenario != meta.scenario_id:
            raise ValueError("Parent belongs to a different scenario")
        return self._propose(meta, feedback, set(), parent=parent, layer=layer)

    def crossover(self, meta, a, b, selected):
        for candidate in (a, b):
            WorldModelBundle.model_validate(candidate)
        child = crossover_modules(a.modules, b.modules, selected)
        return self._bundle(meta, child, [a, b], [], [], 0)

    def record(self, meta, bundle, score):
        """Update only from a completed sandbox evaluation. No proof level is granted."""
        WorldModelBundle.model_validate(bundle)
        if bundle.provenance.origin_scenario != meta.scenario_id:
            raise ValueError("Mismatched scenario")
        admitted = self.archive.offer(candidate_id=bundle.candidate_id, parent_ids=bundle.parent_ids,
                                      modules=bundle.modules, nrmse=score.nrmse, latency_ms=score.latency_ms,
                                      compression=score.compression, fitness=score.fitness)
        for layer, name in FUNCTIONS.items():
            self.library.record(layer=layer, code_template=bundle.modules[name], tags=_tags(meta) + [layer],
                                origin_scenario=meta.scenario_id, valid_param_envelope=_envelope(meta),
                                parent_lineage=bundle.parent_ids, z3_contracts=list(CONTRACT_IDS),
                                passed=True, repair_rounds=bundle.provenance.repair_rounds)
        return admitted
