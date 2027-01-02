"""Layered Meta-Skills for , with caller-reported evaluation history.

The public scenario and its parameter envelope describe an observation, not a
validated operating region. A recorded pass is neither a proof nor a V&V rating.
The active store is bounded per layer. Event history follows the retained templates.
"""
from __future__ import annotations

import ast
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Annotated, Literal
import unicodedata

import networkx as nx
from pydantic import Field, model_validator

from agents.contracts import ContractID
from agents.dsl_spec import MODULE_SIGNATURES, validate_dsl_source
from agents.records import Strict, digest

Layer = Literal["physics", "comm", "mission", "perceptor"]
_FUNCTIONS = {"physics": "step_physics", "comm": "step_comm",
              "mission": "step_mission", "perceptor": "filter_observation"}
_Origin = Annotated[str, Field(pattern=r"^public-[0-9a-f]{64}$")]
_Tag = Annotated[str, Field(min_length=1, max_length=128, pattern=r"\S")]
_Parent = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.:-]{1,192}$")]
_Interval = Annotated[list[int | float], Field(min_length=2, max_length=2)]
_Envelope = dict[str, _Interval]


class SkillUse(Strict):
    """One completed evaluation with its own parents, scenario and declared contract targets."""

    origin_scenario: _Origin
    valid_param_envelope: _Envelope
    parent_lineage: list[_Parent]
    z3_contracts: list[ContractID]
    tags: list[_Tag]
    passed: bool
    repair_rounds: int = Field(ge=0)

    @model_validator(mode="after")
    def check_envelope(self):
        if not self.valid_param_envelope:
            raise ValueError("An observed parameter envelope is required")
        for name, (low, high) in self.valid_param_envelope.items():
            if not name.isidentifier() or name.startswith("_") or low > high:
                raise ValueError("Invalid parameter name or interval")
            if name in {"n_nodes", "n_subnets", "n_flows", "horizon"} and (
                    type(low) is not int or type(high) is not int or low < 1):
                raise ValueError("Count intervals require positive integers")
            if name == "dt_s" and low <= 0:
                raise ValueError("Time steps must be positive")
            if name in {"bw_scale_min", "bw_scale", "bg_load_factor"} and not 0 <= low <= high <= 1:
                raise ValueError("Fraction outside [0, 1]")
        return self


def _signature(layer):
    name = _FUNCTIONS[layer]
    args = ", ".join(f"{arg}: {'int' if arg == 'node_id' else 'dict'}" for arg in MODULE_SIGNATURES[name])
    return f"def {name}({args}) -> dict: ...\n"


def _summary(layer, code, history):
    """Do not interpolate between envelopes. Keep the initial envelope and every separate use."""
    uses = len(history)
    ident = "skill-" + digest([layer, code]) if uses else "seed-" + layer
    return dict(
        skill_id=ident,
        tags=sorted({tag for entry in history for tag in entry.tags}) if uses else [layer],
        z3_contracts=sorted({c for entry in history for c in entry.z3_contracts}),
        origin_scenario=history[0].origin_scenario if uses else None,
        valid_param_envelope=history[0].valid_param_envelope if uses else {},
        parent_lineage=sorted({p for entry in history for p in entry.parent_lineage}),
        usage_count=uses,
        pass_rate=sum(entry.passed for entry in history) / uses if uses else None,
        avg_repair_rounds=sum(entry.repair_rounds for entry in history) / uses if uses else None,
        provenance_sha256=digest([ident, [entry.model_dump() for entry in history]]),
    )


class Skill(Strict):
    skill_id: str
    layer: Layer
    code_template: str
    tags: list[_Tag]
    z3_contracts: list[ContractID]
    origin_scenario: _Origin | None
    valid_param_envelope: _Envelope
    parent_lineage: list[_Parent]
    usage_count: int = Field(ge=0)
    pass_rate: float | None
    avg_repair_rounds: float | None
    history: list[SkillUse]
    provenance_sha256: str
    z3_cert_sha256: None
    redteam_worst_err: None
    credibility_level: Literal["unverified"]

    @property
    def is_seed(self):
        return not self.history

    @model_validator(mode="after")
    def check_record(self):
        if self.is_seed:
            if self.code_template != _signature(self.layer):
                raise ValueError("A seed may contain only its original annotated signature")
        else:
            check = validate_dsl_source(self.code_template, strict=True)
            if (not check.valid or check.defined_functions != (_FUNCTIONS[self.layer],)
                    or len(ast.parse(self.code_template).body) != 1):
                raise ValueError("Expected one strict DSL function for the specified layer")
        expected = _summary(self.layer, self.code_template, self.history)
        if any(getattr(self, key) != value for key, value in expected.items()):
            raise ValueError("Skill identity, provenance or statistics conflict with its evidence")
        return self


def _make_skill(layer, code, history):
    return Skill(layer=layer, code_template=code, history=history, **_summary(layer, code, history),
                 z3_cert_sha256=None, redteam_worst_err=None, credibility_level="unverified")


class _Snapshot(Strict):
    version: Literal["meta-skills-phase2-v1"]
    max_per_layer: int = Field(ge=1)
    skills: list[Skill]
    sha256: str

    @model_validator(mode="after")
    def check_roster(self):
        if self.sha256 != digest(self.model_dump(exclude={"sha256"})):
            raise ValueError("Invalid skill library SHA-256")
        ids = [s.skill_id for s in self.skills]
        if ids != sorted(set(ids)) or {s.layer for s in self.skills if s.is_seed} != set(_FUNCTIONS):
            raise ValueError("Missing seed, duplicate or unordered skill")
        counts = Counter(s.layer for s in self.skills if not s.is_seed)
        if any(n > self.max_per_layer for n in counts.values()):
            raise ValueError("Layer exceeds configured capacity")
        return self


def _tokens(text):
    """Word features, plus adjacent Han pairs so Chinese queries need no external tokenizer."""
    for word in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", unicodedata.normalize("NFKC", text).casefold()):
        if word.isascii() or len(word) == 1:
            yield word
        else:
            yield from (word[i:i+2] for i in range(len(word) - 1))


def _similarities(skills, query):
    documents = [Counter(_tokens(" ".join(s.tags))) for s in skills]
    frequency = Counter(token for doc in documents for token in doc)

    def vector(counts):
        weights = {t: n * (1 + math.log((1 + len(documents)) / (1 + frequency[t])))
                   for t, n in counts.items()}
        norm = math.sqrt(sum(w*w for w in weights.values())) or 1.
        return {t: w / norm for t, w in weights.items()}

    q = vector(Counter(_tokens(query)))
    return {s.skill_id: sum(w * q.get(t, 0.) for t, w in vector(doc).items())
            for s, doc in zip(skills, documents, strict=True)}


def _quality(skill):
    return skill.pass_rate / (1 + skill.avg_repair_rounds)


def _positive(value):
    if type(value) is not int or value < 1:
        raise ValueError("Expected a positive integer limit")
    return value


class SkillLibrary:
    """Single-writer snapshots. Calls on one library are serialized and return detached copies."""

    def __init__(self, max_per_layer: int = 64):
        self.max_per_layer = _positive(max_per_layer)
        self._lock = threading.RLock()
        self._skills = {f"seed-{layer}": _make_skill(layer, _signature(layer), []) for layer in _FUNCTIONS}

    def __len__(self):
        with self._lock:
            return len(self._skills)

    def _layer(self, layer):
        if type(layer) is not str or layer not in _FUNCTIONS:
            raise ValueError("Unknown Meta-Skill layer")
        return [s for s in self._skills.values() if s.layer == layer and not s.is_seed]

    def retrieve(self, layer: str, query: str, k=3) -> list[Skill]:
        """Rank by 70% TF-IDF cosine and 30% repair-adjusted pass rate. Seeds only fill spare slots."""
        _positive(k)
        if type(query) is not str:
            raise ValueError("Expected a text retrieval query")
        with self._lock:
            skills = self._layer(layer)
            scores = _similarities(skills, query)
            skills.sort(key=lambda s: (-(.7 * scores[s.skill_id] + .3 * _quality(s)),
                                       -_quality(s), -s.usage_count, s.skill_id))
            skills.append(self._skills["seed-" + layer])
            return [skill.model_copy(deep=True) for skill in skills[:k]]

    def record(self, *, layer: str, code_template: str, tags: list[str], origin_scenario: str,
               valid_param_envelope: dict, parent_lineage: list[str], z3_contracts: list[str],
               passed: bool, repair_rounds: int) -> Skill:
        """Record exactly one caller evaluation. A low-ranking new skill may be evicted immediately."""
        use = SkillUse(origin_scenario=origin_scenario, valid_param_envelope=valid_param_envelope,
                       tags=tags, parent_lineage=parent_lineage, z3_contracts=z3_contracts,
                       passed=passed, repair_rounds=repair_rounds)
        if type(code_template) is not str:
            raise ValueError("Expected DSL source text")
        with self._lock:
            existing = self._layer(layer)
            previous = self._skills.get("skill-" + digest([layer, code_template]))
            history = previous.history if previous else []
            skill = _make_skill(layer, code_template, [*history, use])
            self._skills[skill.skill_id] = skill
            if previous is None and len(existing) >= self.max_per_layer:
                worst = min([*existing, skill], key=lambda s: (_quality(s), s.usage_count, s.skill_id))
                del self._skills[worst.skill_id]
            return skill.model_copy(deep=True)

    def provenance_graph(self) -> nx.DiGraph:
        """Return an independent graph of entities and activities, including external parent IDs."""
        graph = nx.DiGraph()
        with self._lock:
            for skill in self._skills.values():
                graph.add_node(skill.skill_id, kind="seed" if skill.is_seed else "skill", layer=skill.layer)
                for index, use in enumerate(skill.history):
                    activity = "use-" + digest([skill.skill_id, index, use.model_dump()])
                    graph.add_node(activity, kind="evaluation", **use.model_dump())
                    graph.add_edge(skill.skill_id, activity, relation="prov:wasGeneratedBy")
                    graph.add_node(use.origin_scenario, kind="scenario")
                    for entity in [use.origin_scenario, *use.parent_lineage]:
                        if entity not in graph:
                            graph.add_node(entity, kind="external_parent")
                        graph.add_edge(activity, entity, relation="prov:used")
        return graph

    def save(self, path) -> None:
        """Validate, fsync and atomically replace one JSON snapshot on the same filesystem."""
        path = Path(path)
        with self._lock:
            data = dict(version="meta-skills-phase2-v1", max_per_layer=self.max_per_layer,
                        skills=[self._skills[k].model_dump() for k in sorted(self._skills)])
            raw = _Snapshot(**data, sha256=digest(data)).model_dump_json().encode("utf-8")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
            try:
                with tmp:
                    tmp.write(raw)
                    tmp.flush()
                    os.fsync(tmp.fileno())
                os.replace(tmp.name, path)
            except BaseException:
                Path(tmp.name).unlink(missing_ok=True)
                raise

    @classmethod
    def load(cls, path) -> SkillLibrary:
        def unique(pairs):
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError("Duplicate JSON key")
            return result

        data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
        snapshot = _Snapshot.model_validate(data)
        library = cls(snapshot.max_per_layer)
        library._skills = {s.skill_id: s for s in snapshot.skills}
        return library
