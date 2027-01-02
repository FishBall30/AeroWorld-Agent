"""One isolated development case. Only public context enters the generator."""
from pathlib import Path
from typing import Literal

import networkx as nx

from agents.agent1_decomposer import SemanticContractDecomposer
from agents.agent2_synthesizer import EvolutionarySynthesizer
from agents.map_elites import MapElites
from agents.phase2_evaluator import EvaluationError, Phase2Evaluator, Score
from agents.public_context import public_context
from agents.records import Strict, append_message
from agents.rule_expressions import FUNCTIONS
from agents.sandbox import compile_dsl_module
from agents.skill_library import SkillLibrary


class Scored(Strict):
    kind: Literal["score"] = "score"
    candidate_id: str
    score: Score
    admitted: bool


class Failed(Strict):
    kind: Literal["failed"] = "failed"
    candidate_id: str
    layer: str
    error: str


def _roundtrip(folder, archive, library):
    archive.save(folder / "archive.json")
    library.save(folder / "skills.json")
    saved = MapElites.load(folder / "archive.json")
    skills = SkillLibrary.load(folder / "skills.json")
    if (saved.lineage != archive.lineage or saved.elites != archive.elites
            or any(saved.was_admitted(c.candidate_id) != archive.was_admitted(c.candidate_id)
                   for c in archive.lineage)):
        raise ValueError("Archive changed on reload")
    if (not nx.utils.graphs_equal(library.provenance_graph(), skills.provenance_graph())
            or any(library.retrieve(layer, "", 65) != skills.retrieve(layer, "", 65)
                   for layer in FUNCTIONS)):
        raise ValueError("Skills changed on reload")


def run_case(cfg, folder: Path, client, *, check_text=True):
    folder.mkdir(exist_ok=False)
    log = folder / "messages.jsonl"
    agent = SemanticContractDecomposer(client=client if check_text else None, log_path=log)
    meta = agent.decompose(*public_context(cfg))
    archive, library = MapElites(), SkillLibrary()
    synth = EvolutionarySynthesizer(client=client, library=library, archive=archive, log_path=log)
    initial = synth.synthesize_and_mutate(meta)
    evaluator = Phase2Evaluator(cfg, seed=42)
    measured = {}

    def assess(bundle):
        key = bundle.candidate_id
        try:
            loaded = compile_dsl_module("\n".join(bundle.modules.values()))
            if not loaded.ok or set(loaded.namespace) != set(FUNCTIONS.values()):
                raise EvaluationError(f"Invalid complete module: {loaded.errors}")
            score = evaluator.evaluate(bundle.modules)
        except EvaluationError as exc:
            append_message(log, Failed(candidate_id=key, layer=exc.layer, error=str(exc)))
            raise
        admitted = synth.record(meta, bundle, score)
        append_message(log, Scored(candidate_id=key, score=score, admitted=admitted))
        measured[key] = (bundle, score)

    for bundle in initial:
        assess(bundle)
    # If all roots occupied a single cell, use the best different evaluated
    # donor from this case. Never select a parent from a different scenario.
    parents = archive.sample(2, seed=42)
    if len(parents) < 2:
        donors = [c for c in archive.lineage if c.candidate_id != parents[0].candidate_id]
        parents.append(max(donors, key=lambda c: c.fitness))
    a, b = (measured[c.candidate_id][0] for c in parents)
    changed = next(name for name in ("step_comm", "step_mission", "step_physics", "filter_observation")
                   if a.modules[name] != b.modules[name])
    assess(synth.crossover(meta, a, b, selected=[changed]))
    parent, previous = max(measured.values(), key=lambda pair: pair[1].fitness)
    signal = "large" if previous.r_nrmse >= .2 else "small"
    assess(synth.mutate(meta, parent, layer="comm",
                        feedback=f"Propose a different rate estimator for a {signal} rate residual."))
    _roundtrip(folder, archive, library)
    winner = max(archive.lineage, key=lambda c: c.fitness)
    return dict(case=folder.name, initial=len(initial), scored=len(measured), failed=0,
                cells=len(archive), skills=len(library), winner_id=winner.candidate_id,
                passed=len(initial) == 3 and len(measured) == 5)
