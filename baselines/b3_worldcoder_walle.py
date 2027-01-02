"""B3. Single-lineage program revision and rule induction from execution.

Adaptation of WorldCoder (Tang et al., NeurIPS 2024) and WALL-E (Zhou et al.,
NeurIPS 2025, arXiv:2504.15785). No planner, optimistic reward search, graph
induction, or perceptor synthesis. Each correction regenerates the three
transitions together using the previous code and observed dev discrepancies.
"""
import ast

from agents.dsl_spec import validate_dsl_source
from baselines.generation import Feedback, Generator, Session, TRANSITIONS, decode, digest, note


def _rules(raw):
    """At most one textual condition/effect hypothesis per transition."""
    try:
        data = decode(raw)
    except (ValueError, OverflowError, RecursionError):
        return None
    if type(data) is not dict or not data.keys() <= set(TRANSITIONS):
        return None
    for rule in data.values():
        if (type(rule) is not dict or rule.keys() != {"when", "effect"}
                or not all(note(text, 240) for text in rule.values())):
            return None
    return data


def run(task: str, generate: Generator, feedback: Feedback, *, observation_source: str,
        rounds=3, max_calls=None) -> dict:
    """Use a transition-only public task and a trusted, fixed observation adapter."""
    check = validate_dsl_source(observation_source, strict=True)
    if (not check.valid or check.defined_functions != ("filter_observation",)
            or len(ast.parse(observation_source).body) != 1):
        raise ValueError("Expected a single fixed filter_observation function")
    session = Session("B3", task, generate, feedback, rounds, max_calls)
    session.result["observation_source_sha256"] = digest(observation_source)
    rules = {}
    for index in range(1, rounds + 1):
        row = session.candidate(
            index, "world_model",
            "Align predictions with the observed transitions, preserving consistent behavior. "
            "Return only the complete JSON object with step_physics, step_comm and step_mission. "
            "Observation is handled separately.",
            observation=observation_source, rules=rules,
        )
        if result := session.done(row):
            return result
        if row["feedback"] is None:
            # Syntax rejection produces no execution experience to induce from.
            continue
        if session.remaining < 2:
            return session.finish("call_budget")
        response = session.ask(
            "rule_induction", index,
            "Compare the previous model with the development trajectory. "
            "Update or prune the set of supported condition/effect hypotheses. "
            "Return one JSON object keyed by affected transition names, each value "
            'an object with "when" and "effect" in short plain prose, up to 240 characters '
            "each. No code. Omit unsupported rules. Use {} if evidence is insufficient.",
            experience=session.previous, prior_rules=rules,
        )
        if response is None:
            return session.finish(session.result["status"])
        learned = _rules(response["raw"])
        if learned is None:
            response.update(status="invalid_rules", errors=["expected_transition_hypotheses"])
        else:
            rules = learned
            response["status"] = "rules_ok"
