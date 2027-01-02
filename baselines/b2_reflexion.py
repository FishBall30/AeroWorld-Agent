"""B2. ReAct action/observation loop with Reflexion verbal episodic memory.

Adapted from Yao et al. (arXiv:2210.03629) and Shinn et al. (NeurIPS 2023).
The only action is submission of a whole four-module candidate. The only
environment observation is a format error or the dev evaluator's text.
"""
from baselines.generation import Feedback, Generator, Session, note


def run(task: str, generate: Generator, feedback: Feedback, *, rounds=3, max_calls=None) -> dict:
    """Use at most 2 * rounds - 1 calls. Keep the last three valid reflections."""
    session = Session("B2", task, generate, feedback, rounds, max_calls)
    memory = []
    for index in range(1, rounds + 1):
        row = session.candidate(
            index, "actor",
            "Submit the complete four-function JSON object from the contract. "
            "Use the previous observation and lessons to correct prior failures.",
            lessons=memory,
        )
        if result := session.done(row):
            return result
        if session.remaining < 2:
            return session.finish("call_budget")
        reflection = session.ask(
            "reflection", index,
            "Give one short plain-text lesson about the observed failure and a feasible "
            "correction for the next submission. One line, no code or formatting.",
            experience=session.previous, lessons=memory,
        )
        if reflection is None:
            return session.finish(session.result["status"])
        if note(reflection["raw"]):
            reflection["status"] = "reflection_ok"
            memory = (memory + [reflection["raw"]])[-3:]
        else:
            reflection.update(status="invalid_reflection", errors=["expected_plain_text"])
