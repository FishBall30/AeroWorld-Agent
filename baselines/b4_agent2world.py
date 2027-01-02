"""B4. Restricted adaptation of Agent2World (arXiv:2512.22336, section 3.1).

The researcher uses the public task alone. The tester selects checks from a
closed catalogue on independent synthetic development cases. No web research,
generated Python tests, simulation agent or live environment access.
"""
from baselines.generation import CHECKS, Feedback, Generator, Session, decode, note


def _checks(raw):
    try:
        data = decode(raw, 512)
    except (ValueError, RecursionError, OverflowError):
        return ()
    if type(data) is not dict or data.keys() != {"checks"}:
        return ()
    items = data["checks"]
    if (type(items) is not list or not 1 <= len(items) <= 3
            or any(type(x) is not str or x not in CHECKS for x in items)
            or len(set(items)) != len(items)):
        return ()
    return tuple(items)


def run(task: str, generate: Generator, feedback: Feedback, *, rounds=3, max_calls=None) -> dict:
    """One researcher call and up to one developer and one tester call per round."""
    session = Session("B4", task, generate, feedback, rounds, max_calls)
    research = session.ask(
        "researcher", 0,
        "Study the supplied public specification only. Identify ambiguities and propose "
        "consistent assumptions about layer dependencies, units and visibility. "
        "Return a single line of plain prose, no code, at most 1024 characters.",
    )
    if research is None:
        return session.finish(session.result["status"])
    brief = research["raw"]
    if note(brief):
        research["status"] = "research_ok"
    else:
        brief = None
        research.update(status="invalid_research", errors=["expected_plain_text"])
    if not session.remaining:
        return session.finish("call_budget")
    for index in range(1, rounds + 1):
        prior = session.previous.get("tests")
        row = session.candidate(
            index, "developer",
            "Implement the four-function contract, revising the whole candidate based "
            "on the observed failures. Return only the complete four-key JSON object.",
            research=brief,
        )
        if row is None:
            return session.finish(session.result["status"])
        ready = False
        if row["feedback"] is None:
            row["tester_status"] = "no_executable_candidate"
        elif not session.remaining:
            row["tester_status"] = "call_budget"
            return session.finish("call_budget")
        else:
            tester = session.ask(
                "unit_tester", index,
                'Return only {"checks":["name"]} selecting one to three different names '
                "from the catalogue. Target likely errors in this implementation and "
                "regressions from prior tests. Do not generate code or arguments.",
                catalogue=CHECKS, candidate=session.previous, prior_tests=prior,
            )
            if tester is None:
                row["tester_status"] = session.result["status"]
                return session.finish(session.result["status"])
            checks = _checks(tester["raw"])
            row["checks"] = list(checks)
            if checks:
                tester["status"] = "checks_ok"
                report = session.evaluate(session.previous["sources"], checks)
                if report is None:
                    row["tester_status"] = "feedback_error"
                    session.fail_feedback(row)
                    return session.finish("feedback_error")
                row["adaptive"] = report
                session.previous["tests"] = dict(checks=checks, summary=report["summary"])
                ready = report["ok"] and report["score"] == 1
            else:
                tester.update(status="invalid_checks", errors=["expected_catalogue_subset"])
                session.previous["tests"] = {"status": "invalid_checks"}
            row["tester_status"] = tester["status"]
        if result := session.done(row, adaptive_ready=ready):
            return result
