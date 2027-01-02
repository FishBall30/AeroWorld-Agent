import math

from pathlib import Path

import numpy as np

from llm_backend.client import parse_strict_json

from llm_backend.router_bandit import Context, LinUCB

VALIDATION = tuple(range(360, 400))

class VerifierGatedCascade:
    """Local-arm LinUCB with binary pass feedback and unit ridge/exploration."""

    def __init__(self, tau_bypass=.5):
        if not 0 < tau_bypass < 1:
            raise ValueError("Invalid pass threshold")
        self.tau_bypass = tau_bypass
        self.a, self.b = np.eye(8), np.zeros(8)

    def probability(self, context: Context):
        x = np.asarray(context.vector())
        v = np.linalg.solve(self.a, x)
        return min(1., max(0., float(v @ self.b) + math.sqrt(float(x @ v))))

    def local_first(self, context):
        return self.probability(context) >= self.tau_bypass

    def update(self, context, passed):
        if type(passed) is not bool:
            raise ValueError("Expected verified local feedback")
        x = np.asarray(context.vector())
        self.a += np.outer(x, x)
        self.b += x * int(passed)

    def run(self, context, local, cloud):
        """Callbacks return audited candidates. cloud receives a failure or None."""
        proposal = None
        if self.local_first(context):
            proposal = local()
            self.update(context, proposal["passed"])
            if proposal["passed"]:
                return "local", proposal
        return ("escalate" if proposal is not None else "bypass"), cloud(proposal)

def _read(path):
    return [parse_strict_json(line) for line in Path(path).read_text(encoding="utf8").splitlines()]

def _warm(router, rows):
    """Fallback uses the first 20 validation contexts after routing, excluded from its score."""
    if [r["index"] for r in rows[:20]] != list(VALIDATION[:20]):
        raise ValueError("Warm-up requires exactly the first 20 held-out tasks")
    for row in rows[:20]:
        ctx = Context(**row["context"])
        available = (0, 2) if row["pure"]["receipt"]["list_usd"] is not None else (0,)
        tier = router.choose(ctx, available).tier
        arm = row["local"] if tier == 0 else row["pure"]
        timing = arm if tier == 0 else arm["receipt"]
        cost = 0. if tier == 0 else timing["list_usd"]
        router.update(tier, arm["passed"], cost, timing["latency_ms"])
    return router

def warmed_router(path=None, *, lambda_c=.15):
    """Start without observations unless the caller provides validation records."""
    router = LinUCB(lambda_c)
    return router if path is None else _warm(router, _read(path))
