"""Isolated one-slot proof and stress service for Studio's fixed radio scaffold.

There is no executable Python input. Only the four validated DSL strings cross
this private pipe. The host accepts a response only for the requested digest.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time


def _serve():
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        raise RuntimeError("Requires an isolated interpreter")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    def offline(event, args):
        if event.startswith("socket."):
            raise PermissionError("Offline verifier")

    sys.addaudithook(offline)
    from agents import sandbox
    sandbox._restrict_worker()
    import numpy as np
    from agents.dsl_spec import project_simplex
    from agents.interpreter import evaluate_rule
    from agents.v3 import slot_worker as slot
    from eval_suite import candidates
    from eval_suite.sla import (_inputs, _properties, closure, single, validate, z3)
    from scipy.spatial.distance import cdist  # Load the radio kernel before the first request.

    closure._pinned()
    # Match the receipt, nominal radio and kinematic projection
    # used by the certified Studio template. These bindings are process-local.
    single._inputs = lambda domain: _inputs(domain, receipt=True, kinematic=True, radio=True)
    single._properties = _properties
    single._translate = closure._translate
    original_extras = candidates.extras

    def derived(layer, previous, produced, action, cfg):
        fields = original_extras(layer, previous, produced, action, cfg)
        if layer == 1:
            req = project_simplex(action["slice_w_req"])
            fields.update(los_view=produced["los_mat"][..., None],
                          requested_share=req[cfg["src_node"], cfg["subnet_id"]])
        elif layer == 2:
            p = previous["dag_progress"]
            ready = fields["stage_ready"] & fields["parents_done"]
            fields.update(min_progress=np.min(p, axis=1),
                          pending_blocked=np.any((p < 1.) & ~ready, axis=1))
        return fields

    def interpret(source, function, args):
        # The two development fixtures and interpreter live in this same
        # restricted process. No nested launch or untrusted object protocol.
        if function == "step_physics":
            cfg = dict(args[-1], **slot.motion_bounds())
            cfg["turn_vel"] = slot.turn_velocity(args[0]["vel"], args[1]["accel"]).tolist()
            args = [*args[:-1], cfg]
        elif function == "step_comm":
            physics, _, action, config = args
            cfg = dict(config)
            radio = slot.free_radio(physics["pos"], physics["alive"], physics["los_mat"],
                                    action["tx_power_scale"], cfg["src_node"], cfg["dst_node"],
                                    cfg["link_type"])
            cfg.update({k: v.tolist() for k, v in radio.items()})
            cfg.update(slot._permissions(physics, cfg), c2_endpoints=slot._endpoint_mask(cfg))
            args = [*args[:-1], cfg]
        sandbox._check_request(source, function, args, False)
        return sandbox.RuleResult(True, evaluate_rule(source, function, args))

    candidates.extras = derived
    candidates.run_rule = interpret

    def check(modules, group):
        started = time.perf_counter_ns()
        digest = single._identity(modules)
        if not digest or candidates.Candidate(modules).modules != modules:
            raise ValueError("Invalid DSL")
        if group in ("1", "2"):
            seed, scale, ratio = single._CASES[int(group)-1]
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                trial = single._stress(modules, seed, scale, ratio)
            trial.update(seed=seed, bandwidth_fraction=scale, exit_fraction=ratio)
            return dict(source_sha256=digest, trial=trial)
        if group != "formal":
            raise ValueError("Unknown proof operation")
        deadline = started + 2_000_000_000
        checks = single._worker(modules, deadline)
        single.transport._remaining(deadline)
        formal = dict(source_sha256=digest, mode="single", solver=z3.get_version_string(),
                      scope="v3.1-sla-dev", checks=checks,
                      elapsed_ms=(time.perf_counter_ns()-started)/1e6)
        formal["ok"] = validate(formal, "single", digest)
        return formal

    for _ in range(4096):
        line = sys.stdin.buffer.readline(sandbox._MAX_BYTES + 1)
        if not line:
            return
        if not line.endswith(b"\n"):
            raise ValueError("Invalid request length")
        try:
            command, values = json.loads(line)
            sandbox._check_tree(values)
            if command == "prepare" and not values:
                result = True
            elif command == "certify" and set(values) == {"modules", "group"}:
                result = check(values["modules"], values["group"])
            else:
                raise ValueError("Unexpected verification request")
            payload = json.dumps(dict(result=result), allow_nan=False)
        except Exception as exc:
            payload = json.dumps(dict(error=f"{type(exc).__name__}: {exc}"))
        print(payload, flush=True)


if __name__ == "__main__":
    _serve()
