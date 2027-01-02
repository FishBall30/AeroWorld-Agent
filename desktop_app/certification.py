"""Verify Studio's one-parameter radio edits in independent restricted workers."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
import json
from time import perf_counter_ns

from .engine_worker import Session, model_source


class RadioEdits:
    """One certified scaffold per session. Only proofs and code are reused."""

    def __init__(self):
        self.workers = {k: Session("desktop_app.patch_worker") for k in ("formal", "1", "2")}
        self.pool = ThreadPoolExecutor(3, thread_name_prefix="studio-check")
        self.base = None
        self.by_eta = {}

    def close(self):
        for worker in self.workers.values():
            worker.stop()
        self.pool.shutdown(wait=True, cancel_futures=True)
        with ExitStack() as stack:
            for worker in self.workers.values():
                stack.callback(worker.close)

    def prepare(self):
        if self.base is not None:
            return
        from .telemetry import _runtime
        # The nominal runtime runs its own independent, short-lived checks.
        # Let them finish before starting the three persistent proof services.
        nominal = _runtime(1.)
        self.parent = model_source()
        jobs = [self.pool.submit(worker.request, "prepare") for worker in self.workers.values()]
        for job in jobs:
            job.result()
        # Before accepting edits, compare both routes on this exact installation.
        # Compare the complete witness/obligation records, excluding elapsed time.
        proof = self._audit(self.parent["modules"])
        for group in ("formal", "stress"):
            for field in ("source_sha256", "checks", "ok"):
                if proof[group][field] != nominal.proof[group][field]:
                    raise ValueError("Independent nominal verification mismatch")
        from .scenarios import bandwidth_grid
        self.base = nominal
        try:
            # Proofs are indexed only by the scalar. Selection still requires
            # four settled observations and the original replay improvement.
            for eta in bandwidth_grid():
                self.runtime(eta)
        except BaseException:
            self.base = None
            self.by_eta.clear()
            raise

    def _audit(self, modules):
        from agents.records import digest
        from eval_suite.sla import validate
        identity = digest(modules)
        started = perf_counter_ns()
        jobs = {k: self.pool.submit(w.request, "certify", modules=modules, group=k)
                for k, w in self.workers.items()}
        results = {k: j.result() for k, j in jobs.items()}
        if any(r["source_sha256"] != identity for r in results.values()):
            raise ValueError("Detached verification result")
        formal = results["formal"]
        checks = {k: results[k]["trial"] for k in ("1", "2")}
        if (not formal["ok"] or not validate(formal, "single", identity)
                or [(c["seed"], c["status"]) for c in checks.values()] !=
                [(730301, "passed"), (730302, "passed")]):
            raise ValueError("Uncertified spectrum edit")
        stress = dict(source_sha256=identity, checks=checks, ok=True,
                      elapsed_ms=(perf_counter_ns()-started)/1.e6)
        return dict(formal=formal, stress=stress)

    def runtime(self, eta):
        from agents.v3 import synthesis
        from agents.v3.compiled_runtime import _lower
        if self.base is None:
            raise RuntimeError("Missing nominal certification")
        if eta == 1.:
            return copy(self.base)
        if eta not in self.by_eta:
            params = {k: self.parent["params"][k] for k in synthesis.fields(repair=True)}
            params["eta_bw"] = eta
            program = synthesis.compile_slots(json.dumps(params, allow_nan=False), parent=self.parent)
            modules = program["modules"]
            comm = synthesis._comm(program["params"], refined=True, dynamic_radio=True)
            if modules != dict(self.parent["modules"], step_comm=comm):
                raise ValueError("Outside the approved radio edit grammar")
            runtime = copy(self.base)
            start = perf_counter_ns()
            runtime.proof = self._audit(modules)
            runtime.certification_ns = perf_counter_ns() - start
            start = perf_counter_ns()
            runtime._comm = _lower("step_comm", comm)
            runtime.compile_ns = perf_counter_ns() - start
            if len(self.by_eta) >= 32:
                del self.by_eta[next(iter(self.by_eta))]
            self.by_eta[eta] = runtime
        return copy(self.by_eta[eta])
