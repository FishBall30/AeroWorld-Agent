"""Isolated interpretation of eight candidate bundles on a 25-column public design.

Each column is an independent service episode. The only exogenous transition
inputs are the first measured altitude and energy, fixed quota and bandwidth,
offered rate and measured channel conditions. The availability beacon gates
a local readout. A candidate gets no reference service or progress labels.
"""
from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


_SCRIPT = Path(__file__).resolve()
if __name__ == "__main__":
    if not (sys.flags.isolated and sys.dont_write_bytecode
            and len(sys.argv) == 3 and sys.argv[1] == "--worker"):
        raise SystemExit(1)
    sys.path.insert(0, str(_SCRIPT.parents[1]))

from agents import sandbox, smt_process as transport


_WIDTH, _STEPS, _COUNT = 25, 20, 8
_SCALES = (6350., 7.5, 1., 20., 7.5, 1.)
_METRICS = {"nrmse", "max_rel_err", "visible_mismatch", "hidden_nonzero"}


def _check_programs(programs):
    from agents.dsl_spec import MODULE_SIGNATURES, validate_dsl_source

    if type(programs) is not list or len(programs) != _COUNT:
        raise ValueError("Expected exactly eight programs")
    seen = set()
    for modules in programs:
        if type(modules) is not dict or modules.keys() != MODULE_SIGNATURES.keys():
            raise ValueError("Expected four DSL functions")
        for name, source in modules.items():
            sandbox._check_source(source)
            if (name,source) in seen:
                continue
            check = validate_dsl_source(source, strict=True)
            if not check.valid or check.defined_functions != (name,) or len(ast.parse(source).body) != 1:
                raise ValueError("Expected a single, strictly validated DSL function")
            seen.add((name,source))


def _pack(rows):
    from rlvr_gvpo.fixture import Slot, SHARE
    from rlvr_gvpo.panel import PanelRow

    if type(rows) is not tuple or len(rows) != _WIDTH:
        raise ValueError("Expected 25 independent panel columns")
    for row in rows:
        if (type(row) is not PanelRow or type(row.eta) is not float or not .15 <= row.eta <= 1.
                or any(type(v) is not tuple or len(v) != _STEPS for v in
                       (row.slots,row.visible,row.aoi))):
            raise ValueError("Invalid panel row")
        for t,(slot,vis,age) in enumerate(zip(row.slots,row.visible,row.aoi,strict=True),1):
            if (type(slot) is not Slot or type(slot.t) is not int or slot.t != t
                    or type(slot.los) is not bool or type(vis) is not bool
                    or type(age) is not float or not 0 <= age <= 60 or (vis and age > 12.)
                    or any(type(a) is not float or not math.isfinite(a) for a in
                           (slot.d,slot.energy,slot.gamma,slot.z,slot.rate,slot.progress,slot.queue))
                    or not (0 <= slot.d <= 7.5 and slot.share == SHARE and slot.gamma >= 0.
                            and 0 <= slot.energy <= 1e6 and 150. <= slot.z <= 6500.
                            and 0 <= slot.rate <= slot.d and 0 <= slot.progress <= 1.
                            and 0 <= slot.queue <= 20.)):
                raise ValueError("Invalid service measurements or beacon")
    data = {field:[[getattr(row.slots[t],field) for row in rows] for t in range(_STEPS)]
            for field in ("d","z","rate","queue","progress","gamma","los")}
    data.update(energy=[row.slots[0].energy for row in rows],
                visible=[list(x) for x in zip(*(r.visible for r in rows),strict=True)],
                aoi=[list(x) for x in zip(*(r.aoi for r in rows),strict=True)],
                bw=[60.*r.eta for r in rows], share=SHARE)
    return data


def _rollout(data, programs, deadline):
    if __name__ != "__main__" or not sys.flags.isolated:
        raise RuntimeError("Evaluation requires an isolated worker")
    import numpy as np
    from agents.interpreter import evaluate_rule

    _check_programs(programs)
    cache = {}

    def call(modules, name, *args):
        transport._remaining(deadline)
        # Byte-exact argument representation distinguishes masks, numeric
        # zeros and signed zeros. The cache is private to this worker.
        key = (name, modules[name], json.dumps(args,allow_nan=False,separators=(",",":")))
        if key not in cache:
            cache[key] = evaluate_rule(modules[name],name,list(args))
        return cache[key]

    def vector(value, width=_WIDTH):
        arr = np.asarray(value)
        if arr.dtype.kind not in "iuf" or arr.shape not in ((),(width,)) or not np.isfinite(arr).all():
            raise ValueError("Invalid numeric result")
        return np.broadcast_to(arr,(width,))

    def record(result, fields):
        if type(result) is not dict or result.keys() != fields:
            raise ValueError("Wrong result fields")
        return result

    cfg = dict(bw_mhz=data["bw"],mcs=8.,min_gamma=10.**.8)
    controls = [dict(d=d,los=los,gamma=[min(x,1023.) for x in gamma],
                     slice_w=[data["share"],.5,0.,0.,0.,0.])
                for d,los,gamma in zip(data["d"],data["los"],data["gamma"],strict=True)]
    masks = np.asarray(data["visible"])
    z,r,p,q = (np.asarray(data[k]) for k in ("z","rate","progress","queue"))
    target = np.stack((z,r,p,q,np.where(masks,r,0.),np.where(masks,p,0.)),axis=1)
    results = []
    for modules in programs:
        state = dict(z=data["z"][0],energy=data["energy"],velocity=[0.,0.,0.],alive=True)
        prev = dict(queue=0.,r=0.)
        progress = 0.
        predictions = np.empty_like(target)
        for t,request in enumerate(controls):
            phys = record(call(modules,"step_physics",state,dict(dz=0.),dict(terrain=0.)),
                          {"z","energy","velocity"})
            vector(phys["velocity"],3)
            vector(phys["energy"])
            state = phys | dict(alive=True)
            comm = record(call(modules,"step_comm",phys,prev,request,cfg),
                          {"r","queue","capacity","slice_w"})
            vector(comm["capacity"])
            vector(comm["slice_w"],6)
            prev = dict(queue=comm["queue"],r=comm["r"])
            progress = call(modules,"step_mission",comm,dict(p=progress),
                            dict(threshold=[.99*d for d in request["d"]]))
            local = prev | dict(p=progress,z=phys["z"],energy=phys["energy"],aoi=data["aoi"][t])
            obs = record(call(modules,"filter_observation",local,0,data["visible"][t],{}),{"r","p"})
            predictions[t] = [vector(x) for x in (phys["z"],comm["r"],progress,comm["queue"],
                                                   obs["r"],obs["p"])]
        # Credit is based on raw outputs. A clipped invalid queue, progress
        # value or report would conceal an error from the reward oracle.
        discrepancy = (predictions[:,4:] != predictions[:,1:3]).any(axis=1)
        disclosure = (predictions[:,4:] != 0.).any(axis=1)
        delta = np.abs(predictions-target)/np.asarray(_SCALES)[None,:,None]
        largest = delta.max(axis=0)
        normalized = delta/np.where(largest>0.,largest,1.)
        rmse = largest*np.sqrt((normalized**2).mean(axis=0))
        results.append(dict(nrmse=(rmse/6.).sum(axis=0).tolist(),
                            max_rel_err=largest.max(axis=0).tolist(),
                            visible_mismatch=(masks & discrepancy).sum(axis=0).tolist(),
                            hidden_nonzero=(~masks & disclosure).sum(axis=0).tolist()))
    return dict(results=results)


def _worker(deadline):
    try:
        sandbox._restrict_worker()
        payload = transport._decode(sys.stdin.buffer.read(transport._LIMIT+1),deadline)
        answer = _rollout(**payload,deadline=deadline)
        sys.stdout.buffer.write(transport._encode(answer,deadline))
        sys.stdout.buffer.flush()
        return 0
    except TimeoutError:
        return transport._EXPIRED
    except Exception:
        return 1


# Same one-child, temporary-directory protocol as the Phase 3 transition.
def _exchange(data, deadline, cwd):
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
    env.update(TEMP=cwd, TMP=cwd, TMPDIR=cwd, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", OMP_THREAD_LIMIT="1")
    windows = sys.platform == "win32"
    executable = sys.executable
    if windows and sys.prefix != sys.base_prefix:
        executable = sys._base_executable
        env["__PYVENV_LAUNCHER__"] = sys.executable
    transport._remaining(deadline)
    proc = subprocess.Popen(
        [executable, "-I", "-B", str(_SCRIPT), "--worker", str(deadline)],
        shell=False, cwd=cwd, env=env, close_fds=True, start_new_session=not windows,
        creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
    )
    close_job = None
    try:
        if windows:
            close_job = transport._windows_job(proc)
        return transport._pipes(proc, data, deadline)
    finally:
        proc.stdin.close()
        proc.stdout.close()
        try:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=.25)
        finally:
            if close_job:
                close_job()


def _validated(answer):
    if (type(answer) is not dict or answer.keys() != {"results"}
            or type(answer["results"]) is not list or len(answer["results"]) != _COUNT):
        raise RuntimeError("Invalid rollout result")
    for item in answer["results"]:
        if type(item) is not dict or item.keys() != _METRICS:
            raise RuntimeError("Unexpected rollout metrics")
        for name,values in item.items():
            if type(values) is not list or len(values) != _WIDTH:
                raise RuntimeError("Invalid metric width")
            if name in ("nrmse","max_rel_err"):
                if any(type(x) is not float or not 0 <= x < math.inf for x in values):
                    raise RuntimeError("Invalid metric")
            elif any(type(x) is not int or not 0 <= x <= _STEPS for x in values):
                raise RuntimeError("Invalid disclosure count")
    return answer["results"]


def measure(panel_rows, programs: list[dict[str,str]]) -> list[dict]:
    """Mean six-channel NRMSE, peak scaled error and disclosure errors per 20 slots."""
    deadline = time.perf_counter_ns()+3_000_000_000
    _check_programs(programs)
    data = transport._encode(dict(data=_pack(panel_rows),programs=programs),deadline)
    base = Path(tempfile.gettempdir()).resolve()
    if base.is_relative_to(_SCRIPT.parents[1]):
        raise RuntimeError("Worker directory must be outside the project")
    try:
        with tempfile.TemporaryDirectory(dir=base,prefix="aero-d25-") as cwd:
            answer = _exchange(data,deadline,cwd)
        result = _validated(answer)
        transport._remaining(deadline)
        return result
    except (TimeoutError,subprocess.TimeoutExpired):
        raise TimeoutError("Rollout deadline expired") from None
    except (OSError, RuntimeError, ValueError, RecursionError):
        raise RuntimeError("Isolated rollout failed") from None


if __name__ == "__main__":
    raise SystemExit(_worker(int(sys.argv[2])))
