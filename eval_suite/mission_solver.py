"""Opt-in scalar projection for the one-slot V3 mission closure check.

The two derived inputs are fixed expressions over the previous progress and
the existing independent readiness/parent masks. No truth state, hidden event,
future progress or closure label is supplied as a new binding. Communication
and the two-step physics/radio checks use their original V3 projections.
"""
from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
from functools import wraps
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

if __name__=="__main__":
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode and len(sys.argv)==3
            and sys.argv[1]=="--worker"):
        raise SystemExit(1)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import z3

from agents import smt_process as transport
from eval_suite import panel_checks as single
from eval_suite import radio_solver as v3


_PIN = "0b935474e25a9b8f7eefedc6dcd3984512fe5c2feeeb51edcc09274e29f9beb2"
_BASE = single._properties
_EXCHANGE = v3._exchange
_VERSION = "closure-v1"


def _pinned():
    v3._pinned()
    raw = Path(v3.__file__).read_bytes().replace(b"\r\n",b"\n")
    if sha256(raw).hexdigest()!=_PIN:
        raise RuntimeError("Review changed V3 projection before checking closure")


def _scope():
    return dict(version=_VERSION, layer="step_mission", stages=5, parents="chain",
                min_progress="min(previous progress)", step_t=1, stage_step_rate="1/4",
                pending_blocked="any previous unfinished stage without both readiness and parent approval",
                closure="subnet_closed iff all five output stages are complete",
                closure_time_if_consistent="conditional on a consistent previous closure and time",
                bounds="One local real slot with independent readiness flags. No multi-step mission proof.")


def _bindings(stages,ready,parents):
    if (any(type(row) is not tuple or len(row)!=5 for row in (stages,ready,parents))
            or not all(z3.is_real(p) for p in stages)
            or not all(z3.is_bool(b) for b in (*ready,*parents))):
        raise ValueError("Expected an exact five-stage projection")
    minimum = stages[0]
    for p in stages[1:]:
        minimum = z3.If(p<minimum,p,minimum)
    blocked = z3.Or(*[z3.And(p<1,z3.Not(z3.And(r,h)))
                      for p,r,h in zip(stages,ready,parents,strict=True)])
    return minimum,blocked


def _translate(source,name,args,expected):
    if name=="step_mission":
        _,old,cfg = args
        if {"min_progress","pending_blocked"}.intersection(cfg):
            raise ValueError("Shadowed mission field")
        if (not v3._equal(cfg["step_t"],1) or not v3._equal(cfg["dt_s"],1)
                or not v3._equal(cfg["stage_step_rate"],Fraction(1,4))
                or len(cfg["stage_delta"])!=1
                or not v3._equal(cfg["stage_delta"][0],Fraction(1,4))):
            raise ValueError("Unexpected mission clock or stage rate")
        low,blocked = _bindings(old["dag_progress"],cfg["stage_ready"],cfg["parents_done"])
        # Use scalars for one projected subnet. Keep both in the exact witness.
        cfg.update(min_progress=low,pending_blocked=blocked)
    return v3._translate(source,name,args,expected)


def _properties(group,args,new):
    claims = _BASE(group,args,new)
    if group!="mission":
        return claims
    _,prev,info = args
    # Evaluate the candidate's own output, not the expression recommended to it.
    done = z3.And(*[p==1 for p in new["dag_progress"]])
    prior_done = z3.And(*[p==1 for p in prev["dag_progress"]])
    prior_time = prev["subnet_lct_s"]
    now = info["step_t"]  # Fixed dt_s=1 within the projection.
    consistent = z3.And(prev["subnet_closed"]==prior_done,
                        z3.If(prior_done,z3.And(prior_time>=0,prior_time<=now-1),prior_time==-1))
    stamp = z3.If(done,z3.If(prior_done,prior_time,now),-1)
    claims["closure"] = new["subnet_closed"]==done
    claims["closure_time_if_consistent"] = z3.Implies(consistent,new["subnet_lct_s"]==stamp)
    return claims


def _worker(payload,deadline):
    _pinned()
    if set(payload)!={"modules","mode"} or payload["mode"]!="one":
        raise ValueError("Unexpected mission projection")
    single._translate,single._properties = _translate,_properties
    try:
        checks = single._worker(payload["modules"],deadline)
        for item in checks.values():
            item.update(projection="panel-v3",mission_extension=_VERSION)
        return checks
    finally:
        single._translate,single._properties = v3._TRANSLATE,_BASE


def _exchange(mode,modules,deadline):
    if mode=="two":
        return _EXCHANGE(mode,modules,deadline)
    if mode!="one":
        raise ValueError("Unsupported mode")
    with tempfile.TemporaryDirectory() as folder:
        env = {k:os.environ[k] for k in ("WINDIR","SYSTEMROOT") if k in os.environ}
        env.update(TMP=folder,TEMP=folder,TMPDIR=folder,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
        windows = sys.platform=="win32"
        executable = sys.executable
        if windows and sys.prefix!=sys.base_prefix:
            executable,env["__PYVENV_LAUNCHER__"] = sys._base_executable,sys.executable
        data = transport._encode(dict(mode=mode,modules=modules),deadline)
        with subprocess.Popen(
            [executable,"-I","-B",str(Path(__file__).resolve()),"--worker",str(deadline)],
            env=env,cwd=folder,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,bufsize=0,close_fds=True,
            creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
        ) as proc:
            close = None
            try:
                if windows:
                    close = transport._windows_job(proc)
                groups = transport._pipes(proc,data,deadline)
            finally:
                if proc.poll() is None:
                    proc.kill()
                if close:
                    close()
    if (set(groups)!=set(single._GROUPS) or not all(
            isinstance(v,dict) and "status" in v and v.get("projection")=="panel-v3"
            and v.get("mission_extension")==_VERSION for v in groups.values())):
        raise RuntimeError("Wrong or incomplete projection")
    mission = groups["mission"]
    if mission["status"]=="proved" and not {"closure","closure_time_if_consistent"}.issubset(
            mission.get("obligations",())):
        raise RuntimeError("Missing closure checks")
    return groups


@contextmanager
def symbolic_closure():
    """Use instead of symbolic_v3() in one synchronous main-thread process."""
    _pinned()
    if v3._exchange is not _EXCHANGE or single._properties is not _BASE:
        raise RuntimeError("Unexpected closure solver binding")
    with v3.symbolic_v3():
        original = single.formal

        @wraps(original)
        def annotated(modules):
            if v3._exchange is not _exchange or threading.current_thread() is not threading.main_thread():
                return original(modules)
            result = original(modules)
            return dict(result,closure_bindings=_scope(),scope=result["scope"]+
                        " V3 mission closure on the five predicted stages of this one slot.")

        try:
            v3._exchange,single.formal = _exchange,annotated
            yield
        finally:
            v3._exchange,single.formal = _EXCHANGE,original


if __name__=="__main__":
    limit = int(sys.argv[2])
    try:
        payload = transport._decode(sys.stdin.buffer.read(transport._LIMIT+1),limit)
        answer = _worker(payload,limit)
        sys.stdout.buffer.write(transport._encode(answer,limit))
    except TimeoutError:
        raise SystemExit(transport._EXPIRED)
