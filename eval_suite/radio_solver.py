"""Opt-in, process-local V3 projection of two read-only communication fields.

Never executes a supplied language fragment as Python. The isolated worker
delegates every expression and property check to the original
translators. It binds two extra names to expressions already available in
the symbolic model. No new free variables or input assumptions are added.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from fractions import Fraction
from functools import wraps
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

if __name__ == "__main__":
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode and len(sys.argv) == 3
            and sys.argv[1] == "--worker"):
        raise SystemExit(1)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import z3

from agents import smt_lift, smt_process as transport
from agents.records import ROOT
from eval_suite import panel_checks as single
from eval_suite import two_step as double


_PIN = {
    "agents/dsl_spec.py":"468c0680b183faa6460b9da16bd37212f8c9ba60bc25059064b559ba6122e9fa",
    "agents/smt_lift.py":"e4c53be4b5029ef156f720a50504d2d57a76188325bc872a3909b86dd18dabbc",
    "eval_suite/panel_checks.py":"70bb695c51762ebf88f892fad0fc30eb77dc6c261f69a2ec3418b11cc4b1ec38",
    "eval_suite/two_step.py":"e315e9c26046ffcd7c2df4329aaba0dd070ef2d2b8daff3cf5ea6da224f5e409",
}
_TRANSLATE = single._translate
_ONE = single.formal
_TWO = double.formal
_TRANSPORT = (single._isolate, double._isolate)
_LOCK = threading.Lock()


def _pinned():
    for file,expected in _PIN.items():
        if sha256((ROOT/file).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=expected:
            raise RuntimeError("V3 projection requires a review of changed source")


def _scope():
    return dict(contract="panel-v3", layer="step_comm", src_node=0, subnet_id=0,
                public=single._PUBLIC.copy(), request_row=[1]*6,
                los_view="state_phys.los_mat expanded to one row element",
                requested_share="1/6", bounds="Projected link only. Not arbitrary share rows or tensor shapes.")


def _equal(value, expected):
    return z3.is_rational_value(value) and value.as_fraction()==expected


def _translate(src,name,args,expected):
    """Called only in the trusted worker. Keep the actual bindings in counterexamples."""
    if name=="step_comm":
        physics,_,action,info = args
        fixed = dict(single._PUBLIC,src_node=0,subnet_id=0)
        if any(not _equal(info[k],Fraction(str(v))) for k,v in fixed.items()):
            raise ValueError("V3 metadata outside the projected domain")
        if {"los_view","requested_share"}.intersection(info) or not z3.is_bool(physics["los_mat"]):
            raise ValueError("V3 shadow binding or invalid LoS")
        row = action["slice_w_req"]
        if type(row) is not tuple or len(row)!=6 or not all(_equal(v,1) for v in row):
            raise ValueError("V3 expected six unit requests")
        projected = z3.simplify(smt_lift._project(row)[0])
        if not _equal(projected,Fraction(1,6)):
            raise ValueError("Share projection differs")
        # The caller subsequently serializes these argument records into the
        # exact witness. Do not hide the two new inputs in a throw-away copy.
        info.update(los_view=(physics["los_mat"],),requested_share=projected)
    return _TRANSLATE(src,name,args,expected)


def _worker(payload,deadline):
    _pinned()
    if set(payload)!={"mode","modules"} or payload["mode"] not in ("one","two"):
        raise ValueError("Unexpected projection")
    run = single._worker if payload["mode"]=="one" else double._worker
    single._translate = _translate
    try:
        groups = run(payload["modules"],deadline)
        # Imported aliases to the original formal() also retain scope evidence.
        for group in groups.values():
            group["projection"] = "panel-v3"
        return groups
    finally:
        single._translate = _TRANSLATE


def _exchange(mode,modules,deadline):
    """Same isolated executable, Windows job and deadline-aware pipes as ."""
    with tempfile.TemporaryDirectory() as folder:
        env = {k:os.environ[k] for k in ("WINDIR","SYSTEMROOT") if k in os.environ}
        env.update(TMP=folder,TEMP=folder,TMPDIR=folder,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
        windows = sys.platform=="win32"
        executable = sys.executable
        if windows and sys.prefix!=sys.base_prefix:
            executable, env["__PYVENV_LAUNCHER__"] = sys._base_executable, sys.executable
        data = transport._encode(dict(mode=mode,modules=modules),deadline)
        with subprocess.Popen(
            [executable,"-I","-B",str(Path(__file__).resolve()),"--worker",str(deadline)],
            env=env, cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, bufsize=0, close_fds=True,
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
    roster = single._GROUPS if mode=="one" else double.GROUPS
    if set(groups)!=set(roster) or not all(isinstance(item,dict) and "status" in item
                                          and item.get("projection")=="panel-v3" for item in groups.values()):
        raise RuntimeError("Incomplete or wrong projection")
    return groups


def _dispatch(mode, original):
    def isolated(modules,deadline):
        if not _LOCK.locked() or threading.current_thread() is not threading.main_thread():
            return original(modules,deadline)
        return _exchange(mode,modules,deadline)
    return isolated


def _labels(original):
    @wraps(original)
    def formal(modules):
        result = original(modules)
        if not _LOCK.locked() or threading.current_thread() is not threading.main_thread():
            return result
        # Never relabel an answer obtained from a different transport.
        if result["ok"] and any(v.get("projection")!="panel-v3" for v in result["checks"].values()):
            raise RuntimeError("Unaudited projection")
        return dict(result,v3_bindings=_scope(),scope=result["scope"]+" V3 communication fields on unit requests.")
    return formal


@contextmanager
def symbolic_v3():
    """Scope to one synchronous main-thread evaluation in a dedicated process.

    No concurrent changes to the solver modules are supported. The numerical
    V3 bindings are separate and must be installed by the runtime adapter.
    """
    if threading.current_thread() is not threading.main_thread() or not _LOCK.acquire(blocking=False):
        raise RuntimeError("V3 projection needs a non-nested main-thread session")
    try:
        _pinned()
        if (single.formal is not _ONE or double.formal is not _TWO
                or (single._isolate,double._isolate)!=_TRANSPORT or single._translate is not _TRANSLATE):
            raise RuntimeError("Unexpected solver binding")
        with ExitStack() as stack:
            one,two = _labels(_ONE),_labels(_TWO)
            for target,name,value in (
                (single,"_isolate",_dispatch("one",_TRANSPORT[0])),
                (double,"_isolate",_dispatch("two",_TRANSPORT[1])),
                (single,"formal",one),(double,"formal",two)):
                stack.callback(setattr,target,name,getattr(target,name))
                setattr(target,name,value)
            yield
    finally:
        _LOCK.release()


if __name__ == "__main__":
    limit = int(sys.argv[2])
    try:
        payload = transport._decode(sys.stdin.buffer.read(transport._LIMIT+1),limit)
        result = _worker(payload,limit)
        sys.stdout.buffer.write(transport._encode(result,limit))
    except TimeoutError:
        raise SystemExit(transport._EXPIRED)
