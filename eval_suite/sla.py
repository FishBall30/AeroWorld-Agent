"""Separate public-SLA extension. Retain old V3.1 results and all obligations."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

if __name__ == "__main__" and sys.flags.isolated:
    if not (sys.flags.isolated and sys.dont_write_bytecode and len(sys.argv) == 3
            and sys.argv[1] == "--worker"):
        raise SystemExit(1)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import z3

from agents import smt_process as transport
from agents.v3.slot_worker import motion_bounds
from eval_suite import candidates, panel, panel_checks as single
from eval_suite import two_step as double, mission_solver as closure

BASE_INPUTS = single._inputs
LIMITS = {"min_rate_mbps":(0,8),"max_delay_ms":(0,20000),"max_plr":(0,1)}
SETS = {"single":single._GROUPS,"double":double.GROUPS}


def _inputs(domain, *, receipt=False, kinematic=True, radio=True):
    stages = BASE_INPUTS(domain)
    if kinematic:
        physics, _, motion = stages[0]
        limits = motion_bounds()
        motion.update({k: tuple(map(single._number, v)) for k, v in limits.items()})
        # The trigonometric ray projection is outside QF_LRA. Its independent
        # component bounds suffice for the one-step vertical and exit checks.
        motion["turn_vel"] = domain.row("turn_vel", list(zip(limits["vel_lo"], limits["vel_hi"])))
        # Use fresh horizontal inputs for the enlarged envelope. The frozen
        # 30 km variables have no occurrences in the new layer's expressions.
        xy = domain.row("public_xy", list(zip(limits["pos_lo"][:2], limits["pos_hi"][:2])))
        physics["pos"] = (*xy, physics["pos"][2])
    info = stages[1][-1]
    if set(info)&LIMITS.keys():
        raise ValueError("Overlapping projection")
    info.update({key:domain.real(key,*bounds) for key,bounds in LIMITS.items()})
    if radio:
        # Independent bounded views overapproximate the candidate's nominal
        # RF calculation. No Shannon identity or multi-flow claim is assumed.
        info.update(free_cap=domain.row("free_cap", [(0, 20), (0, 120), (0, 480)]),
                    free_sinr=domain.row("free_sinr", [(0, 1023)] * 3),
                    free_flow_cap=domain.real("free_flow_cap", 0, 480))
    if receipt:
        # The v3 allocation mask is a free Boolean. Prove the same obligations
        # for either availability, independently of the nominal LoS binding.
        info["c2_endpoints"] = z3.Bool("c2_endpoints")
        # The frozen representative flow has link_type=2 (Sens).
        active = info["live_pair"][0]
        info["band_permitted"] = (active, active, info["connected"])
        info["flow_permitted"] = info["connected"]
    return stages


def _properties(group,args,new):
    claims = closure._properties(group,args,new)
    if group=="C2":
        info = args[-1]
        tol = single._number("1/1000000000")
        sla = z3.And(new["flow_rate_mbps"]>=info["min_rate_mbps"]-tol,
                     new["flow_delay_ms"]<=info["max_delay_ms"]+tol,
                     new["flow_plr"]<=info["max_plr"]+tol)
        claims["sla_match"] = sla==new["flow_sla_ok"]
    return claims


def _worker(payload,deadline):
    if not (sys.flags.isolated and __name__=="__main__"):
        raise RuntimeError("Worker only")
    closure._pinned()
    mode = payload["mode"]
    if mode not in SETS or set(payload)!={"mode","modules"}:
        raise ValueError("Unexpected mode")
    # Install only in this isolated worker, never in the parent process.
    comm = payload["modules"]["step_comm"]
    receipt = mode == "single" and "c2_endpoints" in comm
    kinematic = any(key in payload["modules"]["step_physics"] for key in (*motion_bounds(), "turn_vel"))
    radio = any(key in comm for key in ("free_cap", "free_sinr", "free_flow_cap"))
    single._inputs = lambda domain: _inputs(domain, receipt=receipt, kinematic=kinematic, radio=radio)
    single._properties = _properties
    single._translate = closure._translate
    target = single if mode=="single" else double
    return target._worker(payload["modules"],deadline)


def _isolate(modules, mode, deadline):
    with tempfile.TemporaryDirectory() as folder:
        env = {k: os.environ[k] for k in ("WINDIR", "SYSTEMROOT") if k in os.environ}
        env.update(TMP=folder, TEMP=folder, TMPDIR=folder, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        windows = sys.platform == "win32"
        executable = sys.executable
        if windows and sys.prefix != sys.base_prefix:
            executable, env["__PYVENV_LAUNCHER__"] = sys._base_executable, sys.executable
        data = transport._encode(dict(modules=modules,mode=mode), deadline)
        with subprocess.Popen(
            [executable, "-I", "-B", str(Path(__file__).resolve()), "--worker", str(deadline)],
            env=env, cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, bufsize=0, close_fds=True,
            creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
        ) as proc:
            close = None
            try:
                if windows:
                    close = transport._windows_job(proc)
                return transport._pipes(proc, data, deadline)
            finally:
                if proc.poll() is None:
                    proc.kill()
                if close:
                    close()



def formal(modules,mode):
    groups = SETS[mode]
    start = time.perf_counter_ns()
    deadline = start+2_000_000_000
    ident = single._identity(modules)
    try:
        if not ident:
            raise ValueError("Expected full module set")
        candidates.Candidate(modules)
        checks = _isolate(modules,mode,deadline)
        if set(checks)!=set(groups):
            raise RuntimeError("Unexpected response")
        transport._remaining(deadline)
    except (TimeoutError,subprocess.TimeoutExpired):
        checks = {k:dict(status="timeout") for k in groups}
    except (OSError,RuntimeError):
        checks = {k:dict(status="unknown") for k in groups}
    except (ValueError,RecursionError,panel.ContractError):
        checks = {k:dict(status="invalid") for k in groups}
    result = dict(source_sha256=ident,mode=mode,solver=z3.get_version_string(),scope="v3.1-sla-dev",
                  checks=checks,elapsed_ms=(time.perf_counter_ns()-start)/1.e6)
    result["ok"] = validate(result,mode,ident)
    return result


def validate(result,mode,ident):
    checks = result["checks"]
    if (result["source_sha256"]!=ident or result["mode"]!=mode or result["scope"]!="v3.1-sla-dev"
            or set(checks)!=set(SETS[mode])):
        raise ValueError("Unexpected source, scope or groups")
    terms = ({"C2":{"sla_match"},"mission":{"closure","closure_time_if_consistent"},
              "C3":{"declared_layer_reads_only"}} if mode=="single" else
             {"composed":{"t1_sla_match","t2_sla_match","t1_balance","t2_balance"}})
    if not all(item["status"]==("checked" if k=="C3" else "proved") for k,item in checks.items()):
        return False
    if not all(v.issubset(checks[k]["obligations"]) for k,v in terms.items()):
        raise ValueError("Missing obligations")
    return True


if __name__=="__main__" and sys.flags.isolated:
    limit = int(sys.argv[2])
    try:
        payload = transport._decode(sys.stdin.buffer.read(transport._LIMIT+1),limit)
        sys.stdout.buffer.write(transport._encode(_worker(payload,limit),limit))
    except TimeoutError:
        raise SystemExit(transport._EXPIRED)
