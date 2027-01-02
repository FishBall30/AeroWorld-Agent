"""Cache immutable execution evidence for every complete branch, never target labels."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

from agents import sandbox
from agents.audit_schema import AuditDomain, AuditVerdict
from agents.dsl_spec import validate_dsl_source
from agents.records import ROOT, Strict, digest
from agents.z3_verifier import verify
from rlvr_gvpo.dataset_gen import CODES, build, compile_patch, faulty_parent, prompt, split_fields
from rlvr_gvpo.rollout_worker import measure
from rlvr_gvpo.panel import panel, select

DEFAULT = ROOT/"results/training/oracle"


class Reward(Strict):
    r_syntax: float
    r_z3_inv: float
    r_non_leak: float
    r_fidelity: float
    r_redteam: float
    r_len_penalty: float
    r_total: float


def combine(syntax, inv, non_leak, fidelity, redteam, length):
    if any(type(x) is not float or not 0 <= x <= 1 for x in (syntax,inv,non_leak,fidelity,redteam,length)):
        raise ValueError("Each component must be a finite unit score")
    return .15*syntax+.20*inv+.20*non_leak+.25*fidelity+.15*redteam-.05*length


def prove(program,eta):
    for name,source in program.items():
        sandbox._check_source(source)
        validation = validate_dsl_source(source,strict=True)
        if not validation.valid or validation.defined_functions != (name,):
            raise ValueError("Invalid candidate")
    audit = verify(program,domain=AuditDomain(eta=eta))
    if audit.status in ("timeout","unknown","invalid","missing","vacuous","unsupported"):
        raise RuntimeError(f"Unscored audit: {audit.status}")
    if (audit.source_sha256!=digest(program) or audit.domain!=AuditDomain(eta=eta)
            or any(x.status not in ("proved","violated") for x in audit.checks.values())):
        raise RuntimeError("Incomplete audit")
    return audit


def _key(prog,eta):
    return digest([prog,eta])


def jobs(tasks):
    out = {}
    for task in tasks:
        for code in CODES:
            for prog in split_fields(compile_patch(task,code)):
                out[_key(prog,task.eta)] = (prog,task.eta)
    return out


def _witness(task,cache):
    if task.family != "cti":
        return ""
    fault = split_fields(faulty_parent(task))[0]
    cti = cache[_key(fault,task.eta)].minimal_cti
    if cti is None or cti.faulty_function != "step_comm":
        raise ValueError("Missing solver counterexample")
    state = cti.counterexample_state
    return (f"Witness {cti.contract_id} in {cti.faulty_function}, "
            f"{state['field']}={state['actual']} from unclipped backlog. Repair both requested sites.")


def _candidate(task,code,program,metrics,cache):
    ids = [_key(p,task.eta) for p in split_fields(program)]
    pair = [cache[k] for k in ids]
    if any(pair[0].checks[k].status != pair[1].checks[k].status for k in ("C1","C2","C3","mission")):
        raise ValueError("Inconsistent shared proof")
    inv = sum(pair[0].checks[k].status=="proved" for k in ("C1","C2","C3","mission"))/4.
    leak = float(all(v.z3_non_interference_passed for v in pair))
    proof = all(v.passed for v in pair)
    selected = select(metrics["max_rel_err"],metrics["nrmse"])
    worst = max(metrics["max_rel_err"][j] for j in selected)
    error = metrics["nrmse"][0]
    fidelity,robustness = math.exp(-error),math.exp(-worst)
    length = len(code)/768.
    reward = Reward(r_syntax=1.,r_z3_inv=inv,r_non_leak=leak,r_fidelity=fidelity,
                    r_redteam=robustness,r_len_penalty=length,
                    r_total=combine(1.,inv,leak,fidelity,robustness,length))
    passed = proof and error <= .10 and metrics["visible_mismatch"][0]==0 and metrics["hidden_nonzero"][0]==0
    return dict(code=code,source=digest(program), audits=ids, proof=proof, passed=passed,
                reward=reward.model_dump(), nrmse=error,worst=worst,selected=selected,
                stress=[{k:values[j] for k,values in metrics.items()} for j in selected])


def label(task,cache):
    inputs = panel(task.index,task.eta)
    programs = [compile_patch(task,c) for c in CODES]
    metrics = measure(inputs, programs)
    candidates = [_candidate(task,c,p,m,cache) for c,p,m in zip(CODES,programs,metrics,strict=True)]
    return dict(task=task.model_dump(mode="json"),prompt=prompt(task,_witness(task,cache)),
                panel=digest([[asdict(s) for s in row.slots] for row in inputs]), candidates=candidates)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def write(f,x):
    f.write((json.dumps(x,allow_nan=False,separators=(",",":"))+"\n").encode())
    f.flush()


def producer_hash():
    files = [*(ROOT/"rlvr_gvpo"/(name+".py") for name in
               ("fixture","panel","rollout_worker","dataset_gen","reward_oracle")),
             *(ROOT/"agents").glob("*.py"),*(ROOT/"truth_bench").glob("*.py"),ROOT/"configs/default.yaml"]
    return digest({p.relative_to(ROOT).as_posix():p.read_text(encoding="utf8") for p in files})


def generate(folder):
    folder.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    tasks = build()
    work = jobs(tasks)
    manifest = dict(source=producer_hash(),cases=len(tasks),proofs=len(work))
    cache = {}
    print("Unique proof requests",len(work),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        with (folder/"audits.jsonl").open("xb") as f:
            for k,proof in zip(work,pool.map(lambda x:prove(*x),work.values()),strict=True):
                cache[k] = proof
                write(f,[k,proof.model_dump(mode="json")])
        for split in ("train","validation"):
            bank = [t for t in tasks if t.split==split]
            print("Generating",split,flush=True)
            with (folder/(split+".jsonl")).open("xb") as f:
                for row in pool.map(lambda task:label(task,cache),bank):
                    write(f,row)
    if producer_hash()!=manifest["source"]:
        raise RuntimeError("Oracle changed")
    manifest["files"] = {f.name:sha(f) for f in sorted(folder.glob("*.jsonl"))}
    manifest["elapsed_s"] = time.perf_counter()-start
    with (folder/"manifest.json").open("xb") as f:
        write(f,manifest)
    print(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    generate(parser.parse_args().out)
