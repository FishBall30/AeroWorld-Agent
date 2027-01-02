"""Single-GPU, single-prompt training on a frozen, execution-scored patch grammar.

Do not load the validation bank until all optimizer steps and the final save.
No reference model is resident beside the adapted model.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import random

import torch

from agents.records import ROOT, digest
from rlvr_gvpo.comparison import aggregate
from rlvr_gvpo.dataset_gen import CODES
from rlvr_gvpo.model_store import MODEL, REVISION
from rlvr_gvpo.policy import Policy, Monitor, stage, group_loss, preference, dpo_loss, greedy
from rlvr_gvpo.reward_oracle import DEFAULT, sha, write, producer_hash

HOME=DEFAULT.parent
LOG=ROOT/"results/gvpo_logs.jsonl"
ADAPTERS=ROOT/"results/checkpoints/gvpo"


def training_hash():
    return digest({k:(ROOT/f"rlvr_gvpo/{k}.py").read_text(encoding="utf8")
                   for k in ("policy","model_store","train_gvpo","comparison")})


def load_bank(split):
    if split not in ("train","validation"):
        raise ValueError("Invalid split")
    manifest=json.loads((DEFAULT/"manifest.json").read_bytes())
    file=DEFAULT/(split+".jsonl")
    if manifest["source"]!=producer_hash() or manifest["files"][file.name]!=sha(file):
        raise ValueError("Oracle mismatch")
    bank=[]
    ids=range(360) if split=="train" else range(360,400)
    with file.open("rb") as f:
        for i,raw in zip(ids,f,strict=True):
            row=json.loads(raw)
            if (row["task"]["index"]!=i or row["task"]["split"]!=split
                    or tuple(c["code"] for c in row["candidates"])!=CODES):
                raise ValueError("Malformed oracle")
            bank.append(row)
    return bank


class Curriculum:
    def __init__(self,rows):
        self.rng=random.Random(42)
        self.banks={k:[i for i,row in enumerate(rows) if row["task"]["stage"]==k] for k in (1,2,3)}
        self.pending={k:[] for k in self.banks}

    def next(self,step):
        k=stage(step)
        if not self.pending[k]:
            self.pending[k]=self.banks[k].copy()
            self.rng.shuffle(self.pending[k])
        return self.pending[k].pop()


def sample(row,logp,rng):
    values=logp.detach().cpu().tolist()
    weights=[math.exp(x) for x in values]
    if len(values)!=8 or not math.isclose(math.fsum(weights),1.,abs_tol=1e-5):
        raise ValueError("Invalid sampling probabilities")
    draw=rng.choices(range(8),weights=weights,k=4)
    rewards=[row["candidates"][j]["reward"]["r_total"] for j in draw]
    return dict(index=row["task"]["index"],logp=values,draw=draw,rewards=rewards)


def metrics(row,logp):
    choices=row["candidates"]
    best=choices[greedy(logp)]
    probs=logp.double().softmax(0).tolist()
    def mass(key):
        return min(1.,math.fsum(p for p,c in zip(probs,choices,strict=True) if c[key]))
    return dict(passed=best["passed"],proof=best["proof"],p_pass=mass("passed"),
                p_proof=mass("proof"),worst=best["worst"])


def step_summary(bank,groups):
    samples=[bank[g["index"]]["candidates"][i] for g in groups for i in g["draw"]]
    def mean(f):
        return math.fsum(f(s) for s in samples)/len(samples)
    return dict(mean_reward=mean(lambda c:c["reward"]["r_total"]),
                z3_pass_rate=mean(lambda c:c["proof"]),
                non_leak_rate=mean(lambda c:c["reward"]["r_non_leak"]),
                first_pass_rate=math.fsum(bank[g["index"]]["candidates"][g["draw"][0]]["passed"]
                                          for g in groups)/len(groups))


def _save(policy,root,name):
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    path=root/name
    path.mkdir()
    state=get_peft_model_state_dict(policy.model,save_embedding_layers=False)
    if sum(x.numel() for x in state.values())!=policy.n or any(
            not torch.isfinite(x).all() for x in state.values()):
        raise RuntimeError("Invalid adapter")
    save_file({k:v.detach().cpu().contiguous() for k,v in state.items()},
              str(path/"adapter_model.safetensors"),metadata={"format":"pt"})
    cfg=policy.model.peft_config["default"]
    cfg.save_pretrained(path)
    return {p.name:sha(p) for p in path.iterdir()}


def _train(scale,model,monitor,folder,checkpoint,log):
    rows=load_bank("train")
    ids=[model.encode(row["prompt"]) for row in rows]
    gvpo=scale=="3b"
    rng=random.Random(42)
    curriculum=Curriculum(rows)
    references=[]
    pairs=[]
    snapshots={}
    with (folder/"reference.jsonl").open("xb") as output, torch.no_grad():
        model.model.eval()
        for i,x in enumerate(ids):
            ref=model.forward(x)
            references.append(ref.detach())
            group=sample(rows[i],ref,rng) if not gvpo else None
            pair=preference(group["draw"],group["rewards"]) if group else None
            if pair is not None:
                pairs.append((i,pair,group))
            write(output,dict(index=i,logp=ref.tolist(),tokens=len(x),group=group,pair=pair))
            if (i+1)%60==0:
                print("Reference",scale,i+1,monitor.read(),flush=True)
    # 7B draws and preference labels are complete before any DPO update.
    if not gvpo and not pairs:
        raise RuntimeError("No strict preference pairs")
    random.Random(42).shuffle(pairs)
    steps=250 if gvpo else math.ceil(len(pairs)/4)
    model.model.train()
    model.optimizer.zero_grad(set_to_none=True)
    step=skips=attempt=0
    bucket=[]
    with (folder/"updates.jsonl").open("xb") as updates, (folder/"progress.jsonl").open("xb") as progress:
        while step<steps:
            attempt+=1
            if attempt>1000:
                raise RuntimeError("No progress under group filtering")
            active=0
            groups=[]
            todo=([ (curriculum.next(step+1),None,None) for _ in range(4)] if gvpo
                  else pairs[4*step:4*step+4])
            for i,pair,original in todo:
                monitor.read()
                logp=model.forward(ids[i])
                if gvpo:
                    group=sample(rows[i],logp,rng)
                    result=group_loss(logp,references[i],group["draw"],group["rewards"])
                    if result is None:
                        skips+=1
                        groups.append(group|dict(skip=True))
                        del logp
                        continue
                    loss,kl,std=result
                    group.update(kl=kl,std=std)
                else:
                    group=original | dict(pair=pair,current=logp.detach().tolist())
                    loss=dpo_loss(logp,references[i],pair)
                if not torch.isfinite(loss):
                    raise ArithmeticError("Nonfinite loss")
                loss.backward()
                active+=1
                groups.append(group|dict(skip=False,loss=float(loss.detach())))
                del loss,logp
            grad=model.update(active) if active else None
            write(updates,dict(attempt=attempt,step=step+1,groups=groups,active=active,grad_norm=grad))
            bucket.extend(groups)
            if not active:
                continue
            step+=1
            if gvpo and step in (80,170):
                snapshots[str(step)]=_save(model,checkpoint,str(step))
            if step%10==0 or step==steps:
                summary=dict(scale=scale,step=step,attempt=attempt,groups=len(bucket),skipped_total=skips,
                             stage=stage(step) if gvpo else "dpo",**step_summary(rows,bucket),**monitor.read())
                write(progress,summary)
                write(log,summary)
                print(json.dumps(summary),flush=True)
                bucket.clear()
    snapshots["final"]=_save(model,checkpoint,"final")
    return dict(steps=steps,attempts=attempt,dropped_groups=skips,pairs=len(pairs),
                max_train_tokens=max(map(len,ids)),adapters=snapshots)


@torch.no_grad()
def evaluate(model,folder):
    model.model.eval()
    rows=load_bank("validation")
    results=[]
    with (folder/"held.jsonl").open("xb") as out:
        for row in rows:
            ids=model.encode(row["prompt"])
            with model.model.disable_adapter():
                a=model.forward(ids)
            b=model.forward(ids)
            item=dict(index=row["task"]["index"],family=row["task"]["family"],
                      base=metrics(row,a), tuned=metrics(row,b))
            write(out,dict(measurement=item,base=a.tolist(),tuned=b.tolist(),
                           base_code=CODES[greedy(a)],tuned_code=CODES[greedy(b)],tokens=len(ids)))
            results.append(item)
    return aggregate(results)


def run(scale,folder,checkpoint,log_path):
    folder.mkdir(parents=True,exist_ok=False)
    checkpoint.mkdir(parents=True,exist_ok=False)
    log_path.parent.mkdir(parents=True,exist_ok=True)
    if log_path.exists():
        previous=[json.loads(row)["scale"] for row in log_path.read_bytes().splitlines()]
        if scale!="7b" or set(previous)!={"3b"}:
            raise FileExistsError("Use a fresh log path")
    source=training_hash()
    started=datetime.now(timezone.utc).isoformat()
    monitor=Monitor(scale)
    try:
        model=Policy(scale)
        print("Ready",scale,model.n,monitor.read(),flush=True)
        with log_path.open("ab") as log:
            training=_train(scale,model,monitor,folder,checkpoint,log)
        summary=evaluate(model,folder)
        if source!=training_hash():
            raise RuntimeError("Training source changed")
        summary.update(scale=scale,model=MODEL[scale],revision=REVISION[scale],source=source,
                       oracle=sha(DEFAULT/"manifest.json"),utc=started,python=platform.python_version(),
                       torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                       nf4_layers=model.nf4,parameters=model.n,training=training,resources=monitor.read(),
                       files={p.name:sha(p) for p in folder.glob("*.jsonl")})
        with (folder/"summary.json").open("xb") as f:
            write(f,summary)
        print(json.dumps(summary["overall"]),flush=True)
        return summary
    finally:
        monitor.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale",choices=["3b","7b"])
    parser.add_argument("--out",type=Path)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--log",type=Path,default=LOG)
    a=parser.parse_args()
    run(a.scale,a.out or HOME/a.scale,a.checkpoint or ADAPTERS/a.scale,a.log)
