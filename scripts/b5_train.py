"""Train B5 on the offline split and select by held-out 50-slot rollout error.

No model selection on benchmark cases. Training has ten five-slot truncated
backpropagation windows per episode. Validation rolls from the initial state
using the published action sequence without ever replacing a prediction.
"""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from baselines import b5_neural_blackbox_wm as net
from scripts import b5_data as data

SEED = 731915
OUT = data.ROOT/"results/checkpoints/b5"
EPOCHS = 12
REG = dict(pos=.001,vel=.1,energy=.0001,sinr_linear=.1,cap_mbps=.15,
           jam_power_w=.08,slice_w=.2,queue_mb=.25,drop_mb=.4,flow_rate_mbps=.6,
           flow_delay_ms=.4,flow_plr=.5,flow_aoi_s=.2)


def loss(state, target, estimate, logits):
    terms = [F.smooth_l1_loss((estimate[k]-target[k])/scale,torch.zeros_like(target[k]),beta=.15)
             for k,scale in REG.items()]
    binary = {k:target[k] for k in sorted(net.BOOL)}
    binary.update(advance=(target["dag_progress"] > state["dag_progress"]).float(),
                  link=(target["cap_mbps"] > 0).float(),
                  change=(target["bw_scale"] != state["bw_scale"]).float())
    for k, label in binary.items():
        penalty = F.binary_cross_entropy_with_logits(logits[k],label,reduction="none")
        if k in ("advance","subnet_closed"):
            penalty = penalty*(1.+2.*label)
        terms.append(penalty.mean())
    terms.extend([F.cross_entropy(logits["flow_band"].flatten(0,1),target["flow_band"].long().flatten()),
                  (logits["bw_delta"]-(target["bw_scale"]-state["bw_scale"])).square().mean(),
                  ((logits["lct"].sigmoid()-target["subnet_lct_s"]).abs()*target["subnet_closed"]).mean()])
    return torch.stack(terms).sum()


def inventory(cache):
    paths = dict(train=[],validation=[])
    raw = (cache/"manifest.json").read_bytes()
    manifest = json.loads(raw)
    cursor = 0
    for split,(_,count) in data.SPLITS.items():
        for i in range(count):
            seed, cfg = data.design(split,i)
            path = cache/f"{split}-{i:03d}.npz"
            record = dict(split=split,index=i,seed=seed,design=cfg,slots=50,file=path.name,
                          sha256=sha256(path.read_bytes()).hexdigest())
            if manifest[cursor] != record:
                raise ValueError(f"Unexpected B5 supervision {split}/{i}")
            paths[split].append(path)
            cursor += 1
    if cursor != len(manifest):
        raise ValueError("Unexpected trajectory count")
    return paths,sha256(raw).hexdigest()


def groups(files, epoch):
    rng = np.random.default_rng([SEED,epoch])
    for m in rng.permutation(5):
        # Match variable F and M without padding phantom flows.
        bucket = files[m::5]
        rng.shuffle(bucket)
        for j in range(0,len(bucket),20):
            yield bucket[j:j+20]


def batch(files, device):
    # The CPU holds only one bucket batch, never a corpus of tensors.
    arrays = {}
    wanted = net.PUBLIC | set(data.STATE) | net.ACTION
    for i, path in enumerate(files):
        with np.load(path,allow_pickle=False) as episode:
            if set(episode.files) != wanted:
                raise ValueError("Unexpected offline fields")
            for k in sorted(wanted):
                x = episode[k]
                if not i:
                    arrays[k] = np.empty((len(files), *x.shape), np.float32)
                arrays[k][i] = x
    s = net.normalize(net.tensor({k:arrays[k] for k in data.STATE},device))
    a = net.tensor({k:arrays[k] for k in data.ACTION},device)
    cfg = net.tensor({k:arrays[k] for k in net.PUBLIC},device)
    return s,a,cfg


def _slot(block,t):
    return {k:v[:,t] for k,v in block.items()}


def fit(model, dataset, optimizer, epoch, steps=50):
    states,actions,cfg = dataset
    memory = None
    losses = []
    for left in range(0,steps,5):
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for t in range(left,left+5):
            prev = _slot(states,t)
            feedback = t>left and (epoch>=8 or epoch>=4 and t%2)
            x = prediction if feedback else prev
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=x["pos"].is_cuda):
                prediction,memory,logits = model(x,_slot(actions,t),cfg,memory)
                total = total + loss(prev,_slot(states,t+1),prediction,logits)/5.
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        losses.append(total.detach())
        memory = tuple(h.detach() for h in memory)
    return torch.stack(losses).float().mean().item()


@torch.inference_mode()
def evaluate(model, dataset, steps=50):
    states,actions,cfg = dataset
    memory = None
    current = _slot(states,0)
    errors = []
    for t in range(steps):
        current,memory,_ = model(current,_slot(actions,t),cfg,memory)
        errors.append(torch.stack([(current[k]-states[k][:,t+1]).abs().mean() for k in data.STATE]))
    values = torch.stack(errors).cpu().numpy()
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite validation rollout")
    return dict(mean=float(values.mean()),field=dict(zip(data.STATE,map(float,values.mean(0)),strict=True)),
                horizons={str(h):float(values[h-1].mean()) for h in (1,10,30,50) if h<=steps})


def resources():
    mem = psutil.Process().memory_info()
    ram = max(mem.rss,getattr(mem,"peak_wset",0))
    reserved = torch.cuda.max_memory_reserved()
    if ram > 8_000_000_000 or reserved > 9_500_000_000 or psutil.virtual_memory().available < 750_000_000:
        raise MemoryError("B5 resource limit")
    return dict(process_bytes=ram,peak_cuda_reserved=reserved)


def train(cache, out, epochs):
    if not 1 <= epochs <= EPOCHS:
        raise ValueError("Expected 1..12 epochs")
    files, manifest = inventory(cache)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.cuda.set_per_process_memory_fraction(min(1.,9.e9/torch.cuda.get_device_properties(0).total_memory))
    model = net.STGAT().cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00005)
    out.mkdir(parents=True,exist_ok=False)
    with (out/"events.jsonl").open("x",encoding="utf8") as log:
        def record(**row):
            entry = json.dumps(dict(row,**resources()),sort_keys=True,allow_nan=False)
            log.write(entry+"\n")
            log.flush()
            if row["event"] != "batch":
                print(entry,flush=True)

        source = {path.name:sha256(path.read_bytes()).hexdigest() for path in
                  map(Path,[data.__file__,net.__file__,__file__])}
        record(event="start",manifest=manifest,source=source,seed=SEED,epochs=epochs,
               python=platform.python_version(),cuda=torch.version.cuda,torch=str(torch.__version__),
               gpu=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in model.parameters()))
        best = math.inf
        clock = perf_counter()
        for epoch in range(1,epochs+1):
            start = perf_counter()
            model.train()
            losses = []
            for paths in groups(files["train"],epoch):
                value = fit(model,batch(paths,"cuda"),optimizer,epoch)
                losses.append(value)
                record(event="batch",epoch=epoch,files=[p.name for p in paths],loss=value)
            model.eval()
            checks = [evaluate(model,batch(paths,"cuda")) for paths in groups(files["validation"],0)]
            risk = math.fsum(c["mean"] for c in checks)/len(checks)
            if risk < best:
                best = risk
                selected = epoch
                weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            record(event="epoch",epoch=epoch,lr=optimizer.param_groups[0]["lr"],
                   loss=math.fsum(losses)/len(losses),validation=checks,risk=risk,
                   selected=selected,seconds=perf_counter()-start)
            schedule.step()
        path = out/"best.pt"
        with path.open("xb") as f:
            torch.save(weights,f)
        record(event="finish",selected=selected,risk=best,seconds=perf_counter()-clock,
               weights_sha256=sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=data.CACHE)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--epochs",type=int,default=EPOCHS)
    args = parser.parse_args()
    train(args.cache,args.out,args.epochs)
