"""Offline mutation-group DAPO-GVPO, filtered GRPO and iterated RFT/DPO.

Training uses the full string of each execution-scored proposal. The behavior
and KL denominator are fixed to the frozen NF4 model for one offline epoch.
Validation is free generation from the prompt, with no candidate menu.

Run rlvr_gvpo.v3.ast_dataset once. This module then provides "train dapo",
"generate dapo" (including Base), "score base", "score dapo", and
"train rft_dpo". If DAPO misses the gate run train/generate/score grpo
before "summarize". No phase reads an archived training set or calls a cloud.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
from random import Random
import time

import psutil
import torch
import torch.nn.functional as F

from agents.records import ROOT
from llm_backend.v3_gcd import V3LocalBackend
from rlvr_gvpo.model_store import REVISION
from rlvr_gvpo.policy import Monitor, TARGETS
from rlvr_gvpo.v3.ast_dataset import OUT, build, evaluate, save
from rlvr_gvpo.v3.lex_reward import scan

CHECKPOINTS = ROOT / "results/checkpoints/v3_dapo"
SEED = 42
STEPS = 250


def objective(logp, old, reference, rewards, valid, fault, *, grpo=False):
    """Token clipping before reduction. Skip a whole group on low population SD."""
    if (logp.ndim != 2 or any(x.shape != logp.shape for x in (old, reference, valid, fault))
            or len(rewards) != logp.shape[0] or not valid.any(dim=1).all()):
        raise ValueError("Malformed group")
    r = logp.new_tensor(rewards)
    std = r.std(unbiased=False)
    if std.item() < 1.e-3:
        return None
    adv = ((r-r.mean())/(std+1.e-6))[:, None]
    ratio = (logp-old.detach()).exp()
    clipped = ratio.clamp(.8, 1.20 if grpo else 1.28)
    diff = reference.detach() - logp
    kl = torch.expm1(diff) - diff
    element = -torch.minimum(adv*ratio, adv*clipped) + .04*kl
    if grpo:
        return ((element*valid).sum(-1)/valid.sum(-1)).mean()
    weights = valid.float() * (1.+fault.float())
    return (element*weights).sum()/weights.sum()


def preference_loss(logp, ref, valid):
    """Chosen then rejected. Combine reference-relative DPO with chosen-token RFT."""
    gain = ((logp-ref.detach()) * valid).sum(-1)
    dpo = -F.logsigmoid(.1 * (gain[0]-gain[1]))
    rft = -(logp[0]*valid[0]).sum()/valid[0].sum()
    return dpo + .1*rft


def encode_response(tokenizer, raw, line):
    # In canonical single-quoted DSL, JSON newline escapes separate Python lines.
    start = sum(len(s)+2 for s in raw.split("\\n")[:line-1])
    end = raw.find("\\n", start)
    if end == -1:
        end = len(raw)
    encoded = tokenizer(raw, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    marked = [a < end and b > start for a, b in encoded["offset_mapping"]]
    if not 64 <= len(ids) <= 256 or not any(marked):
        raise ValueError("Invalid completion length or fault line")
    return ids + [tokenizer.eos_token_id], marked + [False]


def _prompt(tok, prompt):
    rendered = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       add_generation_prompt=True, tokenize=False)
    ids = tok.encode(rendered, add_special_tokens=False)
    if not 0 < len(ids) <= 1024:
        raise ValueError("Prompt exceeds specification")
    return ids


def batch(tok, row, candidates):
    ids = _prompt(tok, row["prompt"])
    responses = [encode_response(tok, c["raw"], row["line"]) for c in candidates]
    width = max(len(x) for x, _ in responses)
    suffix = torch.tensor([x+[tok.pad_token_id]*(width-len(x)) for x, _ in responses], device="cuda")
    masks = torch.tensor([m+[False]*(width-len(m)) for _, m in responses], device="cuda")
    full = torch.cat((torch.tensor([ids]*len(responses), device="cuda"), suffix[:, :-1]), dim=1)
    return full, suffix, masks, suffix != tok.pad_token_id


def _logp(model, inputs):
    full, target = inputs[:2]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Right-padding is downstream of every scored token in causal attention.
        logits = model(input_ids=full, use_cache=False, logits_to_keep=target.shape[1]).logits
        nll = F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="none")
    return -nll.view_as(target)


class Resources(Monitor):
    """Include OS peak working set and child processes in the RSS check."""
    def __init__(self, scale):
        super().__init__(scale)
        torch.cuda.set_per_process_memory_fraction(9_000_000_000/torch.cuda.mem_get_info()[1])

    def read(self):
        if not self.watch.is_alive():
            raise RuntimeError("Lost monitor")
        self.rss = max(self.rss, getattr(psutil.Process().memory_info(), "peak_wset", 0))
        reserved = torch.cuda.max_memory_reserved()
        peak = max(reserved, self.delta, self.free-torch.cuda.mem_get_info()[0])
        if not (0 < peak <= 9_500_000_000 and 0 < self.rss <= 8_000_000_000):
            raise RuntimeError(f"Hard resource limit: {peak} VRAM and {self.rss} RSS")
        return dict(peak_vram_bytes=peak, peak_rss_bytes=self.rss,
                    elapsed_s=time.perf_counter()-self.started, workers=2)


def policy(scale):
    import bitsandbytes as bnb
    from peft import get_peft_model, LoraConfig

    torch.manual_seed(SEED)
    resident = V3LocalBackend(scale).load().resident
    base = resident.model
    base.requires_grad_(False)
    base.config.use_cache = False
    if scale == "7b":
        base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    # Fit the largest four-response batches on a 12 GB laptop by freezing the
    # prefix. All seven projections of the final eight blocks use rank 16.
    n = base.config.num_hidden_layers
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0., bias="none", task_type="CAUSAL_LM",
                     target_modules=TARGETS, layers_to_transform=list(range(n-8, n)))
    model = get_peft_model(base, cfg)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if len(trainable) != 2*8*7 or not all(p.dtype == torch.float32 for p in trainable):
        raise RuntimeError("Wrong LoRA targets")
    optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=5e-6, weight_decay=.01)
    return model, resident.tokenizer, trainable, optimizer


def _sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _schedule(rows, method):
    rng = Random(SEED)
    if method == "rft_dpo":
        # Two independent, balanced passes. Re-select preferences under the
        # updated model before the second pass. No validation data in either.
        groups = [rng.sample(rows[i::4], 8) for i in range(4)]
        for j in range(8):
            for group in groups:
                yield j//4+1, [group[j]]
        return
    # Cover every one of the 360 independent prompts in 250 optimizer updates.
    for stage, families, steps in ((1, (0,), 80), (2, (1, 2), 90), (3, (3,), 80)):
        group = [r for r in rows if r["index"] % 4 in families]
        rng.shuffle(group)
        for i in range(steps):
            yield stage, group[i::steps]


def _group(model, tok, row, method):
    candidates = row["candidates"]
    inputs = batch(tok, row, candidates)
    rewards = [c["reward"]["r_total"] for c in candidates]
    chosen = list(range(4))
    if method == "rft_dpo":
        # Rejection sampling: the current policy ranks the verified proposals.
        # Require a hard proof gap, then retain the most likely in each class.
        with torch.no_grad():
            parts = [_logp(model, tuple(t[i:i+2] for t in inputs)) for i in (0, 2)]
            p = (torch.cat(parts)*inputs[3]).sum(-1)/inputs[3].sum(-1)
        chosen = [max((i for i, c in enumerate(candidates) if c["proof"] == label),
                      key=lambda i: p[i].item()) for label in (True, False)]
        inputs = tuple(t[chosen] for t in inputs)
        with torch.no_grad(), model.disable_adapter():
            ref = _logp(model, inputs)
        loss = preference_loss(_logp(model, inputs), ref, inputs[3])
    else:
        with torch.no_grad(), model.disable_adapter():
            ref = _logp(model, inputs)
        loss = objective(_logp(model, inputs), ref, ref, rewards, inputs[3], inputs[2],
                         grpo=method == "grpo")
    return loss, dict(index=row["index"], selected=chosen, rewards=rewards,
                      completion_tokens=int(inputs[3].sum()), fault_tokens=int(inputs[2].sum()),
                      z3_passes=sum(c["proof"] for c in candidates),
                      non_leak=sum(c["reward"]["r_non_leak"] for c in candidates))


def _bank(tasks):
    rows = _rows("train")
    for task, row in zip(tasks[:360], rows, strict=True):
        if (row["index"] != task.index or row["prompt"] != task.prompt or row["line"] != task.line
                or tuple(c["raw"] for c in row["candidates"]) != task.candidates):
            raise ValueError("Training prompt or patch drift")
    return rows


def train(method, monitor):
    path = OUT/"u4_train.jsonl"
    rows = _bank(build())
    scale = "7b" if method == "rft_dpo" else "3b"
    model, tok, params, optimizer = policy(scale)
    print("Ready", method, monitor.read(), flush=True)
    step = skips = 0
    bucket = []
    log = OUT/f"u4_{method}_updates.jsonl"
    with log.open("w", encoding="utf8") as output:
        for stage, group in _schedule(rows, method):
            optimizer.zero_grad(set_to_none=True)
            samples = []
            for row in group:
                monitor.read()
                loss, info = _group(model, tok, row, method)
                if loss is None:
                    skips += 1
                    continue
                if not torch.isfinite(loss):
                    raise ArithmeticError("Nonfinite objective")
                loss.backward()
                info["loss"] = float(loss.detach())
                samples.append(info)
                del loss
            if not samples:
                continue
            for p in params:
                if p.grad is None:
                    raise ValueError("Disconnected adapter")
                p.grad.div_(len(samples))
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            step += 1
            bucket.extend(samples)
            record = dict(step=step, stage=stage, skipped=skips, grad_norm=float(norm),
                          groups=samples, **monitor.read())
            if step % 10 == 0 or step in (1, 32, 250):
                size = 4*len(bucket)
                stats = dict(mean_reward=sum(sum(x["rewards"]) for x in bucket)/size,
                             z3_pass_rate=sum(x["z3_passes"] for x in bucket)/size,
                             non_leak_rate=sum(x["non_leak"] for x in bucket)/size)
                record.update(stats)
                print(method, step, stats, monitor.read(), flush=True)
                bucket.clear()
            print(json.dumps(record, allow_nan=False), file=output, flush=True)
    if step != (32 if method == "rft_dpo" else STEPS):
        raise ValueError("Incomplete training")
    checkpoint = CHECKPOINTS/method
    checkpoint.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint, safe_serialization=True, save_embedding_layers=False)
    summary = dict(method=method, scale=scale, revision=REVISION[scale], steps=step,
                   skipped=skips, adapter=checkpoint.relative_to(ROOT).as_posix(),
                   weights=_sha(checkpoint/"adapter_model.safetensors"), config=_sha(checkpoint/"adapter_config.json"),
                   parameters=sum(p.numel() for p in params), train_sha256=_sha(path), updates=_sha(log),
                   strategy="offline mutation groups, NF4 double-quantized, LoRA r16 final 8 blocks",
                   completion="full JSON functions", seed=SEED, resources=monitor.read(),
                   torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    _write_summary(OUT/f"u4_{method}_training.json", summary)
    return model, tok


def _write_summary(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, indent=2)+"\n", encoding="utf8")
    tmp.replace(path)


def _rows(name):
    return [json.loads(line) for line in (OUT/f"u4_{name}.jsonl").read_bytes().splitlines()]


@torch.inference_mode()
def _generate(model, tok, tasks):
    """Identical left-padded greedy generation for both local arms, GCD disabled."""
    prompts = [_prompt(tok, t.prompt) for t in tasks]
    width = max(map(len, prompts))
    padded = torch.tensor([[tok.pad_token_id]*(width-len(ids))+ids for ids in prompts], device="cuda")
    torch.manual_seed(SEED)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    output = model.generate(input_ids=padded, attention_mask=(padded != tok.pad_token_id).long(),
                            max_new_tokens=256, do_sample=False, temperature=None, top_p=None,
                            top_k=None, use_cache=True, pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    latency = 1000*(time.perf_counter()-begin)
    replies = tok.batch_decode(output[:, width:].tolist(), skip_special_tokens=True)
    return [dict(index=t.index, raw=reply, latency_ms=latency/len(tasks), batch_size=len(tasks),
                 prompt_sha256=sha256(t.prompt.encode()).hexdigest(), tokens_prompt=len(ids),
                 seed=SEED, max_new_tokens=256, constrained=False)
            for t, reply, ids in zip(tasks, replies, prompts, strict=True)]


def generate(method, monitor):
    training = json.loads((OUT/f"u4_{method}_training.json").read_bytes())
    if _sha(CHECKPOINTS/method/"adapter_model.safetensors") != training["weights"]:
        raise ValueError("Adapter digest mismatch")
    tasks = build()[360:]
    resident = V3LocalBackend("3b", adapter=CHECKPOINTS/method).load().resident
    model, tok = resident.model, resident.tokenizer
    arms = ("base", method) if method == "dapo" else (method,)
    for arm in arms:
        output = []
        with model.disable_adapter() if arm == "base" else nullcontext():
            for i in range(0, 40, 20):
                output.extend(_generate(model, tok, tasks[i:i+20]))
                print("generation", arm, i+20, monitor.read(), flush=True)
        save(OUT/f"u4_{arm}_generated.jsonl", output)
        _write_summary(OUT/f"u4_{arm}_resources.json", monitor.read())


def score(arm):
    tasks = build()
    generated = _rows(arm+"_generated")
    if [x["index"] for x in generated] != list(range(360, 400)):
        raise ValueError("Incomplete generation")
    def recheck(record):
        task = tasks[record["index"]]
        if sha256(task.prompt.encode()).hexdigest() != record["prompt_sha256"]:
            raise ValueError("Prompt mismatch")
        return record | evaluate(task, record["raw"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        save(OUT/f"u4_{arm}.jsonl", pool.map(recheck, generated))
    print(arm, _summary(_rows(arm)), flush=True)


def _summary(rows):
    if [r["index"] for r in rows] != list(range(360, 400)):
        raise ValueError("Expected all 40 held-out prompts")
    return dict(n=len(rows), fenced=sum(r["raw"].lstrip().startswith("```") for r in rows),
                **{key: sum(r[key] for r in rows)
                               for key in ("json_valid", "legal", "proof", "execution", "passed")})


def _check_training(method, report, bank):
    checkpoint = CHECKPOINTS/method
    paths = {"weights": checkpoint/"adapter_model.safetensors",
             "config": checkpoint/"adapter_config.json", "train_sha256": OUT/"u4_train.jsonl",
             "updates": OUT/f"u4_{method}_updates.jsonl"}
    if any(report[k] != _sha(path) for k, path in paths.items()):
        raise ValueError(f"Unbound training evidence for {method}")
    expected = list(_schedule(bank, method))
    updates = _rows(method+"_updates")
    if len(updates) != len(expected) or report["steps"] != len(expected):
        raise ValueError("Missing optimizer updates")
    for step, ((stage, group), update) in enumerate(zip(expected, updates, strict=True), 1):
        if (update["step"], update["stage"]) != (step, stage):
            raise ValueError("Wrong curriculum order")
        for actual, row in zip(update["groups"], group, strict=True):
            candidates = row["candidates"]
            if (actual["index"] != row["index"] or
                    actual["rewards"] != [c["reward"]["r_total"] for c in candidates]):
                raise ValueError("Training label mismatch")
            selected = actual["selected"]
            if method == "rft_dpo":
                if [candidates[i]["proof"] for i in selected] != [True, False]:
                    raise ValueError("Missing hard-gated preference pair")
            elif selected != [0, 1, 2, 3]:
                raise ValueError("Incomplete training group")


def _checked_arm(arm, tasks):
    rows = _rows(arm)
    for t, generated, scored in zip(tasks[360:], _rows(arm+"_generated"), rows, strict=True):
        if (t.index != generated["index"] or sha256(t.prompt.encode()).hexdigest() != generated["prompt_sha256"]
                or any(scored[k] != v for k, v in generated.items()) or generated["seed"] != SEED
                or generated["max_new_tokens"] != 256 or generated["constrained"]):
            raise ValueError("Mismatched paired prompt or generation")
    return rows


def summarize():
    tasks = build()
    if _rows("tasks") != json.loads(json.dumps([asdict(t) for t in tasks])):
        raise ValueError("Dataset drift")
    bank = _bank(tasks)
    base, dapo = (_checked_arm(arm, tasks) for arm in ("base", "dapo"))
    left, right = _summary(base), _summary(dapo)
    diff = [int(b["passed"])-int(a["passed"]) for a, b in zip(base, dapo, strict=True)]
    delta = dict(net=sum(diff), pp=2.5*sum(diff), wins=diff.count(1), ties=diff.count(0),
                 losses=diff.count(-1))
    methods = ["dapo", "rft_dpo"]
    all_rows = [c for t in bank for c in t["candidates"]] + base + dapo
    primary = ordering = scan(all_rows)
    if delta["net"] < 8 or ordering["inversions"] or not ordering["ranges_ok"]:
        methods.append("grpo")
        fallback = _checked_arm("grpo", tasks)
        right["grpo"] = _summary(fallback)
        ordering = scan(all_rows + fallback)
    training = {m: json.loads((OUT/f"u4_{m}_training.json").read_bytes()) for m in methods}
    for method in methods:
        _check_training(method, training[method], bank)
    resources = [t["resources"] for t in training.values()]
    for arm in ["base", *(m for m in methods if m != "rft_dpo")]:
        resources.append(json.loads((OUT/f"u4_{arm}_resources.json").read_bytes()))
    maxes = {k: max(r[k] for r in resources) for k in ("peak_vram_bytes", "peak_rss_bytes", "workers")}
    maxes["workers"] = max(3, maxes["workers"])  # offline execution pool
    maxes["dapo_target_7_5gb"] = training["dapo"]["resources"]["peak_vram_bytes"] <= 7_500_000_000
    checks = dict(net_gain=delta["net"] >= 8, reward_order=ordering["inversions"] == 0 and ordering["ranges_ok"],
                  resources=maxes["peak_vram_bytes"] <= 9_500_000_000
                  and maxes["peak_rss_bytes"] <= 8_000_000_000 and maxes["workers"] <= 4)
    ok = all(checks.values())
    result = dict(baseline_metrics=left, upgrade_metrics=right, delta=delta, checks=checks,
                  decision="GO" if ok else "NO-GO", enabled=ok,
                  reason="All criteria met" if ok else "Failed: "+", ".join(k for k, v in checks.items() if not v),
                  selected="dapo" if ok else "grpo", training=training, resources=maxes, reward_scan=ordering,
                  primary_reward_scan=primary, task_sha256=_sha(OUT/"u4_tasks.jsonl"),
                  evidence_sha256={p.name: _sha(p) for p in sorted(OUT.glob("u4_*"))
                                   if p.suffix in (".json", ".jsonl")},
                  protocol="Offline group of four complete AST patches. Free greedy 256-token validation "
                           "with strict JSON, DSL, both C4 projections, execution, NRMSE20 <= .10 and no observation errors.")
    _write_summary(OUT/"u4.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["train", "generate", "score", "summarize"])
    parser.add_argument("method", nargs="?", choices=["dapo", "rft_dpo", "grpo", "base"])
    args = parser.parse_args()
    if args.phase == "summarize":
        return summarize()
    if args.phase == "score" and args.method in ("base", "dapo", "grpo"):
        return score(args.method)
    if args.method not in ("dapo", "rft_dpo", "grpo") or args.phase == "score" or (
            args.phase == "generate" and args.method == "rft_dpo"):
        parser.error("Select an applicable method")
    monitor = Resources("7b" if args.method == "rft_dpo" else "3b")
    try:
        (train if args.phase == "train" else generate)(args.method, monitor)
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
