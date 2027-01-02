"""Exact probabilities for an autoregressive 2 x 4 patch grammar. One prompt per group."""
import math
import threading
import time

import psutil
import torch
import torch.nn.functional as F

from rlvr_gvpo.model_store import resolve

LIMITS = {"3b":6_500_000_000,"7b":8_499_999_999}
TARGETS = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]


def check_memory(scale,vram,rss):
    if not (0 < vram <= LIMITS[scale] and 0 < rss <= 8_000_000_000):
        raise RuntimeError(f"Resource guard {scale}, GPU={vram}, RSS={rss}")


class Monitor:
    """PyTorch reserved peak plus sampled device delta and process-tree RSS."""
    def __init__(self,scale):
        self.scale = scale
        self.rss = self.delta = 0
        self.started = time.perf_counter()
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA bf16 required")
        self.free,total = torch.cuda.mem_get_info()
        if "5070 Ti" not in torch.cuda.get_device_name() or self.free < LIMITS[scale]:
            raise RuntimeError("Unexpected device or insufficient VRAM")
        torch.cuda.set_per_process_memory_fraction(LIMITS[scale]/total)
        torch.cuda.reset_peak_memory_stats()
        self.stop = threading.Event()
        self.watch = threading.Thread(target=self._monitor,daemon=True)
        self.watch.start()

    def _monitor(self):
        proc=psutil.Process()
        while not self.stop.is_set():
            rss=0
            for p in (proc,*proc.children(recursive=True)):
                try:
                    rss += p.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            self.rss=max(self.rss,rss)
            self.delta=max(self.delta,self.free-torch.cuda.mem_get_info()[0])
            self.stop.wait(.1)

    def read(self):
        if not self.watch.is_alive():
            raise RuntimeError("Resource monitor stopped")
        reserved=torch.cuda.max_memory_reserved()
        peak=max(reserved,self.delta,self.free-torch.cuda.mem_get_info()[0])
        check_memory(self.scale,peak,self.rss)
        return dict(peak_vram_mb=peak/1e6,peak_ram_mb=self.rss/1e6,
                    reserved_mb=reserved/1e6,elapsed_s=time.perf_counter()-self.started)

    def close(self):
        self.stop.set()
        self.watch.join()


def stage(step):
    if type(step) is not int or not 1 <= step <= 250:
        raise ValueError("Invalid step")
    return 1 if step<=80 else 2 if step<=170 else 3


def distribution(root,children):
    if root.shape!=(2,) or children.shape!=(2,4):
        raise ValueError("Wrong grammar shape")
    return (root.float().log_softmax(-1)[:,None]+children.float().log_softmax(-1)).reshape(8)


def greedy(logp):
    # Tokenwise greedy, not the maximum joint path.
    branches = logp.view(2,4)
    first = int(branches.logsumexp(1).argmax())
    return first*4+int(branches[first].argmax())


def group_loss(logp,reference,draw,rewards,old=None):
    if (len(draw)!=4 or len(rewards)!=4 or any(type(i)!=int or not 0<=i<8 for i in draw)
            or any(not math.isfinite(v) or not -1<=v<=1 for v in rewards)):
        raise ValueError("Invalid sampling group")
    mean = math.fsum(rewards)/4.
    std = math.sqrt(math.fsum((x-mean)**2 for x in rewards)/4.)
    if std<.001:
        return None
    adv = logp.new_tensor([(x-mean)/(std+1e-6) for x in rewards])
    previous = logp.detach() if old is None else old.detach()
    ratios = (logp[draw]-previous[draw]).exp()
    clipped = torch.minimum(ratios*adv,ratios.clamp(.8,1.2)*adv)
    kl = torch.sum(logp.exp()*(logp-reference.detach()))
    return -clipped.mean()+.04*kl, float(kl.detach()), std


def preference(draw,rewards):
    if len(draw)!=4 or len(rewards)!=4 or not all(math.isfinite(x) for x in rewards):
        raise ValueError("Invalid group")
    first, last = max(rewards), min(rewards)
    if first == last:
        return None
    return draw[rewards.index(first)],draw[rewards.index(last)]


def dpo_loss(logp, reference, pair):
    good,bad=pair
    delta=logp-reference.detach()
    return -F.logsigmoid(.1*(delta[good]-delta[bad]))


class Policy:
    def __init__(self,scale):
        from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
        from peft import LoraConfig,get_peft_model
        import bitsandbytes as bnb

        path=resolve(scale)
        torch.manual_seed(42)
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        def terminals(symbols):
            encoded=[self.tokenizer.encode(k,add_special_tokens=False) for k in symbols]
            if any(len(k)!=1 for k in encoded):
                raise ValueError("Each production needs one token")
            return [k[0] for k in encoded]

        self.first,self.second=terminals("AB"),terminals("0123")
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
        base=AutoModelForCausalLM.from_pretrained(
            path,local_files_only=True,use_safetensors=True,trust_remote_code=False,
            quantization_config=quant,device_map={"":0},dtype=torch.bfloat16,use_kernels=False)
        self.nf4=sum(isinstance(m,bnb.nn.Linear4bit) and m.weight.quant_state.nested
                     and m.weight.quant_state.quant_type=="nf4" and m.compute_dtype==torch.bfloat16
                     for m in base.modules())
        if self.nf4!=base.config.num_hidden_layers*7 or any(p.device.type!="cuda" for p in base.parameters()):
            raise RuntimeError("Expected only local double-quantized CUDA blocks")
        base.requires_grad_(False)
        base.config.use_cache=False
        base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant":False})
        cfg=LoraConfig(r=16,lora_alpha=32,target_modules=TARGETS,lora_dropout=0.,bias="none",task_type="CAUSAL_LM")
        self.model=get_peft_model(base,cfg)
        self.params=[v for v in self.model.parameters() if v.requires_grad]
        self.n=sum(v.numel() for v in self.params)
        if (not self.model.is_activation_checkpointing or not self.n or
                any("lora_" not in k or v.dtype!=torch.float32
                    for k,v in self.model.named_parameters() if v.requires_grad)):
            raise RuntimeError("Unexpected trainable layers")
        self.optimizer=bnb.optim.PagedAdamW8bit(self.params,lr=5e-6,weight_decay=.01)

    def encode(self,text):
        rendered=self.tokenizer.apply_chat_template([dict(role="user",content=text)],
                                                   tokenize=False,add_generation_prompt=True)
        ids=self.tokenizer.encode(rendered,add_special_tokens=False)
        if not 1<=len(ids)<=1024:
            raise ValueError("Prompt length exceeds specification")
        return ids

    def forward(self,ids):
        # One prompt. Evaluate both continuations in one forward operation;
        # the causal mask prevents either prefix from changing the root.
        batch=torch.tensor([ids+[token] for token in self.first],device="cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=self.model(input_ids=batch,use_cache=False,logits_to_keep=2).logits
        return distribution(logits[0,0,self.first],logits[:,1,self.second])

    def update(self,count):
        for p in self.params:
            if p.grad is None:
                raise RuntimeError("Disconnected gradient")
            p.grad.div_(count)
        norm=torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return float(norm)
