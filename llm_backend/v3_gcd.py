"""Offline NF4 generation of AeroRule functions and bounded numeric slots."""
from contextlib import nullcontext
from decimal import Decimal
import gc
import hashlib
import json
import math
import re
from pathlib import Path
from threading import RLock
from uuid import uuid4

from agents.dsl_spec import MODULE_SIGNATURES
from llm_backend import local
from rlvr_gvpo import model_store

_GPU = RLock()
MIN_FREE_BYTES = (3_200_000_000, 6_200_000_000)


def resolve(scale):
    folder = model_store.resolve(scale)
    if scale == "7b":
        path = folder.parent / "verified.json"
        expected = dict(revision=model_store.REVISION[scale], sha256=model_store.SHA256[scale])
        if not path.exists():
            tmp = path.with_suffix("." + uuid4().hex)
            tmp.write_bytes(json.dumps(expected, sort_keys=True).encode())
            try:
                tmp.rename(path)
            except FileExistsError:
                tmp.unlink()
        if path.is_symlink() or json.loads(path.read_bytes()) != expected:
            raise ValueError("Unexpected 7B manifest")
    return folder


def header(name):
    return f"def {name}({', '.join(MODULE_SIGNATURES[name])}):"


def _vocabulary(tokenizer):
    tokens = {}
    for piece, i in tokenizer.get_vocab().items():
        text = piece.replace("Ġ", " ")
        if (text and text.isascii() and text.isprintable() and '"' not in text
                and "\x60" not in text and "\\" not in text.replace("\\n", "")
                and "import" not in text and not text.startswith("<|")):
            tokens[i] = text
    return tokens


_CONTROL = re.compile(r"\b(?:if|else|for|while|raise|try|lambda|import)\b")
_PAIRS = {"(": ")", "[": "]", "{": "}"}


def _scan_body(text, stack="", quoted=False):
    """Scan decoded pieces, including mixed punctuation within a BPE token."""
    outside = []
    for char in text.replace("\\n", "\n"):
        if char == "'":
            quoted = not quoted
            outside.append(" ")
        elif not quoted:
            if char in "#;":
                return None
            if char in _PAIRS:
                stack += _PAIRS[char]
            elif char in ")]}":
                if not stack or stack[-1] != char:
                    return None
                stack = stack[:-1]
            outside.append(char)
    code = "".join(outside)
    if _CONTROL.search(code):
        return None
    return stack, quoted, code


class DSLJsonLogitsProcessor:
    """Canonical header, restricted JSON string, forced closure and EOS.

    Admit single-quoted Python keys and newline escapes. The strict external
    parser, proof and sandbox are still mandatory for the generated body.
    """
    def __init__(self, tokenizer, name, prompt_length, max_new_tokens=256,
                 *, strict_dsl_tokens: bool = False):
        self.strict_dsl_tokens = strict_dsl_tokens
        self.start, self.limit = prompt_length, max_new_tokens
        encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
        self.prefix = encode('{"' + name + '":"' + header(name) + '\\n    ')
        self.close = encode('"}')
        self.slash, self.n = encode("\\"), encode("n")
        if len(self.slash) != 1 or len(self.n) != 1 or len(self.close) != 1:
            raise ValueError("Unexpected Qwen tokenizer")
        if max_new_tokens < len(self.prefix) + 3:
            raise ValueError("Insufficient budget for JSON function")
        self.eos = tokenizer.eos_token_id
        if not hasattr(tokenizer, "_aero_body"):
            tokenizer._aero_body = _vocabulary(tokenizer)
        self.tokens = tokenizer._aero_body
        self.masks = {}
        if strict_dsl_tokens:
            # Ordinary identifiers cannot affect nesting. Inspect all mixed
            # pieces and all potential continuations of a forbidden word.
            self.special = {i: t for i, t in self.tokens.items()
                            if re.search(r"['()\[\]{}#;\\]", t) or _CONTROL.search(t)}
            self.words = ("if", "else", "for", "while", "raise", "try", "lambda", "import")
            self.prefixes = {word[:i] for word in self.words for i in range(1, len(word))}

    def _strict(self, ids, scores, count):
        import torch
        for row, pieces in zip(scores, ids.tolist(), strict=True):
            if self.close[0] in pieces or self.eos in pieces:
                row.fill_(-torch.inf)
                row[self.eos] = 0.
                continue
            if pieces and pieces[-1] == self.slash[0]:
                row.fill_(-torch.inf)
                row[self.n[0]] = 0.
                continue
            body = "".join("\\" if i == self.slash[0] else self.tokens[i] for i in pieces)
            state = _scan_body(body)
            if state is None:
                raise ValueError("Invalid DSL prefix")
            stack, quoted, code = state
            match = re.search(r"\w+$", code)
            word = match[0] if match else ""
            prefix = word if word in self.prefixes else ("x" if word else "")
            key = row.device, row.numel(), stack, quoted, prefix
            if key not in self.masks:
                mask = torch.ones_like(row, dtype=torch.bool)
                mask[list(self.tokens)] = False
                sensitive = self.special
                if not quoted and prefix in self.prefixes:
                    tails = tuple(w[len(prefix):] for w in self.words if w.startswith(prefix))
                    sensitive = sensitive | {i: t for i, t in self.tokens.items() if t.startswith(tails)}
                blocked = [i for i, t in sensitive.items() if _scan_body(prefix + t, stack, quoted) is None]
                if blocked:
                    mask[blocked] = True
                if len(self.masks) >= 32:
                    self.masks.pop(next(iter(self.masks)))
                self.masks[key] = mask
            can_close = not stack and not quoted and re.search(r"(?m)^ *return +\S", code)
            mask = self.masks[key].clone()
            mask[self.slash[0]] = quoted or count >= self.limit - 2
            mask[self.close[0]] = not can_close
            row.masked_fill_(mask, -torch.inf)
            if can_close and count == self.limit - 1:
                row.fill_(-torch.inf)
                row[self.close[0]] = 0.
            # Exhaustion with an open construct must never manufacture a
            # closing token. The caller validates the unmodified completion.
        return scores

    def __call__(self, input_ids, scores):
        import torch
        count = input_ids.shape[-1] - self.start
        if count < 0:
            raise ValueError("Missing prompt")
        if count < len(self.prefix):
            scores.fill_(-torch.inf)
            scores[:, self.prefix[count]] = 0
            return scores
        if self.strict_dsl_tokens:
            return self._strict(input_ids[:, self.start + len(self.prefix):], scores, count)
        # Reject import across BPE boundaries as well as within pieces.
        for row, ids in zip(scores, input_ids[:, -6:].tolist(), strict=True):
            last = ids[-1]
            if last in (self.close[0], self.eos):
                forced = self.eos
            elif last == self.slash[0]:
                forced = self.n[0]
            elif count == self.limit - 1:
                forced = self.close[0]
            else:
                forced = None
            if forced is not None:
                row.fill_(-torch.inf)
                row[forced] = 0
                continue
            suffix = "".join(self.tokens.get(i, " ") for i in ids)
            banned = tuple("import"[k:] for k in range(1, 6) if suffix.endswith("import"[:k]))
            key = (row.device, row.numel(), banned)
            if key not in self.masks:
                allowed = [i for i, t in self.tokens.items() if not t.startswith(banned)]
                mask = torch.ones_like(row, dtype=torch.bool)
                mask[allowed + self.slash + self.close] = False
                self.masks[key] = mask
            row.masked_fill_(self.masks[key], -torch.inf)
            if count >= self.limit - 2:
                row[self.slash[0]] = -torch.inf
        return scores


def _literals(lo, hi):
    """Integer slots use unit steps. Real slots admit hundredths and both exact endpoints."""
    if (any(type(v) not in (float, int) or not math.isfinite(v) for v in (lo, hi))
            or lo > hi):
        raise ValueError("Invalid numeric bounds")
    integer = type(lo) is type(hi) is int
    scale = 1 if integer else 100
    start = math.ceil(Decimal(str(lo)) * scale)
    stop = math.floor(Decimal(str(hi)) * scale)
    if stop - start > 4096:
        raise ValueError("Slot grid too large")
    yield json.dumps(lo)
    for tick in range(start, stop+1):
        value = tick if integer else tick / scale
        if lo < value < hi:
            yield json.dumps(value)
    if lo != hi:
        yield json.dumps(hi)


def decode_slots(tokenizer, bounds, score, max_tokens=192):
    """Greedy prefix scoring over legal numeric tokens, including the delimiter.

    Feed forced keys and punctuation to the next scoring call as one block.
    The emitted token stream itself must parse, with no response rewriting.
    """
    if not bounds or any(type(key) is not str for key in bounds):
        raise ValueError("Missing or invalid slot keys")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    keys = [json.dumps(key) + ":" for key in bounds]
    tokens = encode("{" + keys[0])
    segments = []
    for index, interval in enumerate(bounds.values()):
        suffix = encode("," + keys[index+1] if index+1 < len(keys) else "}")
        segments.append([encode(literal) + suffix for literal in _literals(*interval)])
    if len(tokens) + sum(max(map(len, paths)) for paths in segments) > max_tokens:
        raise ValueError("Insufficient output budget for slot grammar")
    for paths in segments:
        index = 0
        while len(paths) > 1:
            if any(len(path) <= index for path in paths):
                raise ValueError("Ambiguous numeric tokenization")
            allowed = sorted({path[index] for path in paths})
            token = allowed[0]
            if len(allowed) > 1:
                scores = score(tokens, allowed)
                if len(scores) != len(allowed) or not all(map(math.isfinite, scores)):
                    raise ValueError("Invalid numeric slot logits")
                token = allowed[max(range(len(scores)), key=scores.__getitem__)]
            tokens.append(token)
            paths = [path for path in paths if path[index] == token]
            index += 1
        tokens.extend(paths[0][index:])
    return tokens


def _generate_slots(resident, prompt_ids, bounds, max_tokens):
    import torch
    cache, offset = None, 0

    def score(prefix, allowed):
        nonlocal cache, offset
        ids = prompt_ids.new_tensor([prefix[offset:]])
        if cache is None:
            ids = torch.cat((prompt_ids, ids), dim=1)
        output = resident.model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
        cache, offset = output.cache, len(prefix)
        if cache is None:
            raise RuntimeError("Missing Qwen KV cache")
        return output.logits[0, -1, allowed].float().tolist()

    return decode_slots(resident.tokenizer, bounds, score, max_tokens)


def _load_nf4(folder, identity, tier):
    """V3-only admission thresholds. Keep the historical local backend untouched."""
    import torch
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cuda = torch.cuda
    if not cuda.is_available() or not cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Local inference requires CUDA with native BF16 support")
    free, total = cuda.mem_get_info(0)
    if free < MIN_FREE_BYTES[tier]:
        raise RuntimeError("Insufficient free CUDA memory for the selected local model")
    cuda.set_per_process_memory_fraction(
        min(cuda.get_per_process_memory_fraction(0), local.VRAM_LIMIT / total), 0)
    # Keep peak statistics across scale changes within the same cell.
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        folder, quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16,
        use_safetensors=True, local_files_only=True, trust_remote_code=False, use_kernels=False,
    ).eval()
    if not getattr(model, "is_loaded_in_4bit", False) or any(
            p.device.type != "cuda" or p.device.index != 0 for p in model.parameters()):
        raise RuntimeError("Expected a fully CUDA:0-resident 4-bit model")
    layers = sum(isinstance(m, bnb.nn.Linear4bit) and m.compute_dtype == torch.bfloat16
                 and m.weight.quant_state.quant_type == "nf4" and m.weight.quant_state.nested
                 for m in model.modules())
    if layers != 7 * model.config.num_hidden_layers or (tier == 0 and layers != 252):
        raise RuntimeError("Missing double-quantized NF4 BF16 projections")
    local._check_memory(cuda, free)
    return local._Resident(identity, model, tokenizer, free)


class V3LocalBackend:
    def __init__(self, scale="3b", *, adapter=None, seed=42):
        self.folder = resolve(scale)
        self.tier = ("3b", "7b").index(scale)
        self.seed = seed
        self.model = model_store.MODEL[scale]
        self._revision = model_store.REVISION[scale]
        self._mounted = self.adapter = None
        self.resident = None
        self.select_adapter(adapter)

    def select_adapter(self, adapter):
        """A single LoRA can remain mounted across intervening base-only calls."""
        with _GPU:
            path = Path(adapter).resolve(strict=True) if adapter is not None else None
            if path and self._mounted and path != self._mounted:
                raise ValueError("Different LoRA on a resident scale")
            identity = self._revision
            if path:
                for name in ("adapter_config.json", "adapter_model.safetensors"):
                    with (path / name).open("rb") as stream:
                        identity += ":" + hashlib.file_digest(stream, "sha256").hexdigest()
                if self._mounted and identity != self.resident.identity:
                    raise ValueError("Resident LoRA changed on disk")
            self.adapter, self.cache_identity = path, identity
        return self

    def load(self):
        with _GPU, local._offline_load():
            if self.resident is None:
                self.resident = _load_nf4(self.folder, self._revision, self.tier)
            if self.adapter and self._mounted is None:
                import torch
                from peft import PeftModel
                resident = self.resident
                resident.model = PeftModel.from_pretrained(
                    resident.model, str(self.adapter), local_files_only=True,
                    is_trainable=False, use_safetensors=True).eval()
                resident.identity = self.cache_identity
                self._mounted = self.adapter
                local._check_memory(torch.cuda, resident.free_before)
        return self

    def generate(self, messages, *, name=None, constrained=False, max_tokens=256,
                 temperature=0., json_schema=None, prefill="", bounds=None, strict_dsl_tokens=False):
        import torch
        if bounds is not None and (constrained or prefill or temperature):
            raise ValueError("Slot grammar requires greedy decoding without a second grammar")
        with _GPU, torch.inference_mode():
            resident = self.load().resident
            tok = resident.tokenizer
            if constrained and name is None and json_schema:
                name, = json_schema["required"]
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if constrained and prefill:
                raise ValueError("Cannot combine wire grammars")
            data = tok(prompt + prefill, add_special_tokens=False, return_tensors="pt").to("cuda:0")
            size = data["input_ids"].shape[-1]
            if not 0 < max_tokens <= resident.model.config.max_position_embeddings - size:
                raise ValueError("Invalid output budget")
            processors = [DSLJsonLogitsProcessor(tok, name, size, max_tokens,
                          strict_dsl_tokens=strict_dsl_tokens)] if constrained else []
            torch.manual_seed(self.seed)
            base_only = self._mounted is not None and self.adapter is None
            with resident.model.disable_adapter() if base_only else nullcontext():
                if bounds is not None:
                    completion = _generate_slots(resident, data["input_ids"], bounds, max_tokens)
                else:
                    output = resident.model.generate(
                        **data, max_new_tokens=max_tokens, use_cache=True, do_sample=temperature > 0,
                        top_k=None, top_p=None, temperature=temperature or None, logits_processor=processors)
                    completion = output[0, size:].tolist()
            local._check_memory(torch.cuda, resident.free_before)
            return prefill + tok.decode(completion, skip_special_tokens=True), size, len(completion), 0.

    def release(self):
        with _GPU:
            if self.resident is None:
                return
            import torch
            torch.cuda.synchronize()
            self.resident.model = None
            self.resident = None
            self._mounted = None
            gc.collect()
            gc.collect()
            # On the pinned Windows build a 32 MiB cuBLAS workspace can
            # keep the entire old NF4 allocation segment live across scales.
            # The runner owns CUDA exclusively and all streams are quiescent.
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
