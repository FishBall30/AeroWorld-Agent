"""synchronous, text-only inference with an explicit backend per tier.

Only project-owned schemas are accepted. A cache hit replays the original
token counts but reports zero incremental spend. No generated text is run.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import threading
from time import perf_counter
from typing import Protocol

from filelock import FileLock
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

from llm_backend.cache import CachedResponse, LLMDiskCache, cache_enabled, schema_hash

DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "results/cache/llm_cache.sqlite"


class InvalidModelOutput(ValueError):
    """The response failed the contract and must never enter the cache."""


class Backend(Protocol):
    model: str
    cache_identity: str

    def generate(self, messages: list[dict[str, str]], *, temperature: float, max_tokens: int,
                 json_schema: dict | None) -> tuple[str, int, int, float]: ...


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate object key")
    return obj


def _finite_float(s):
    value = float(s)
    if not math.isfinite(value):
        raise ValueError("Non-finite number")
    return value


def parse_strict_json(text: str):
    """Parse original JSON without repairing fences, duplicate keys or non-finite numbers."""
    return json.loads(text, object_pairs_hook=_unique_object,
                      parse_float=_finite_float, parse_constant=_finite_float)


def _check_response(text, validator):
    if not isinstance(text, str) or not text.strip():
        raise InvalidModelOutput("Expected nonempty text")
    if validator is None:
        return
    try:
        value = parse_strict_json(text)
        validator.validate(value)
    except (ValueError, ValidationError, Unresolvable, RecursionError) as exc:
        # Provider output and schema values should not leak through error messages.
        raise InvalidModelOutput(f"Structured response rejected ({type(exc).__name__})") from None


def _schema_constraints(value):
    if isinstance(value, dict):
        for k, v in value.items():
            if k in ("$ref", "$dynamicRef") and isinstance(v, str) and not v.startswith("#"):
                raise ValueError("Only in-document schema references are permitted")
            if k == "$schema" and isinstance(v, str) and v != Draft202012Validator.META_SCHEMA["$id"]:
                raise ValueError("Expected JSON Schema draft 2020-12")
            _schema_constraints(v)
    elif isinstance(value, list):
        for item in value:
            _schema_constraints(item)


def _prepare(messages, schema):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected chat messages")
    chat = []
    for i, m in enumerate(messages):
        if (not isinstance(m, dict) or set(m) != {"role", "content"}
                or m["role"] not in ("user", "assistant", "system")
                or (m["role"] == "system" and i != 0)
                or not isinstance(m["content"], str) or not m["content"].strip()):
            raise ValueError("Expected a role and nonempty text, with any system message first")
        chat.append(dict(m))
    if chat[-1]["role"] != "user":
        raise ValueError("The last message must be from the user")
    if schema is None:
        return chat, None
    if not isinstance(schema, dict):
        raise ValueError("Expected an object schema")
    _schema_constraints(schema)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError:
        raise ValueError("Invalid JSON Schema") from None
    # Supply the same instruction even for providers without constrained decoding.
    prompt = "Return only JSON matching this schema, without Markdown or commentary.\n" + json.dumps(
        schema, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    if chat[0]["role"] == "system":
        chat[0]["content"] += "\n\n" + prompt
    else:
        chat.insert(0, {"role": "system", "content": prompt})
    return chat, Draft202012Validator(schema, registry=Registry())


class UnifiedLLMClient:
    """Tiers 0/1 are lazy and offline. Tier 2 requires an explicitly injected backend."""

    def __init__(self, *, cache_path: str | Path = DEFAULT_CACHE, temperature: float = 0.,
                 max_tokens: int = 512, backends: dict[int, Backend] | None = None):
        if (type(temperature) not in (int, float) or not 0 <= temperature <= 2
                or type(max_tokens) is not int or max_tokens < 1):
            raise ValueError("Invalid temperature or token limit")
        self.temperature = float(temperature)
        self.max_tokens = max_tokens
        self.cache_path = Path(cache_path).resolve()
        self._backends = dict(backends or {})
        if any(type(t) is not int or t not in (0, 1, 2) for t in self._backends):
            raise ValueError("Invalid tier in backend mapping")
        self._mutex = threading.RLock()
        self._disk = None

    def _backend(self, tier):
        if type(tier) is not int or tier not in (0, 1, 2):
            raise ValueError("Expected an integer tier 0, 1 or 2")
        with self._mutex:
            if tier not in self._backends:
                if tier == 2:
                    raise RuntimeError("Tier 2 is disabled without an explicit cloud backend and budget")
                from llm_backend.local import LocalBackend
                self._backends[tier] = LocalBackend(tier)
            return self._backends[tier]

    def generate(self, tier: int, messages: list[dict[str, str]],
                 json_schema: dict | None = None) -> CachedResponse:
        start = perf_counter()
        chat, validator = _prepare(messages, json_schema)
        backend = self._backend(tier)
        identity = json.dumps([1, tier, backend.cache_identity, self.max_tokens, schema_hash(json_schema)],
                              ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        key = LLMDiskCache.make_key(backend.model, chat, self.temperature, schema_tag=identity)

        def infer():
            text, prompt, completion, cost = backend.generate(
                chat, temperature=self.temperature, max_tokens=self.max_tokens, json_schema=json_schema
            )
            _check_response(text, validator)
            if (type(prompt) is not int or type(completion) is not int or prompt < 0
                    or not 0 <= completion <= self.max_tokens or type(cost) not in (float, int)
                    or not math.isfinite(cost) or cost < 0):
                raise InvalidModelOutput("Invalid token or cost metadata")
            return CachedResponse(key, backend.model, text, prompt, completion,
                                  (perf_counter() - start) * 1000., float(cost), False)

        if not cache_enabled():
            return infer()
        # The same prompt uses the same OS lock across clients and processes.
        # Stripe locks to bound the number of tiny lock files per database.
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(f"{self.cache_path}.{key[:2]}.lock", timeout=180):
            with self._mutex:
                if self._disk is None:
                    self._disk = LLMDiskCache(self.cache_path)
                disk = self._disk
            hit = disk.get(key)
            if hit is not None:
                if hit.model != backend.model:
                    raise InvalidModelOutput("Mismatched cached model")
                _check_response(hit.response_text, validator)
                return replace(hit, cost_usd=0., latency_ms=(perf_counter() - start) * 1000.)
            result = infer()
            disk.put(key, result.model, self.temperature, result.response_text, result.prompt_tokens,
                     result.completion_tokens, result.latency_ms, result.cost_usd)
            return result

    def release(self):
        """Unload shared local weights after outstanding requests finish."""
        with self._mutex:
            distinct = {id(b): b for b in self._backends.values()}
            for backend in distinct.values():
                unload = getattr(backend, "release", None)
                if unload is not None:
                    unload()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()
