"""SQLite response cache. Request coordination and spend accounting live in the client."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def cache_enabled() -> bool:
    """Read the client switch on demand. The original environment name is a fallback."""
    name = "USE_CACHE" if "USE_CACHE" in os.environ else "AEROWORLD_USE_CACHE"
    value = os.environ.get(name, "1")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def _check_json(value: Any) -> None:
    # json.dumps alone silently turns tuples into arrays and integer keys into strings.
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings")
            _check_json(item)
    elif isinstance(value, list):
        for item in value:
            _check_json(item)
    elif value is not None and type(value) not in (bool, int, str, float):
        raise ValueError("Expected JSON data")


def _digest(value: dict | None) -> str:
    try:
        _check_json(value)
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    except (ValueError, TypeError, RecursionError):
        raise ValueError("Cache inputs must be finite, acyclic UTF-8 JSON") from None


def schema_hash(schema: dict | None) -> str:
    """SHA-256 over sorted compact UTF-8 JSON. Absent schema hashes as JSON null."""
    if schema is not None and not isinstance(schema, dict):
        raise ValueError("Expected a schema object or None")
    return _digest(schema)


def _text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _number(value: float, name: str) -> float:
    if type(value) not in (int, float) or not 0 <= value < math.inf:
        raise ValueError(f"{name} must be finite and nonnegative")
    if type(value) is int and (value >= 2**63 or float(value) != value):
        raise ValueError(f"{name} cannot be stored exactly by SQLite")
    return float(value) if value else 0.0


@dataclass(frozen=True)
class CachedResponse:
    cache_key: str
    model: str
    response_text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float
    from_cache: bool

    def __post_init__(self) -> None:
        _text(self.cache_key, "cache_key")
        _text(self.model, "model")
        if not isinstance(self.response_text, str) or type(self.from_cache) is not bool:
            raise ValueError("Expected response text and a Boolean cache flag")
        for count in (self.prompt_tokens, self.completion_tokens):
            if type(count) is not int or not 0 <= count < 2**63:
                raise ValueError("Token counts must be nonnegative SQLite integers")
        _number(self.latency_ms, "latency_ms")
        _number(self.cost_usd, "cost_usd")


class LLMDiskCache:
    """One short-lived SQLite connection per operation, with atomic replacement by key."""

    def __init__(self, db_path: str | Path = "results/cache/llm_cache.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    temperature REAL NOT NULL,
                    response_text TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    created_ts REAL NOT NULL
                )
                """
            )

    @staticmethod
    def make_key(
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        schema_tag: str = "",
    ) -> str:
        _text(model, "model")
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise ValueError("messages must be a list of JSON objects")
        if not isinstance(schema_tag, str):
            raise ValueError("schema_tag must be a string")
        # Compact encoding separates these keys from the old four-decimal namespace.
        return _digest(dict(model=model, temperature=_number(temperature, "temperature"),
                            schema_tag=schema_tag, messages=messages))

    def get(self, cache_key: str) -> CachedResponse | None:
        _text(cache_key, "cache_key")
        with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
            row = conn.execute(
                """
                SELECT cache_key, model, response_text, prompt_tokens, completion_tokens,
                       latency_ms, cost_usd, temperature, created_ts
                FROM llm_cache WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        _number(row[7], "temperature")
        _number(row[8], "created_ts")
        return CachedResponse(*row[:7], from_cache=True)

    def put(
        self,
        cache_key: str,
        model: str,
        temperature: float,
        response_text: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: float = 0.0,
        cost_usd: float = 0.0,
    ) -> None:
        temperature = _number(temperature, "temperature")
        record = CachedResponse(cache_key, model, response_text, prompt_tokens, completion_tokens,
                                latency_ms, cost_usd, from_cache=False)
        with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache
                (cache_key, model, temperature, response_text, prompt_tokens, completion_tokens, latency_ms, cost_usd, created_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.cache_key,
                    record.model,
                    temperature,
                    record.response_text,
                    record.prompt_tokens,
                    record.completion_tokens,
                    record.latency_ms,
                    record.cost_usd,
                    _number(time.time(), "created_ts"),
                ),
            )

    def total_cost_usd(self) -> float:
        """Sum costs of currently stored rows. Replacements discard the earlier cost."""
        with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
            rows = conn.execute("SELECT cost_usd FROM llm_cache")
            return math.fsum(_number(row[0], "cost_usd") for row in rows)
