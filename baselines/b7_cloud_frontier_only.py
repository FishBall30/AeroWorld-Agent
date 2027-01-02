"""Offline B7 routing boundary, reusable as a text callback by B1–B4.

The harness injects one synthetic flagship completion per fresh request. There is
no transport, key, tool, local model or retry path here. The allowlist represents
an offline fixture, never permission to transmit. Callers must use one dedicated
persistent simulation ledger. The ledger is neither a provider bill nor
protection against a malicious callback or replacement of the database.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import KW_ONLY, asdict, astuple, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from time import perf_counter_ns

from datetime import timedelta

BJ = timezone(timedelta(hours=8))

def band(end: datetime) -> str:
    if end.utcoffset() is None:
        raise ValueError("Timezone required")
    return "busy" if 8 <= end.astimezone(BJ).hour < 22 else "off_peak"

def remaining(caps, reserved, upper: int, count: int):
    """Require one request, remaining batch, UTC-day and lifetime headroom."""
    if (len(caps) != 4 or len(reserved) != 3 or type(count) is not int or count < 1
            or any(type(x) is not int or not 0 <= x < 2**63 for x in (*caps, *reserved, upper))
            or upper > caps[0] or any(n+upper*count > cap
                                      for n, cap in zip(reserved, caps[1:], strict=True))):
        raise ValueError("Insufficient budget, bad precision or invalid reservation")



@dataclass(frozen=True)
class Caps:
    """Maximum synthetic list prices in integer nano-CNY. The day is UTC."""
    request: int
    batch: int
    daily: int
    project: int


@dataclass(frozen=True)
class Request:
    stage: str
    model: str
    prompt: str
    input_limit: int
    output_limit: int


@dataclass(frozen=True)
class Reply:
    model: str
    raw: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    finish: str = "stop"


class FrontierBlocked(RuntimeError):
    """No permitted completion. Never retry or substitute a local result."""


def _utc():
    return datetime.now(timezone.utc)


def _hash(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _dump(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _label(text):
    return (type(text) is str and 0 < len(text) <= 128 and text == text.strip()
            and text.isprintable())


def _amount(value):
    return type(value) is int and 0 <= value < 2**63


def _cost(rates, inputs, outputs, hits):
    regular, cached, output = rates
    return (inputs - hits) * regular + hits * cached + outputs * output


def _init(db):
    db.execute("CREATE TABLE policy (specification TEXT PRIMARY KEY)")
    db.execute("CREATE TABLE batches (batch TEXT PRIMARY KEY, manifest TEXT NOT NULL)")
    db.execute("""CREATE TABLE attempts (
        id INTEGER PRIMARY KEY, batch TEXT NOT NULL, stage TEXT NOT NULL,
        prompt_sha256 TEXT NOT NULL, started_utc TEXT NOT NULL, state TEXT NOT NULL,
        reserved_nano INTEGER NOT NULL, cost_nano INTEGER, receipt TEXT, checksum TEXT,
        UNIQUE(stage,prompt_sha256))""")
    db.execute("""CREATE TABLE replays (
        id INTEGER PRIMARY KEY, attempt INTEGER NOT NULL, batch TEXT NOT NULL, utc TEXT NOT NULL)""")


@dataclass(frozen=True)
class Frontier:
    """One immutable model, token limits, price schedule and caps per ledger.

    Both rates are triples of integer nano-CNY per token in the order uncached
    input, cached input, output. Supply explicit synthetic rates. No old tariff,
    free quota or paid authorization is inferred. A manifest pins each batch to
    exact (stage, UTF-8 prompt SHA-256) pairs. Same-stage replays span batches.
    """
    ledger: Path
    _: KW_ONLY
    batch: str
    model: str
    allowed: frozenset[tuple[str, str]]
    caps: Caps
    input_limit: int
    output_limit: int
    busy: tuple[int, int, int]
    off_peak: tuple[int, int, int]
    simulate: Callable[[Request], Reply]
    clock: Callable[[], datetime] = _utc

    def __post_init__(self):
        if (not isinstance(self.ledger, Path) or self.ledger.name in ("", ":memory:")
                or not _label(self.model) or not _label(self.batch)
                or not callable(self.simulate) or not callable(self.clock)):
            raise ValueError("Expected a dedicated ledger and fixed simulation configuration")
        if (type(self.allowed) is not frozenset or not self.allowed or any(
                type(pair) is not tuple or len(pair) != 2 or not _label(pair[0])
                or type(pair[1]) is not str or not re.fullmatch("[0-9a-f]{64}", pair[1])
                for pair in self.allowed)):
            raise ValueError("Expected an immutable stage and prompt manifest")
        if (type(self.caps) is not Caps or not all(map(_amount, astuple(self.caps)))
                or any(not _amount(x) or not x for x in (self.input_limit, self.output_limit))):
            raise ValueError("Invalid budget or token limits")
        for rate in (self.busy, self.off_peak):
            if (type(rate) is not tuple or len(rate) != 3 or not all(map(_amount, rate))
                    or rate[1] > rate[0] or not rate[0] or not rate[2]):
                raise ValueError("Invalid price schedule")
        if not _amount(self._upper):
            raise ValueError("Reservation exceeds ledger precision")
        object.__setattr__(self, "ledger", self.ledger.resolve())
        with self._transaction(setup=True):
            pass

    @property
    def _upper(self):
        return max(_cost(rates, self.input_limit, self.output_limit, 0)
                   for rates in (self.busy, self.off_peak))

    def _now(self):
        now = self.clock()
        if not isinstance(now, datetime) or now.utcoffset() is None:
            raise ValueError("Expected an aware simulation clock")
        return now.astimezone(timezone.utc)

    @contextmanager
    def _transaction(self, *, setup=False):
        mode = "rwc" if setup else "rw"
        uri = self.ledger.as_uri() + "?mode=" + mode
        policy = _dump(dict(version="b7-offline-v1", model=self.model, caps_nano=asdict(self.caps),
                            input_limit=self.input_limit, output_limit=self.output_limit,
                            busy_nano=self.busy, off_peak_nano=self.off_peak))
        manifest = _dump(sorted(self.allowed))
        with closing(sqlite3.connect(uri, uri=True)) as db, db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if setup and not tables:
                _init(db)
                db.execute("INSERT INTO policy VALUES (?)", (policy,))
            elif (tables != {"policy", "batches", "attempts", "replays"} or
                  db.execute("SELECT specification FROM policy").fetchall() != [(policy,)]):
                raise FrontierBlocked("Wrong ledger or changed model, limits or prices")
            row = db.execute("SELECT manifest FROM batches WHERE batch=?", (self.batch,)).fetchone()
            if setup and row is None:
                db.execute("INSERT INTO batches VALUES (?,?)", (self.batch, manifest))
            elif row != (manifest,):
                raise FrontierBlocked("Unknown or changed batch manifest")
            yield db

    def _reserve(self, stage, key):
        """Commit before calling out. An interruption leaves a blocking reservation."""
        with self._transaction() as db:
            now = self._now()
            if db.execute("""SELECT 1 FROM attempts WHERE state NOT IN ('observed','truncated','refused')
                           OR cost_nano IS NULL OR cost_nano < 0 OR cost_nano > reserved_nano""").fetchone():
                raise FrontierBlocked("Outstanding or unresolved attempt")
            row = db.execute("""SELECT id,state,cost_nano,receipt,checksum FROM attempts
                                WHERE stage=? AND prompt_sha256=?""", (stage, key)).fetchone()
            if row:
                index, state, cost, saved, checksum = row
                if not saved or _hash(saved) != checksum:
                    raise FrontierBlocked("Damaged receipt")
                receipt = json.loads(saved)
                if ((receipt["attempt"], receipt["stage"], receipt["prompt_sha256"],
                     receipt["status"], receipt["cost_nano"]) != (index, stage, key, state, cost)):
                    raise FrontierBlocked("Mismatched receipt")
                db.execute("INSERT INTO replays(attempt,batch,utc) VALUES (?,?,?)",
                           (index, self.batch, now.isoformat()))
                return index, now, receipt
            usage = db.execute("""SELECT sum(CASE WHEN batch=? THEN cost_nano ELSE 0 END),
                                      sum(CASE WHEN substr(started_utc,1,10)=? THEN cost_nano ELSE 0 END),
                                      sum(cost_nano) FROM attempts""",
                               (self.batch, now.date().isoformat())).fetchone()
            try:
                remaining(astuple(self.caps), tuple(x or 0 for x in usage), self._upper, 1)
            except ValueError:
                raise FrontierBlocked("Insufficient request, batch, UTC day or project budget") from None
            index = db.execute("""INSERT INTO attempts(batch,stage,prompt_sha256,started_utc,state,
                                   reserved_nano) VALUES (?,?,?,?,'reserved',?)""",
                               (self.batch, stage, key, now.isoformat(), self._upper)).lastrowid
            return index, now, None

    def _observe(self, reply, start, end):
        """Keep text even when accounting metadata is inconsistent. Never parse code."""
        data = dict(raw=None, response_sha256=None, status="unknown", cost_nano=None,
                    standard_nano=None)
        if type(reply) is not Reply:
            return data
        for field in ("raw", "model", "finish", "prompt_tokens", "completion_tokens", "cached_tokens"):
            value = getattr(reply, field)
            if type(value) is str or _amount(value):
                data["reply_model" if field == "model" else field] = value
        if type(reply.raw) is not str:
            return data
        try:
            data["response_sha256"] = _hash(reply.raw)
        except UnicodeEncodeError:
            return data
        counts = (reply.prompt_tokens, reply.completion_tokens, reply.cached_tokens)
        if (end is None or end < start or type(reply.model) is not str or reply.model != self.model
                or not all(map(_amount, counts)) or not reply.prompt_tokens
                or (not reply.completion_tokens and reply.raw)
                or reply.cached_tokens > reply.prompt_tokens):
            return data
        rates = self.busy if band(end) == "busy" else self.off_peak
        data.update(price_band=band(end), cost_nano=_cost(rates, *counts),
                    standard_nano=_cost(self.busy, reply.prompt_tokens, reply.completion_tokens, 0))
        if (end.date() != start.date() or reply.prompt_tokens > self.input_limit
                or reply.completion_tokens > self.output_limit or type(reply.finish) is not str):
            return data
        data["status"] = {"stop": "observed", "length": "truncated",
                          "content_filter": "refused"}.get(reply.finish, "unknown")
        return data

    def route(self, stage: str, prompt: str) -> dict:
        """Return original simulation elapsed_ns and the present call's wall_ns."""
        before = perf_counter_ns()
        if not _label(stage) or type(prompt) is not str or not prompt.strip():
            raise FrontierBlocked("Invalid stage or prompt")
        try:
            key = _hash(prompt)
        except UnicodeEncodeError:
            raise FrontierBlocked("Invalid prompt encoding") from None
        if (stage, key) not in self.allowed:
            raise FrontierBlocked("Stage and prompt are not in the public manifest")
        index, start, receipt = self._reserve(stage, key)
        if receipt is not None:
            return receipt | dict(source="cache", batch=self.batch, incremental_nano=0,
                                  wall_ns=perf_counter_ns()-before)
        request = Request(stage, self.model, prompt, self.input_limit, self.output_limit)
        t0 = perf_counter_ns()
        try:
            reply = self.simulate(request)
        except Exception:
            reply = None  # A provider exception may include private data.
        elapsed = perf_counter_ns() - t0
        try:
            end = self._now()
        except Exception:
            end = None
        receipt = self._observe(reply, start, end)
        receipt.update(attempt=index, stage=stage, tier=2, model=self.model,
                       origin_batch=self.batch, prompt_sha256=key, simulated=True,
                       started_utc=start.isoformat(), ended_utc=end.isoformat() if end else None,
                       elapsed_ns=elapsed, reserved_nano=self._upper)
        saved = _dump(receipt)
        state = receipt["status"]
        settled = receipt["cost_nano"] if state != "unknown" else None
        with self._transaction() as db:
            changed = db.execute("""UPDATE attempts SET state=?,cost_nano=?,receipt=?,checksum=?
                                  WHERE id=? AND state='reserved' AND batch=? AND prompt_sha256=?""",
                                 (state, settled, saved, _hash(saved), index, self.batch, key)).rowcount
            if changed != 1:
                raise FrontierBlocked("Missing reservation")
        if state == "unknown":
            raise FrontierBlocked("Unresolved completion. Ledger blocked")
        return receipt | dict(source="new", batch=self.batch, incremental_nano=settled,
                              wall_ns=perf_counter_ns()-before)

    def for_stage(self, stage: str) -> Callable[[str], str]:
        """Use as a generation callback. Never return incomplete or refused text."""
        def generate(prompt):
            receipt = self.route(stage, prompt)
            if receipt["status"] != "observed":
                raise FrontierBlocked("Completion unavailable")
            return receipt["raw"]
        return generate


def envelope(messages, json_schema=None):
    """Bind exactly the chat and schema used by the common client at temperature zero."""
    from llm_backend.client import _prepare
    chat,validator = _prepare(messages,json_schema)
    return _dump(dict(messages=chat,json_schema=json_schema,temperature=0.)),validator


@dataclass(frozen=True)
class FrontierClient:
    """Injected in place of a routing client at every language-model call site.

    Never consult a local tier or an external response cache. Dollar charges are
    zero for this offline simulator. Synthetic nano-CNY are in the separate ledger.
    """
    frontier: Frontier
    stage: str

    def generate(self,tier,messages,json_schema=None):
        from llm_backend.cache import CachedResponse
        from llm_backend.client import _check_response
        if type(tier) is not int or tier not in (0,1,2):
            raise ValueError("Invalid caller tier")
        prompt,validator = envelope(messages,json_schema)
        receipt = self.frontier.route(self.stage,prompt)
        if receipt["status"]!="observed":
            raise FrontierBlocked("No complete simulated output")
        _check_response(receipt["raw"],validator)
        key = _hash(_dump([receipt["model"],self.stage,receipt["prompt_sha256"]]))
        return CachedResponse(key,receipt["model"],receipt["raw"],receipt["prompt_tokens"],
                              receipt["completion_tokens"],receipt["wall_ns"]/1.e6,0.,
                              receipt["source"]=="cache")
