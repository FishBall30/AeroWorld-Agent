"""Shared, strictly validated append-only experimental messages."""
import hashlib
import json
from pathlib import Path

from filelock import FileLock
from pydantic import BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = ROOT / "results/cache/agent_messages.jsonl"


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False,
                              serialize_by_alias=True, revalidate_instances="always")


def digest(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def append_message(path, message: Strict):
    """One writer at a time. Revalidate mutable containers on the serialized boundary."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = message.model_dump_json(by_alias=True)
    type(message).model_validate_json(raw)
    lock_key = hashlib.sha256(str(target.resolve()).casefold().encode()).hexdigest()
    with FileLock(target.parent / (lock_key + ".lock"), timeout=15):
        with target.open("ab") as out:
            out.write((raw + "\n").encode())
