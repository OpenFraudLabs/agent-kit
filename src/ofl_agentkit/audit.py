"""A tamper-evident audit trail.

Every event the agent records is chained to the one before it with a SHA-256
hash, the way a ledger is. If anyone edits, deletes or reorders an event after
the fact, :meth:`AuditLog.verify` reports exactly where the chain breaks.

Events are redacted before they are stored, so the log is safe to share with an
auditor or regulator.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable

from .redact import redact

GENESIS = "0" * 64


def _canonical(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


@dataclass
class AuditEvent:
    seq: int
    run_id: str
    kind: str
    data: dict
    at: float
    prev_hash: str
    hash: str = ""

    def body(self) -> dict:
        return {"seq": self.seq, "run_id": self.run_id, "kind": self.kind, "data": self.data,
                "at": self.at, "prev_hash": self.prev_hash}

    def compute_hash(self) -> str:
        return hashlib.sha256(_canonical(self.body()).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return {**self.body(), "hash": self.hash}


@dataclass
class VerifyResult:
    ok: bool
    events: int
    broken_at: int | None = None
    problem: str = ""


@dataclass
class AuditLog:
    """Append-only, hash-chained event log. Give ``path`` to keep it in a JSONL file."""

    path: str | None = None
    events: list[AuditEvent] = field(default_factory=list)
    clock: Any = time.time

    def __post_init__(self) -> None:
        if self.path and os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        d = json.loads(line)
                        self.events.append(AuditEvent(**d))

    @staticmethod
    def new_run_id() -> str:
        return uuid.uuid4().hex

    def record(self, run_id: str, kind: str, data: dict | None = None) -> AuditEvent:
        prev = self.events[-1].hash if self.events else GENESIS
        ev = AuditEvent(seq=len(self.events), run_id=run_id, kind=kind, data=redact(data or {}),
                        at=round(float(self.clock()), 3), prev_hash=prev)
        ev.hash = ev.compute_hash()
        self.events.append(ev)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(_canonical(ev.to_dict()) + "\n")
        return ev

    def for_run(self, run_id: str) -> list[AuditEvent]:
        return [e for e in self.events if e.run_id == run_id]

    def verify(self, events: Iterable[AuditEvent] | None = None) -> VerifyResult:
        evs = list(self.events if events is None else events)
        prev = GENESIS
        for i, ev in enumerate(evs):
            if ev.seq != i:
                return VerifyResult(False, len(evs), i, f"event {i} has sequence number {ev.seq}: an event was removed or moved")
            if ev.prev_hash != prev:
                return VerifyResult(False, len(evs), i, f"event {i} does not follow event {i - 1}: the chain was broken")
            if ev.compute_hash() != ev.hash:
                return VerifyResult(False, len(evs), i, f"event {i} was changed after it was recorded")
            prev = ev.hash
        return VerifyResult(True, len(evs))

    def export(self, run_id: str | None = None) -> list[dict]:
        evs = self.for_run(run_id) if run_id else self.events
        return [e.to_dict() for e in evs]
