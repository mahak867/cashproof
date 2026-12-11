"""Append-only, hash-chained, tamper-evident audit log.

Each entry stores ``hash = SHA-256(prev_hash + canonical_json(body))`` where
``body`` is the entry without its own hash. Changing, reordering, inserting or
deleting any entry breaks the chain, and ``verify()`` reports the first bad
index. Copied from TraceProof with underwriting events. Optional post-quantum signatures (ML-DSA via liboqs-python) are used only
if the ``oqs`` module imports cleanly; otherwise entries are hash-chained only.
"""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64
EVENTS = {"statement_ingested", "integrity_checked", "memo_drafted", "claim_checked", "policy_decided",
          "underwriter_approved", "underwriter_rejected", "underwriter_override", "kill_switch"}

try:  # optional, never required
    import oqs  # type: ignore
    _SIG_ALG = "ML-DSA-65"
    _signer = oqs.Signature(_SIG_ALG)
    _PUB = _signer.generate_keypair()
except Exception:  # liboqs not installed / not buildable
    oqs = None
    _SIG_ALG, _signer, _PUB = None, None, None


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def entry_hash(prev_hash: str, body: dict) -> str:
    return hashlib.sha256((prev_hash + canonical(body)).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.entries: list[dict] = []
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            self.entries = [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]

    @property
    def head(self) -> str:
        return self.entries[-1]["hash"] if self.entries else GENESIS

    @property
    def signing(self) -> str | None:
        return _SIG_ALG

    def append(self, event: str, actor: str = "system", case: str | None = None, **data) -> dict:
        if event not in EVENTS:
            raise ValueError(f"unknown audit event {event!r}")
        with self._lock:
            body = dict(seq=len(self.entries), ts=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                        event=event, actor=actor, case=case, data=data, prev_hash=self.head)
            e = dict(body, hash=entry_hash(body["prev_hash"], body))
            if _signer is not None:
                e["sig"] = _signer.sign(e["hash"].encode()).hex()
            self.entries.append(e)
            if self.path:
                with self.path.open("a") as f:
                    f.write(canonical(e) + "\n")
            return e

    def for_case(self, case: str) -> list[dict]:
        return [e for e in self.entries if e.get("case") == case]

    def verify(self) -> dict:
        return verify(self.entries)


def verify(entries: list[dict]) -> dict:
    prev = GENESIS
    for i, e in enumerate(entries):
        body = {k: v for k, v in e.items() if k not in ("hash", "sig")}
        if e.get("seq") != i:
            return dict(valid=False, length=len(entries), bad_index=i, reason="sequence gap or reorder")
        if body.get("prev_hash") != prev:
            return dict(valid=False, length=len(entries), bad_index=i, reason="broken link to previous entry")
        if entry_hash(prev, body) != e.get("hash"):
            return dict(valid=False, length=len(entries), bad_index=i, reason="entry contents altered")
        if "sig" in e and _signer is not None and oqs is not None:
            v = oqs.Signature(_SIG_ALG)
            if not v.verify(e["hash"].encode(), bytes.fromhex(e["sig"]), _PUB):
                return dict(valid=False, length=len(entries), bad_index=i, reason="bad signature")
        prev = e["hash"]
    return dict(valid=True, length=len(entries), head=prev, bad_index=None, reason="ok")
