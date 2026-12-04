"""Persistent risk state (audit R-01).

A restart must not reset daily P/L, consecutive losses, cooldowns, peak equity, the day lock
or the kill switch. State is written on EVERY change (write-ahead) to SQLite in a single
transaction. On boot:
  - existing valid state  -> loaded (it wins over config values)
  - corrupt state         -> RiskStateError (refuse to start; operator must investigate)
  - empty store           -> allowed only with allow_init=True (explicit first start)

SQLite is used now (stdlib, single process). The PostgreSQL risk_snapshots table is the
reporting copy, not the source of truth for restarts.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, fields
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mnq.risk.manager import RiskState


class RiskStateError(RuntimeError):
    pass


_SCHEMA = """
CREATE TABLE IF NOT EXISTS risk_state (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    state_json  TEXT    NOT NULL,
    version     INTEGER NOT NULL,
    updated_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE IF NOT EXISTS risk_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    message     TEXT    NOT NULL
);
"""

_DATE_FIELDS = {"day"}
_DATETIME_FIELDS = {"cooldown_until"}


def _encode(state: "RiskState") -> str:
    d = asdict(state)
    d.pop("events", None)                     # events live in their own append-only table
    for k in _DATE_FIELDS | _DATETIME_FIELDS:
        if d.get(k) is not None:
            d[k] = d[k].isoformat()
    return json.dumps(d, sort_keys=True)


def _decode(raw: str) -> dict:
    d = json.loads(raw)
    for k in _DATE_FIELDS:
        if d.get(k) is not None:
            d[k] = date.fromisoformat(d[k])
    for k in _DATETIME_FIELDS:
        if d.get(k) is not None:
            d[k] = datetime.fromisoformat(d[k])
    return d


class RiskStateStore:
    def __init__(self, path: str | Path, allow_init: bool = False):
        self.path = str(path)
        self.allow_init = allow_init
        try:
            self._conn = sqlite3.connect(self.path, isolation_level=None)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.executescript(_SCHEMA)
        except sqlite3.DatabaseError as exc:
            raise RiskStateError(f"risk state store unreadable: {exc}") from exc
        self.version = 0

    def load(self, state_cls) -> "RiskState | None":
        try:
            row = self._conn.execute("SELECT state_json, version FROM risk_state WHERE id = 1").fetchone()
        except sqlite3.DatabaseError as exc:
            raise RiskStateError(f"risk state store unreadable: {exc}") from exc
        if row is None:
            if not self.allow_init:
                raise RiskStateError(
                    "risk state store is empty. Refusing to start with fresh limits. "
                    "If this is a deliberate first start, open the store with allow_init=True.")
            return None
        try:
            data = _decode(row[0])
            known = {f.name for f in fields(state_cls)}
            unknown = set(data) - known
            if unknown:
                raise ValueError(f"unknown fields {sorted(unknown)}")
            state = state_cls(**data)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise RiskStateError(f"risk state corrupt: {exc}") from exc
        self.version = int(row[1])
        return state

    def save(self, state: "RiskState") -> None:
        self.version += 1
        self._conn.execute(
            "INSERT INTO risk_state (id, state_json, version) VALUES (1, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET state_json = excluded.state_json, version = excluded.version, "
            "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')",
            (_encode(state), self.version))

    def append_event(self, message: str) -> None:
        self._conn.execute("INSERT INTO risk_events (message) VALUES (?)", (message,))

    def events(self, limit: int = 100) -> list[str]:
        rows = self._conn.execute("SELECT message FROM risk_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [r[0] for r in reversed(rows)]

    def close(self) -> None:
        self._conn.close()
