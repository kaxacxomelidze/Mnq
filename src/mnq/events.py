"""Scheduled economic-event blackout calendar (audit F-09).

The file is DATA supplied by the operator (CSV: ts_utc,name,importance). Nothing is
fabricated here: with no file loaded and `require_event_calendar=True`, the engine refuses
entries. `covered_until` marks how far the file is known to be complete.

CSV example (data/events_template.csv):
    ts_utc,name,importance
    2026-12-10T13:30:00Z,CPI,high
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


@dataclass(frozen=True)
class ScheduledEvent:
    ts: datetime
    name: str
    importance: str


class EventCalendar:
    def __init__(self, events: list[ScheduledEvent], covered_until: datetime,
                 before: timedelta = timedelta(minutes=15), after: timedelta = timedelta(minutes=15),
                 importance: tuple[str, ...] = ("high",)):
        if covered_until.tzinfo is None:
            raise ValueError("covered_until must be timezone-aware")
        self.events = sorted((e for e in events if e.importance in importance), key=lambda e: e.ts)
        self.covered_until = covered_until
        self.before, self.after = before, after

    @classmethod
    def from_csv(cls, path: str | Path, covered_until: datetime, **kw) -> "EventCalendar":
        evs = []
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ts = datetime.fromisoformat(row["ts_utc"].replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                evs.append(ScheduledEvent(ts, row["name"].strip(), row.get("importance", "high").strip().lower()))
        return cls(evs, covered_until, **kw)

    def check(self, ts: datetime) -> tuple[bool, str]:
        """(blocked, reason)."""
        if ts > self.covered_until:
            return True, f"event calendar not known beyond {self.covered_until.isoformat()}"
        for e in self.events:
            if e.ts - self.before <= ts <= e.ts + self.after:
                return True, f"event blackout: {e.name} at {e.ts.isoformat()}"
            if e.ts - self.before > ts:
                break
        return False, ""
