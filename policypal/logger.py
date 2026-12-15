"""Simple logging: every question and answer is saved as one line of
JSON in logs/events.jsonl. The Insights page in the app reads this file
to show what people ask, what PolicyPal could not answer, and the cost.
Personal data is already hidden by the privacy filter before logging."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone

from . import config

_lock = threading.Lock()


def log_path():
    return config.LOG_DIR / "events.jsonl"


def log_event(kind: str, data: dict) -> None:
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": kind, **data}
    with _lock, open(log_path(), "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_events() -> list[dict]:
    path = log_path()
    if not path.exists():
        return []
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # skip a half-written line
    return events


def answers_today() -> int:
    """How many questions were answered today (UTC)."""
    today = datetime.now(timezone.utc).date().isoformat()
    return sum(1 for e in read_events() if e.get("kind") == "answer" and e.get("time", "").startswith(today))
