#!/usr/bin/env python3
"""Print study topic slugs that still have session or cheat-sheet files past TTL."""

from __future__ import annotations

import datetime as dt
import re
import sys
from pathlib import Path

SESSION_TTL_DAYS = 45
STUDY_TOPICS_DIR = Path.home() / ".cursor" / "study" / "topics"
INDEX_FILENAME = "INDEX.md"
SESSIONS_DIRNAME = "sessions"
CHEATSHEETS_DIRNAME = "cheatsheets"
LAST_ACTIVE_PATTERN = re.compile(
    r"^last_active:\s*(\d{4}-\d{2}-\d{2})\s*$", re.MULTILINE
)


def read_last_active(index_path: Path) -> dt.date | None:
    text = index_path.read_text(encoding="utf-8")
    match = LAST_ACTIVE_PATTERN.search(text)
    if match is None:
        return None
    return dt.date.fromisoformat(match.group(1))


def has_expirable_files(topic_dir: Path) -> bool:
    for dirname in (SESSIONS_DIRNAME, CHEATSHEETS_DIRNAME):
        folder = topic_dir / dirname
        if not folder.is_dir():
            continue
        if any(path.is_file() for path in folder.iterdir()):
            return True
    return False


def is_stale(last_active: dt.date | None, today: dt.date) -> bool:
    if last_active is None:
        return True
    return (today - last_active).days > SESSION_TTL_DAYS


def list_stale_topic_slugs(topics_dir: Path, today: dt.date) -> list[str]:
    if not topics_dir.is_dir():
        return []
    stale_slugs: list[str] = []
    for topic_dir in sorted(path for path in topics_dir.iterdir() if path.is_dir()):
        if not has_expirable_files(topic_dir):
            continue
        index_path = topic_dir / INDEX_FILENAME
        last_active = read_last_active(index_path) if index_path.is_file() else None
        if is_stale(last_active, today):
            stale_slugs.append(topic_dir.name)
    return stale_slugs


def main() -> int:
    today = dt.date.today()
    for slug in list_stale_topic_slugs(STUDY_TOPICS_DIR, today):
        print(slug)
    return 0


if __name__ == "__main__":
    sys.exit(main())
