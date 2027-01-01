"""Agent-saved memory files.

Rudy keeps a small per-user markdown file under MEMORY_DIR (default
``memory/``) that he appends to after check-ins, and loads back into his
context on later turns. Numbers and words only — never images.
"""

import os
from datetime import datetime, timezone
from pathlib import Path


def memory_dir():
    return Path(os.getenv("MEMORY_DIR", "memory"))


def memory_path(user_id):
    return memory_dir() / f"user-{int(user_id)}.md"


def read_memory(user_id, max_chars=4000):
    path = memory_path(user_id)
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8")
    return text[-max_chars:]


def append_memory(user_id, note):
    path = memory_path(user_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"- [{stamp}] {note.strip()}\n")
    return path
