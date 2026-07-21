"""Append-only UTF-8 JSONL persistence for completed matches."""

import json
from pathlib import Path

from .models import MatchRecord


class JsonlMatchLogger:
    """Append one versioned match record per line to a configured JSONL file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, record: MatchRecord) -> None:
        """Persist ``record`` as one UTF-8 JSON object followed by a newline."""
        payload = json.dumps(record.to_dict(), ensure_ascii=False, allow_nan=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as output:
            output.write(payload + "\n")


__all__ = ["JsonlMatchLogger"]
