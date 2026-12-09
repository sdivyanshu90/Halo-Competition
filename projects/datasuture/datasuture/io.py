"""Canonical JSON and streamed JSONL used by both evaluation and inference."""

from hashlib import sha256
import json
from pathlib import Path


def json_line(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(value: object) -> str:
    return sha256(json_line(value).encode()).hexdigest()


def write_rows(path: Path, rows) -> None:
    with path.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json_line(row) + "\n")


def read_rows(path: Path):
    with path.open(encoding="utf-8") as source:
        for number, row in enumerate(source, 1):
            if len(row) > 250_000:
                raise ValueError(f"{path}:{number}: row too large")
            yield json.loads(row)
