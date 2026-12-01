"""JSON and JSONL helpers for run artifacts."""
from __future__ import annotations

import json
import os
from pathlib import Path


def _write_atomically(path, write) -> None:
    """`write(file)` into a temporary file beside `path`, then renamed over it: a crash or a full disk leaves the earlier
    file, never a truncated one."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(temporary, "w") as f:
            write(f)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, obj) -> None:
    _write_atomically(path, lambda f: f.write(json.dumps(obj, indent=2, default=str)))


def read_json(path):
    return json.loads(Path(path).read_text())


def write_jsonl(path, rows) -> None:
    def write(f):
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")
    _write_atomically(path, write)


def read_jsonl(path) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

