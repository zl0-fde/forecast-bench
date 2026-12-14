"""Load settings from a local `.env` file (no extra dependency).

The file holds one `NAME=value` per line; blank lines and `#` comments are skipped, and
quotes around a value are removed. A line with an empty value means "not set" and is ignored.

A non-empty value in `.env` takes precedence over the same variable in the environment:
the project's own file is the more specific setting, and a stale key left in the shell
or the system environment would otherwise win silently.

`.env` is git-ignored; `.env.example` lists the names and is the file to commit.
"""
from __future__ import annotations

import os
from pathlib import Path


def parse_env(text: str) -> dict[str, str]:
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name and value:
            values[name] = value
    return values


def load_env(path: str | Path = ".env") -> list[str]:
    """Set the variables from `path` and return their names (never their values)."""
    p = Path(path)
    if not p.is_file():
        return []
    values = parse_env(p.read_text(encoding="utf-8"))
    os.environ.update(values)
    return sorted(values)
