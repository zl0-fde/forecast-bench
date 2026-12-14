"""Content-addressed cache for model calls -> reruns are reproducible and free.

Key = sha256(model_id, system prompt, user prompt, temperature, tool schema version).
Changing any input produces a new key, so the cache never returns a stale answer.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path


class LLMCache:
    """One connection shared by all worker threads, guarded by a lock.

    The backtest runs questions in a thread pool and FastAPI runs sync endpoints in one,
    so the connection must not be bound to the thread that created it.
    """

    def __init__(self, path: str | Path = "runs/llm_cache.sqlite"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
        self.hits = self.misses = 0

    @staticmethod
    def key(**parts) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()

    def get(self, k: str):
        with self.lock:
            row = self.db.execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
            if row:
                self.hits += 1
            else:
                self.misses += 1
        return json.loads(row[0]) if row else None

    def put(self, k: str, value) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (k, json.dumps(value, default=str)))
            self.db.commit()
