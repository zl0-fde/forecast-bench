"""Point-in-time retrieval: the agent can only see documents published before the cutoff.

Two layers of defence:
1. Ask the search backend for a date window that ends at the cutoff.
2. LeakageGuard re-checks every document, because search APIs are not always strict.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from .schema import Evidence

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_MIN_INTERVAL = 6.0     # seconds; GDELT allows one request every 5. Env GDELT_MIN_INTERVAL overrides it


def _min_interval() -> float:
    """Read at call time, so a value from .env applies."""
    return float(os.getenv("GDELT_MIN_INTERVAL") or GDELT_MIN_INTERVAL)
log = logging.getLogger("fbench.retrieval")
_gdelt_lock = threading.Lock()
_gdelt_last = 0.0


def _gdelt_get(params: dict, attempts: int = 5) -> requests.Response:
    """One request at a time for the whole process, spaced out, with backoff when GDELT still says 429.

    Without this a backtest with several workers is rejected on almost every search. A search that
    still fails after the retries raises, so the question is reported as failed instead of being
    forecast with no evidence.
    """
    global _gdelt_last
    delay, status = 10.0, 0
    for attempt in range(attempts):
        with _gdelt_lock:
            wait = _min_interval() - (time.monotonic() - _gdelt_last)
            if wait > 0:
                time.sleep(wait)
            resp = requests.get(GDELT_URL, params=params, timeout=30)
            _gdelt_last = time.monotonic()
        status = resp.status_code
        if status != 429 and status < 500:
            resp.raise_for_status()
            return resp
        if attempt < attempts - 1:
            log.warning("news search got HTTP %d, retrying in %.0fs (attempt %d)", status, delay, attempt + 1)
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError(f"news search failed after {attempts} attempts (HTTP {status})")


class LeakageGuard:
    """Drops documents that are too new or that look like they mention the resolution."""

    RESOLUTION_HINTS = re.compile(
        r"\b(resolved|final result|officially announced|wins? the|was elected|confirmed that)\b", re.I)

    def __init__(self, cutoff: datetime, strict_text_check: bool = False):
        self.cutoff = cutoff if cutoff.tzinfo else cutoff.replace(tzinfo=timezone.utc)
        self.strict_text_check = strict_text_check
        self.dropped = 0

    def allow(self, doc: Evidence) -> bool:
        pub = doc.published_at if doc.published_at.tzinfo else doc.published_at.replace(tzinfo=timezone.utc)
        if pub >= self.cutoff:
            self.dropped += 1
            return False
        if self.strict_text_check and self.RESOLUTION_HINTS.search(f"{doc.title} {doc.snippet}"):
            self.dropped += 1
            return False
        return True

    def filter(self, docs: list[Evidence]) -> list[Evidence]:
        return [d for d in docs if self.allow(d)]


def gdelt_search(query: str, cutoff: datetime, lookback_days: int = 30, max_records: int = 15) -> list[Evidence]:
    """News search restricted to [cutoff - lookback, cutoff)."""
    start = cutoff - timedelta(days=lookback_days)
    params = {
        "query": query, "mode": "ArtList", "format": "json", "sort": "DateDesc",
        "maxrecords": max_records,
        "startdatetime": start.strftime("%Y%m%d%H%M%S"),
        # GDELT treats the end of the window as inclusive, and many articles carry a timestamp exactly on
        # the boundary. The guard drops those anyway; asking one second earlier keeps them from using
        # up the result list (in one real query all 15 results were boundary documents).
        "enddatetime": (cutoff - timedelta(seconds=1)).strftime("%Y%m%d%H%M%S"),
    }
    resp = _gdelt_get(params)
    try:
        articles = resp.json().get("articles", [])
    except ValueError:                  # GDELT answers some queries (too short, bad syntax) with plain text
        log.warning("news search returned no JSON for %r: %s", query, resp.text[:120].replace("\n", " "))
        articles = []
    docs = []
    for a in articles:
        docs.append(Evidence(
            url=a["url"], title=a.get("title", ""), source=a.get("domain", ""),
            published_at=datetime.strptime(a["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc),
        ))
    return docs


class EvidenceStore:
    """Frozen snapshot of every search result, keyed by (query, cutoff).

    LLM caching alone is not enough for reproducibility: news APIs change their results
    over time (re-indexing, deleted articles). Snapshotting the raw evidence means a rerun
    of the same queries sees byte-identical inputs. Two forecast models see the same evidence
    only when the research model (and so the queries) is the same: in frozen mode a query that
    was never snapshotted returns nothing.
    """

    def __init__(self, path: str | Path = "runs/evidence.sqlite"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS ev (k TEXT PRIMARY KEY, docs TEXT, fetched_at TEXT)")
        self.lock = threading.Lock()

    @staticmethod
    def key(query: str, cutoff: datetime) -> str:
        return f"{cutoff.isoformat()}|{query.strip().lower()}"

    def get(self, query: str, cutoff: datetime) -> list[Evidence] | None:
        with self.lock:
            row = self.db.execute("SELECT docs FROM ev WHERE k=?", (self.key(query, cutoff),)).fetchone()
        return [Evidence.model_validate(d) for d in json.loads(row[0])] if row else None

    def put(self, query: str, cutoff: datetime, docs: list[Evidence]) -> None:
        payload = json.dumps([d.model_dump(mode="json") for d in docs])
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO ev VALUES (?, ?, ?)",
                            (self.key(query, cutoff), payload, datetime.now(timezone.utc).isoformat()))
            self.db.commit()


class PointInTimeSearch:
    """Wraps any backend and enforces the guard. One instance per question.

    Order matters: snapshot -> backend -> guard. The guard runs on snapshot hits too,
    so a leaky document can never slip in through the cache.
    """

    def __init__(self, cutoff: datetime, backend=gdelt_search, offline_docs: list[Evidence] | None = None,
                 store: EvidenceStore | None = None, frozen: bool = False, strict_text_check: bool = False):
        self.cutoff = cutoff
        self.backend = backend
        self.offline_docs = offline_docs
        self.store = store
        self.frozen = frozen          # frozen=True: never hit the live backend (pure replay)
        # strict_text_check also drops pre-cutoff titles that read like a result ("wins the", "confirmed that").
        # Off by default: GDELT gives titles only, and the pattern drops many harmless headlines too.
        self.guard = LeakageGuard(cutoff, strict_text_check=strict_text_check)
        self.seen: list[Evidence] = []
        self._urls: set[str] = set()

    def _raw(self, query: str) -> list[Evidence]:
        if self.offline_docs is not None:      # tests / mock mode
            return [d for d in self.offline_docs if query.lower().split()[0] in d.title.lower()] or self.offline_docs
        if self.store and (hit := self.store.get(query, self.cutoff)) is not None:
            return hit
        if self.frozen:
            return []
        docs = self.backend(query, self.cutoff)
        if self.store:
            self.store.put(query, self.cutoff, docs)
        return docs

    def search(self, query: str) -> list[Evidence]:
        docs = [d for d in self.guard.filter(self._raw(query)) if d.url not in self._urls]   # dedupe across queries
        self._urls.update(d.url for d in docs)
        self.seen.extend(docs)
        return docs
