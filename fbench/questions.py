"""Load resolved binary questions (Polymarket Gamma API or a local JSONL file)."""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from .schema import Question

GAMMA_URL = "https://gamma-api.polymarket.com/markets"
PRICE_HISTORY_URL = "https://data-api.polymarket.com/v2/prices-history"
PAGE = 100          # the API returns at most 100 markets per request
log = logging.getLogger("fbench.questions")


def load_jsonl(path: str | Path) -> list[Question]:
    with open(path, encoding="utf-8") as f:
        return [Question.model_validate_json(line) for line in f if line.strip()]


def save_jsonl(questions: list[Question], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(q.model_dump_json() + "\n")


def parse_ts(value: str) -> datetime:
    """The API mixes formats: '2026-09-09T10:30:00Z' and '2026-09-09 14:25:04.992417+00'."""
    s = value.strip().replace("Z", "+00:00").replace(" ", "T", 1)
    s = re.sub(r"([+-]\d{2})$", r"\1:00", s)                                        # '+00' -> '+00:00'
    s = re.sub(r"\.(\d+)", lambda m: "." + m.group(1)[:6].ljust(6, "0"), s)           # Python 3.10 wants 6 digits
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def market_to_question(m: dict, horizon_days: int = 7, min_volume: float = 50_000) -> Question | None:
    """One closed market -> Question, or None when it is not a cleanly resolved Yes/No market.

    `endDate` is only the scheduled end. Many markets settle earlier (the event happens and
    the market closes), so a cutoff taken from `endDate` can fall after the outcome is public.
    The cutoff is therefore measured from the earlier of the scheduled end and the actual close.
    """
    try:
        outcomes = json.loads(m.get("outcomes", "[]"))
        prices = [float(p) for p in json.loads(m.get("outcomePrices", "[]"))]
        if outcomes != ["Yes", "No"] or float(m.get("volume") or 0) < min_volume:
            return None
        if max(prices) < 0.99:          # not cleanly resolved
            return None
        scheduled_end = parse_ts(m["endDate"])
        closed = parse_ts(m["closedTime"]) if m.get("closedTime") else scheduled_end
        resolved = min(scheduled_end, closed)
        return Question(
            id=f"pm-{m['id']}",
            title=m["question"],
            description=m.get("description", "")[:2000],
            source="polymarket",
            cutoff=resolved - timedelta(days=horizon_days),
            resolved_at=resolved,
            outcome=1 if prices[0] > 0.5 else 0,
            market_prob_at_cutoff=None,      # filled by market_price_at, which needs a network call
        )
    except (KeyError, ValueError, TypeError):
        return None


def yes_token_id(m: dict) -> str | None:
    """Token of the "Yes" outcome. `clobTokenIds` is in the same order as `outcomes`."""
    try:
        ids = json.loads(m.get("clobTokenIds") or "[]")
    except (ValueError, TypeError):
        return None
    return str(ids[0]) if ids else None


def market_price_at(token_id: str, at: datetime, attempts: int = 3) -> float | None:
    """Market probability of YES at `at`, for the crowd baseline. None when it cannot be known.

    The baseline must be taken at the cutoff too, or the baseline itself leaks. `as_of` returns
    the last price bucket starting before `at`; a bucket that ends after `at` can contain later
    trades, so the query is repeated just before that bucket until a whole bucket is before `at`.
    """
    as_of = int(at.timestamp()) - 1
    for _ in range(attempts):
        try:
            resp = requests.get(PRICE_HISTORY_URL, params={"token_id": token_id, "as_of": as_of}, timeout=30)
            resp.raise_for_status()
            points = resp.json().get("data") or []
        except (requests.RequestException, ValueError) as e:
            log.warning("market price for %s unavailable: %s", token_id, e)
            return None
        if not points:
            return None
        p = max(points, key=lambda x: x["timestamp"])
        start, length = int(p["timestamp"]), int(p.get("resolution_seconds") or 0)
        if start + length <= at.timestamp():
            return float(p["price"])
        as_of = start - 1
    return None


def event_key(m: dict) -> str:
    """Markets of one event are one piece of evidence ("Will <team> win the World Cup?" x 48)."""
    events = m.get("events") or []
    return str(events[0].get("id")) if events and events[0].get("id") else f"market-{m.get('id')}"


def fetch_polymarket_resolved(limit: int = 50, horizon_days: int = 7, min_volume: float = 50_000,
                              resolved_after: datetime | None = None, max_pages: int = 10,
                              max_per_event: int = 1, with_market_price: bool = True) -> list[Question]:
    """Pull closed binary markets, largest first, and set the cutoff `horizon_days` before resolution.

    The cutoff is the key design choice: the agent is asked to forecast as if it
    were standing at `cutoff`, so retrieval must never return anything newer.
    `resolved_after` asks the API for markets ending after that time (use the model's
    training cutoff); without it the largest markets are old ones the model has seen.
    `max_per_event` keeps only the largest markets of each event, so that one event with
    dozens of near-certain NO markets does not dominate the question set.
    `with_market_price` adds the market's own probability at the cutoff (one extra request per
    question), so the market can be scored as a baseline.
    """
    out: list[Question] = []
    per_event: dict[str, int] = {}
    for page in range(max_pages):
        # `volumeNum` is numeric. `volume` is a string and sorts as text ("999" above "50000").
        params = {"closed": "true", "limit": PAGE, "offset": page * PAGE, "order": "volumeNum", "ascending": "false"}
        if resolved_after is not None:
            params["end_date_min"] = resolved_after.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        resp = requests.get(GAMMA_URL, params=params, timeout=30)
        resp.raise_for_status()
        markets = resp.json()
        for m in markets:
            q = market_to_question(m, horizon_days, min_volume)
            if q is None or (resolved_after is not None and q.resolved_at <= resolved_after):
                continue
            if per_event.get(event_key(m), 0) >= max_per_event:
                continue
            per_event[event_key(m)] = per_event.get(event_key(m), 0) + 1
            if with_market_price and (token := yes_token_id(m)):
                q = q.model_copy(update={"market_prob_at_cutoff": market_price_at(token, q.cutoff)})
            out.append(q)
            if len(out) >= limit:
                return out
        if len(markets) < PAGE:
            break
    return out


def filter_after_model_cutoff(questions: list[Question], model_training_cutoff: datetime) -> list[Question]:
    """Keep only questions that resolved after the model's training cutoff.

    Retrieval filtering cannot stop leakage that is already inside the weights.
    """
    if model_training_cutoff.tzinfo is None:
        model_training_cutoff = model_training_cutoff.replace(tzinfo=timezone.utc)
    return [q for q in questions if q.resolved_at > model_training_cutoff]
