"""Live forecasting API (FastAPI). Each forecast is locked with a timestamp and appended to
forecasts/ledger.jsonl, so it can be scored once the question resolves (a public track record).

    uvicorn server:app --port 8000
    curl -X POST localhost:8000/forecast -H 'content-type: application/json' \
         -d '{"title": "Will X happen by 2027-01-31?"}'
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

from fbench.agents import OpenForecaster
from fbench.llm import LLMClient
from fbench.llm_cache import LLMCache
from fbench.retrieval import PointInTimeSearch
from fbench.schema import Question

MODEL = os.getenv("FORECAST_MODEL", "qwen2.5:7b")
LEDGER = Path("forecasts/ledger.jsonl")
LEDGER.parent.mkdir(exist_ok=True)
LEDGER_LOCK = threading.Lock()   # sync endpoints run in a thread pool; one writer at a time

cache = LLMCache("forecasts/llm_cache.sqlite")
agent = OpenForecaster(LLMClient(model=MODEL, cache=cache), LLMClient(model=MODEL, cache=cache))
app = FastAPI(title="forecast-bench")
API_KEY = os.getenv("API_KEY")           # unset = open (local dev)


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid API key")


class ForecastRequest(BaseModel):
    title: str
    description: str = ""
    id: str | None = None


@app.get("/health")
def health() -> dict:
    return {"ok": True, "model": agent.model_id}


@app.post("/forecast", dependencies=[Depends(require_key)])
def forecast(req: ForecastRequest) -> dict:
    now = datetime.now(timezone.utc)
    q = Question(id=req.id or f"live-{now:%Y%m%d%H%M%S}", title=req.title, description=req.description,
                 cutoff=now, resolved_at=now + timedelta(days=365), outcome=0)  # outcome unknown yet
    searcher = PointInTimeSearch(now)
    res = agent.run(q, searcher)
    entry = {
        "id": q.id, "title": q.title, "locked_at": now.isoformat(), "model": agent.model_id,
        "probability": res.forecast.probability, "rationale": res.forecast.rationale,
        "evidence": [e.model_dump(mode="json") for e in searcher.seen],
    }
    with LEDGER_LOCK, LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry
