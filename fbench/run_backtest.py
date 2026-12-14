"""CLI: replay resolved questions through the agent, write a trace per run, then score.

    # offline, no model needed
    python -m fbench.run_backtest --questions data/sample_questions.jsonl --mock

    # free local models via Ollama
    ollama pull qwen2.5:7b
    python -m fbench.run_backtest --polymarket 30 --research-model qwen2.5:7b --forecast-model qwen2.5:7b \
        --model-cutoff 2024-09-01

    # Claude / OpenAI (provider auto-detected from the model name)
    export ANTHROPIC_API_KEY=... OPENAI_API_KEY=...
    python -m fbench.run_backtest --polymarket 30 --research-model claude-sonnet-5-5 \
        --forecast-model claude-haiku-5-5 --research-price 2,10 --forecast-price 0.1,0.5

    # any other OpenAI-compatible host
    LLM_BASE_URL=https://openrouter.ai/api/v1 LLM_API_KEY=sk-... python -m fbench.run_backtest ...
"""
from __future__ import annotations

import argparse
import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .agents import MockForecaster, NoEvidenceForecaster, OpenForecaster
from .env import load_env
from .evaluate import bootstrap_ci, brier_decomposition, plot_reliability, summarize
from .leakage import probe_answer
from .llm import LLMClient
from .llm_cache import LLMCache
from .questions import fetch_polymarket_resolved, filter_after_model_cutoff, load_jsonl
from .retrieval import EvidenceStore, PointInTimeSearch
from .schema import Evidence, ForecastRecord, Question


def offline_docs_for(q: Question) -> list[Evidence]:
    """Mock evidence: one doc before the cutoff and one leaky doc after it (must be dropped)."""
    return [
        Evidence(url=f"https://example.org/{q.id}/pre", title=f"{q.title} - preview", published_at=q.cutoff.replace(day=1)),
        Evidence(url=f"https://example.org/{q.id}/post", title=f"{q.title} - RESULT", published_at=q.resolved_at),
    ]


log = logging.getLogger("fbench.run")


def run_one(agent, q: Question, run_id: str, mock: bool, probe_llm: LLMClient | None,
            store: EvidenceStore | None = None, frozen: bool = False,
            strict_text_check: bool = False) -> ForecastRecord | None:
    searcher = PointInTimeSearch(q.cutoff, offline_docs=offline_docs_for(q) if mock else None,
                                 store=store, frozen=frozen, strict_text_check=strict_text_check)
    try:
        res = agent.run(q, searcher)
        recalled = probe_answer(q, probe_llm, res.usage)     # the probe's tokens count toward this question
    except Exception as e:                       # one bad question must not kill a 500-question run
        log.error("question %s failed: %s: %s", q.id, type(e).__name__, e)
        return None
    u = res.usage
    return ForecastRecord(
        run_id=run_id, question_id=q.id, model_id=agent.model_id, cutoff=q.cutoff,
        probability=res.forecast.probability, outcome=q.outcome,
        market_prob_at_cutoff=q.market_prob_at_cutoff, evidence=searcher.seen,
        dropped_leaky_docs=searcher.guard.dropped,
        memorization_flag=recalled != "UNKNOWN", memorization_answer=recalled,
        rationale=res.forecast.rationale, agent_steps=res.steps or [], latency_s=u.latency_s,
        input_tokens=u.input_tokens, output_tokens=u.output_tokens, cost_usd=u.cost_usd,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", help="JSONL of resolved questions")
    ap.add_argument("--polymarket", type=int, help="fetch N resolved Polymarket questions")
    ap.add_argument("--mock", action="store_true", help="offline mock agent, no model needed")
    ap.add_argument("--research-model", default="qwen2.5:7b")
    ap.add_argument("--forecast-model", default="qwen2.5:7b")
    ap.add_argument("--provider", default="", help="local | openai | anthropic (default: auto from model name)")
    ap.add_argument("--research-price", default="0,0", help="USD per 1M tokens 'in,out' for cost tracking")
    ap.add_argument("--forecast-price", default="0,0")
    ap.add_argument("--model-cutoff", help="YYYY-MM-DD training cutoff; drop questions resolved before it")
    ap.add_argument("--workers", type=int, default=2, help="keep low for local models")
    ap.add_argument("--samples", type=int, default=1, help="forecast samples per question (median ensemble)")
    ap.add_argument("--mock-skill", type=float, default=0.6, help="mock only: 0 = coin flip, 1 = oracle")
    ap.add_argument("--frozen", action="store_true", help="replay evidence snapshots only, never call the news API")
    ap.add_argument("--no-evidence", action="store_true", help="control arm: forecast model only, no search at all")
    ap.add_argument("--max-per-event", type=int, default=1, help="Polymarket only: markets kept per event (correlated questions)")
    ap.add_argument("--no-market-price", action="store_true",
                    help="Polymarket only: skip fetching the market price at the cutoff (the market baseline)")
    ap.add_argument("--strict-text-guard", action="store_true",
                    help="also drop pre-cutoff documents whose title reads like a result")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='{"ts":"%(asctime)s","lvl":"%(levelname)s","src":"%(name)s","msg":"%(message)s"}')
    if loaded := load_env():                     # names only; values are never logged
        log.info("loaded from .env: %s", ", ".join(loaded))

    model_cutoff = datetime.fromisoformat(args.model_cutoff).replace(tzinfo=timezone.utc) if args.model_cutoff else None
    qs = (load_jsonl(args.questions) if args.questions
          else fetch_polymarket_resolved(args.polymarket or 30, resolved_after=model_cutoff,
                                         max_per_event=args.max_per_event,
                                         with_market_price=not args.no_market_price))
    if model_cutoff:
        qs = filter_after_model_cutoff(qs, model_cutoff)
    if not qs:
        raise SystemExit("no questions to run: check --questions / --polymarket / --model-cutoff")

    cache = LLMCache(Path(args.out) / "llm_cache.sqlite")
    store = EvidenceStore(Path(args.out) / "evidence.sqlite")
    if args.mock:
        agent, probe_llm = MockForecaster(args.mock_skill), None
    else:
        rp = tuple(float(x) for x in args.research_price.split(","))
        fp = tuple(float(x) for x in args.forecast_price.split(","))
        research = LLMClient(model=args.research_model, provider=args.provider, price_per_mtok=rp, cache=cache)
        forecast = LLMClient(model=args.forecast_model, provider=args.provider, price_per_mtok=fp, cache=cache)
        probe_llm = LLMClient(model=args.forecast_model, provider=args.provider, temperature=0.0,
                              price_per_mtok=fp, cache=cache)
        agent = (NoEvidenceForecaster(forecast, n_samples=args.samples) if args.no_evidence
                 else OpenForecaster(research, forecast, n_samples=args.samples))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    run_dir = Path(args.out) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda q: run_one(agent, q, run_id, args.mock, probe_llm, store, args.frozen,
                                                  args.strict_text_guard), qs))
    records = [r for r in results if r is not None]
    log.info("run %s: %d/%d questions succeeded", run_id, len(records), len(qs))
    if not records:                              # every question failed: that is a broken run, not a result
        raise SystemExit(f"run {run_id}: 0/{len(qs)} questions succeeded, see the errors above")

    with open(run_dir / "trace.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
    summary = summarize(records)
    scored = [r for r in records if not r.memorization_flag]
    if scored:
        _, lo, hi = bootstrap_ci(scored)
        summary["brier_ci95"] = [lo, hi]
        summary["brier_decomposition"] = brier_decomposition(scored)
    summary.update({"run_id": run_id, "model_id": agent.model_id, "failed_questions": len(qs) - len(records),
                    "config": vars(args), "cache_hits": cache.hits, "cache_misses": cache.misses})
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if scored:                                   # same questions as the headline score: memorised ones left out
        plot_reliability(scored, str(run_dir / "reliability.png"))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
