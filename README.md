# forecast-bench

**Let LLM agents forecast real-world events, then let reality score them.** Source available (no license is granted; all rights reserved). Runs free on local models through Ollama, and natively supports **Claude (Anthropic API) and OpenAI**, as well as any OpenAI-compatible endpoint.

- Point-in-time retrieval: the agent only sees news published before the cutoff, with several layers of defence against leaking the future
- A research agent and a forecast agent, orchestrated as a **LangGraph** state machine (plan → search loop → brief → forecast); every node's steps go into the trace
- Rigorous evaluation: Brier score with **bootstrap confidence intervals**, **paired significance tests** between models, **Murphy decomposition** (calibration vs. discrimination), **cross-fitted Platt scaling**, and a multi-model leaderboard
- Reproducible: LLM call cache plus **evidence snapshots** (`--frozen` replays only; with the same research model, different forecast models see exactly the same evidence)
- Robust: per-provider concurrency limits, exponential backoff with retries; a failed question is logged without stopping the run; optional median of several samples (`--samples`)
- Every run writes a full trace: evidence, documents dropped by the guard, tokens, latency, cost
- A FastAPI live forecasting endpoint: each forecast is timestamped into a ledger and scored after resolution

## Architecture

```
Resolved questions (Polymarket Gamma API / JSONL)
        │  cutoff = N days before actual resolution (earlier of scheduled end and actual close)
        │  market price at the cutoff = crowd baseline
        ▼
┌──────────────── Orchestrator (run_backtest.py, parallel) ────────────────┐
│  ResearchAgent                                                            │
│    plan (JSON query list) ──▶ PointInTimeSearch ──▶ GDELT news (free)      │
│        ▲          │             └─ LeakageGuard: drops docs ≥ cutoff        │
│        └─ round 2 ┘                                                        │
│    brief (cites evidence [i])                                              │
│  Forecaster ──▶ JSON + Pydantic validation; errors are fed back for retry   │
│  Memorization probe: no retrieval; claims to remember → flagged, excluded   │
└──────────────────────────────────────────────────────────────────────────┘
        │  LLMClient (Anthropic / OpenAI-compatible) ── SQLite cache ──▶ free, reproducible reruns
        ▼
runs/<id>/trace.jsonl · summary.json · reliability.png
        │
server.py (FastAPI) ──▶ forecasts/ledger.jsonl (public track record)
```

## Agent graph (LangGraph)

```mermaid
graph TD
  START([start]) --> plan
  plan -.needs more evidence.-> search
  plan -.enough evidence.-> brief
  search -.rounds left.-> plan
  search -.budget used.-> brief
  brief --> forecast --> END([end])
```

## Quick start

```bash
pip install -r requirements.txt
pytest -q

# 1) Offline mock, no model needed
python -m fbench.run_backtest --questions data/sample_questions.jsonl --mock

# 2) Free local models
ollama pull qwen2.5:7b
python -m fbench.run_backtest --polymarket 30 \
  --research-model qwen2.5:7b --forecast-model qwen2.5:7b \
  --model-cutoff 2024-09-01          # keep only questions resolved after the model's training cutoff

# 3) Claude / OpenAI (provider detected from the model name; override with --provider)
# create .env with ANTHROPIC_API_KEY or OPENAI_API_KEY (.env is git-ignored)
python -m fbench.run_backtest --polymarket 30 \
  --research-model claude-sonnet-5-5 --forecast-model claude-haiku-5-5 \
  --research-price 2,10 --forecast-price 0.1,0.5 --model-cutoff <training-cutoff-date>
# OpenAI: --research-model <OpenAI model name> --provider openai
# Prices (USD per 1M tokens, "input,output") are only used for cost tracking; use current list prices

# 4) Other OpenAI-compatible hosts (OpenRouter free models / Groq / DeepSeek / vLLM)
# set LLM_BASE_URL=https://openrouter.ai/api/v1 and LLM_API_KEY in .env
python -m fbench.run_backtest --polymarket 30 --research-model <model> --forecast-model <model>

# 5) Compare models (confidence intervals + paired tests)
python -m fbench.compare_runs runs/<run_a> runs/<run_b> > leaderboard.md

# 6) Live forecasting API (RESEARCH_MODEL and FORECAST_MODEL; default qwen2.5:7b)
FORECAST_MODEL=claude-haiku-5-5 RESEARCH_MODEL=claude-sonnet-5-5 uvicorn server:app --port 8000
curl -X POST localhost:8000/forecast -H 'content-type: application/json' -d '{"title":"Will X happen by 2027-01-31?"}'
```

> `data/sample_questions.jsonl` is **synthetic** and only exercises the pipeline; mock-mode scores mean nothing.

Settings (API keys, Claude effort, concurrency, news-search interval, live API) live in `.env`, one `NAME=value` per line: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `LLM_BASE_URL` and `LLM_API_KEY` (any OpenAI-compatible host), `ANTHROPIC_EFFORT` (low to max, default low), `LLM_MAX_CONCURRENCY` (default 4), `GDELT_MIN_INTERVAL` (seconds between news searches, default 6), and for `server.py` `FORECAST_MODEL`, `RESEARCH_MODEL`, `LLM_PROVIDER` and `API_KEY`. Empty values are ignored. A non-empty value in `.env` takes precedence over the same variable in your environment.

See **[DESIGN.md](DESIGN.md)** for the design trade-offs, leakage defences, evaluation method and failure modes in detail.

## Design trade-offs

| Decision | Why |
|---|---|
| LangGraph orchestration; nodes ask the model for a JSON list of queries instead of native function calling | The graph makes loops and exit conditions explicit (max rounds, stop when evidence is enough), easy to visualise and unit-test; small open models are unreliable at function calling but reliable at "return a JSON list" |
| No LangChain chat models in the model layer | Only LangGraph is used for orchestration; one lightweight client covers the native Anthropic API and the OpenAI protocol, so there are few dependencies and switching models is a name change |
| OpenAI-compatible protocol for everything else | One environment variable switches between Ollama, vLLM and hosted APIs, which makes multi-model comparison easy |
| Research and forecasting can use different models | Research needs reasoning; the final probability can come from a small model, which lets you compare cost and latency |
| Content-addressed cache (SQLite) | The key includes model, prompt, temperature and seed, so reruns are fully reproducible and never return a stale answer |
| Memorised questions reported separately | Retrieval filtering cannot remove what is already in the weights; flagged questions must not count toward the headline score |

## Three layers of leakage defence

1. **Retrieval**: GDELT is queried only for `[cutoff − 30 days, cutoff)`; LeakageGuard re-checks every document's publication time.
2. **Model**: `--model-cutoff` keeps only questions resolved after the model's training cutoff.
3. **Audit**: every question gets a memorisation probe. A question is flagged whenever the model *claims* to remember the outcome, right or wrong (flagging only correct recalls would select questions by outcome). Flagged questions are excluded from the headline score and the raw answer stays in the trace; the trace also records how many documents the guard dropped.

The cutoff is measured from the **actual resolution time**: Polymarket's `endDate` is only the scheduled end, and many markets settle early. The market baseline is the market's own price at the cutoff, never later.

## Status

The free GDELT news API is strictly rate-limited (officially one request every 5 seconds; in practice an IP can be refused for a long time, and a shared exit IP such as a VPN makes this worse). The code rate-limits all searches in the process and retries with backoff; a question whose search still fails is recorded as failed rather than silently forecast without evidence. Large runs collect evidence slowly, but evidence is snapshotted, so a rerun does not hit the API again. When searches keep failing, raise `GDELT_MIN_INTERVAL` in `.env` (seconds between searches, default 6), run with `--workers 1`, and let `scripts/run_until_complete.sh` rerun the backtest until every question succeeds: it waits for GDELT to answer before each pass, and each pass reuses the snapshots and cached LLM calls of the ones before it. The 5-question pilot below needed five passes.

The only real result so far is the **no-evidence control arm** (2026-12-01, run `20261201T004146-3a3a07`): `claude-haiku-5-5`, no search, one sample per question, all 40 questions succeeded. Brier 0.291 (95% CI 0.206 to 0.387), against 0.25 for a coin flip and 0.234 for always guessing this set's base rate; log loss 0.936, ECE 0.304. The memorisation probe answered UNKNOWN on all 40. Total cost $0.011, 3.1 s per question on average.

How to read it: without evidence, the model is no better than a coin flip on questions that resolved after its training cutoff (the confidence interval contains 0.25). It leans towards "won't happen" (mean probability 0.39, while 62.5% of these questions resolved YES), and its worst misses are surprising YES outcomes. That is what a control arm should look like: the score does not come from memory. The 40 questions are correlated and each was sampled once, so this is a baseline, not a conclusion.

A first **pilot with evidence** ran on 2026-12-14 (run `20261214T053210-c0b6c6`): `claude-sonnet-5-5` for research, `claude-haiku-5-5` for the forecast, on 5 questions with the market price at the cutoff (`data/polymarket_5_with_market_price.jsonl`). GDELT kept answering 429, so it took five passes; evidence snapshots and the LLM cache carried over between passes, and the final pass completed all 5 questions.

| Question | Outcome | Agent with evidence | No-evidence control | Market at cutoff |
|---|---|---|---|---|
| Flávio Bolsonaro wins the 2026 Brazilian presidential election | NO | 0.45 | 0.30 | 0.787 |
| No change in Fed rates after the September 2026 meeting | NO | 0.75 | 0.50 | 0.455 |
| Democrats win the House in the 2026 midterms | YES | 0.80 | 0.78 | 0.915 |
| No change in Fed rates after the October 2026 meeting | YES | 0.80 | 0.72 | 0.875 |
| Republicans win both the Senate and the House | NO | 0.20 | 0.22 | 0.075 |
| **Brier on these 5** | | **0.177** [0.040, 0.386] | **0.103** | **0.171** |

The guard dropped 54 documents dated at or after the cutoff; the memorisation probe answered UNKNOWN on all 5. Each question cost about $0.014 the first time it ran (research on Sonnet is most of it) and took about 13 s excluding news-search waits, so 40 questions would cost roughly $0.55. On these 5 questions evidence did **not** help: the agent with evidence scored about the same as the market and worse than the no-evidence control, mostly because of the September Fed question, where the evidence pushed it towards the wrong answer. Five correlated questions cannot settle whether evidence helps; the full 40-question run can.

Mock mode only checks the pipeline; its scores mean nothing.

## Roadmap

- [ ] First real backtest with evidence, results published (including the questions it gets badly wrong): control arm done (40 questions), evidence pilot done on 5 questions; the full 40-question run is waiting on news-search rate limits
- [x] Control arm: same model, same questions, no evidence (`--no-evidence`)
- [x] De-correlated question set: by default only the highest-volume market per event (`--max-per-event`)
- [x] Polymarket price at the cutoff (`market_prob_at_cutoff`) as the market baseline; `--no-market-price` turns it off
- [ ] Add market prices to `data/polymarket_resolved_after_2026-08-01.jsonl` and recompute the control arm's market baseline
- [ ] Multi-model leaderboard: Brier, cost, latency (Claude / OpenAI / Qwen / Llama / DeepSeek)
- [ ] Weekly scheduled job that locks forecasts on open questions (`score_ledger` already scores them)
- [ ] OpenTelemetry export to Langfuse / Phoenix (both open source and self-hostable)
- [ ] A second news source as a fallback when GDELT is rate-limited
