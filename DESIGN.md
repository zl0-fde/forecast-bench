# Design notes: forecast-bench

This document covers the main design trade-offs, the leakage defences, the evaluation method and the known failure modes. For installation and usage, see [README.md](README.md).

---

## 1. Overview

1. **Input**: questions that have already resolved. Each question gets a `cutoff` N days before its actual resolution.
2. **Agent**: a LangGraph graph, `plan ⇄ search → brief → forecast`. Search goes through the **Guard**, and its results are stored as **evidence snapshots**.
3. **Output and evaluation**: each run writes `trace.jsonl`, then evaluates it (Brier with confidence intervals, paired tests, Murphy decomposition, calibration) and produces a leaderboard.
4. **Live**: a FastAPI endpoint returns forecasts, each locked into a ledger with a timestamp and scored once the question resolves, which builds a public track record.

---

## 2. Key design trade-offs

| Decision | Why | Rejected alternative |
|---|---|---|
| **LangGraph state machine**; nodes ask the model for a JSON list of queries instead of native function calling | The number of rounds and the exit conditions live in the graph, so they can be tested and visualised. Small models are unreliable at function calling but reliable at returning a JSON list | Free-form ReAct loop: the number of rounds is uncontrolled, and cost and latency run away |
| **Evidence snapshots**, not just an LLM call cache | News API results change over time (re-indexing, deleted articles). With only the LLM calls cached, a rerun already has different inputs | Live search every time: not reproducible, and model comparisons are unfair |
| **The Guard runs on snapshot hits too** | The cache is another path through which a leak could enter; the defence must have no bypass | Filtering only on write: once the cutoff logic changes, the old cache leaks through |
| **Paired comparison**, not two independent means | Question difficulty varies a lot; pairing removes that variance, so even 40 questions can support a conclusion | Separate confidence intervals for two means: they overlap and say nothing |
| **Median of several samples**, with the spread recorded | The median is robust to an occasional wild sample; a wide spread means the model itself is unsure | The mean: a single 0.99 skews it |

---

## 3. Leakage defences

**Three layers**
1. **Retrieval**: the API is queried only for the window `[cutoff − 30d, cutoff)`, and the Guard re-checks each document's publication time, because the API does not always respect the window. A document published exactly at the cutoff is dropped too.
2. **Model**: `--model-cutoff` keeps only questions that resolved after the model's training cutoff. Retrieval filtering cannot remove what is already in the weights.
3. **Audit: memorisation probe**. With no retrieval at all, the model is asked whether it remembers how the question resolved, and may answer only RESOLVED_YES, RESOLVED_NO or UNKNOWN. A question is flagged whenever the model claims to remember, whether or not the claim is right. Flagging only correct recalls would select questions by their outcome and remove exactly the ones the model happened to guess right. Flagged questions are excluded from the headline score and reported separately; the raw answer stays in the trace.

**Open problems**
- GDELT's timestamp is the time an article was *seen*, which is not exactly its publication time. Articles can also be **edited** after publication.
- **Selection bias**: high-volume Polymarket questions do not represent all real-world questions, so scores do not generalise directly. The questions are also highly correlated: one World Cup produces a question per team, almost all resolving NO, which makes the base-rate baseline strong and means the number of questions is not the number of independent samples.
- **The cutoff must be measured from the actual resolution**: `endDate` is only the scheduled end. A check on 2026-12-01 of 93 high-volume Yes/No markets (scheduled to end after 2026-07-01) found 68 that closed before their scheduled end. Taking the cutoff as `endDate` minus 7 days could put it after the outcome was public. The cutoff is now taken from the earlier of the scheduled end and the actual close.
- The memorisation probe only catches clear recall, not **partial memory** ("I think rates were cut"). A stronger test compares the model's performance on questions resolved before and after its training cutoff.
- When comparing with the market, the market price must also be taken **at the cutoff**, or the baseline itself leaks. Current approach: from the Polymarket price-history API (`data-api.polymarket.com/v2/prices-history`), take the last complete price bucket before the cutoff; if that bucket crosses the cutoff, step back one bucket. When no price can be found it is left empty rather than filled with a price that might leak.
- **The text check is off by default**: `--strict-text-guard` also drops documents from before the cutoff whose title reads like a result ("wins the", "confirmed that"). GDELT returns titles only, and the pattern also drops many harmless headlines, so it is off unless you want to be more conservative.

---

## 4. Evaluation

- **Brier, not accuracy**: accuracy does not reward calibration; saying 51% and saying 99% count as equally "right". The Brier score is a strictly proper scoring rule: reporting your true belief is the only way to get the best score.
- **Log loss as well**: it punishes overconfidence harder; being wrong at 99% is very costly. Read the two together.
- **Murphy decomposition**: Brier ≈ reliability − resolution + uncertainty. It separates a model that is poorly calibrated (fixable after the fact) from one that cannot tell cases apart (the agent itself needs to change).
- **Cross-fitted Platt scaling**: if Brier drops a lot after calibration, the problem is overconfidence rather than missing information. Cross-fitting is used because fitting and scoring on the same questions would be cheating.
- **Three baselines**: coin flip (0.25), base rate, and the **market price at the cutoff** (`market_brier`, computed only on questions that have a price). Beating a coin flip is easy; getting close to the market is what matters. An LLM agent beating a liquid prediction market is hard.

---

## 5. Failure modes and handling

| Where the agent can fail silently | Handling |
|---|---|
| The model returns invalid JSON | Pydantic validation; the error is sent back to the model for a retry, at most twice |
| Search returns nothing | Forecast as usual; the trace records zero evidence, so results can be bucketed by evidence count later |
| 429 rate limits or 5xx | Exponential backoff with jitter, honouring Retry-After. 400 and 401 fail immediately without retrying |
| One question throws | Log it (with the exception type) and skip it, so a 500-question run does not crash. The summary reports `failed_questions`. **If every question fails, exit with an error** instead of producing an empty result |
| Leaked documents | Dropped by the Guard; the trace records `dropped_leaky_docs` for auditing |
| The model already knows the answer | Flagged by the memorisation probe (any claimed recall) and excluded from the headline score |
| Cache breaks in the thread pool | A SQLite connection can by default only be used on the thread that created it. The cache and the evidence store use `check_same_thread=False` with a lock. Mock mode bypasses the cache and cannot catch this, so there is a dedicated multi-threaded test |
| Results not reproducible | LLM cache (key includes model, prompt, temperature, seed), plus evidence snapshots, plus `--frozen` pure replay |
| News API rate limits (GDELT allows one request every 5 seconds; back-to-back calls get 429, and an IP can stay refused for a long time) | One rate limit for the whole process, plus backoff and retries. A question that still fails is recorded as failed, never silently forecast without evidence |
| The search window is inclusive and returns only boundary documents | In one real query the Guard dropped 15 of 25 results. Ending the query one second before the cutoff lets the Guard keep them all |
| Cost tracking misses some calls | The memorisation probe's tokens and cost count toward each question, at the forecast model's price |
| Reliability plot and headline score use different questions | The plot only includes questions that count toward the headline score; memorised ones are left out |
| Model API changes (current Claude models reject non-default temperature and think by default) | No temperature is sent; reproducibility comes from the cache. `max_tokens` leaves room for thinking. Refusals and truncation count as failures. No fallback model is configured, because an evaluation must know which model produced every number |
| Highly correlated questions (dozens of markets under one event) | By default only the highest-volume market per event (`--max-per-event`). Correlation across events remains |

---

## 6. FAQ

1. **How do you show the score is not from leakage?** The three layers of defence, plus `dropped_leaky_docs` in the trace, the number of questions excluded by the memorisation probe, and a comparison of questions resolved before and after the training cutoff.
2. **Are 40 questions enough?** Not for a single model's score: the confidence interval is wide. A paired comparison removes the variance from question difficulty, though. So report confidence intervals and p-values, never a bare number. For more questions, raise `--polymarket`.
3. **How is cost controlled?** Separate models for research and forecasting, a cap on search rounds, caching, per-provider concurrency limits, and cost per question on the leaderboard.
4. **How would a multi-agent simulation work?** Same LangGraph nodes, with the forecaster replaced by several agents representing different stakeholders, all sharing the same frozen evidence. Reproducibility comes from the same cache and snapshots; cost is kept down by letting small models play most of the roles.
5. **How is it used live?** Call the FastAPI `/forecast` endpoint; each forecast is timestamped into the ledger and committed to git (the commit history proves when it was made), then scored with `score_ledger` after resolution.

**Possible next steps**: retrieval from web snapshots taken at the cutoff; analysis by domain (e.g. monetary policy vs. geopolitics); a standalone calibration layer; more question sources (e.g. Metaculus); multi-agent stakeholder simulation.

---

## 7. Results

```bash
python -m fbench.run_backtest --polymarket 60 --research-model claude-sonnet-5-5 --forecast-model claude-haiku-5-5 \
    --model-cutoff <training-cutoff-date> --samples 3
python -m fbench.run_backtest --polymarket 60 --research-model claude-sonnet-5-5 --forecast-model qwen2.5:7b \
    --model-cutoff <training-cutoff-date> --frozen
python -m fbench.compare_runs runs/<a> runs/<b> > results.md

# Control arm: same forecast model, same questions, no search at all. The gap to the evidence run is what the evidence is worth
python -m fbench.run_backtest --questions data/polymarket_resolved_after_2026-08-01.jsonl \
    --forecast-model claude-haiku-5-5 --forecast-price 0.1,0.5 --no-evidence
```

The second run keeps the research model and changes only the forecast model, with `--frozen`. Every research step then comes from the cache, so both forecast models see exactly the same evidence. If the research model changes too, the queries differ, and in `--frozen` mode a query without a snapshot returns nothing, so the evidence would differ.

| Model | n | Brier [95% CI] | After calibration | Cost per question | Latency per question |
|---|---|---|---|---|---|
| claude-haiku-5-5, no-evidence control arm (2026-12-01) | 40 | 0.291 [0.206, 0.387] | not computed | $0.0003 | 3.1 s |
| claude-sonnet-5-5 research + claude-haiku-5-5 forecast, with evidence, pilot (2026-12-14) | 5 | 0.177 [0.040, 0.386] | not computed | $0.014 | about 13 s plus news-search waits |

For reference: coin flip 0.25, base-rate baseline for this set 0.234. These questions were fetched before market prices were added, so there is no market baseline yet. The memorisation probe answered UNKNOWN on all 40.

The evidence pilot is in `runs/20261214T053210-c0b6c6/` (its own cost and latency fields show only the last pass; the earlier passes were served from the cache). On its 5 questions the no-evidence control scored 0.103 and the market at the cutoff 0.171, against 0.177 for the agent with evidence. Five correlated questions show the pipeline working with a real model; they do not show whether evidence helps.

How to read the control arm: without evidence, the model is no better than a coin flip on questions that resolved after its training cutoff (the confidence interval contains 0.25). It leans towards "won't happen": its mean probability was 0.39, while 62.5% of the questions resolved YES. Its worst misses are surprising YES outcomes. That is what a control arm should look like: the score does not come from memory. The 40 questions are correlated and each was sampled once, so this number is a baseline, not a conclusion. The run is in `runs/20261201T004146-3a3a07/`.
