"""Research + forecast pipeline as a LangGraph state machine.

    START → plan ─┬─(need evidence)→ search ─┬─(rounds left)→ plan
                  │                          └─(budget used)→ brief
                  └─(enough evidence)──────────────────────→ brief → forecast → END

Models are called through `LLMClient` (any OpenAI-compatible endpoint, e.g. local Ollama),
so the graph has no dependency on a specific model vendor or on LangChain chat models.
Per-run objects (searcher, usage) travel in the state; no checkpointer is needed because a
backtest run is short-lived and fully reproducible from the LLM cache.
"""
from __future__ import annotations

import hashlib
import statistics
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from .llm import LLMClient, Usage
from .retrieval import PointInTimeSearch
from .schema import Forecast, Question


class QueryPlan(BaseModel):
    queries: list[str] = Field(description="2-4 short news search queries", max_length=4)
    done: bool = Field(default=False, description="true if current evidence is already sufficient")


PLAN_PROMPT = """Today is {cutoff:%Y-%m-%d}. You know nothing after today.
Plan news searches that would help forecast this question.
Question: {title}
Details: {description}
Evidence so far:
{evidence}"""

BRIEF_PROMPT = """Today is {cutoff:%Y-%m-%d}. You know nothing after today.
Write a concise research brief for a forecaster: base rate, key drivers, latest signals,
what must happen for YES. Cite evidence as [index]. Do not state a final probability.
Question: {title}
Evidence:
{evidence}"""

FORECAST_PROMPT = """You are a calibrated superforecaster. Today is {cutoff:%Y-%m-%d}.
Start from a base rate, adjust for evidence, avoid extremes unless evidence is overwhelming.
Question: {title}
Research brief:
{brief}"""


class ForecastState(TypedDict, total=False):
    question: Question
    searcher: PointInTimeSearch
    usage: Usage
    round: int
    queries: list[str]
    plan_done: bool
    brief: str
    forecast: Forecast | None
    steps: list[str]          # node-level trace, saved alongside the forecast


@dataclass
class AgentResult:
    forecast: Forecast
    brief: str
    usage: Usage
    steps: list[str] | None = None


def format_evidence(searcher: PointInTimeSearch, limit: int = 25) -> str:
    if not searcher.seen:
        return "(none yet)"
    return "\n".join(f"[{i}] {d.published_at:%Y-%m-%d} {d.source}: {d.title}"
                     for i, d in enumerate(searcher.seen[:limit]))


def _ctx(q: Question) -> dict[str, Any]:
    return dict(cutoff=q.cutoff, title=q.title, description=q.description[:1500])


def build_graph(research_llm: LLMClient, forecast_llm: LLMClient, max_rounds: int = 2, n_samples: int = 1):
    def plan(state: ForecastState) -> ForecastState:
        q, s = state["question"], state["searcher"]
        p = research_llm.structured(
            [{"role": "user", "content": PLAN_PROMPT.format(evidence=format_evidence(s), **_ctx(q))}],
            QueryPlan, state["usage"])
        return {"queries": p.queries[:4], "plan_done": p.done, "round": state.get("round", 0) + 1,
                "steps": state.get("steps", []) + [f"plan#{state.get('round', 0) + 1}: {p.queries} done={p.done}"]}

    def search(state: ForecastState) -> ForecastState:
        s = state["searcher"]
        before = len(s.seen)
        for query in state["queries"]:
            s.search(query)
        return {"steps": state["steps"] + [f"search: +{len(s.seen) - before} docs, dropped={s.guard.dropped}"]}

    def brief(state: ForecastState) -> ForecastState:
        q, s = state["question"], state["searcher"]
        text = research_llm.chat(
            [{"role": "user", "content": BRIEF_PROMPT.format(evidence=format_evidence(s), **_ctx(q))}], state["usage"])
        return {"brief": text, "steps": state["steps"] + ["brief"]}

    def forecast(state: ForecastState) -> ForecastState:
        """Draw n_samples independent forecasts and take the median.

        Median is robust to the occasional wild sample; the spread is logged as a
        disagreement signal (wide spread = the model itself is unsure).
        """
        q = state["question"]
        msgs = [{"role": "user", "content": FORECAST_PROMPT.format(brief=state["brief"], **_ctx(q))}]
        samples = [forecast_llm.structured(msgs, Forecast, state["usage"], sample_idx=i) for i in range(n_samples)]
        probs = sorted(f.probability for f in samples)
        median = statistics.median(probs)
        best = min(samples, key=lambda f: abs(f.probability - median))   # keep the rationale closest to the median
        fc = best.model_copy(update={"probability": round(median, 4)})
        return {"forecast": fc, "steps": state["steps"] + [f"forecast: p={fc.probability} samples={probs}"]}

    def after_plan(state: ForecastState) -> Literal["search", "brief"]:
        if state["plan_done"] and state["searcher"].seen:
            return "brief"
        return "search" if state["queries"] else "brief"

    def after_search(state: ForecastState) -> Literal["plan", "brief"]:
        return "plan" if state["round"] < max_rounds else "brief"

    g = StateGraph(ForecastState)
    g.add_node("plan", plan)
    g.add_node("search", search)
    g.add_node("brief", brief)
    g.add_node("forecast", forecast)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", after_plan)
    g.add_conditional_edges("search", after_search)
    g.add_edge("brief", "forecast")
    g.add_edge("forecast", END)
    return g.compile()


class OpenForecaster:
    def __init__(self, research_llm: LLMClient, forecast_llm: LLMClient, max_rounds: int = 2, n_samples: int = 1):
        self.research_llm = research_llm
        self.forecast_llm = forecast_llm
        self.n_samples = n_samples
        self.graph = build_graph(research_llm, forecast_llm, max_rounds, n_samples)

    @property
    def model_id(self) -> str:
        suffix = f"@x{self.n_samples}" if self.n_samples > 1 else ""
        return f"{self.research_llm.model}+{self.forecast_llm.model}{suffix}"

    def run(self, q: Question, searcher: PointInTimeSearch) -> AgentResult:
        out = self.graph.invoke({"question": q, "searcher": searcher, "usage": Usage(), "round": 0, "steps": []},
                                {"recursion_limit": 25})
        return AgentResult(forecast=out["forecast"], brief=out["brief"], usage=out["usage"], steps=out["steps"])


NO_EVIDENCE_BRIEF = "(No research was done. Forecast only from what you knew before today, and say so in the rationale.)"


class NoEvidenceForecaster:
    """Control arm: the same forecast prompt and model, with no retrieval at all.

    The gap between this run and the full agent on the same questions is what the evidence
    is worth. On questions that resolved after the model's training cutoff it also shows the
    model's prior on its own.
    """

    def __init__(self, forecast_llm: LLMClient, n_samples: int = 1):
        self.forecast_llm = forecast_llm
        self.n_samples = n_samples

    @property
    def model_id(self) -> str:
        suffix = f"@x{self.n_samples}" if self.n_samples > 1 else ""
        return f"{self.forecast_llm.model}@no-evidence{suffix}"

    def run(self, q: Question, searcher: PointInTimeSearch) -> AgentResult:
        usage = Usage()
        msgs = [{"role": "user", "content": FORECAST_PROMPT.format(brief=NO_EVIDENCE_BRIEF, **_ctx(q))}]
        samples = [self.forecast_llm.structured(msgs, Forecast, usage, sample_idx=i) for i in range(self.n_samples)]
        probs = sorted(f.probability for f in samples)
        median = statistics.median(probs)
        best = min(samples, key=lambda f: abs(f.probability - median))
        fc = best.model_copy(update={"probability": round(median, 4), "key_evidence": []})
        return AgentResult(forecast=fc, brief=NO_EVIDENCE_BRIEF, usage=usage,
                           steps=[f"forecast(no evidence): p={fc.probability} samples={probs}"])


class MockForecaster:
    """Deterministic stand-in so the harness, scoring and tracing can be tested offline."""

    def __init__(self, skill: float = 0.6):
        self.skill = skill
        self.model_id = f"mock-skill{skill}"

    def run(self, q: Question, searcher: PointInTimeSearch) -> AgentResult:
        docs = searcher.search(q.title)
        h = int(hashlib.md5(q.id.encode()).hexdigest(), 16) % 1000 / 1000
        p = min(0.97, max(0.03, 0.5 + (q.outcome - 0.5) * self.skill + (h - 0.5) * 0.5))
        fc = Forecast(probability=round(p, 3), rationale=f"mock using {len(docs)} docs",
                      key_evidence=list(range(min(3, len(docs)))))
        return AgentResult(forecast=fc, brief="(mock brief)", usage=Usage(latency_s=0.01), steps=["mock"])
