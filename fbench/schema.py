"""Core data types shared by every stage of the pipeline."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class Question(BaseModel):
    """A resolved binary question used for backtesting."""
    id: str
    title: str
    description: str = ""
    source: str = "local"              # polymarket | metaculus | local
    cutoff: datetime                   # agent may only see information before this time
    resolved_at: datetime
    outcome: int = Field(ge=0, le=1)   # 1 = YES happened
    market_prob_at_cutoff: float | None = None  # crowd baseline, if known


class Evidence(BaseModel):
    """One retrieved document. published_at is what the leakage guard checks."""
    url: str
    title: str
    published_at: datetime
    snippet: str = ""
    source: str = ""


class Forecast(BaseModel):
    """Structured output the forecaster agent must return."""
    probability: float = Field(ge=0.0, le=1.0, description="P(YES)")
    rationale: str = Field(description="Short reasoning, citing evidence ids")
    key_evidence: list[int] = Field(default_factory=list, description="Indexes into the evidence list")


class ForecastRecord(BaseModel):
    """Everything needed to score and replay a single prediction."""
    run_id: str
    question_id: str
    model_id: str
    cutoff: datetime
    probability: float
    outcome: int
    market_prob_at_cutoff: float | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    dropped_leaky_docs: int = 0
    memorization_flag: bool = False
    memorization_answer: str = ""      # RESOLVED_YES | RESOLVED_NO | UNKNOWN from the probe
    rationale: str = ""
    agent_steps: list[str] = Field(default_factory=list)
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
