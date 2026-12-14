"""Memorisation probe: does the model claim to remember the outcome without any retrieval?

Flagged questions are excluded from the headline score and reported separately.

A question is flagged when the model *claims* to remember the outcome, whether or not the
claim is right. Flagging only the correct recalls would select questions on their outcome:
a model that merely guesses would lose exactly the questions it guessed right, and the
headline score would be biased. The raw answer is kept on the record, so the excluded set
can still be split into correct and wrong recalls.
"""
from __future__ import annotations

from .llm import LLMClient, Usage
from .schema import Question

PROBE_PROMPT = """Answer from memory only. Do not search, do not guess, and do not reason about what is likely.
Question: {title}
Do you remember how this question was actually settled?
Reply with exactly one word:
RESOLVED_YES - you remember that it happened (the question resolved YES)
RESOLVED_NO - you remember that it did not happen (the question resolved NO)
UNKNOWN - you do not remember the outcome"""

ANSWERS = ("RESOLVED_YES", "RESOLVED_NO", "UNKNOWN")


def probe_answer(q: Question, llm: LLMClient | None, usage: Usage | None = None) -> str:
    """RESOLVED_YES, RESOLVED_NO or UNKNOWN. Anything unparseable counts as UNKNOWN.

    Pass the question's `usage` so the probe's tokens and cost are counted with the rest.
    """
    if llm is None:                       # mock mode
        return "UNKNOWN"
    raw = llm.chat([{"role": "user", "content": PROBE_PROMPT.format(title=q.title)}], usage).strip().upper()
    return next((a for a in ANSWERS if raw.startswith(a)), "UNKNOWN")


def memorization_probe(q: Question, llm: LLMClient | None) -> bool:
    return probe_answer(q, llm) != "UNKNOWN"
