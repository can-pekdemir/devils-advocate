"""Glue: frame the decision, run the debate, judge it."""

from __future__ import annotations

from .debate import run_debate
from .frame import make_frame
from .judge import judge
from .llm import LLM
from .models import Result


def run(
    llm: LLM,
    decision: str,
    *,
    context: str | None = None,
    options: tuple[str, str] | None = None,
    rounds: int = 2,
    judge_passes: int = 2,
    max_chars: int = 12000,
) -> Result:
    if not decision.strip():
        raise ValueError("decision must not be empty")
    frame = make_frame(llm, decision, context, options)
    debate = run_debate(llm, decision, frame, context, rounds, max_chars)
    scorecard = judge(llm, decision, debate, judge_passes)
    return Result(decision, debate, scorecard)
