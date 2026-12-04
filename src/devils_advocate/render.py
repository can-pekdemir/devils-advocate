"""Markdown, JSON and JSONL output."""

from __future__ import annotations

import json

from .models import CRITERIA, Result

_STOPPED = {
    "rounds_complete": None,
    "exhausted": "A debater had nothing new to add, so the debate ended early.",
    "stalled": "A debater started repeating itself, so the debate ended early.",
    "budget": "The transcript hit its length budget, so the debate ended early.",
}


def _verdict_line(result: Result) -> str:
    card = result.scorecard
    if card.unstable:
        return (
            "**The judge disagreed with itself when the sides were swapped. "
            "Treat these scores as noise.**"
        )
    if card.close:
        return f"**Too close to call** (margin {card.margin:+.1f} of 20)."
    side = "A" if card.margin > 0 else "B"
    return f"**The case for {side} was stronger** (margin {abs(card.margin):.1f} of 20)."


def to_markdown(result: Result) -> str:
    frame, card = result.debate.frame, result.scorecard
    lines = [
        f"# Devil's advocate: {result.decision.strip()}",
        "",
        f"- **A:** {frame.option_a}",
        f"- **B:** {frame.option_b}",
        "",
        "## The debate",
    ]
    for turn in result.debate.turns:
        lines += ["", f"**{turn.side}, round {turn.round}:** {turn.text}"]
    note = _STOPPED[result.debate.stopped_reason]
    if note:
        lines += ["", f"_{note}_"]

    passes = len(card.pass_margins)
    lines += [
        "",
        "## Scorecard",
        f"_Argument quality, 1-5, averaged over {passes} judge pass{'es' if passes > 1 else ''}"
        + (" with the sides swapped" if passes > 1 else "")
        + ". The judge scores arguments, not options._",
        "",
        "| criterion | A | B |",
        "| --- | --- | --- |",
    ]
    lines += [f"| {c} | {card.scores['A'][c]:.1f} | {card.scores['B'][c]:.1f} |" for c in CRITERIA]
    lines += [f"| **total** | **{card.total('A'):.1f}** | **{card.total('B'):.1f}** |", ""]
    lines.append(_verdict_line(result))
    if card.deciding_factor:
        lines += ["", "## What it hinges on", card.deciding_factor]
    if card.unasked_question:
        lines += ["", "## The question you're avoiding", card.unasked_question]
    return "\n".join(lines) + "\n"


def _payload(result: Result) -> dict:
    card = result.scorecard
    return {
        "decision": result.decision,
        "options": {"A": result.debate.frame.option_a, "B": result.debate.frame.option_b},
        "stopped_reason": result.debate.stopped_reason,
        "turns": [{"side": t.side, "round": t.round, "text": t.text} for t in result.debate.turns],
        "scores": card.scores,
        "totals": {"A": card.total("A"), "B": card.total("B")},
        "margin": card.margin,
        "close": card.close,
        "unstable": card.unstable,
        "pass_margins": list(card.pass_margins),
        "deciding_factor": card.deciding_factor,
        "unasked_question": card.unasked_question,
    }


def to_json(result: Result) -> str:
    return json.dumps(_payload(result), indent=2, ensure_ascii=False) + "\n"


def to_jsonl(result: Result) -> str:
    """One event per line (options, each turn, scorecard) for logging and replay."""
    p = _payload(result)
    events = [
        {"event": "frame", "decision": p["decision"], "options": p["options"]},
        *({"event": "turn", **t} for t in p["turns"]),
        {
            "event": "scorecard",
            **{k: v for k, v in p.items() if k not in ("turns", "decision", "options")},
        },
    ]
    return "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events)
