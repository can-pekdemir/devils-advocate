"""Canned backend so you can see the output format without an API key.

Everything here is scripted, not generated. The judge still goes through the real
position-swapping logic: it reads which label is attached to which option and scores accordingly.
"""

from __future__ import annotations

import json
import re

DECISION = "Should I quit my job to start my own company?"
OPTION_A = "Quit now and start the company full-time"
OPTION_B = "Keep the job and build on nights and weekends for six more months"

_TURNS = {
    ("A", 1): "Six months of nights and weekends is how side projects quietly die. Customers can "
    "tell when a founder is only half there. Quitting forces the focus and speed that decide "
    "whether the idea works at all.",
    ("B", 1): "You have not yet shown a single paying customer. Quitting with no revenue turns "
    "every setback into a rent problem. Six months of evidence costs you little and could "
    "save you from burning your savings on a guess.",
    ("A", 2): "Fair point on revenue, but waiting for proof you cannot get part-time is a trap. "
    "Cut your expenses, set a hard runway of nine months, and the downside is bounded.",
    ("B", 2): "A bounded downside is still a downside, and you have not said what your runway "
    "actually is. If the number is under six months, quitting now is a bet, not a plan.",
}

# Scripted quality of each side's argument: (specificity, rebuttal, honesty, relevance).
_QUALITY = {"A": (3, 3, 2, 4), "B": (4, 4, 4, 4)}


class DemoLLM:
    def complete(self, system: str, user: str) -> str:
        if "turn a personal decision into exactly two" in system:
            return json.dumps({"safe": True, "option_a": OPTION_A, "option_b": OPTION_B})
        if "sharp debater" in system:
            side = re.search(r"You argue for option ([AB])", user).group(1)
            rnd = int(re.search(r"Round (\d+)\.", user).group(1))
            return _TURNS[(side, rnd)]
        if "JUDGE THE QUALITY" in system.upper():
            scores = {}
            for label in ("X", "Y"):
                position = re.search(rf"Position {label}: (.*)", user).group(1)
                side = "A" if position == OPTION_A else "B"
                scores[label] = dict(
                    zip(
                        ("specificity", "rebuttal", "honesty", "relevance"),
                        _QUALITY[side],
                        strict=True,
                    )
                )
            return json.dumps(
                {
                    **scores,
                    "deciding_factor": "Whether your actual runway is long enough that quitting "
                    "now is a calculated risk rather than a hopeful one.",
                    "unasked_question": "How many months can you really live on your savings, and "
                    "have you told anyone that number out loud?",
                }
            )
        raise AssertionError("demo has no script for this prompt")
