from __future__ import annotations

import json
import re

from devils_advocate.models import Debate, Frame, Turn

OPT_A, OPT_B = "Quit now", "Stay six months"
FRAME = Frame(OPT_A, OPT_B)


class ScriptedLLM:
    """Returns queued replies in order and records every call."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if not self.replies:
            raise AssertionError("LLM called more times than scripted")
        return self.replies.pop(0)


class FakeLLM:
    """Routes by role. The judge reads the position labels, like a real one would have to."""

    def __init__(self, turns=None, quality=None, biased_to_x=False):
        self.turns = turns or {}  # (side, round) -> text
        self.quality = quality or {"A": (3, 3, 3, 3), "B": (4, 4, 4, 4)}
        self.biased_to_x = biased_to_x
        self.judge_prompts: list[str] = []
        self.speakers: list[tuple[str, int]] = []

    def complete(self, system: str, user: str) -> str:
        if "exactly two concrete" in system:
            return json.dumps({"safe": True, "option_a": OPT_A, "option_b": OPT_B})
        if "sharp debater" in system:
            side = re.search(r"You argue for option ([AB])", user).group(1)
            rnd = int(re.search(r"Round (\d+)\.", user).group(1))
            self.speakers.append((side, rnd))
            return self.turns.get(
                (side, rnd), f"Argument {side}{rnd} about distinct things {rnd}{side}"
            )
        if "QUALITY OF ARGUMENTS" in system:
            self.judge_prompts.append(user)
            out = {}
            for label in "XY":
                position = re.search(rf"Position {label}: (.*)", user).group(1)
                side = "A" if position == OPT_A else "B"
                if self.biased_to_x:
                    values = (5, 5, 5, 5) if label == "X" else (1, 1, 1, 1)
                else:
                    values = self.quality[side]
                out[label] = dict(
                    zip(("specificity", "rebuttal", "honesty", "relevance"), values, strict=True)
                )
            return json.dumps(
                {
                    **out,
                    "deciding_factor": "the runway",
                    "unasked_question": "How long can you last?",
                }
            )
        raise AssertionError(f"unexpected prompt: {system[:60]}")


def make_debate(*turns: tuple[str, int, str], reason="rounds_complete") -> Debate:
    return Debate(FRAME, tuple(Turn(s, r, t) for s, r, t in turns), reason)


FULL_DEBATE = make_debate(("A", 1, "a1"), ("B", 1, "b1"), ("A", 2, "a2"), ("B", 2, "b2"))
