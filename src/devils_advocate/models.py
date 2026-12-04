"""Plain data types shared across the package."""

from __future__ import annotations

from dataclasses import dataclass

SIDES = ("A", "B")
CRITERIA = ("specificity", "rebuttal", "honesty", "relevance")


@dataclass(frozen=True)
class Frame:
    option_a: str
    option_b: str

    def option(self, side: str) -> str:
        return self.option_a if side == "A" else self.option_b


@dataclass(frozen=True)
class Turn:
    side: str  # "A" or "B"
    round: int
    text: str


@dataclass(frozen=True)
class Debate:
    frame: Frame
    turns: tuple[Turn, ...]
    stopped_reason: str  # rounds_complete | stalled | exhausted | budget


@dataclass(frozen=True)
class Scorecard:
    scores: dict[str, dict[str, float]]  # side -> criterion -> mean over judge passes
    pass_margins: tuple[float, ...]  # (A total - B total) in each judge pass
    deciding_factor: str
    unasked_question: str

    def total(self, side: str) -> float:
        return sum(self.scores[side].values())

    @property
    def margin(self) -> float:
        return self.total("A") - self.total("B")

    @property
    def close(self) -> bool:
        return abs(self.margin) <= 1.0

    @property
    def unstable(self) -> bool:
        """True if the judge picked opposite winners once the sides were swapped."""
        margins = [m for m in self.pass_margins if abs(m) >= 1.0]
        return any(m > 0 for m in margins) and any(m < 0 for m in margins)


@dataclass(frozen=True)
class Result:
    decision: str
    debate: Debate
    scorecard: Scorecard
