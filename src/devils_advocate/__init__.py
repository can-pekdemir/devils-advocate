"""devils-advocate: two agents argue your decision; a judge scores the arguments."""

from .models import Debate, Frame, Result, Scorecard, Turn
from .pipeline import run

__all__ = ["Debate", "Frame", "Result", "Scorecard", "Turn", "run"]
__version__ = "0.1.0"
