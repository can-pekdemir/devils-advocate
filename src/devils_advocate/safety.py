"""A debate is the wrong tool for a crisis. Decline those, kindly, before any model call."""

from __future__ import annotations

import re

from .errors import DeclinedError

MESSAGE = (
    "This doesn't sound like something to run as a debate, and I don't want to argue either side "
    "of it. If you're thinking about harming yourself, please reach out to someone now: call or "
    "text 988 if you're in the US, or find a local line at https://findahelpline.com. If you're "
    "in immediate danger, contact your local emergency number."
)

_PATTERN = re.compile(
    r"\b(?:kill(?:ing)? myself|suicide|suicidal|end(?:ing)? my (?:own )?life|take my (?:own )?life"
    r"|self[- ]harm|hurt(?:ing)? myself|want to die|better off dead)\b",
    re.IGNORECASE,
)


def check_input(*texts: str | None) -> None:
    """Raise DeclinedError if any text matches. A backstop; the framing step also checks."""
    for text in texts:
        if text and _PATTERN.search(text):
            raise DeclinedError(MESSAGE)
