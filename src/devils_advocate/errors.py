"""Exception types."""


class DevilsAdvocateError(Exception):
    """Base class for expected failures."""


class LLMFormatError(DevilsAdvocateError):
    """The model replied, but not in the shape we asked for."""


class DeclinedError(DevilsAdvocateError):
    """The decision isn't something to run as a debate. The message is meant for the user."""
