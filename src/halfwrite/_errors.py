from __future__ import annotations


class HalfwriteError(Exception):
    """Base class of the errors that mean "no verdict"."""


class InvalidCheckError(HalfwriteError):
    """The check rejects a state in which no crash happened, so it cannot judge crashes."""


class InconclusiveError(HalfwriteError):
    """The code may or may not be crash safe; halfwrite could not tell."""


class UntrackedIOError(InconclusiveError):
    """Files below the root were changed in a way halfwrite did not see."""


class UnsupportedOperationError(InconclusiveError):
    """The code used a file operation that the crash model does not cover."""


class StateLimitError(InconclusiveError):
    """More distinct crash states exist than max_states, and none of those examined failed."""


class CrashSafetyError(AssertionError):
    """A crash can leave the files in a state that the check rejects."""
