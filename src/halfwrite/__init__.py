"""Crash-consistency testing for ordinary Python code."""

from __future__ import annotations

from importlib.metadata import version

from ._errors import (
    CrashSafetyError,
    HalfwriteError,
    InconclusiveError,
    InvalidCheckError,
    StateLimitError,
    UnsupportedOperationError,
    UntrackedIOError,
)
from ._runner import Report, check_crash_safety

__version__ = version("halfwrite")

__all__ = [
    "CrashSafetyError",
    "HalfwriteError",
    "InconclusiveError",
    "InvalidCheckError",
    "Report",
    "StateLimitError",
    "UnsupportedOperationError",
    "UntrackedIOError",
    "__version__",
    "check_crash_safety",
]
