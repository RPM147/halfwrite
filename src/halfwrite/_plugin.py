from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import pytest

from ._runner import Callback, Report, check_crash_safety


class _Fixture(Protocol):
    def __call__(
        self,
        run: Callback,
        check: Callback,
        *,
        setup: Callback | None = None,
        recover: Callback | None = None,
        check_done: Callback | None = None,
        models: Sequence[str] = ("kill", "power"),
        max_states: int = 2000,
    ) -> Report: ...


def _adapt(check: Callback) -> Callback:
    def wrapped(root: Path) -> object:
        __tracebackhide__ = True
        try:
            return check(root)
        except pytest.fail.Exception as exc:
            # pytest outcomes bypass Exception. Only explicit failures are verdicts.
            raise AssertionError(str(exc)) from None

    return wrapped


@pytest.fixture
def crash_safety(tmp_path: Path) -> _Fixture:
    def verify(
        run: Callback,
        check: Callback,
        *,
        setup: Callback | None = None,
        recover: Callback | None = None,
        check_done: Callback | None = None,
        models: Sequence[str] = ("kill", "power"),
        max_states: int = 2000,
    ) -> Report:
        __tracebackhide__ = True
        return check_crash_safety(
            run,
            _adapt(check),
            setup=setup,
            recover=None if recover is None else _adapt(recover),
            check_done=None if check_done is None else _adapt(check_done),
            models=models,
            max_states=max_states,
            workdir=tmp_path,
        )

    return verify
