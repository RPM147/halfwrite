from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ._errors import CrashSafetyError, InconclusiveError, InvalidCheckError, StateLimitError
from ._model import CrashState, apply_ops, enumerate_states, validate
from ._ops import Tree
from ._recorder import record
from ._report import describe_error, failure_report

Callback = Callable[[Path], object]


@dataclass(frozen=True)
class Report:
    operations: int
    states: int

    def __str__(self) -> str:
        return f"crash-safe: {self.states} states of {self.operations} operations checked"


def _materialise(parent: Path, tree: Tree) -> Path:
    root = Path(tempfile.mkdtemp(dir=parent, prefix="halfwrite-state-"))
    try:
        for name, data in sorted(tree.items()):
            path = root / name
            if data is None:
                path.mkdir()
            else:
                with path.open("xb") as stream:
                    stream.write(data)
    except BaseException as exc:
        shutil.rmtree(root, ignore_errors=True)
        if isinstance(exc, (OSError, ValueError)):
            raise InconclusiveError(f"could not recreate a crash state: {describe_error(exc)}") from exc
        raise
    return root


def _failure(parent: Path, tree: Tree, callback: Callback, name: str) -> Exception | None:
    __tracebackhide__ = True
    root = _materialise(parent, tree)
    try:
        if callback(root) is False:
            return AssertionError(f"{name} returned False")
    except Exception as exc:
        return exc
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return None


def check_crash_safety(
    run: Callback,
    check: Callback,
    *,
    setup: Callback | None = None,
    check_done: Callback | None = None,
    models: Sequence[str] = ("kill", "power"),
    max_states: int = 2000,
    workdir: Path | None = None,
) -> Report:
    """Record one save, validate the checks, and test every distinct restart tree."""
    __tracebackhide__ = True
    models = tuple(models)
    validate(models, max_states)
    with tempfile.TemporaryDirectory(dir=workdir, prefix="halfwrite-", ignore_cleanup_errors=True) as tmp:
        parent = Path(tmp).resolve()
        root = parent / "work"
        root.mkdir()
        if setup is not None:
            setup(root)
        recording = record(root, run)
        n = len(recording.ops)
        if not n:
            raise InconclusiveError("run changed nothing below root")

        def baseline(callback: Callback, name: str, tree: Tree, label: str) -> None:
            __tracebackhide__ = True
            exc = _failure(parent, tree, callback, name)
            if exc is not None:
                raise InvalidCheckError(
                    f"{name} failed on the {label} state without a crash: {describe_error(exc)}"
                ) from exc

        baseline(check, "check", apply_ops(recording, 0), "initial")
        final = apply_ops(recording, n)
        baseline(check, "check", final, "final")
        if check_done is not None:
            baseline(check_done, "check_done", final, "final")

        enumeration = enumerate_states(
            recording,
            models=models,
            max_states=max_states,
            metadata_durable_at_end=os.name == "nt",
            track_done=check_done is not None,
        )

        def verify(state: CrashState, callback: Callback, name: str) -> None:
            __tracebackhide__ = True
            exc = _failure(parent, state.tree, callback, name)
            if exc is not None:
                # Checks can perform recovery or delete files. Preserve an untouched copy.
                directory = _materialise(parent.parent, state.tree)
                try:
                    message = failure_report(recording, state, directory, exc, name == "check_done")
                except BaseException:
                    shutil.rmtree(directory, ignore_errors=True)
                    raise
                error = CrashSafetyError(message)
                vars(error).update(report=message, state=state, state_dir=directory)
                raise error from exc

        for state in enumeration.states:
            verify(state, check, "check")
        if check_done is not None:
            # Recovery in check may have changed the files, so start fresh.
            witnesses = [s.done_witness for s in enumeration.states if s.done_witness is not None]
            for witness in sorted(witnesses, key=CrashState.rank):
                verify(witness, check_done, "check_done")

        if not enumeration.complete:
            raise StateLimitError(
                f"enumeration incomplete (max_states={max_states}). "
                "Use less data per save in the test or increase max_states."
            )
        return Report(n, len(enumeration.states))
