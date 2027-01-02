from __future__ import annotations

import inspect
import os
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from ._errors import CrashSafetyError, InconclusiveError, InvalidCheckError, StateLimitError
from ._model import CrashState, Enumeration, TreeKey, apply_ops, enumerate_states, kill_sources, validate
from ._ops import HardLinkTo, Recording, SymlinkTo, Tree
from ._recorder import record
from ._recorder_tree import read_symlink
from ._report import Restart, describe_error, failure_report

Callback = Callable[[Path], object]


@dataclass(frozen=True)
class Report:
    operations: int
    states: int
    threads: int = 1
    recovery_states: int = 0

    def __str__(self) -> str:
        message = f"crash-safe: {self.states} states of {self.operations} operations checked"
        if self.recovery_states:
            message += f", and {self.recovery_states} more after a second crash during recovery"
        if self.threads > 1:
            message += f" (observed order of {self.threads} threads)"
        return message


def _materialise(parent: Path, tree: Tree) -> Path:
    root = Path(tempfile.mkdtemp(dir=parent, prefix="halfwrite-state-"))
    try:
        for name, data in sorted(tree.items()):
            path = root / name
            if data is None:
                path.mkdir()
            elif isinstance(data, HardLinkTo):
                os.link(root / data.path, path)
            elif isinstance(data, SymlinkTo):
                os.symlink(data.target, path, target_is_directory=data.is_dir)
                # Windows can infer directory type from an already existing target.
                if read_symlink(path, path.lstat()) != data:
                    raise OSError(f"symlink target or directory flag changed for {name}")
            else:
                with path.open("xb") as stream:
                    stream.write(data)
    except BaseException as exc:
        shutil.rmtree(root, ignore_errors=True)
        if isinstance(exc, (OSError, ValueError, NotImplementedError)):
            raise InconclusiveError(f"could not recreate a crash state: {describe_error(exc)}") from exc
        raise
    return root


def _deferred(result: object) -> bool:
    return inspect.isawaitable(result) or inspect.isgenerator(result) or inspect.isasyncgen(result)


def _require_sync(result: object, name: str) -> None:
    __tracebackhide__ = True
    if not _deferred(result):
        return
    error = InconclusiveError(
        f"{name} returned an awaitable or generator; its body did not run to completion. "
        "Use asyncio.run(...) inside a normal function or consume the generator there."
    )
    if inspect.iscoroutine(result) or inspect.isgenerator(result):
        try:
            result.close()
        except Exception as exc:
            raise error from exc
    raise error


def _capture(root: Path, callback: Callback, name: str) -> Recording:
    __tracebackhide__ = True
    deferred: object = None
    failure: Exception | None = None

    def capture(path: Path) -> None:
        __tracebackhide__ = True
        nonlocal deferred, failure
        try:
            result = callback(path)
        except Exception as exc:
            if name == "run":
                raise
            # Let the recorder check for unsupported operations even on failure.
            failure = exc
        else:
            if _deferred(result):
                deferred = result

    try:
        recording = record(root, capture)
    except Exception as exc:
        if name == "run" or isinstance(exc, InconclusiveError):
            raise
        raise InconclusiveError(f"could not record recover: {describe_error(exc)}") from exc
    finally:
        # Closing a suspended generator can itself execute user code.
        _require_sync(deferred, name)
    if failure is not None:
        raise failure
    return recording


@dataclass(frozen=True)
class _Failure:
    name: str
    error: Exception


def _judge(
    parent: Path, tree: Tree, recover: Callback | None, callback: Callback, name: str
) -> Recording | _Failure | None:
    __tracebackhide__ = True
    root = _materialise(parent, tree)
    phase = name
    recovery = None
    try:
        if recover is not None:
            phase = "recover"
            recovery = _capture(root, recover, phase)
            if apply_ops(recovery, 0) != tree:
                raise InconclusiveError("recover started on a different tree from the crash state")
            phase = name
        result = callback(root)
        _require_sync(result, name)
        cls = type(result)
        numpy_bool = cls.__module__ == "numpy" and cls.__name__ in ("bool_", "bool")
        if result is False or (numpy_bool and not result):
            return _Failure(name, AssertionError(f"{name} returned False"))
        return recovery
    except InconclusiveError:
        raise
    except Exception as exc:
        return _Failure(phase, exc)
    finally:
        shutil.rmtree(root, ignore_errors=True)


@dataclass
class _Checks:
    parent: Path
    check: Callback
    check_done: Callback | None
    recover: Callback | None
    max_states: int
    threads: int
    seen: set[TreeKey] = field(default_factory=set)
    done: set[TreeKey] = field(default_factory=set)
    recoveries: dict[TreeKey, Recording] = field(default_factory=dict)

    def baseline(self, callback: Callback, name: str, tree: Tree, label: str) -> None:
        __tracebackhide__ = True
        result = _judge(self.parent, tree, self.recover, callback, name)
        if isinstance(result, _Failure):
            raise InvalidCheckError(
                f"{result.name} failed on the {label} state without a crash: {describe_error(result.error)}"
            ) from result.error
        if result is not None:
            self.threads = max(self.threads, result.threads)

    def verify(
        self, recording: Recording, state: CrashState, callback: Callback, name: str, restart: Restart | None
    ) -> None:
        __tracebackhide__ = True
        result = _judge(self.parent, state.tree, self.recover, callback, name)
        if isinstance(result, _Failure):
            directory = _materialise(self.parent.parent, state.tree)
            try:
                message = failure_report(
                    recording,
                    state,
                    directory,
                    result.error,
                    name == "check_done",
                    recovered=self.recover is not None,
                    recover_failed=result.name == "recover",
                    restart=restart,
                )
            except BaseException:
                shutil.rmtree(directory, ignore_errors=True)
                raise
            error = CrashSafetyError(message)
            vars(error).update(report=message, state=state, state_dir=directory)
            raise error from result.error
        if result is not None:
            self.threads = max(self.threads, result.threads)
            if restart is None and name == "check":
                self.recoveries[frozenset(state.tree.items())] = result

    def batch(self, recording: Recording, enumeration: Enumeration, restart: Restart | None = None) -> None:
        __tracebackhide__ = True
        witnesses: list[CrashState] = []
        complete = enumeration.complete
        for state in enumeration.states:
            key = frozenset(state.tree.items())
            if key not in self.seen:
                if len(self.seen) >= self.max_states:
                    complete = False
                    break
                self.verify(recording, state, self.check, "check", restart)
                self.seen.add(key)
            if state.done_witness is not None and key not in self.done:
                witnesses.append(state.done_witness)
        if self.check_done is not None:
            if complete:
                witnesses.sort(key=CrashState.rank)
            for witness in witnesses:
                self.verify(recording, witness, self.check_done, "check_done", restart)
                self.done.add(frozenset(witness.tree.items()))
        if not complete:
            raise StateLimitError(
                f"enumeration incomplete (max_states={self.max_states}). "
                "Use less data per save in the test or increase max_states."
            )

    def second_crashes(self, run: Recording, states: list[CrashState], models: Sequence[str]) -> None:
        __tracebackhide__ = True

        # With no recovery operations every second outcome (including done)
        # was already covered at the corresponding first crash point.
        if not any(rec.ops for rec in self.recoveries.values()):
            return

        def visit(source: CrashState, recording: Recording, first: int) -> None:
            __tracebackhide__ = True
            enumeration = enumerate_states(
                recording,
                models=models,
                max_states=self.max_states,
                metadata_durable_at_end=os.name == "nt",
                first=first,
                done_from=first if source.done and self.check_done is not None else None,
            )
            self.batch(recording, enumeration, Restart(run, source))

        if "power" in models:
            # Every lossless kill witness is also a possible fully durable power outcome.
            for state in states:
                visit(replace(state, model="power"), self.recoveries[frozenset(state.tree.items())], 0)
        if "kill" in models:
            for prefix, joined in kill_sources(run, self.recoveries):
                visit(prefix, joined, prefix.crash_after)


def check_crash_safety(
    run: Callback,
    check: Callback,
    *,
    setup: Callback | None = None,
    recover: Callback | None = None,
    check_done: Callback | None = None,
    models: Sequence[str] = ("kill", "power"),
    max_states: int = 2000,
    workdir: Path | None = None,
) -> Report:
    """Test every distinct restart tree for one observed save.

    If supplied, recover runs before each check and is itself tested for a
    second crash. Join workers or shut down executors inside run and recover.
    Only the observed order of operations is checked. Other thread interleavings
    are not explored.
    """
    __tracebackhide__ = True
    models = tuple(models)
    validate(models, max_states)
    with tempfile.TemporaryDirectory(dir=workdir, prefix="halfwrite-", ignore_cleanup_errors=True) as tmp:
        parent = Path(tmp).resolve()
        root = parent / "work"
        root.mkdir()
        if setup is not None:
            _require_sync(setup(root), "setup")
        recording = _capture(root, run, "run")
        n = len(recording.ops)
        if not n:
            raise InconclusiveError("run changed nothing below root")

        checks = _Checks(parent, check, check_done, recover, max_states, recording.threads)
        checks.baseline(check, "check", apply_ops(recording, 0), "initial")
        final = apply_ops(recording, n)
        checks.baseline(check, "check", final, "final")
        if check_done is not None:
            checks.baseline(check_done, "check_done", final, "final")

        enumeration = enumerate_states(
            recording,
            models=models,
            max_states=max_states,
            metadata_durable_at_end=os.name == "nt",
            done_from=n if check_done is not None else None,
        )
        checks.batch(recording, enumeration)
        count = len(enumeration.states)
        if recover is not None:
            checks.second_crashes(recording, enumeration.states, models)
        return Report(n, count, checks.threads, len(checks.seen) - count)
