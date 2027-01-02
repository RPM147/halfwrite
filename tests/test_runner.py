from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
import threading
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import pytest

from halfwrite import (
    CrashSafetyError,
    InconclusiveError,
    InvalidCheckError,
    Report,
    StateLimitError,
    UnsupportedOperationError,
    UntrackedIOError,
    _runner,
    check_crash_safety,
)
from halfwrite.__main__ import main
from halfwrite._model import CrashState
from halfwrite._ops import HardLinkTo, Link, Recording, Rename, SymlinkTo, Truncate, Write
from halfwrite._report import failure_report

SAVE = Recording(
    {1: b"old"},
    {0: {"f": 1}},
    (Truncate(1, 0, "f"), Write(1, 0, b"new", "f")),
)
SPLIT_SAVE = Recording(
    {1: b"old"},
    {0: {"f": 1}},
    (Truncate(1, 0, "f"), Write(1, 0, b"ab", "f"), Write(1, 2, b"cd", "f")),
)


def _stub(monkeypatch: pytest.MonkeyPatch, rec: Recording = SAVE) -> None:
    def capture(root: Path, run: _runner.Callback) -> Recording:
        assert root.is_absolute() and root.name == "work"
        run(root)
        return rec

    monkeypatch.setattr(_runner, "record", capture)


def _pass(root: Path) -> None:
    assert root == root.resolve() and root.is_dir()


def _read(root: Path) -> bytes:
    return (root / "f").read_bytes()


def test_isolated_checks_order_and_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch)
    calls: list[tuple[str, bytes]] = []
    roots: list[Path] = []

    def setup(root: Path) -> None:
        assert root.is_relative_to(tmp_path)
        (root / "f").write_bytes(b"old")

    def run(root: Path) -> None:
        calls.append(("run", _read(root)))

    def check(root: Path) -> int:
        roots.append(root)
        calls.append(("check", _read(root)))
        (root / "f").unlink()
        return 0

    def done(root: Path) -> None:
        roots.append(root)
        calls.append(("done", _read(root)))

    report = check_crash_safety(run, check, setup=setup, check_done=done, models=("kill",), workdir=tmp_path)
    assert calls == [
        ("run", b"old"),
        ("check", b"old"),
        ("check", b"new"),
        ("done", b"new"),
        ("check", b"old"),
        ("check", b""),
        ("check", b"new"),
        ("done", b"new"),
    ]
    assert len(set(roots)) == len(roots)
    assert report == Report(2, 3)
    assert str(report) == "crash-safe: 3 states of 2 operations checked"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("label", ["initial", "final", "check_done"])
def test_invalid_check(label: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch)

    def check(root: Path) -> bool:
        if label == "initial":
            raise LookupError("missing")
        return label != "final" or _read(root) != b"new"

    with pytest.raises(InvalidCheckError, match=label) as caught:
        check_crash_safety(_pass, check, check_done=lambda root: False, workdir=tmp_path)
    assert isinstance(caught.value.__cause__, LookupError if label == "initial" else AssertionError)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("models,limit", [((), 2), (("kill", "oops"), 1), (("power",), 0)])
def test_validate_before_user_code(tmp_path: Path, models: tuple[str, ...], limit: int) -> None:
    with pytest.raises(ValueError):
        check_crash_safety(
            lambda root: pytest.fail(),
            _pass,
            setup=lambda root: pytest.fail(),
            models=models,
            max_states=limit,
            workdir=tmp_path,
        )
    assert not list(tmp_path.iterdir())


def test_zero_operations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch, Recording({}, {0: {}}, ()))
    with pytest.raises(InconclusiveError, match="run changed nothing below root"):
        check_crash_safety(_pass, _pass, workdir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["setup", "run", "recover", "check", "check_done"])
def test_async_callback(tmp_path: Path, name: str) -> None:
    async def body(root: Path) -> None:
        pytest.fail("must not run")

    callbacks = {"run": lambda root: (root / "f").touch(), "check": _pass}
    callbacks[name] = partial(body)
    with pytest.raises(InconclusiveError, match=rf"{name}.*body.*asyncio.run"):
        check_crash_safety(**callbacks, workdir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_run_generator_closed_after_recording(tmp_path: Path) -> None:
    original = os.write
    closed: list[bool] = []

    def generate() -> Iterator[int]:
        try:
            yield 1
        finally:
            closed.append(os.write is original)

    result = generate()

    def run(root: Path) -> Iterator[int]:
        (root / "f").touch()
        next(result)
        return result

    with pytest.raises(InconclusiveError, match="run.*body"):
        check_crash_safety(run, _pass, workdir=tmp_path)
    assert closed == [True]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_generator_only_on_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asynchronous: bool) -> None:
    _stub(monkeypatch)

    def generate() -> Iterator[int]:
        yield 1

    async def stream() -> AsyncIterator[int]:
        yield 1

    def check(root: Path) -> object:
        if _read(root):
            return None
        return stream() if asynchronous else generate()

    with pytest.raises(InconclusiveError, match="check.*body.*asyncio.run"):
        check_crash_safety(_pass, check, workdir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("task", [False, True])
def test_pending_future_is_left_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: bool) -> None:
    _stub(monkeypatch)
    with asyncio.Runner() as runner:
        loop = runner.get_loop()
        future = loop.create_task(asyncio.sleep(0)) if task else loop.create_future()
        with pytest.raises(InconclusiveError, match="check_done"):
            check_crash_safety(_pass, _pass, check_done=lambda root: future, workdir=tmp_path)
        assert not future.done()
        if task:
            loop.run_until_complete(future)


@pytest.mark.parametrize("name", ["bool_", "bool"])
def test_numpy_boolean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    _stub(monkeypatch)
    scalar = type(name, (int,), {"__module__": "numpy"})
    with pytest.raises(CrashSafetyError, match="check returned False"):
        check_crash_safety(_pass, lambda root: scalar(bool(_read(root))), workdir=tmp_path)


@pytest.mark.parametrize("value", [{}, "", 0, None])
def test_falsy_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: object) -> None:
    _stub(monkeypatch)
    check_crash_safety(_pass, lambda root: value, workdir=tmp_path)


def test_failure_keeps_pristine_state_even_when_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub(monkeypatch)

    def check(root: Path) -> None:
        if not _read(root):
            (root / "f").write_bytes(b"fixed")
            (root / "other").mkdir()
            raise ValueError("bad \u00e9\nmessage")

    with pytest.raises(CrashSafetyError) as caught:
        check_crash_safety(_pass, check, max_states=2, workdir=tmp_path)
    error = caught.value
    assert isinstance(error.__cause__, ValueError)
    assert vars(error)["report"] == str(error) and str(error).isascii()
    assert "not executed" in str(error) and "os.replace" in str(error)
    assert vars(error)["state"] == CrashState("kill", 1, False, {"f": b""}, {})
    kept = vars(error)["state_dir"]
    assert list(tmp_path.iterdir()) == [kept]
    assert list(kept.iterdir()) == [kept / "f"] and _read(kept) == b""


def test_state_limit_never_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch)
    with pytest.raises(StateLimitError, match="less data.*max_states"):
        check_crash_safety(_pass, _pass, max_states=1, workdir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_many_blocks_lost_before_limit(tmp_path: Path) -> None:
    def save(root: Path) -> None:
        with (root / "tmp").open("wb", buffering=0) as stream:
            for _ in range(32):
                stream.write(b"payload")
        os.replace(root / "tmp", root / "f")

    with pytest.raises(CrashSafetyError) as caught:
        check_crash_safety(
            save,
            lambda root: bool(_read(root)),
            setup=lambda root: (root / "f").write_bytes(b"old"),
            max_states=75,
            workdir=tmp_path,
        )
    state = vars(caught.value)["state"]
    assert state.tree == {"f": b""} and state.crash_after == 34
    assert state.lost == dict.fromkeys(range(2, 34), "lost")


def test_disk_failure_is_inconclusive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch)

    def full(path: Path, mode: str) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", full)
        with pytest.raises(InconclusiveError, match="disk full"):
            check_crash_safety(_pass, _pass, workdir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_deferred_cleanup_retries_locked_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch)
    original = shutil.rmtree
    deferred: list[Path] = []

    def remove(path: Path, **kwargs: object) -> None:
        if kwargs.get("ignore_errors") and not deferred:
            deferred.append(path)
        else:
            original(path)

    monkeypatch.setattr(shutil, "rmtree", remove)
    assert check_crash_safety(_pass, _pass, workdir=tmp_path).states > 0
    assert deferred and not list(tmp_path.iterdir())


def test_done_failure_and_false_return(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch)
    with pytest.raises(CrashSafetyError, match="check_done returned False") as caught:
        check_crash_safety(_pass, _pass, check_done=lambda root: _read(root) == b"new", workdir=tmp_path)
    state = vars(caught.value)["state"]
    assert state.done and state.model == "power" and state.crash_after == 2
    assert "hint:" not in str(caught.value)


def test_check_with_done_reports_kill_and_keeps_truncate_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub(monkeypatch, SPLIT_SAVE)
    with pytest.raises(CrashSafetyError, match="process kill after step 1 of 3") as caught:
        check_crash_safety(_pass, lambda root: bool(_read(root)), check_done=_pass, workdir=tmp_path)
    state = vars(caught.value)["state"]
    assert state.lost == {} and state.done
    assert "os.replace" in str(caught.value)


def test_later_check_failure_wins_before_any_done_crash_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub(monkeypatch, SPLIT_SAVE)
    done_calls: list[bytes] = []

    def done(root: Path) -> bool:
        done_calls.append(_read(root))
        return _read(root) == b"abcd"

    with pytest.raises(CrashSafetyError, match="check returned False") as caught:
        check_crash_safety(_pass, lambda root: _read(root) != b"a", check_done=done, workdir=tmp_path)
    assert done_calls == [b"abcd"]  # Only the no-crash baseline.
    assert vars(caught.value)["state"].tree == {"f": b"a"}


def test_done_failure_uses_fewest_post_return_losses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch, SPLIT_SAVE)

    def check(root: Path) -> None:
        (root / "f").unlink()

    with pytest.raises(CrashSafetyError, match="power loss after step 3 of 3") as caught:
        check_crash_safety(
            _pass, check, check_done=lambda root: _read(root) not in (b"", b"ab"), workdir=tmp_path
        )
    assert vars(caught.value)["state"] == CrashState("power", 3, True, {"f": b"ab"}, {3: "lost"})
    assert _read(vars(caught.value)["state_dir"]) == b"ab"


def test_rename_hint_and_kept_tree_use_destination_spelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = Recording(
        {1: b"old", 2: b""},
        {0: {"Config": 1, "temp": 2}},
        (Write(2, 0, b"new", "temp"), Rename(0, "temp", 0, "config", replaced="Config")),
    )
    _stub(monkeypatch, rec)

    def check(root: Path) -> bool:
        return all(p.read_bytes() for p in root.iterdir() if p.name == "config")

    with pytest.raises(CrashSafetyError, match="hint: sync temp") as caught:
        check_crash_safety(_pass, check, workdir=tmp_path)
    assert [p.name for p in vars(caught.value)["state_dir"].iterdir()] == ["config"]


def test_platform_done_metadata_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch, Recording({}, {0: {}}, (Link(0, "f", 1, False),)))

    def verify() -> Report:
        return check_crash_safety(
            _pass, _pass, check_done=lambda root: (root / "f").exists(), workdir=tmp_path
        )

    if os.name == "nt":
        assert verify().states == 2
    else:
        with pytest.raises(CrashSafetyError, match="sync the directory"):
            verify()


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_interrupt_during_crash_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    _stub(monkeypatch)

    def interrupt(root: Path) -> None:
        if not _read(root):
            raise error()

    with pytest.raises(error):
        check_crash_safety(_pass, interrupt, workdir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("phase", ["setup", "record", "run"])
def test_propagate_user_and_recorder_exceptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    def fail(root: Path) -> None:
        raise RuntimeError("user error")

    def failed_capture(root: Path, run: _runner.Callback) -> Recording:
        raise UntrackedIOError("record failed")

    if phase == "record":
        monkeypatch.setattr(_runner, "record", failed_capture)
    else:
        _stub(monkeypatch)
    with pytest.raises(UntrackedIOError if phase == "record" else RuntimeError):
        check_crash_safety(fail, _pass, setup=fail if phase == "setup" else None, workdir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_long_trace_and_directory_hint(tmp_path: Path) -> None:
    rec = Recording({}, {0: {}}, (Link(0, "f", 1, False),) + (Write(1, 0, b"x", "f"),) * 50)
    state = CrashState("power", 51, True, {}, {1: "lost"})
    report = failure_report(rec, state, tmp_path, AssertionError("missing"), True)
    assert ("sync the directory" in report) == (os.name != "nt") and "..." in report
    assert "create" in report and "51  write" in report and len(report.splitlines()) < 25


def test_real_recording_demo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    assert main() == 0
    text = capsys.readouterr().out
    assert text.isascii()
    assert "a power loss" in text and "config.json  0 bytes (before: 14 bytes)" in text
    assert "hint: sync config.json.tmp" in text and "crash-safe:" in text
    assert not list(tmp_path.iterdir())


def test_real_nested_tree(tmp_path: Path) -> None:
    def save(root: Path) -> None:
        (root / "sub").mkdir()
        (root / "sub" / "file").write_bytes(b"OK")

    def check(root: Path) -> None:
        file = root / "sub" / "file"
        if file.exists():
            assert file.parent.is_dir()
            assert file.read_bytes() in (b"", b"OK")

    report = check_crash_safety(save, check, models=("kill",), workdir=tmp_path)
    assert report.states == 4
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("method", ["async", "pool", "thread"])
@pytest.mark.parametrize("broken", [True, False])
def test_worker_verdict(tmp_path: Path, method: str, broken: bool) -> None:
    def save(root: Path) -> None:
        target = root / "f"
        path = target if broken else root / "temp"
        with path.open("wb") as stream:
            stream.write(b"new")
            stream.flush()
            os.fsync(stream.fileno())
        if not broken:
            path.replace(target)

    def run(root: Path) -> None:
        (root / "marker").touch()
        if method == "async":
            asyncio.run(asyncio.wait_for(asyncio.to_thread(save, root), 3))
        elif method == "pool":
            pool = ThreadPoolExecutor(1)
            try:
                pool.submit(save, root).result(3)
            finally:
                pool.shutdown(wait=False)
        else:
            done: Future[None] = Future()

            def worker() -> None:
                try:
                    done.set_result(save(root))
                except BaseException as exc:
                    done.set_exception(exc)

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            thread.join(3)
            assert not thread.is_alive()
            done.result(0)

    def check(root: Path) -> bool:
        return _read(root) in (b"old", b"new")

    def setup(root: Path) -> None:
        (root / "f").write_bytes(b"old")

    if broken:
        with pytest.raises(CrashSafetyError) as caught:
            check_crash_safety(run, check, setup=setup, workdir=tmp_path)
        assert "operations of 2 threads, in the observed order" in str(caught.value).splitlines()
    else:
        report = check_crash_safety(run, check, setup=setup, workdir=tmp_path)
        assert report.threads == 2
        assert str(report).endswith(" (observed order of 2 threads)")


def _sync(path: Path) -> None:
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())


def _sync_dir(path: Path) -> None:
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _old(root: Path) -> None:
    (root / "data").write_bytes(b"old")


def _valid(root: Path) -> bool:
    return (root / "data").read_bytes() in (b"old", b"new")


def _new(root: Path) -> bool:
    return (root / "data").read_bytes() == b"new"


def test_kill_then_power_loses_run_data_after_recovery_rename(tmp_path: Path) -> None:
    def save(root: Path) -> None:
        temp = root / "tmp"
        temp.write_bytes(b"hello")
        _sync(temp)
        temp.replace(root / "data")

    def repair(root: Path, *, sync: bool = False) -> None:
        temp = root / "tmp"
        if temp.exists() and temp.read_bytes() == b"hello":
            if sync:
                _sync(temp)
            temp.replace(root / "data")

    def check(root: Path) -> bool:
        return (root / "data").read_bytes() in (b"old", b"hello")

    for models in (("kill",), ("power",)):
        check_crash_safety(save, check, setup=_old, recover=repair, models=models, workdir=tmp_path)
    with pytest.raises(CrashSafetyError) as caught:
        check_crash_safety(save, check, setup=_old, recover=repair, workdir=tmp_path)
    error = caught.value
    assert error.state == CrashState("power", 3, False, {"data": b""}, {2: "lost"})
    assert error.report == str(error)
    assert error.report.startswith("a power loss during recovery breaks the check\n")
    assert "2  write   tmp  5 bytes at 0" in error.report and "LOST: not synced" in error.report
    assert (
        ">>> process kill after step 2 of 4\nrecover starts\n   3  rename  tmp -> data\n >>> power loss"
        in (error.report)
    )
    assert "files after the second restart:" in error.report
    assert "check failed after recover: AssertionError: check returned False" in error.report
    assert "hint: sync tmp (flush, then os.fsync) before renaming it" in error.report
    assert "not executed" not in error.report
    check_crash_safety(save, check, setup=_old, recover=partial(repair, sync=True), workdir=tmp_path)


def _publish(root: Path) -> None:
    tmp = root / "tmp"
    tmp.write_bytes(b"new")
    _sync(tmp)
    tmp.replace(root / "wal")
    _sync_dir(root)


def _redo(root: Path, *, sync: bool = True) -> None:
    wal = root / "wal"
    if wal.exists():
        data = root / "staged"
        data.write_bytes(wal.read_bytes())
        if sync:
            _sync(data)
        data.replace(root / "data")
        wal.unlink()


def test_redo_journal_and_early_unlink(tmp_path: Path) -> None:
    def save(root: Path) -> None:
        _publish(root)
        _redo(root)

    result = check_crash_safety(save, _valid, setup=_old, recover=_redo, check_done=_new, workdir=tmp_path)
    assert result.recovery_states > 0
    with pytest.raises(CrashSafetyError, match="power loss during recovery") as caught:
        check_crash_safety(
            save, _valid, setup=_old, recover=partial(_redo, sync=False), check_done=_new, workdir=tmp_path
        )
    assert "wal" not in caught.value.state.tree
    assert caught.value.state.tree["data"] not in (b"old", b"new")


def test_non_idempotent_append_fails_only_after_restart(tmp_path: Path) -> None:
    def append(root: Path) -> None:
        wal = root / "wal"
        if wal.exists():
            with (root / "data").open("ab") as stream:
                stream.write(wal.read_bytes())
            wal.unlink()

    def check(root: Path) -> bool:
        return (root / "data").read_bytes() in (b"old", b"oldnew")

    with pytest.raises(CrashSafetyError, match="process kill during recovery") as caught:
        check_crash_safety(_publish, check, setup=_old, recover=append, models=("kill",), workdir=tmp_path)
    assert caught.value.state.tree == {"data": b"oldnew", "wal": b"new"}
    assert "unlink  wal  (not executed)" in caught.value.report


def test_check_done_on_tree_already_seen_without_done(tmp_path: Path) -> None:
    def save(root: Path) -> None:
        (root / "wal").write_bytes(b"new")
        _sync(root / "wal")
        _sync_dir(root)

    def recover(root: Path) -> None:
        wal = root / "wal"
        if wal.exists():
            data = wal.read_bytes()
            wal.unlink()
            (root / "data").write_bytes(data)

    with pytest.raises(CrashSafetyError, match="during recovery breaks the check_done") as caught:
        check_crash_safety(
            save, _pass, setup=_old, recover=recover, check_done=_new, models=("kill",), workdir=tmp_path
        )
    assert caught.value.state.tree == {"data": b"old"}
    assert caught.value.state.done
    assert "check_done failed after recover" in caught.value.report
    assert (caught.value.state_dir / "data").read_bytes() == b"old"


@pytest.mark.parametrize("models", [("power",), ("kill", "power")])
def test_lossless_power_base_is_durable(tmp_path: Path, models: tuple[str, ...]) -> None:
    def append(root: Path, data: bytes) -> None:
        with (root / "f").open("ab") as stream:
            stream.write(data)

    def recover(root: Path) -> None:
        if _read(root) == b"A\n":
            append(root, b"B\n")

    with pytest.raises(CrashSafetyError, match="power loss during recovery") as caught:
        check_crash_safety(
            partial(append, data=b"A\n"),
            lambda root: _read(root) != b"A\n\0\0",
            setup=lambda root: (root / "f").touch(),
            recover=recover,
            models=models,
            workdir=tmp_path,
        )
    assert caught.value.report.count(">>> power loss") == 2
    assert "   2  write   f  2 bytes at 2" in caught.value.report
    assert "LOST: size only" in caught.value.report
    assert _read(caught.value.state_dir) == b"A\n\0\0"


def test_equal_kill_trees_keep_different_pending_writes(tmp_path: Path) -> None:
    def save(root: Path) -> None:
        with (root / "f").open("wb", buffering=0) as stream:
            stream.write(b"A")
            stream.truncate(0)

    def recover(root: Path) -> None:
        if not _read(root):
            (root / "marker").touch()

    def check(root: Path) -> bool:
        return not (_read(root) == b"A" and (root / "marker").exists())

    with pytest.raises(CrashSafetyError, match="during recovery") as caught:
        check_crash_safety(
            save, check, setup=lambda root: (root / "f").touch(), recover=recover, workdir=tmp_path
        )
    assert ">>> process kill after step" in caught.value.report
    assert caught.value.state.tree == {"f": b"A", "marker": b""}


def test_power_timeline_uses_done_witness(tmp_path: Path) -> None:
    def save(root: Path) -> None:
        (root / "f").write_bytes(b"x")
        _sync(root / "f")

    def repair(root: Path) -> None:
        if (root / "marker").exists() and (root / "f").exists():
            (root / "failed").touch()
        (root / "marker").touch()
        (root / "f").unlink(missing_ok=True)

    def done(root: Path) -> bool:
        return not (root / "failed").exists()

    with pytest.raises(CrashSafetyError, match="during recovery breaks the check_done") as caught:
        check_crash_safety(save, _pass, recover=repair, check_done=done, workdir=tmp_path)
    report = caught.value.report
    assert "   3  fsync   f\n >>> power loss\nrecover starts\n   4  create  marker" in report
    assert "   5  unlink  f  (not executed)" in report
    assert caught.value.state.tree == {"f": b"x", "marker": b""}


def test_lost_run_write_in_power_timeline(tmp_path: Path) -> None:
    def recover(root: Path) -> None:
        if (root / "f").exists() and _read(root) == b"a":
            if (root / "started").exists():
                raise ValueError("torn twice")
            (root / "started").touch()

    with pytest.raises(CrashSafetyError, match="power loss during recovery breaks recover") as caught:
        check_crash_safety(
            lambda root: (root / "f").write_bytes(b"ab"),
            _pass,
            recover=recover,
            models=("power",),
            workdir=tmp_path,
        )
    assert "LOST: torn at 1 of 2 bytes\n >>> power loss\nrecover starts\n   3  create" in caught.value.report
    assert caught.value.state.crash_after == 1 and caught.value.state.lost == {}


@pytest.mark.parametrize("phase", ["recover", "check"])
def test_failure_on_first_crash_after_mutation(tmp_path: Path, phase: str) -> None:
    def repair(root: Path) -> None:
        if (root / "f").exists() and not _read(root):
            (root / "f").write_bytes(b"bad")
            if phase == "recover":
                raise ValueError("incomplete")

    with pytest.raises(CrashSafetyError) as caught:
        check_crash_safety(
            lambda root: (root / "f").write_bytes(b"ok"),
            lambda root: not (root / "f").exists() or _read(root) == b"ok",
            recover=repair,
            workdir=tmp_path,
        )
    assert _read(caught.value.state_dir) == b""
    assert "files after the restart:" in caught.value.report
    if phase == "recover":
        assert "after step 1 of 2 breaks recover" in caught.value.report
        assert "recover failed: ValueError: incomplete" in caught.value.report
    else:
        assert "after step 1 of 2 breaks the check" in caught.value.report
        assert "check failed after recover: AssertionError" in caught.value.report


@pytest.mark.parametrize("unsupported", [False, True])
def test_second_recovery_exception_and_unsupported_io(tmp_path: Path, unsupported: bool) -> None:
    def repair(root: Path) -> None:
        if (root / "marker").exists():
            (root / "marker").unlink()
            if unsupported:
                sys.audit("os.system", "unused")
            raise LookupError("restarted twice")
        (root / "marker").touch()

    with pytest.raises(UnsupportedOperationError if unsupported else CrashSafetyError) as caught:
        check_crash_safety(lambda root: (root / "f").touch(), _pass, recover=repair, workdir=tmp_path)
    if unsupported:
        assert "os.system" in str(caught.value)
    else:
        assert "during recovery breaks recover" in caught.value.report
        assert "recover failed: LookupError: restarted twice" in caught.value.report
        assert (caught.value.state_dir / "marker").exists()


@pytest.mark.parametrize("label", ["initial", "final", "check", "check_done"])
def test_recovered_baselines(tmp_path: Path, label: str) -> None:
    def repair(root: Path) -> None:
        if label == ("final" if (root / "f").exists() else "initial"):
            raise RuntimeError("broken baseline")
        (root / "ready").touch()

    with pytest.raises(InvalidCheckError, match=label):
        check_crash_safety(
            lambda root: (root / "f").touch(),
            lambda root: label != "check" or not (root / "ready").exists(),
            recover=repair,
            check_done=lambda root: label != "check_done" or not (root / "ready").exists(),
            workdir=tmp_path,
        )


def test_fresh_recoveries_and_independent_deduplication(tmp_path: Path) -> None:
    calls: list[tuple[str, bool, bool]] = []
    roots: set[Path] = set()

    def repair(root: Path) -> bool:
        assert root not in roots
        roots.add(root)
        calls.append(("recover", (root / "f").exists(), (root / "ready").exists()))
        (root / "ready").touch()
        return False

    def check(root: Path) -> None:
        assert root in roots
        (root / "ready").unlink()
        (root / "f").unlink(missing_ok=True)

    def done(root: Path) -> None:
        assert root in roots and (root / "ready").exists() and (root / "f").exists()

    report = check_crash_safety(
        lambda root: (root / "f").touch(),
        check,
        recover=repair,
        check_done=done,
        models=("kill",),
        workdir=tmp_path,
        max_states=4,
    )
    assert report == Report(1, 2, 1, 2)
    assert str(report) == (
        "crash-safe: 2 states of 1 operations checked, and 2 more after a second crash during recovery"
    )
    assert calls == [
        ("recover", False, False),
        ("recover", True, False),
        ("recover", True, False),
        ("recover", False, False),
        ("recover", True, False),
        ("recover", True, False),
        ("recover", False, True),
        ("recover", True, True),
        ("recover", True, True),
    ]


@pytest.mark.parametrize("fail", [False, True])
def test_total_limit_during_second_crashes(tmp_path: Path, fail: bool) -> None:
    seen = []

    def repair(root: Path) -> None:
        if (root / "marker").exists():
            seen.append((root / "f").exists())
            if fail:
                raise RuntimeError("found within limit")
        (root / "marker").touch()

    with pytest.raises(CrashSafetyError if fail else StateLimitError):
        check_crash_safety(
            lambda root: (root / "f").touch(),
            _pass,
            recover=repair,
            max_states=3,
            models=("kill",),
            workdir=tmp_path,
        )
    assert seen == [False]


def test_incomplete_recovery_enumeration_never_passes(tmp_path: Path) -> None:
    def repair(root: Path) -> None:
        with (root / "f").open("r+b", buffering=0) as stream:
            for _ in range(50):
                stream.write(b"x")
                stream.seek(0)

    with pytest.raises(StateLimitError):
        check_crash_safety(
            lambda root: _sync(root / "f"),
            _pass,
            setup=lambda root: (root / "f").write_bytes(b"x"),
            recover=repair,
            max_states=1,
            models=("kill",),
            workdir=tmp_path,
        )


def test_random_names_and_nested_recovery(tmp_path: Path) -> None:
    def save(root: Path) -> None:
        (root / "deleted").touch()
        (root / "deleted").unlink()
        (root / "dir").mkdir()
        (root / "dir" / "f").write_bytes(b"value")

    def repair(root: Path) -> None:
        target = root / "dir" / "f"
        if not target.exists() or target.read_bytes() != b"value":
            return
        sub = target.parent / "nested"
        sub.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=sub, delete=False) as stream:
            stream.write(target.read_bytes())
        Path(stream.name).replace(sub / "copy")
        _sync(target)
        target.replace(sub / "moved")

    def check(root: Path) -> None:
        sub = root / "dir" / "nested"
        if (sub / "moved").exists():
            assert (sub / "copy").read_bytes() == (sub / "moved").read_bytes() == b"value"

    result = check_crash_safety(save, check, recover=repair, models=("kill",), workdir=tmp_path)
    assert result.recovery_states == 5


def test_report_without_recovery_matches_legacy_bytes() -> None:
    state = CrashState("power", 2, True, {"f": b""}, {2: "lost"})
    assert failure_report(SAVE, state, Path("kept"), AssertionError("bad"), True) == (
        "a power loss after step 2 of 2 breaks the check_done\n\n"
        "   1  truncate f to 0 bytes\n"
        "   2  write   f  3 bytes at 0                     LOST: not synced before the crash\n"
        " >>> power loss\n\nfiles after the restart:\n"
        "   f  0 bytes (before: 3 bytes)\n\n"
        "check_done failed: AssertionError: bad\nstate kept in: kept"
    )


def test_plain_rename_report_keeps_legacy_hint_and_preview() -> None:
    rec = Recording(
        {1: b"old"}, {0: {"tmp": 1}},
        (Write(1, 0, b"new", "tmp"), Rename(0, "tmp", 0, "file", path="tmp", dst_path="file")),
    )
    state = CrashState("power", 2, False, {"file": b"old"}, {1: "lost"})
    assert failure_report(rec, state, Path("kept"), AssertionError("bad"), False) == (
        "a power loss after step 2 of 2 breaks the check\n\n"
        "   1  write   tmp  3 bytes at 0                   LOST: not synced before the crash\n"
        "   2  rename  tmp -> file\n"
        " >>> power loss\n\nfiles after the restart:\n"
        "   file  3 bytes  b'old'\n   tmp  missing (before: 3 bytes)\n\n"
        "check failed: AssertionError: bad\n"
        "hint: sync tmp (flush, then os.fsync) before renaming it\nstate kept in: kept"
    )


def test_no_op_recovery_does_not_add_states(tmp_path: Path) -> None:
    def save(root: Path) -> None:
        (root / "f").write_bytes(b"new")

    plain = check_crash_safety(save, _pass, workdir=tmp_path)
    recovered = check_crash_safety(
        save, _pass, recover=lambda root: False, max_states=plain.states, workdir=tmp_path
    )
    assert plain == recovered and recovered.recovery_states == 0


def test_untracked_changes_in_second_recovery(tmp_path: Path) -> None:
    bypass = os.write

    def recover(root: Path) -> None:
        marker = root / "marker"
        if marker.exists():
            with marker.open("r+b") as stream:
                bypass(stream.fileno(), b"untracked")
        else:
            marker.touch()

    with pytest.raises(UntrackedIOError, match="marker"):
        check_crash_safety(lambda root: (root / "f").touch(), _pass, recover=recover, workdir=tmp_path)


def test_recovery_worker_must_finish(tmp_path: Path) -> None:
    stop = threading.Event()
    worker = threading.Thread(name="recovery-worker", target=stop.wait)

    def recover(root: Path) -> None:
        worker.start()

    try:
        with pytest.raises(UnsupportedOperationError, match="recovery-worker"):
            check_crash_safety(lambda root: (root / "f").touch(), _pass, recover=recover, workdir=tmp_path)
    finally:
        stop.set()
        if worker.ident is not None:
            worker.join()


def test_recovery_threads_in_success_report(tmp_path: Path) -> None:
    def recover(root: Path) -> None:
        (root / "marker").touch()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit((root / "worker").touch).result()

    result = check_crash_safety(
        lambda root: (root / "f").touch(), _pass, recover=recover, models=("kill",), workdir=tmp_path
    )
    assert result.threads == 2
    assert str(result).endswith("4 more after a second crash during recovery (observed order of 2 threads)")


def test_generator_recovery_is_inconclusive(tmp_path: Path) -> None:
    def recover(root: Path) -> Iterator[Path]:
        yield root

    with pytest.raises(InconclusiveError, match="recover returned an awaitable or generator"):
        check_crash_safety(lambda root: (root / "f").touch(), _pass, recover=recover, workdir=tmp_path)


def test_no_clobber_publish(tmp_path: Path) -> None:
    def publish(root: Path, *, sync: bool) -> None:
        tmp = root / "tmp"
        tmp.write_bytes(b"new")
        if sync:
            _sync(tmp)
        os.link(tmp, root / "name")
        tmp.unlink()

    def check(root: Path) -> bool:
        name, tmp = root / "name", root / "tmp"
        if name.exists() and tmp.exists():
            assert name.samefile(tmp)
        return not name.exists() or name.read_bytes() == b"new"

    with pytest.raises(CrashSafetyError, match="power loss") as caught:
        check_crash_safety(partial(publish, sync=False), check, workdir=tmp_path)
    assert "hardlink name -> tmp" in str(caught.value)
    assert "tmp  hard link of name" in str(caught.value)
    assert "sync tmp" in str(caught.value)
    report = check_crash_safety(partial(publish, sync=True), check, workdir=tmp_path)
    assert report.operations == 5 and report.states >= 5


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory sync")
@pytest.mark.parametrize("kind", ["link", "symlink", "publish"])
def test_link_publication_done(tmp_path: Path, kind: str) -> None:
    def run(root: Path, *, sync: bool) -> None:
        if kind == "symlink":
            (root / "name").symlink_to("data")
        else:
            os.link(root / "data", root / "name")
        if kind == "publish":
            (root / "data").unlink()
        if sync:
            _sync_dir(root)

    def done(root: Path) -> bool:
        return (root / "name").read_bytes() == b"old"

    with pytest.raises(CrashSafetyError, match="sync the directory"):
        check_crash_safety(partial(run, sync=False), _pass, setup=_old, check_done=done, workdir=tmp_path)
    report = check_crash_safety(partial(run, sync=True), _pass, setup=_old, check_done=done, workdir=tmp_path)
    assert report.states == (3 if kind == "publish" else 2)


def test_backup_before_replace(tmp_path: Path) -> None:
    def run(root: Path) -> None:
        (root / "backup").hardlink_to(root / "data")
        (root / "next").write_bytes(b"new")
        _sync(root / "next")
        (root / "next").replace(root / "data")

    def check(root: Path) -> None:
        data, backup = root / "data", root / "backup"
        if data.read_bytes() == b"new":
            assert backup.read_bytes() == b"old" and not backup.samefile(data)
        else:
            assert data.read_bytes() == b"old"
            if backup.exists():
                assert backup.samefile(data)

    assert check_crash_safety(run, check, setup=_old, workdir=tmp_path).operations == 5


@pytest.mark.parametrize("unlink", [False, True])
def test_write_and_sync_different_names(tmp_path: Path, unlink: bool) -> None:
    def setup(root: Path) -> None:
        (root / "a").mkdir()
        (root / "a/z").write_bytes(b"old")
        (root / "a-b").hardlink_to(root / "a/z")

    def run(root: Path, *, sync: bool) -> None:
        (root / "a/z").write_bytes(b"new")
        if sync:
            _sync(root / "a-b")
        if not unlink:
            return
        (root / "a/z").unlink()
        with (root / "a-b").open("ab") as out:
            out.write(b"!")
        if sync:
            _sync(root / "a-b")

    def check(root: Path) -> None:
        first, other = root / "a-b", root / "a/z"
        assert first.is_file()
        if other.exists():
            assert first.samefile(other) and first.read_bytes() == other.read_bytes()

    def done(root: Path) -> bool:
        if unlink:
            return (root / "a-b").read_bytes() == b"new!"
        return (root / "a-b").read_bytes() == (root / "a/z").read_bytes() == b"new"

    with pytest.raises(CrashSafetyError, match="check_done"):
        check_crash_safety(partial(run, sync=False), check, setup=setup, check_done=done, workdir=tmp_path)
    result = check_crash_safety(
        partial(run, sync=True), check, setup=setup, check_done=done, workdir=tmp_path
    )
    assert result.states >= 5


@pytest.fixture
def symlinks(tmp_path: Path) -> None:
    probe = tmp_path / "probe"
    try:
        probe.symlink_to("missing")
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("symlink privilege unavailable")
        raise
    probe.unlink()


def _replace_corrupt_target(root: Path) -> None:
    assert (root / "target").read_bytes() == b"CORRUPT"
    tmp = root / "tmp"
    tmp.write_bytes(b"ok")
    _sync(tmp)
    tmp.replace(root / "target")


def _reject_corrupt_target(root: Path) -> bool:
    target = root / "target"
    return not target.exists() or target.read_bytes() != b"CORRUPT"


@pytest.mark.skipif(os.name != "nt", reason="Windows verbatim names")
@pytest.mark.parametrize(
    ("name", "via_alias"),
    [
        ("dir.", False), ("dir ", False), ("link.", False),
        ("dir.", True), ("dir ", True), ("link.", True), ("NUL.txt", True),
    ],
)
def test_ambiguous_windows_write_before_replace(
    tmp_path: Path, request: pytest.FixtureRequest, name: str, via_alias: bool
) -> None:
    import _winapi

    if via_alias or name == "link.":
        request.getfixturevalue("symlinks")
    outside = tmp_path / "outside"
    outside.mkdir()
    entry = Path("\\\\?\\" + str(outside)) / name
    relative = Path(name) if name == "link." else Path(name) / "target"

    def setup(root: Path) -> None:
        if name == "link.":
            entry.symlink_to(root / "target")
            cleanup.callback(entry.unlink)
        else:
            _winapi.CreateJunction(str(root), str(entry))
            cleanup.callback(entry.rmdir)
        if via_alias:
            (outside / "alias").symlink_to(relative)

    def run(root: Path) -> None:
        path = outside / "alias" if via_alias else entry.parent / relative
        path.write_bytes(b"CORRUPT")
        _replace_corrupt_target(root)

    # Ordinary cleanup would trim the unusual entry's name.
    with ExitStack() as cleanup, pytest.raises(InconclusiveError, match="cannot resolve"):
        check_crash_safety(run, _reject_corrupt_target, setup=setup, workdir=tmp_path)


@pytest.mark.skipif(os.name != "nt", reason="Windows MAX_PATH")
def test_long_dangling_link_before_replace(
    tmp_path: Path, symlinks: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import _winapi

    outside = Path("\\\\?\\" + str(tmp_path))
    directory = outside / ("x" * 180) / ("y" * 90)
    junction = directory / "dir"
    alias = tmp_path / "alias"
    lstat = os.lstat

    def limited(path: Path, *args: object, **kwargs: object) -> os.stat_result:
        # Reproduce MAX_PATH on hosts where long plain paths are enabled.
        if len(str(path)) >= 260 and not str(path).startswith("\\\\?\\"):
            raise FileNotFoundError(path)
        return lstat(path, *args, **kwargs)

    def setup(root: Path) -> None:
        directory.mkdir(parents=True)
        cleanup.callback(directory.parent.rmdir)
        cleanup.callback(directory.rmdir)
        _winapi.CreateJunction(str(root), str(junction))
        cleanup.callback(junction.rmdir)
        alias.symlink_to(junction.relative_to(outside) / "target")

    def run(root: Path) -> None:
        with monkeypatch.context() as patch:
            patch.setattr(os, "lstat", limited)
            alias.write_bytes(b"CORRUPT")
        _replace_corrupt_target(root)

    with ExitStack() as cleanup, pytest.raises(CrashSafetyError, match="process kill") as caught:
        check_crash_safety(run, _reject_corrupt_target, setup=setup, workdir=tmp_path, models=("kill",))
    assert caught.value.state.tree["target"] == b"CORRUPT"


@pytest.mark.skipif(os.name != "nt", reason="Windows dangling links")
def test_dangling_link_parent_traversal_before_replace(tmp_path: Path, symlinks: None) -> None:
    def setup(root: Path) -> None:
        directory = root.parent / "outside/sub"
        directory.mkdir(parents=True)
        (root.parent / "alias").symlink_to(directory, target_is_directory=True)
        (directory / "link").symlink_to(Path("..") / ".." / root.name / "target")

    def run(root: Path) -> None:
        (root.parent / "alias/link").write_bytes(b"CORRUPT")
        _replace_corrupt_target(root)

    with pytest.raises(InconclusiveError, match="cannot resolve.*link"):
        check_crash_safety(run, _reject_corrupt_target, setup=setup, workdir=tmp_path)


@pytest.mark.parametrize(
    "via",
    [
        "ancestor",
        pytest.param("short", marks=pytest.mark.skipif(os.name != "nt", reason="Windows short names")),
        pytest.param("cwd", marks=pytest.mark.skipif(os.name != "nt", reason="Windows short names")),
    ],
)
def test_dangling_link_write_before_replace(tmp_path: Path, symlinks: None, via: str) -> None:
    folder = "Long Folder Name"
    link = "Long Symlink"

    def setup(root: Path) -> None:
        directory = root / folder
        directory.mkdir()
        (directory / link).symlink_to("target")
        if via == "ancestor":
            (directory / "chain").symlink_to(link)
            (root.parent / "alias").symlink_to(root.name, target_is_directory=True)

    def run(root: Path) -> None:
        directory = root / folder
        if via == "ancestor":
            path = root.parent / "alias" / folder / "chain"
        else:
            import ctypes

            buf = ctypes.create_unicode_buffer(32768)
            assert ctypes.windll.kernel32.GetShortPathNameW(str(directory / link), buf, len(buf))
            path = Path(buf.value)
            if path.is_relative_to(root):
                pytest.skip("no short name for the recording root on this volume")
        if via == "cwd":
            cwd = Path.cwd()
            try:
                os.chdir(path.parent)
                Path(link).write_bytes(b"CORRUPT")
            finally:
                os.chdir(cwd)
        else:
            path.write_bytes(b"CORRUPT")
        tmp = directory / "tmp"
        tmp.write_bytes(b"ok")
        _sync(tmp)
        tmp.replace(directory / "target")

    def check(root: Path) -> bool:
        target = root / folder / "target"
        return not target.exists() or target.read_bytes() != b"CORRUPT"

    with pytest.raises(CrashSafetyError, match="process kill") as caught:
        check_crash_safety(run, check, setup=setup, workdir=tmp_path, models=("kill",))
    assert caught.value.state.tree[f"{folder}/target"] == b"CORRUPT"


@pytest.mark.skipif(os.name != "nt", reason="Windows infers directory type from an existing target")
def test_dangling_link_that_later_points_to_directory(tmp_path: Path, symlinks: None) -> None:
    def run(root: Path) -> None:
        (root / "s").symlink_to("dir")
        (root / "dir").mkdir()

    with pytest.raises(InconclusiveError, match="directory flag changed"):
        check_crash_safety(run, _pass, workdir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["atomic", "early", "gap"])
def test_version_switch(tmp_path: Path, symlinks: None, mode: str) -> None:
    def setup(root: Path) -> None:
        (root / "v1").write_bytes(b"old")
        (root / "cur").symlink_to("v1")

    def run(root: Path) -> None:
        (root / "v2").write_bytes(b"new")
        if mode != "early":
            _sync(root / "v2")
        if mode == "gap":
            (root / "cur").unlink()
            (root / "cur").symlink_to("v2")
        else:
            (root / "cur.tmp").symlink_to("v2")
            (root / "cur.tmp").replace(root / "cur")
        if mode == "early":
            _sync(root / "v2")

    def check(root: Path) -> bool:
        current = root / "cur"
        return current.is_symlink() and current.read_bytes() in (b"old", b"new")

    if mode == "atomic":
        report = check_crash_safety(run, check, setup=setup, workdir=tmp_path)
        assert report.operations == 5
        assert not list(tmp_path.iterdir())
    else:
        with pytest.raises(CrashSafetyError) as caught:
            check_crash_safety(run, check, setup=setup, workdir=tmp_path)
        message = str(caught.value)
        if mode == "gap":
            assert "process kill" in message and "cur  missing (before: symlink to v1)" in message
        else:
            assert "power loss" in message and "symlink cur.tmp -> v2" in message
            assert "cur  symlink to v2 (before: symlink to v1)" in message


def test_recover_with_both_link_kinds(tmp_path: Path, symlinks: None) -> None:
    def run(root: Path) -> None:
        (root / "tmp").write_bytes(b"ok")
        (root / "unused").symlink_to("does-not-exist")
        (root / "unused").unlink()

    def recover(root: Path) -> None:
        tmp, alias = root / "tmp", root / "saved"
        if tmp.exists() and tmp.read_bytes() == b"ok" and not alias.exists():
            alias.hardlink_to(tmp)
            (root / "pointer").symlink_to("saved")

    def check(root: Path) -> None:
        if (root / "saved").exists():
            assert (root / "saved").samefile(root / "tmp")
            assert (root / "saved").read_bytes() == b"ok"

    # A kill leaves the unsynced bytes visible to recover. Only a second power
    # loss can expose a damaged file under the name recover published.
    with pytest.raises(CrashSafetyError, match="during recovery") as caught:
        check_crash_safety(run, check, recover=recover, workdir=tmp_path)
    assert "process kill after step" in str(caught.value)
    assert "hardlink saved -> tmp" in str(caught.value)


@pytest.mark.parametrize("symbolic", [True, False])
def test_materialise_link_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, symbolic: bool) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("links unavailable")

    monkeypatch.setattr(os, "symlink" if symbolic else "link", fail)
    value = SymlinkTo("a", False) if symbolic else HardLinkTo("a")
    with pytest.raises(InconclusiveError, match="recreate.*links unavailable"):
        _runner._materialise(tmp_path, {"a": b"data", "b": value})
    assert not list(tmp_path.iterdir())
