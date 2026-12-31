from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from halfwrite import (
    CrashSafetyError,
    InconclusiveError,
    InvalidCheckError,
    Report,
    StateLimitError,
    UntrackedIOError,
    _runner,
    check_crash_safety,
)
from halfwrite.__main__ import main
from halfwrite._model import CrashState
from halfwrite._ops import Link, Recording, Rename, Truncate, Write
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
    assert "sync the directory" in report and "..." in report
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
