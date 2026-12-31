"""Save functions as people really write them, each with a known verdict."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from halfwrite import CrashSafetyError, InconclusiveError, check_crash_safety

OLD, NEW = {"v": "old"}, {"v": "new", "extra": [1, 2, 3]}
NAME = "config.json"


def setup(root: Path) -> None:
    (root / NAME).write_text(json.dumps(OLD))


def old_or_new(root: Path) -> bool:
    return json.loads((root / NAME).read_text()) in (OLD, NEW)


def is_new(root: Path) -> bool:
    return json.loads((root / NAME).read_text()) == NEW


def sync_dir(path: Path) -> None:
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def in_place(root):
    (root / NAME).write_text(json.dumps(NEW))


def in_place_with_fsync(root):
    with open(root / NAME, "w") as f:
        json.dump(NEW, f)
        f.flush()
        os.fsync(f.fileno())


def rename_without_fsync(root):
    tmp = root / (NAME + ".tmp")
    tmp.write_text(json.dumps(NEW))
    os.replace(tmp, root / NAME)


def fsync_without_flush(root):
    with open(root / "t", "w") as f:
        json.dump(NEW, f)
        os.fsync(f.fileno())  # the data is still in Python's buffer
    os.replace(root / "t", root / NAME)


def replace_before_close(root):
    f = open(root / "t", "w")  # noqa: SIM115
    f.write(json.dumps(NEW))
    f.flush()
    os.fsync(f.fileno())
    f.write(" ")  # flushed by close, after the only sync
    f.close()
    os.replace(root / "t", root / NAME)


def delete_then_rename(root):
    with open(root / "t", "w") as f:
        json.dump(NEW, f)
        f.flush()
        os.fsync(f.fileno())
    os.remove(root / NAME)
    os.rename(root / "t", root / NAME)


def copy_over(root):
    with open(root / "t", "w") as f:
        json.dump(NEW, f)
        f.flush()
        os.fsync(f.fileno())
    shutil.copyfile(root / "t", root / NAME)


def atomic(root):
    with open(root / "t", "w") as f:
        json.dump(NEW, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(root / "t", root / NAME)
    sync_dir(root)


def atomic_with_tempfile(root):
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as f:
        json.dump(NEW, f)
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(root / NAME)
    sync_dir(root)


def atomic_with_mkstemp(root):
    fd, name = tempfile.mkstemp(dir=root)
    with os.fdopen(fd, "wb") as f:
        f.write(json.dumps(NEW).encode())
        f.flush()
        os.fsync(fd)
    os.replace(name, root / NAME)
    sync_dir(root)


def raw_descriptors(root):
    fd = os.open(root / "t", os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(fd, json.dumps(NEW).encode())
    os.fsync(fd)
    os.close(fd)
    os.replace(root / "t", root / NAME)
    sync_dir(root)


BROKEN_BY_KILL = [in_place, in_place_with_fsync, delete_then_rename, copy_over]
BROKEN_BY_POWER_ONLY = [rename_without_fsync, fsync_without_flush]
CORRECT = [atomic, atomic_with_tempfile, atomic_with_mkstemp, raw_descriptors]


@pytest.mark.parametrize("save", BROKEN_BY_KILL)
def test_broken_even_without_a_power_loss(save, tmp_path):
    with pytest.raises(CrashSafetyError) as caught:
        check_crash_safety(save, old_or_new, setup=setup, models=("kill",), workdir=tmp_path)
    assert caught.value.state.model == "kill"


@pytest.mark.parametrize("save", BROKEN_BY_POWER_ONLY)
def test_broken_only_by_a_power_loss(save, tmp_path):
    check_crash_safety(save, old_or_new, setup=setup, models=("kill",), workdir=tmp_path)
    with pytest.raises(CrashSafetyError) as caught:
        check_crash_safety(save, old_or_new, setup=setup, workdir=tmp_path)
    assert caught.value.state.model == "power"
    # The state on disk really is what the report claims.
    kept = caught.value.state_dir / NAME
    assert kept.read_bytes() == caught.value.state.tree[NAME]
    with pytest.raises(ValueError):
        json.loads(kept.read_bytes())


def test_data_written_after_the_sync_is_not_protected(tmp_path):
    # The unsynced tail is one blank, so JSON still parses; an exact comparison sees the difference.
    full = json.dumps(NEW) + " "

    def exact(root):
        return (root / NAME).read_text() in (json.dumps(OLD), full)

    with pytest.raises(CrashSafetyError):
        check_crash_safety(replace_before_close, exact, setup=setup, workdir=tmp_path)


@pytest.mark.parametrize("save", CORRECT)
def test_correct(save, tmp_path):
    report = check_crash_safety(save, old_or_new, setup=setup, check_done=is_new, workdir=tmp_path)
    assert report.states > 3
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(os.name == "nt", reason="directories cannot be synced on Windows")
def test_a_rename_is_not_durable_before_the_directory_is_synced(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "sync_dir", lambda path: None)
    check_crash_safety(atomic, old_or_new, setup=setup, workdir=tmp_path)
    with pytest.raises(CrashSafetyError):
        check_crash_safety(atomic, old_or_new, setup=setup, check_done=is_new, workdir=tmp_path)


def append_record(root):
    with open(root / "log", "ab") as f:
        f.write(b"second\n")
        f.flush()
        os.fsync(f.fileno())


def test_append_only_log_needs_a_tolerant_reader(tmp_path):
    def start(root):
        (root / "log").write_bytes(b"first\n")

    def strict(root):
        return (root / "log").read_bytes().split(b"\n") in ([b"first", b""], [b"first", b"second", b""])

    def tolerant(root):
        complete = (root / "log").read_bytes().split(b"\n")[:-1]
        return complete in ([b"first"], [b"first", b"second"])

    with pytest.raises(CrashSafetyError):
        check_crash_safety(append_record, strict, setup=start, workdir=tmp_path)
    check_crash_safety(append_record, tolerant, setup=start, check_done=lambda r: b"second" in
                       (r / "log").read_bytes(), workdir=tmp_path)


def test_sqlite_is_reported_instead_of_passed(tmp_path):
    import sqlite3

    def run(root):
        db = sqlite3.connect(root / "app.db")
        db.execute("create table t(x)")
        db.commit()
        db.close()

    with pytest.raises(InconclusiveError):
        check_crash_safety(run, lambda root: True, workdir=tmp_path)
