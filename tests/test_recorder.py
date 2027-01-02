from __future__ import annotations

import _thread
import builtins
import inspect
import io
import mmap
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from io import open as early_open
from os import link as early_link
from os import replace as early_replace
from os import symlink as early_symlink
from os import write as early_write
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from halfwrite import _recorder
from halfwrite._errors import UnsupportedOperationError, UntrackedIOError
from halfwrite._model import apply_ops
from halfwrite._ops import (
    HardLink,
    HardLinkTo,
    Link,
    Op,
    Rename,
    Symlink,
    SymlinkTo,
    SyncAll,
    SyncDir,
    SyncFile,
    Truncate,
    Unlink,
    Write,
)
from halfwrite._recorder import record
from halfwrite._recorder_tree import initial, replay, snapshot

_BINARY = getattr(os, "O_BINARY", 0)
_posix = pytest.mark.skipif(os.name != "posix", reason="POSIX descriptors")
_windows = pytest.mark.skipif(os.name != "nt", reason="Windows CRT")
_darwin = pytest.mark.skipif(sys.platform != "darwin", reason="macOS F_FULLFSYNC")
if sys.platform == "darwin":
    from fcntl import fcntl as early_fcntl


def test_snapshot_and_metadata(tmp_path: Path) -> None:
    (tmp_path / "old").mkdir()
    (tmp_path / "old/data").write_bytes(b"first")
    (tmp_path / "target").touch()

    def run(root: Path) -> None:
        os.makedirs(root / "a/b")
        os.rename(root / "old", root / "new")
        p = root / "new/data"
        p.rename(p)
        p.replace(root / "target")
        (root / "target").write_bytes(b"next")
        os.remove(root / "target")
        os.removedirs(root / "a/b")

    result = record(tmp_path, run)
    assert result.files == {2: b"first", 3: b""}
    assert result.dirs == {0: {"old": 1, "target": 3}, 1: {"data": 2}}
    assert result.ops == (
        Link(0, "a", 4, True),
        Link(4, "b", 5, True),
        Rename(0, "old", 0, "new"),
        Rename(1, "data", 0, "target"),
        Truncate(2, 0),
        Write(2, 0, b"next"),
        Unlink(0, "target"),
        Unlink(4, "b"),
        Unlink(0, "a"),
    )
    assert [op.path for op in result.ops[2:6]] == ["old", "new/data", "target", "target"]
    assert replay(result) == {"new": None}


def test_file_modes_and_buffering(tmp_path: Path) -> None:
    events: list[Op] = []

    def run(root: Path) -> None:
        p = root / "data"
        text_mode = "xt"
        with early_open(p, text_mode, 1, "ascii", "replace", "\r\n") as f:  # noqa: UP020
            assert isinstance(f, io.TextIOWrapper)
            assert f.name == str(p) and f.mode == "xt" and f.line_buffering
            f.write("a\u00e9")
            assert len(events) == 1
            f.write("\n")
            assert events[-1] == Write(1, 0, b"a?\r\n")
        with open(p, "ab+", buffering=8) as b:
            assert isinstance(b, io.BufferedRandom) and b.mode == "ab+"
            b.seek(0)
            b.write(b"bc")
            assert len(events) == 2
            b.flush()
            assert events[-1] == Write(1, 4, b"bc")
            b.truncate(10)
        with p.open("r+b", buffering=0) as raw:
            assert isinstance(raw, io.FileIO)
            raw.seek(2)
            raw.write(memoryview(b"Q"))
            raw.truncate()
        with open(p, "rb") as reader:
            assert isinstance(reader, io.BufferedReader)
            assert reader.read() == b"a?Q"
        with open(p, "wb") as writer:
            assert isinstance(writer, io.BufferedWriter)
        with open(p, "w"):
            pass

    record(tmp_path, run, on_op=lambda _, op: events.append(op))
    assert events == [
        Link(0, "data", 1, False),
        Write(1, 0, b"a?\r\n"),
        Write(1, 4, b"bc"),
        Truncate(1, 10),
        Write(1, 2, b"Q"),
        Truncate(1, 3),
        Truncate(1, 0),
    ]


def test_left_open(tmp_path: Path) -> None:
    handles: list[Any] = []

    def run(root: Path) -> None:
        handle = open(root / "live", "wb")
        handles.append(handle)
        handle.write(b"held")

    result = record(tmp_path, run)
    with handles[0] as f:
        assert result.ops == (Link(0, "live", 1, False),)
        assert (tmp_path / "live").read_bytes() == b""
        f.write(b" later")
        f.flush()
        f.truncate(8)
    assert (tmp_path / "live").read_bytes() == b"held lat"


def test_descriptors(tmp_path: Path) -> None:
    (tmp_path / "x").write_bytes(b"old")

    def run(root: Path) -> None:
        fd = os.open(path=root / "x", flags=os.O_RDWR | os.O_TRUNC | _BINARY)
        dup = os.dup(fd)
        os.close(fd)
        early_write(dup, b"abc")
        os.ftruncate(dup, 2)
        os.fsync(dup)
        second = os.open(root / "y", os.O_CREAT | os.O_RDWR | _BINARY)
        os.dup2(dup, second)
        os.close(dup)
        with open(second, "wb", closefd=False) as handle:
            assert handle.name == second
            handle.write(b"!")
        os.close(second)
        os.truncate(root / "x", 7)
        append = os.open(root / "x", os.O_APPEND | os.O_WRONLY | _BINARY)
        os.write(append, b"tail")
        os.close(append)

    assert record(tmp_path, run).ops == (
        Truncate(1, 0),
        Write(1, 0, b"abc"),
        Truncate(1, 2),
        SyncFile(1),
        Link(0, "y", 2, False),
        Write(1, 3, b"!"),
        Truncate(1, 7),
        Write(1, 7, b"tail"),
    )


def test_short_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = os.write

    def short(fd: int, data: bytes) -> int:
        return original(fd, data[:2])

    def run(root: Path) -> None:
        fd = os.open(root / "short", os.O_WRONLY | os.O_CREAT)
        try:
            assert os.write(fd, b"payload") == 2
        finally:
            os.close(fd)

    monkeypatch.setattr(os, "write", short)
    assert record(tmp_path, run).ops[-1] == Write(1, 0, b"pa")


def test_paths_and_imports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dir").mkdir()

    def run(root: Path) -> None:
        with open(b"dir/../name", "xb", opener=lambda p, f: os.open(p, f)) as handle:
            handle.write(b"text")
        early_replace("name", root / "Name")
        (root / "Name").rename("dir/new")

    result = record(tmp_path, run)
    assert result.ops == (
        Link(0, "name", 2, False),
        Write(2, 0, b"text"),
        Rename(0, "name", 0, "Name"),
        Rename(0, "Name", 1, "new"),
    )


def test_failed_operations(tmp_path: Path) -> None:
    (tmp_path / "file").touch()

    def run(root: Path) -> None:
        with pytest.raises(FileExistsError):
            open(root / "file", "xb")
        with pytest.raises(FileNotFoundError):
            os.replace(root / "missing", root / "file")
        with pytest.raises(FileNotFoundError):
            (root / "missing").unlink()
        with pytest.raises(ValueError):
            open(root / "file", "ww")
        with open(root / "file", "rb") as f, pytest.raises(OSError):
            os.write(f.fileno(), b"no")

    assert not record(tmp_path, run).ops


def test_caught_invalid_open(tmp_path: Path) -> None:
    (tmp_path / "file").touch()

    def run(root: Path) -> None:
        with pytest.raises(ValueError):
            open(-1, "wb")
        with pytest.raises(ValueError):
            open(root / "nul\0byte", "wb")
        with pytest.raises(OSError):
            open(root / "file/child", "wb")
        if os.name == "nt":
            with pytest.raises(OSError):
                open(root / "bad?name", "wb")

    assert not record(tmp_path, run).ops


def test_failed_unresolved_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    existing = tmp_path / "inaccessible"
    existing.touch()
    original = _recorder._stored

    def fail(path: Path) -> Path:
        if path.name in ("inaccessible", "missing"):
            raise PermissionError("no access to resolve path")
        return original(path)

    monkeypatch.setattr(_recorder, "_stored", fail)

    def run(root: Path) -> None:
        missing = root / "missing"
        with pytest.raises(FileExistsError):
            open(existing, "xb")
        with pytest.raises(FileExistsError):
            os.open(existing, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        with pytest.raises(FileExistsError):
            os.mkdir(existing)
        with pytest.raises(FileNotFoundError):
            os.unlink(missing)
        with pytest.raises(FileNotFoundError):
            os.replace(missing, existing)
        with pytest.raises(FileNotFoundError):
            os.truncate(missing, 1)

    assert not record(tmp_path, run).ops
    with pytest.raises(UnsupportedOperationError, match="os.truncate.*inaccessible"):
        record(tmp_path, lambda root: os.truncate(existing, 0))

    # A bypass gives the audit hook no way to observe success or failure.
    bypass = os.unlink

    def bypass_wrapper(root: Path) -> None:
        with pytest.raises(FileNotFoundError):
            bypass(root / "missing")

    with pytest.raises(UnsupportedOperationError, match="os.remove.*missing"):
        record(tmp_path, bypass_wrapper)


@_posix
def test_failed_dir_fd(tmp_path: Path) -> None:
    def run(root: Path) -> None:
        fd = os.open(root, os.O_RDONLY)
        try:
            with pytest.raises(FileNotFoundError):
                os.unlink("missing", dir_fd=fd)
            with pytest.raises(FileNotFoundError):
                os.open("missing", os.O_WRONLY, dir_fd=fd)
        finally:
            os.close(fd)
        with pytest.raises(OSError):
            os.open("missing", os.O_WRONLY, dir_fd=1234567)

    assert not record(tmp_path, run).ops


def test_failed_untracked_truncate(tmp_path: Path) -> None:
    with open(tmp_path / "existing", "wb") as f:

        def run(root: Path) -> None:
            with pytest.raises(OSError):
                os.ftruncate(f.fileno(), -1)
            with pytest.raises(OSError):
                os.truncate(-1, 0)

        assert not record(tmp_path, run).ops
        with pytest.raises(UnsupportedOperationError, match="os.ftruncate.*existing"):
            record(tmp_path, lambda root: os.ftruncate(f.fileno(), 0))


@_posix
def test_failed_special_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "inside"
    root.mkdir()
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    original = _recorder._stored

    def unresolved(path: Path) -> Path:
        if path == fifo:
            raise PermissionError("cannot resolve fifo")
        return original(path)

    monkeypatch.setattr(_recorder, "_stored", unresolved)

    def run(_: Path) -> None:
        with pytest.raises(OSError):
            os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)  # no reader

    assert not record(root, run).ops
    with pytest.raises(UnsupportedOperationError, match="cannot resolve fifo"):
        record(root, lambda _: os.close(os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)))


@pytest.mark.parametrize("kind", ["fd", "path", "ftruncate"])
def test_truncate_indices(tmp_path: Path, kind: str) -> None:
    class Index:
        def __init__(self, value: int) -> None:
            self.value = value
            self.calls = 0

        def __index__(self) -> int:
            self.calls += 1
            assert self.calls == 1
            return self.value

    path = tmp_path / "data"
    path.write_bytes(b"abc")
    size: Any = Index(2)

    def run(root: Path) -> None:
        if kind == "path":
            os.truncate(path=path, length=size)
        else:
            with open(path, "r+b") as f:
                fd: Any = Index(f.fileno())
                if kind == "fd":
                    os.truncate(path=fd, length=size)
                else:
                    os.ftruncate(fd, size)
                assert fd.calls == 1

    result = record(tmp_path, run)
    assert size.calls == 1
    assert result.ops == (Truncate(1, 2),)
    assert path.read_bytes() == b"ab"


def test_composite_helpers(tmp_path: Path) -> None:
    def run(root: Path) -> None:
        sub = root / "src"
        sub.mkdir()
        with tempfile.NamedTemporaryFile(dir=sub, delete=False) as f:
            f.write(b"named")
        fd, path = tempfile.mkstemp(dir=sub)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write("other")
        shutil.copyfile(f.name, sub / "copy")
        shutil.copy2(path, sub / "copy2")
        shutil.move(sub / "copy", root / "moved")
        shutil.copytree(sub, root / "dst")
        shutil.rmtree(sub)
        copy = getattr(Path, "copy", None)
        if copy:
            copy(root / "moved", root / "extra")

    result = record(tmp_path, run)
    assert len([op for op in result.ops if isinstance(op, Write)]) == 7 + hasattr(Path, "copy")
    assert (tmp_path / "moved").read_bytes() == b"named"


@pytest.mark.parametrize("fail", [True, False])
def test_restoration(tmp_path: Path, fail: bool) -> None:
    def originals() -> list[Any]:
        return [
            builtins.open,
            io.open,
            early_open,
            early_replace,
            early_write,
            *(getattr(os, name, None) for name in _recorder._OS),
            *(
                getattr(shutil, name, None)
                for name in (
                    "_USE_CP_SENDFILE",
                    "_HAS_FCOPYFILE",
                    "_USE_CP_COPY_FILE_RANGE",
                    "_use_fd_functions",
                    "_rmtree_impl",
                    "_winapi",
                )
            ),
            getattr(Path, "_copy_from_file", None),
            *(
                getattr(sys.modules.get("pathlib._os"), key, None)
                for key in ("_ficlone", "_fcopyfile", "_sendfile", "_copy_file_range")
            ),
        ]

    saved = originals()
    error = ValueError("original")

    def run(root: Path) -> None:
        assert early_open is io.open is builtins.open
        assert early_replace is os.replace and early_write is os.write
        assert early_open is not saved[0]
        with pytest.raises(RuntimeError):
            record(root, run)
        if fail:
            sys.audit("os.fork")
            raise error

    if fail:
        with pytest.raises(ValueError) as caught:
            record(tmp_path, run)
        assert caught.value is error
    else:
        record(tmp_path, run)
    assert all(a is b for a, b in zip(saved, originals(), strict=True))


def test_final_guard(tmp_path: Path) -> None:
    (tmp_path / "unseen").write_bytes(b"old")
    bypass = os.write

    def run(root: Path) -> None:
        with open(root / "unseen", "r+b") as f:
            bypass(f.fileno(), b"new")

    with pytest.raises(UntrackedIOError, match="unseen"):
        record(tmp_path, run)


def test_preexisting_descriptor_with_no_final_difference(tmp_path: Path) -> None:
    with open(tmp_path / "preexisting", "w+b") as f:

        def run(root: Path) -> None:
            os.write(f.fileno(), b"transient")
            os.ftruncate(f.fileno(), 0)

        with pytest.raises(UnsupportedOperationError, match="os.write.*preexisting"):
            record(tmp_path, run)


def test_import_during_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("late_import")

    def run(root: Path) -> None:
        monkeypatch.setitem(sys.modules, module.__name__, module)
        vars(module).update(write=os.write, stream=io.open)

    record(tmp_path, run)
    assert module.write is os.write
    assert module.stream is io.open


def test_dup2_replaces_tracked_fd_with_outside_fd(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()

    def run(folder: Path) -> None:
        with open(folder / "inside", "wb") as inside, open(tmp_path / "outside", "wb") as outside:
            os.dup2(outside.fileno(), inside.fileno())
            os.write(inside.fileno(), b"outside")

    assert record(root, run).ops == (Link(0, "inside", 1, False),)
    assert (tmp_path / "outside").read_bytes() == b"outside"


def test_audit_bypass_even_if_undone(tmp_path: Path) -> None:
    bypass = open
    completed = []

    def run(root: Path) -> None:
        p = root / "hidden"
        try:
            with bypass(p, "wb") as f:
                f.write(b"lost")
            p.unlink()
        except UnsupportedOperationError:
            pytest.fail("issue raised in user code")
        completed.append(True)

    with pytest.raises(UnsupportedOperationError, match="open.*hidden"):
        record(tmp_path, run)
    assert completed


@pytest.mark.parametrize("call", ["rename", "remove", "mkdir", "rmdir", "truncate"])
def test_unwrapped_os_calls(tmp_path: Path, call: str) -> None:
    bypass = getattr(os, call)
    path = tmp_path / "item"
    if call == "rmdir":
        path.mkdir()
    elif call != "mkdir":
        path.touch()
    extra = {"rename": (tmp_path / "dest",), "truncate": (1,)}.get(call, ())
    with pytest.raises(UnsupportedOperationError, match=f"os.{call}.*item"):
        record(tmp_path, lambda root: bypass(path, *extra))


def test_reading_and_outside(tmp_path: Path) -> None:
    sub = tmp_path / "inside"
    sub.mkdir()
    (sub / "data").write_bytes(b"abc")
    bypass = open

    def run(root: Path) -> None:
        with bypass(root / "data", "rb") as stream:
            assert stream.read() == b"abc"
        with open(root / "data", "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            assert m[:] == b"abc"
        (root.parent / "out").write_text("unrelated")
        with io.FileIO(root.parent / "out", "w"):
            pass

    assert not record(sub, run).ops


def test_writable_mapping(tmp_path: Path) -> None:
    (tmp_path / "map").write_bytes(b"abc")

    def run(root: Path) -> None:
        with open(root / "map", "r+b") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE):
            pass

    with pytest.raises(UnsupportedOperationError, match="mmap.*map"):
        record(tmp_path, run)


def test_sqlite(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedOperationError, match="sqlite3.connect.*db"):
        record(tmp_path, lambda root: sqlite3.connect(root / "db").close())


def test_native_names_and_ascii_diagnostics(tmp_path: Path) -> None:
    name = "caf\u00e9"
    result = record(tmp_path, lambda root: (root / name).write_bytes(b"text"))
    assert result.ops[0].path == next(tmp_path.iterdir()).name
    with pytest.raises(UnsupportedOperationError) as caught:
        record(tmp_path, lambda root: io.FileIO(root / name, "w").close())
    assert str(caught.value).isascii() and "caf" in str(caught.value)


def test_process(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedOperationError, match="subprocess.Popen"):
        record(tmp_path, lambda root: subprocess.run([sys.executable, "-c", "pass"], check=True))


@pytest.mark.parametrize("event", ["os.system", "os.exec", "os.posix_spawn", "os.fork"])
def test_process_events(tmp_path: Path, event: str) -> None:
    with pytest.raises(UnsupportedOperationError, match=event):
        record(tmp_path, lambda root: sys.audit(event))


@pytest.mark.parametrize("inbound", [True, False])
def test_boundary(tmp_path: Path, inbound: bool) -> None:
    root = tmp_path / "inside"
    root.mkdir()
    src, dst = tmp_path / "outside", root / "target"
    if not inbound:
        src, dst = dst, src
    src.touch()
    with pytest.raises(UnsupportedOperationError, match="replace.*outside.*same directory"):
        record(root, lambda _: os.replace(src, dst))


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


@pytest.mark.parametrize("setup", [True, False])
def test_link_order_and_identity(tmp_path: Path, setup: bool) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a/z").write_bytes(b"data")

    def link(root: Path) -> None:
        early_link(src=root / "a/z", dst=root / "a-b", follow_symlinks=False)

    if setup:
        link(tmp_path)
    result = record(tmp_path, lambda root: None if setup else link(root))
    if setup:
        assert result.dirs[0]["a-b"] == result.dirs[result.dirs[0]["a"]]["z"]
    else:
        assert result.ops == (HardLink(0, "a-b", 2),)
        assert result.ops[0].src_path == "a/z"
    expected = {"a": None, "a-b": b"data", "a/z": HardLinkTo("a-b")}
    assert replay(result) == apply_ops(result, len(result.ops)) == snapshot(tmp_path, []) == expected


@pytest.mark.parametrize("setup", [True, False])
@pytest.mark.parametrize("target", ["absolute", "../escape", "ok/../still-inside", "C:drive"])
def test_unsupported_targets(tmp_path: Path, symlinks: None, setup: bool, target: str) -> None:
    def link(root: Path) -> None:
        early_symlink(src=str(root / "file") if target == "absolute" else target, dst=root / "s")

    if setup:
        link(tmp_path)
    with pytest.raises(UnsupportedOperationError, match="symlink.*relative"):
        record(tmp_path, lambda root: None if setup else (link(root), (root / "s").unlink()))


def test_failed_empty_symlink(tmp_path: Path, symlinks: None) -> None:
    created = False

    def run(root: Path) -> None:
        nonlocal created
        try:
            os.symlink("", root / "x")
        except OSError:
            return
        created = True  # macOS can create a link with an empty target.

    try:
        result = record(tmp_path, run)
    except UnsupportedOperationError as exc:
        assert created and "os.symlink:" in str(exc) and "relative" in str(exc)
    else:
        assert not created and not result.ops


def test_missing_symlink_source(tmp_path: Path) -> None:
    def run(root: Path) -> None:
        with pytest.raises(TypeError):
            os.symlink(dst=root / "x")

    assert not record(tmp_path, run).ops


def test_unreadable_symlink(tmp_path: Path, symlinks: None, monkeypatch: pytest.MonkeyPatch) -> None:
    original = os.readlink

    def unreadable(path: Path) -> str:
        if Path(path).name != "s":
            return original(path)
        raise OSError("cannot read target")

    (tmp_path / "s").symlink_to("absent")
    monkeypatch.setattr(os, "readlink", unreadable)
    with pytest.raises(UnsupportedOperationError, match="cannot read symlink.*relative"):
        record(tmp_path, lambda _: None)

    (tmp_path / "s").unlink()
    monkeypatch.setattr(os, "readlink", lambda p: "" if Path(p).name == "s" else original(p))
    with pytest.raises(UnsupportedOperationError, match="nonempty relative"):
        record(tmp_path, lambda root: (root / "s").symlink_to("absent"))


@pytest.mark.parametrize("inbound", [False, True])
@pytest.mark.parametrize("setup", [False, True])
def test_external_hard_link(tmp_path: Path, inbound: bool, setup: bool) -> None:
    root = tmp_path / "root"
    root.mkdir()
    src, dst = tmp_path / "outside", root / "inside"
    if not inbound:
        src, dst = dst, src
    src.touch()
    if setup:
        os.link(src, dst)
    with pytest.raises(UnsupportedOperationError, match="link.*root"):
        record(root, lambda _: None if setup else (os.link(src, dst), dst.unlink()))


def test_missing_inode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = tmp_path / "f"
    file.touch()
    original = Path.lstat
    monkeypatch.setattr(
        Path,
        "lstat",
        lambda p: (
            SimpleNamespace(st_mode=file.stat().st_mode, st_ino=0, st_nlink=2)
            if p.name == file.name
            else original(p)
        ),
    )
    with pytest.raises(UnsupportedOperationError, match="inode.*hard link"):
        record(tmp_path, lambda _: None)


@_windows
def test_junction(tmp_path: Path) -> None:
    import _winapi

    (tmp_path / "dir").mkdir()
    _winapi.CreateJunction(str(tmp_path / "dir"), str(tmp_path / "junction"))
    with pytest.raises(UnsupportedOperationError, match="reparse point"):
        record(tmp_path, lambda _: None)


@pytest.mark.parametrize("setup", [False, True])
def test_hard_link_of_symlink(tmp_path: Path, symlinks: None, setup: bool) -> None:
    (tmp_path / "f").touch()
    (tmp_path / "s").symlink_to("f")

    def link(root: Path) -> None:
        os.link(root / "s", root / "alias", follow_symlinks=False)

    if setup:
        link(tmp_path)
    with pytest.raises(UnsupportedOperationError, match="hard link of symlink"):
        record(tmp_path, lambda root: None if setup else link(root))


@pytest.mark.parametrize("kind", ["link", "symlink"])
def test_link_bypass(tmp_path: Path, request: pytest.FixtureRequest, kind: str) -> None:
    if kind == "symlink":
        request.getfixturevalue("symlinks")
    (tmp_path / "f").touch()
    bypass = getattr(os, kind)

    def run(root: Path) -> None:
        bypass("f" if kind == "symlink" else root / "f", root / "new")
        (root / "new").unlink()

    with pytest.raises(UnsupportedOperationError, match=f"os.{kind} outside recorder"):
        record(tmp_path, run)


@_posix
@pytest.mark.parametrize("argument", ["src_dir_fd", "dst_dir_fd", "dir_fd"])
def test_link_dir_fd(tmp_path: Path, symlinks: None, argument: str) -> None:
    (tmp_path / "f").touch()

    def run(root: Path) -> None:
        fd = os.open(root, os.O_RDONLY)
        try:
            if argument == "dir_fd":
                os.symlink("f", "alias", dir_fd=fd)
            elif argument == "src_dir_fd":
                os.link("f", root / "alias", src_dir_fd=fd)
            else:
                os.link(root / "f", "alias", dst_dir_fd=fd)
        finally:
            os.close(fd)

    with pytest.raises(UnsupportedOperationError, match="link dir_fd.*absolute"):
        record(tmp_path, run)


def test_failed_mkdir_trailing_separator(tmp_path: Path, symlinks: None) -> None:
    (tmp_path / "dir").mkdir()
    (tmp_path / "cur").symlink_to("dir", target_is_directory=True)
    result = record(tmp_path, lambda root: os.makedirs(str(root / "cur") + os.sep, exist_ok=True))
    assert result.ops == ()


def test_failed_hard_link_of_symlink(tmp_path: Path, symlinks: None) -> None:
    (tmp_path / "data").touch()
    (tmp_path / "s").symlink_to("data")

    def run(root: Path) -> None:
        with pytest.raises(FileExistsError):
            os.link(root / "s", root / "data")

    assert not record(tmp_path, run).ops


def test_trailing_separator(tmp_path: Path, symlinks: None) -> None:
    (tmp_path / "dir").mkdir()
    (tmp_path / "s").symlink_to("dir", target_is_directory=True)

    name = str(tmp_path / "s") + os.sep
    with pytest.raises(UnsupportedOperationError, match="trailing separator"):
        record(tmp_path, lambda _: sys.audit("os.rmdir", name, -1))

    removed = False

    def run(root: Path) -> None:
        nonlocal removed
        try:
            os.rmdir(name)
            removed = True
        except OSError:
            assert (root / "s").is_symlink()

    try:
        result = record(tmp_path, run)
    except UnsupportedOperationError as exc:
        assert "trailing separator" in str(exc) and removed
    else:
        assert not result.ops and not removed


def test_symlink_descriptor_never_syncs_target(
    tmp_path: Path, symlinks: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    target, link = tmp_path / "target", tmp_path / "s"
    target.touch()
    link.symlink_to("target")
    info, link_info = target.stat(), link.lstat()
    fstat = os.fstat

    def link_fstat(fd: int) -> os.stat_result:
        actual = fstat(fd)
        return link_info if os.path.samestat(actual, info) else actual

    def run(root: Path) -> None:
        # Simulate the descriptor returned by macOS O_SYMLINK, including a successful sync.
        with monkeypatch.context() as patch:
            patch.setattr(os, "fstat", link_fstat)
            fd = os.open(link, os.O_RDWR)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    ops: list[Op] = []
    with pytest.raises(UnsupportedOperationError, match="symlink"):
        record(tmp_path, run, on_op=lambda _, op: ops.append(op))
    assert not ops


@pytest.mark.skipif(not hasattr(os, "O_SYMLINK"), reason="macOS O_SYMLINK")
def test_native_symlink_descriptor(tmp_path: Path, symlinks: None) -> None:
    (tmp_path / "target").touch()
    (tmp_path / "s").symlink_to("target")
    with pytest.raises(UnsupportedOperationError, match="symlink"):
        record(tmp_path, lambda root: os.close(os.open(root / "s", os.O_SYMLINK)))


@pytest.mark.skipif(not hasattr(os, "O_PATH"), reason="O_PATH")
def test_open_link_itself(tmp_path: Path, symlinks: None) -> None:
    (tmp_path / "s").symlink_to("missing")
    with pytest.raises(UnsupportedOperationError, match="symlink"):
        record(tmp_path, lambda root: os.close(os.open(root / "s", os.O_PATH | os.O_NOFOLLOW)))


@pytest.mark.skipif(not hasattr(os, "O_PATH"), reason="O_PATH")
def test_open_cyclic_link_itself(tmp_path: Path, symlinks: None) -> None:
    (tmp_path / "s").symlink_to("s")
    flags = os.O_PATH | os.O_NOFOLLOW

    def failed(root: Path) -> None:
        with pytest.raises(OSError):
            os.open(root / "s", flags | os.O_DIRECTORY)

    assert not record(tmp_path, failed).ops
    with pytest.raises(UnsupportedOperationError, match="cannot resolve|symlink"):
        record(tmp_path, lambda root: os.close(os.open(root / "s", flags)))


@_windows
def test_windows_crt_and_case(tmp_path: Path) -> None:
    (tmp_path / "Folder").mkdir()
    (tmp_path / "Folder/Long File Name").touch()

    def run(root: Path) -> None:
        p = root / "folder/LONG FILE NAME"
        fd = os.open(p, os.O_WRONLY | vars(os)["O_TEXT"])
        os.write(fd, b"abc\n")
        os.close(fd)
        os.truncate(p, 0)

    result = record(tmp_path, run)
    assert result.ops == (Write(2, 0, b"abc\r\n"), Truncate(2, 0))
    assert result.ops[0].path == "Folder/Long File Name"


@_windows
@pytest.mark.parametrize("name", ["dir ", "dir..", "dir"])
@pytest.mark.parametrize("call", ["replace", "rename", "link", "unlink", "mkdir", "rmdir"])
def test_plain_junction_parent(tmp_path: Path, name: str, call: str) -> None:
    import _winapi

    root = tmp_path / "work"
    root.mkdir()
    (root / "source").touch()
    if call == "unlink":
        os.link(root / "source", root / "target")
    elif call == "rmdir":
        (root / "target").mkdir()

    # Invoke the operation and its inverse through the plain spelling. An
    # empty recording would pass the final snapshot check despite the change.
    junction = tmp_path / name
    source, target = junction / "source", junction / "target"
    actions = {
        "replace": (lambda: os.replace(source, target), lambda: os.replace(target, source)),
        "rename": (lambda: os.rename(source, target), lambda: os.rename(target, source)),
        "link": (lambda: os.link(source, target), target.unlink),
        "unlink": (target.unlink, lambda: os.link(source, target)),
        "mkdir": (target.mkdir, target.rmdir),
        "rmdir": (target.rmdir, target.mkdir),
    }

    def run(folder: Path) -> None:
        first, undo = actions[call]
        first()
        assert (folder / "target").exists() == (call not in ("unlink", "rmdir"))
        undo()

    entry = Path("\\\\?\\" + str(junction))
    _winapi.CreateJunction(str(root), str(entry))
    try:
        result = record(root, run)
    finally:
        entry.rmdir()

    rename = (Rename(0, "source", 0, "target"), Rename(0, "target", 0, "source"))
    remove = Unlink(0, "target")
    link = HardLink(0, "target", 1)
    assert (
        result.ops
        == {
            "replace": rename,
            "rename": rename,
            "link": (link, remove),
            "unlink": (remove, link),
            "mkdir": (Link(0, "target", 2, True), remove),
            "rmdir": (remove, Link(0, "target", 3, True)),
        }[call]
    )


@_windows
@pytest.mark.parametrize("name", ["real ", "real.."])
def test_resolved_parent_cannot_be_trimmed(tmp_path: Path, symlinks: None, name: str) -> None:
    real = Path("\\\\?\\" + str(tmp_path)) / name
    (tmp_path / "real").mkdir()
    real.mkdir()
    try:
        alias = tmp_path / "alias"
        alias.symlink_to(name, target_is_directory=True)
        with pytest.raises(OSError, match="ambiguous Windows component"):
            _recorder._stored(alias)
    finally:
        real.rmdir()


@_windows
@pytest.mark.parametrize(
    "name",
    ["dir \\", "dir..\\", "dir. \\", "dir .\\", "dir \\.\\", "dir /", "NUL\\", "NUL/", "NUL \\"],
)
@pytest.mark.parametrize("relative", [False, True])
def test_trailing_separator_keeps_the_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, relative: bool
) -> None:
    # Windows trims "dir " to "dir", but not "dir \\". Nothing is left at the end.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dir").mkdir()
    other = name if relative else f"{tmp_path}\\{name}"

    def rename(root: Path) -> None:
        os.rename(root / "dir", other)
        assert os.listdir(root) != ["dir"]
        os.rename(other, root / "dir")

    def make(root: Path) -> None:
        os.mkdir(other)
        assert len(os.listdir(root)) == 2
        os.rmdir(other)

    for run in (rename, make):
        with pytest.raises(UnsupportedOperationError, match="ambiguous Windows component"):
            record(tmp_path, run)


@_windows
@pytest.mark.parametrize("prefix", ["\\\\.\\C:\\..\\", "//./C:/../", "\\\\.\\\\", "//.//"])
def test_device_namespace_spelling(tmp_path: Path, prefix: str) -> None:
    name = prefix + str(tmp_path / "file")

    def run(root: Path) -> None:
        with open(name, "wb") as f:
            f.write(b"new")
        assert (root / "file").read_bytes() == b"new"

    result = record(tmp_path, run)
    assert result.ops == (Link(0, "file", 1, False), Write(1, 0, b"new"))


@_windows
def test_nt_namespace_input(tmp_path: Path) -> None:
    name = "\\??\\" + str(tmp_path / "file")
    with pytest.raises(UnsupportedOperationError, match="cannot resolve"):
        record(tmp_path, lambda _: sys.audit("open", name, "w", os.O_WRONLY))


@_windows
def test_outside_write_via_alias_is_not_a_lost_path(tmp_path: Path, symlinks: None) -> None:
    root = tmp_path / "work"
    root.mkdir()
    outside = tmp_path / "outside"
    (outside / "work").mkdir(parents=True)
    directory = outside / "sub/child"
    directory.mkdir(parents=True)
    alias = tmp_path / "branch/alias"
    alias.parent.mkdir()
    alias.symlink_to(directory, target_is_directory=True)
    (directory / "link").symlink_to(r"..\..\work\target")

    with pytest.raises(UnsupportedOperationError, match="cannot resolve.*link") as caught:
        record(root, lambda _: (alias / "link").write_bytes(b"outside"))
    assert "lost path" not in str(caught.value)
    assert (outside / "work/target").read_bytes() == b"outside"
    assert not list(root.iterdir())


@_windows
def test_unreadable_dangling_ancestor(
    tmp_path: Path, symlinks: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "inside"
    root.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to("missing", target_is_directory=True)
    original = os.readlink

    def unreadable(path: Path) -> str:
        if Path(path) == Path("\\\\?\\" + str(alias)):
            raise PermissionError("unreadable ancestor")
        return original(path)

    monkeypatch.setattr(os, "readlink", unreadable)
    # A bypass reports only the attempt. Its success cannot be observed.
    with pytest.raises(UnsupportedOperationError, match="cannot resolve.*unreadable ancestor"):
        record(root, lambda _: sys.audit("open", str(alias / "sub/file"), "w", os.O_WRONLY))


@_windows
def test_dangling_junction_ancestor(tmp_path: Path) -> None:
    import _winapi

    root = tmp_path / "inside"
    root.mkdir()
    directory, junction = tmp_path / "dir", tmp_path / "junction"
    directory.mkdir()
    _winapi.CreateJunction(str(directory), str(junction))
    directory.rmdir()
    with pytest.raises(UnsupportedOperationError, match="cannot resolve.*junction"):
        record(root, lambda _: sys.audit("open", str(junction / "file"), "w", os.O_WRONLY))


@_windows
@pytest.mark.parametrize("kind", ["absolute", "extended"])
def test_dangling_link_rooted_target(tmp_path: Path, symlinks: None, kind: str) -> None:
    root = tmp_path / "inside"
    root.mkdir()
    target = root / "target"
    alias = tmp_path / "alias"
    name = str(target)
    if kind == "extended":
        name = "\\\\?\\" + name
    alias.symlink_to(name)
    result = record(root, lambda _: alias.write_bytes(b"new"))
    assert result.ops == (Link(0, "target", 1, False), Write(1, 0, b"new"))


@_windows
def test_dangling_link_single_backslash(tmp_path: Path, symlinks: None) -> None:
    root = tmp_path / "inside"
    root.mkdir()
    target = root / "target"
    alias = tmp_path / "alias"
    alias.symlink_to(str(target)[len(target.drive) :])
    with pytest.raises(UnsupportedOperationError, match="cannot resolve.*alias"):
        record(root, lambda _: alias.write_bytes(b"new"))
    assert target.read_bytes() == b"new"


@_windows
@pytest.mark.parametrize("target", [r"\Device\HarddiskVolume3\data", r"\DosDevices\C:\data", r"\??\C:\data"])
def test_dangling_link_nt_target(
    tmp_path: Path, symlinks: None, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    alias = tmp_path / "alias"
    alias.symlink_to("missing")
    monkeypatch.setattr(os, "readlink", lambda _: target)
    with pytest.raises(OSError, match="ambiguous symlink target"):
        _recorder._stored(alias)


def test_missing_parents_under_link(tmp_path: Path, symlinks: None) -> None:
    (tmp_path / "dir").mkdir()
    (tmp_path / "alias").symlink_to("dir", target_is_directory=True)
    (tmp_path / "dir/link").symlink_to("absent", target_is_directory=True)
    missing = tmp_path / "alias/link/sub/file"
    assert _recorder._stored(missing) == tmp_path.resolve() / "dir/absent/sub/file"

    def run(_: Path) -> None:
        with pytest.raises(FileNotFoundError):
            missing.write_bytes(b"data")

    assert not record(tmp_path, run).ops


@_windows
def test_short_names(tmp_path: Path) -> None:
    import ctypes

    p = tmp_path / "Long File Name.txt"
    p.touch()
    buf = ctypes.create_unicode_buffer(32768)
    assert vars(ctypes)["windll"].kernel32.GetShortPathNameW(str(p), buf, len(buf))
    short = Path(buf.value)
    if short.name == p.name:
        pytest.skip("short names disabled on this volume")
    result = record(tmp_path, lambda _: short.write_bytes(b"content"))
    assert result.ops[0].path == p.name


@_windows
def test_delete_on_close(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedOperationError, match="O_TEMPORARY"):
        record(tmp_path, lambda root: tempfile.NamedTemporaryFile(dir=root).close())


@_posix
def test_unlinked_open_file_and_sync(tmp_path: Path) -> None:
    (tmp_path / "x").touch()

    def run(root: Path) -> None:
        with open(root / "x", "r+b", buffering=0) as f:
            os.rename(root / "x", root / "renamed")
            f.write(b"first")
            os.unlink(root / "renamed")
            (root / "renamed").write_bytes(b"new")
            f.write(b"old")
        with open(root / "renamed", "rb") as reader:
            os.fsync(reader.fileno())
        directory = os.open(root, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    result = record(tmp_path, run)
    assert result.ops == (
        Rename(0, "x", 0, "renamed"),
        Write(1, 0, b"first"),
        Unlink(0, "renamed"),
        Link(0, "renamed", 2, False),
        Write(2, 0, b"new"),
        Write(1, 5, b"old"),
        SyncFile(2),
        SyncDir(0),
    )
    assert result.ops[1].path == "renamed"


@_posix
def test_vector_and_offset_writes(tmp_path: Path) -> None:
    def run(root: Path) -> None:
        fd = os.open(root / "data", os.O_CREAT | os.O_RDWR)
        try:
            vars(os)["writev"](fd, [b"a", b"b"])
            vars(os)["pwrite"](fd, b"c", 5)
            if hasattr(os, "pwritev"):
                vars(os)["pwritev"](fd, [b"d", b"e"], 3)
            os.truncate(fd, 9)
            if hasattr(os, "fdatasync"):
                vars(os)["fdatasync"](fd)
        finally:
            os.close(fd)

    expected: list[Op] = [Link(0, "data", 1, False), Write(1, 0, b"ab"), Write(1, 5, b"c")]
    if hasattr(os, "pwritev"):
        expected.append(Write(1, 3, b"de"))
    expected.append(Truncate(1, 9))
    if hasattr(os, "fdatasync"):
        expected.append(SyncFile(1))
    assert record(tmp_path, run).ops == tuple(expected)


@_posix
@pytest.mark.parametrize("flag", ["O_SYNC", "O_DSYNC"])
def test_synchronous_write(tmp_path: Path, flag: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(os, flag):
        pytest.skip(flag)
    # Avoid flushing every volume on the test host.
    monkeypatch.setattr(os, "sync", lambda: None)

    def run(root: Path) -> None:
        fd = os.open(root / "f", os.O_CREAT | os.O_WRONLY | vars(os)[flag])
        os.write(fd, b"data")
        os.close(fd)
        vars(os)["sync"]()

    assert record(tmp_path, run).ops == (
        Link(0, "f", 1, False),
        Write(1, 0, b"data"),
        SyncFile(1),
        SyncAll(),
    )


@_posix
def test_dir_fd(tmp_path: Path) -> None:
    def run(root: Path) -> None:
        fd = os.open(root, os.O_RDONLY)
        try:
            os.mkdir("nested", dir_fd=fd)
        finally:
            os.close(fd)

    with pytest.raises(UnsupportedOperationError, match="dir_fd.*nested"):
        record(tmp_path, run)


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="requires posix_fallocate")
def test_fallocate(tmp_path: Path) -> None:
    def run(root: Path) -> None:
        with open(root / "space", "wb") as f:
            vars(os)["posix_fallocate"](f.fileno(), 0, 1024)

    with pytest.raises(UnsupportedOperationError, match="posix_fallocate.*space"):
        record(tmp_path, run)


@settings(max_examples=45, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["wb", "ab", "update", "truncate", "replace", "unlink"]),
            st.integers(0, 3),
            st.integers(0, 20),
            st.binary(max_size=16),
        ),
        min_size=1,
        max_size=24,
    )
)
def test_random_sequences(steps: list[tuple[str, int, int, bytes]]) -> None:
    def run(root: Path) -> None:
        for action, index, offset, payload in steps:
            path = root / str(index)
            if action == "unlink":
                path.unlink(missing_ok=True)
            elif action == "replace":
                if path.exists():
                    path.replace(root / str(offset % 4))
            elif action == "truncate":
                if path.exists():
                    os.truncate(path, offset)
            elif action == "update":
                with path.open("r+b" if path.exists() else "w+b") as f:
                    f.seek(offset)
                    f.write(payload)
            else:
                with open(path, action) as stream:
                    stream.write(payload)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "0").write_bytes(b"initial")
        record(root, run)


def _workload(root: Path) -> None:
    (root / "work").mkdir()
    pending = root / "work/temp"
    with open(pending, "wb") as f:
        f.write(b"payload")
        f.flush()
        os.fsync(f.fileno())
    pending.replace(root / "live")
    (root / "work").rmdir()
    with open(root / "log", "wb", buffering=0) as stream:
        stream.write(b"entry")
        stream.truncate(3)
    (root / "log").unlink()


def test_real_crash_prefixes(tmp_path: Path) -> None:
    def setup(name: str) -> Path:
        root = tmp_path / name
        root.mkdir()
        (root / "live").write_bytes(b"old")
        (root / "log").write_bytes(b"start")
        return root

    recording = record(setup("baseline"), _workload)
    script = (
        """
import os, sys
from pathlib import Path
from halfwrite._recorder import record
"""
        + inspect.getsource(_workload)
        + """
def stop(number, op):
    if number == int(sys.argv[2]):
        os._exit(1)
record(Path(sys.argv[1]), _workload, on_op=stop)
"""
    )
    assert len(recording.ops) == 10
    for n in range(1, len(recording.ops) + 1):
        root = setup(str(n))
        process = subprocess.run(
            [sys.executable, "-c", script, str(root), str(n)], capture_output=True, timeout=10
        )
        assert process.returncode == 1 and not process.stderr, process.stderr
        actual = {
            p.relative_to(root).as_posix(): None if p.is_dir() else p.read_bytes() for p in root.rglob("*")
        }
        assert actual == replay(replace(recording, ops=recording.ops[:n])), n


@_windows
def test_null_device_spellings(tmp_path: Path) -> None:
    def run(root: Path) -> None:
        for name in (os.devnull, r"\\.\NUL", "//./NUL", "\\\\.\\nUl\\", Path(os.devnull).resolve()):
            with open(name, "wb") as stream:
                assert stream.write(b"ok") == 2
            fd = os.open(name, os.O_WRONLY)
            try:
                assert os.write(fd, b"ok") == 2
            finally:
                os.close(fd)

    assert not record(tmp_path, run).ops


@_windows
def test_device_audit_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    def run(root: Path) -> None:
        for name in ("CON", r"\\.\CON", "//./nuL/", r"\\.\pipe\halfwrite-test"):
            sys.audit("open", name, "w", os.O_WRONLY)

    assert not record(tmp_path, run).ops


@_windows
@pytest.mark.parametrize("prefix", ["\\\\?\\", "//?/", "\\\\.\\"])
@pytest.mark.parametrize("extended_root", [False, True])
def test_device_prefix(tmp_path: Path, prefix: str, extended_root: bool) -> None:
    path = tmp_path / "existing"
    path.write_bytes(b"old")

    def extended(p: Path) -> str:
        return prefix + (p.as_posix() if prefix.startswith("/") else str(p))

    def run(root: Path) -> None:
        with open(str(path) if extended_root else extended(path), "r+b", buffering=0) as f:
            f.write(b"bad")
            f.seek(0)
            f.write(b"old")

    result = record(Path(extended(tmp_path)) if extended_root else tmp_path, run)
    assert result.ops == (Write(1, 0, b"bad"), Write(1, 0, b"old"))


@_windows
def test_verbatim_ordinary_entries(tmp_path: Path) -> None:
    (tmp_path / "old").write_bytes(b"old")

    def run(root: Path) -> None:
        path = Path("\\\\?\\" + str(root))
        (path / "old").write_bytes(b"new")
        (path / "dir").mkdir()
        (path / "dir/file").write_bytes(b"data")

    result = record(tmp_path, run)
    assert result.ops == (
        Truncate(1, 0),
        Write(1, 0, b"new"),
        Link(0, "dir", 2, True),
        Link(2, "file", 3, False),
        Write(3, 0, b"data"),
    )
    assert replay(result) == {"old": b"new", "dir": None, "dir/file": b"data"}


@_windows
@pytest.mark.parametrize("component", [".", "..", "dir.", "dir ", "NUL", "con.txt", "COM1", "LPT9.log"])
def test_verbatim_ambiguous_component(tmp_path: Path, component: str) -> None:
    name = f"\\\\?\\{tmp_path.parent}\\{component}\\file"
    with pytest.raises(UnsupportedOperationError, match="cannot resolve"):
        record(tmp_path, lambda _: sys.audit("open", name, "w", os.O_WRONLY))


@_windows
def test_unc_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _recorder._verbatim(Path(r"\\server\share\dir")) == Path(r"\\?\UNC\server\share\dir")
    monkeypatch.setattr(os.path, "realpath", lambda p, **kw: str(p))
    assert _recorder._stored(Path(r"\\?\UNC\server\share\dir")) == Path(r"\\server\share\dir")


@pytest.mark.parametrize("event", ["_winapi.CreateProcess", "_posixsubprocess.fork_exec"])
def test_child_audit_events(tmp_path: Path, event: str) -> None:
    with pytest.raises(UnsupportedOperationError, match=event):
        record(tmp_path, lambda _: sys.audit(event))


def test_import_multiprocessing_during_run(tmp_path: Path) -> None:
    script = """
import sys
from pathlib import Path
from halfwrite._recorder import record
from halfwrite._errors import UnsupportedOperationError

def run(root):
    assert 'multiprocessing' not in sys.modules
    import multiprocessing as mp
    p = mp.get_context("spawn").Process(target=int)
    p.start()
    p.join(10)
    assert p.exitcode == 0

try:
    record(Path(sys.argv[1]), run)
except UnsupportedOperationError as exc:
    assert "CreateProcess" in str(exc) or "fork_exec" in str(exc)
else:
    raise AssertionError('missed child')
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, timeout=20)


@pytest.mark.parametrize("kind", ["pool", "executor", "forkserver"])
def test_child_workers(tmp_path: Path, kind: str) -> None:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    if kind == "forkserver" and kind not in mp.get_all_start_methods():
        pytest.skip("no forkserver")
    ctx: Any = mp.get_context("forkserver" if kind == "forkserver" else "spawn")
    if kind == "forkserver":
        warm = ctx.Process(target=int)
        warm.start()
        warm.join(10)
        assert warm.exitcode == 0

    def run(root: Path) -> None:
        if kind == "pool":
            with ctx.Pool(1) as pool:
                assert pool.apply_async(int, ("42",)).get(10) == 42
        else:
            with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as executor:
                assert executor.submit(int, "42").result(10) == 42

    with pytest.raises(UnsupportedOperationError, match="CreateProcess|fork_exec|forkserver"):
        record(tmp_path, run)


@pytest.mark.parametrize("inside", [True, False])
def test_opener_redirect(tmp_path: Path, inside: bool) -> None:
    folder = tmp_path / "folder"
    folder.mkdir()
    actual, nominal = folder / "actual", tmp_path / "nominal"
    if not inside:
        actual, nominal = nominal, actual
    actual.write_bytes(b"old")

    def run(root: Path) -> None:
        with open(nominal, "r+b", opener=lambda _, flags: os.open(actual, flags)) as stream:
            assert stream.name == str(nominal)
            stream.write(b"bad")
            stream.seek(0)
            stream.write(b"old")
            stream.truncate(3)

    result = record(folder, run)
    expected = (Write(1, 0, b"bad"), Write(1, 0, b"old"), Truncate(1, 3))
    assert result.ops == (expected if inside else ())
    assert actual.read_bytes() == b"old" and not nominal.exists()


def test_unresolved_audit_directory(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedOperationError, match="os.remove.*dir_fd"):
        record(tmp_path, lambda _: sys.audit("os.remove", "missing", 1234567))


@_posix
def test_unresolved_dir_fd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "inside"
    root.mkdir()
    fd = os.open(tmp_path, os.O_RDONLY)
    monkeypatch.chdir(tmp_path.parent)

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise OSError("no descriptor path")

    if sys.platform == "darwin":
        import fcntl

        monkeypatch.setattr(fcntl, "fcntl", unavailable)
    else:
        monkeypatch.setattr(os, "readlink", unavailable)

    def run(_: Path) -> None:
        os.mkdir("inside/sub", dir_fd=fd)
        os.rmdir("inside/sub", dir_fd=fd)

    try:
        with pytest.raises(UnsupportedOperationError, match="dir_fd"):
            record(root, run)
    finally:
        os.close(fd)


@_posix
def test_resolved_parent_dir_fd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "inside"
    root.mkdir()
    monkeypatch.chdir(tmp_path.parent)
    fd = os.open(tmp_path, os.O_RDONLY)
    try:
        record(root, lambda _: os.mkdir("sibling", dir_fd=fd))
        with pytest.raises(UnsupportedOperationError, match="dir_fd"):
            record(root, lambda _: os.mkdir("inside/sub", dir_fd=fd))
    finally:
        os.close(fd)


@pytest.mark.parametrize("relative", [False, True])
def test_sqlite_file_uri(tmp_path: Path, relative: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path.parent)
    root = tmp_path / "my folder"
    root.mkdir()
    path = root / "my db"
    path.touch()
    uri = "file:" + path.relative_to(Path.cwd()).as_posix().replace(" ", "%20") if relative else path.as_uri()
    with pytest.raises(UnsupportedOperationError, match="sqlite3.connect.*my db"):
        record(root, lambda _: sqlite3.connect(uri + "?mode=rw#fragment", uri=True).close())


def test_sqlite_memory_and_outside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    def run(root: Path) -> None:
        for uri in (
            ":memory:",
            "file::memory:?cache=shared",
            "file:mem?mode=memory",
            (root.parent / "outside").as_uri(),
        ):
            sqlite3.connect(uri, uri=True).close()

    assert not record(tmp_path, run).ops


def test_unknown_sqlite_location(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedOperationError, match="sqlite3.connect"):
        record(tmp_path, lambda _: sys.audit("sqlite3.connect", "file://unknown-host/path/db"))


def test_replace_spelling(tmp_path: Path) -> None:
    (tmp_path / "Config.json").write_bytes(b"old")
    if not (tmp_path / "config.json").exists():
        pytest.skip("case-sensitive volume")
    (tmp_path / "tmp").write_bytes(b"new")
    result = record(tmp_path, lambda root: os.replace(root / "tmp", root / "config.json"))
    actual = next(tmp_path.iterdir()).name
    assert result.ops == (
        Rename(0, "tmp", 0, actual, replaced="Config.json" if actual == "config.json" else ""),
    )
    assert replay(result) == {actual: b"new"}


def test_replay_replaced_spelling() -> None:
    from halfwrite._ops import Recording

    op = Rename(0, "tmp", 0, "config", replaced="Config")
    assert replay(Recording({1: b"x", 2: b"y"}, {0: {"Config": 1, "tmp": 2}}, (op,))) == {"config": b"y"}


@pytest.mark.parametrize("action", ["write", "truncate", "dup", "dup2"])
def test_untracked_handle(tmp_path: Path, action: str) -> None:
    handles: list[Any] = []
    record(tmp_path, lambda root: handles.append(open(root / "held", "w+b", buffering=0)))

    with handles[0] as handle:
        handle.write(b"a")
        handle.seek(0)

        def run(root: Path) -> None:
            if action == "write":
                handle.write(b"a")
            elif action == "truncate":
                handle.truncate(1)
            elif action == "dup":
                os.close(os.dup(handle.fileno()))
            else:
                with open(os.devnull, "wb") as other:
                    os.dup2(handle.fileno(), other.fileno())

        with pytest.raises(UnsupportedOperationError, match=f"{action}.*untracked descriptor.*held"):
            record(tmp_path, run)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS case resolution")
def test_dangling_sibling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "Folder"
    root.mkdir()
    lower = tmp_path / "folder"
    if not lower.exists():
        pytest.skip("case-sensitive volume")
    broken = tmp_path / "dangling"
    broken.symlink_to(tmp_path / "missing")
    original = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda p: iter([broken, root]) if p == tmp_path else original(p))
    assert _recorder._stored(lower) == root.resolve()


@pytest.mark.parametrize("audit", [True, False])
def test_unknown_path_classification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, audit: bool) -> None:
    original = _recorder._stored
    p = tmp_path / "uncertain"
    p.write_bytes(b"a")

    def fail(path: Path) -> Path:
        if path.name == p.name:
            raise PermissionError("cannot resolve")
        return original(path)

    monkeypatch.setattr(_recorder, "_stored", fail)

    def run(root: Path) -> None:
        assert p.read_bytes() == b"a"
        if audit:
            sys.audit("os.remove", str(p), -1)
        else:
            with open(p, "r+b") as f:
                f.write(b"a")

    with pytest.raises(UnsupportedOperationError, match="uncertain"):
        record(tmp_path, run)


def test_unclassifiable_fd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = os.fstat
    with open(tmp_path / "fd", "w+b") as f:
        f.write(b"x")
        f.seek(0)
        target = f.fileno()

        def fail(fd: int) -> os.stat_result:
            if fd == target:
                raise OSError("cannot identify")
            return original(fd)

        monkeypatch.setattr(os, "fstat", fail)
        with pytest.raises(UnsupportedOperationError, match="os.write"):
            record(tmp_path, lambda root: os.write(f.fileno(), b"x"))


def test_active_forkserver_address(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    server = ModuleType("multiprocessing.forkserver")
    vars(server)["_forkserver"] = SimpleNamespace(_forkserver_address="/tmp/test-forkserver")
    monkeypatch.setitem(sys.modules, server.__name__, server)
    record(tmp_path, lambda root: sys.audit("socket.connect", None, "/tmp/ordinary"))
    with pytest.raises(UnsupportedOperationError, match="forkserver"):
        record(tmp_path, lambda root: sys.audit("socket.connect", None, "/tmp/test-forkserver"))


def test_descriptor_stat_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "data"
    path.write_bytes(b"a")
    original = os.stat

    def fail(p: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if p == path:
            raise PermissionError("no identity")
        return original(p, *args, **kwargs)

    with open(path, "r+b") as f:

        def run(_: Path) -> None:
            with monkeypatch.context() as patch:
                patch.setattr(os, "stat", fail)
                os.write(f.fileno(), b"a")

        with pytest.raises(UnsupportedOperationError, match="os.write"):
            record(tmp_path, run)


def test_index_descriptor(tmp_path: Path) -> None:
    class Handle:
        def __index__(self) -> int:
            return f.fileno()

    with open(tmp_path / "data", "w+b") as f:
        f.write(b"a")
        f.seek(0)
        fd: Any = Handle()
        with pytest.raises(UnsupportedOperationError, match="os.write"):
            record(tmp_path, lambda _: os.write(fd, b"a"))


def test_fsync_file_object(tmp_path: Path) -> None:
    sub = tmp_path / "in"
    sub.mkdir()

    def run(root: Path) -> None:
        for folder in (root, root.parent):
            with open(folder / "data", "wb") as f:
                handle: Any = f
                os.fsync(handle)

    assert record(sub, run).ops == (Link(0, "data", 1, False), SyncFile(1))


def test_fullfsync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("fcntl")
    late = ModuleType("late_fcntl")
    calls: list[tuple[object, ...]] = []

    class Index:
        def __init__(self, value: int):
            self.value = value

        def __index__(self) -> int:
            value, self.value = self.value, -1
            return value

    def original(*args: object) -> int:
        calls.append(args)
        if args[-1] == "fail":
            raise OSError("sync failed")
        return 7

    vars(module).update(fcntl=original, F_FULLFSYNC=51, F_BARRIERFSYNC=85, F_GETPATH=50)
    monkeypatch.setitem(sys.modules, "fcntl", module)
    monkeypatch.setattr(sys, "platform", "darwin")

    def run(root: Path) -> None:
        import fcntl

        monkeypatch.setitem(sys.modules, late.__name__, late)
        exec("from fcntl import fcntl", vars(late))
        with (root / "file").open("wb") as f:
            fd = f.fileno()
            assert late.fcntl(Index(fd), Index(51)) == 7
            assert fcntl.fcntl(f, 51, 0) == 7
            with pytest.raises(OSError, match="sync failed"):
                fcntl.fcntl(fd, 51, "fail")
            fcntl.fcntl(fd, fcntl.F_BARRIERFSYNC)
            fcntl.fcntl(fd, fcntl.F_GETPATH, b"path")
            assert calls == [(fd, 51), (fd, 51, 0), (fd, 51, "fail"), (fd, 85), (fd, 50, b"path")]

    assert record(tmp_path, run).ops == (Link(0, "file", 1, False), SyncFile(1), SyncFile(1))
    assert late.fcntl is module.fcntl is original


def test_fullfsync_directory_and_unknown_fd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with (tmp_path / "file").open("wb") as stream:
        rec = _recorder._Recorder(tmp_path, None)
        directory = _recorder._Descriptor(0, os.O_RDONLY, tmp_path.stat())
        monkeypatch.setattr(rec, "descriptor", lambda fd: directory if fd == 999999 else None)
        fcntl = _recorder._watch_fullfsync(lambda fd, cmd: 0, 51)
        with monkeypatch.context() as patch:
            patch.setattr(_recorder, "_active", rec)
            fcntl(999999, 51)
            fcntl(stream, 51)
        assert rec.ops == [SyncDir(0)]
        with pytest.raises(UnsupportedOperationError, match="untracked descriptor"):
            rec.finish()


@_darwin
def test_real_fullfsync(tmp_path: Path) -> None:
    import fcntl

    original = fcntl.fcntl

    def run(root: Path) -> None:
        with (root / "file").open("wb") as f:
            fcntl.fcntl(f, fcntl.F_FULLFSYNC)
            early_fcntl(f.fileno(), fcntl.F_FULLFSYNC)

    assert record(tmp_path, run).ops == (Link(0, "file", 1, False), SyncFile(1), SyncFile(1))
    assert early_fcntl is fcntl.fcntl is original


@_darwin
def test_failed_fullfsync(tmp_path: Path) -> None:
    import fcntl

    def run(root: Path) -> None:
        with pytest.raises(OSError):
            fcntl.fcntl(999999, fcntl.F_FULLFSYNC)

    assert not record(tmp_path, run).ops


@_darwin
def test_untracked_fullfsync(tmp_path: Path) -> None:
    import fcntl

    with (tmp_path / "file").open("wb") as f:
        with pytest.raises(UnsupportedOperationError, match="untracked descriptor"):
            record(tmp_path, lambda root: fcntl.fcntl(f, fcntl.F_FULLFSYNC))


def test_open_identity_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "existing"
    p.touch()

    def fail(fd: int) -> os.stat_result:
        raise OSError("cannot identify")

    def run(root: Path) -> None:
        with monkeypatch.context() as patch:
            patch.setattr(os, "fstat", fail)
            fd = os.open(p, os.O_WRONLY)
            os.close(fd)

    with pytest.raises(UnsupportedOperationError, match="os.open.*existing"):
        record(tmp_path, run)


@_posix
def test_preopened_unlinked_descriptor(tmp_path: Path) -> None:
    path = tmp_path / "data"
    with open(path, "wb") as f:

        def run(root: Path) -> None:
            path.unlink()
            os.write(f.fileno(), b"would matter if unlink is lost")

        with pytest.raises(UnsupportedOperationError, match="os.write.*data"):
            record(tmp_path, run)


@_posix
def test_outside_relative_open_dir_fd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sub = tmp_path / "root"
    sub.mkdir()
    monkeypatch.chdir(sub)
    fd = os.open(tmp_path, os.O_RDONLY)
    try:

        def run(root: Path) -> None:
            file = os.open("sibling", os.O_CREAT | os.O_WRONLY, dir_fd=fd)
            os.close(file)

        assert not record(sub, run).ops
    finally:
        os.close(fd)


@_posix
def test_unwrapped_relative_open_without_audited_dir_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    bypass = os.open
    (root / "data").touch()
    fd = os.open(root, os.O_RDONLY)
    try:
        with pytest.raises(UnsupportedOperationError, match="open.*dir_fd"):
            record(root, lambda _: os.close(bypass("data", os.O_WRONLY, dir_fd=fd)))
    finally:
        os.close(fd)


def test_unknown_size_before_truncate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "data"
    path.write_bytes(b"a")

    def run(root: Path) -> None:
        with monkeypatch.context() as patch:
            patch.setattr(_recorder, "_stat", lambda *args: None)
            fd = os.open(path, os.O_WRONLY | os.O_TRUNC)
        try:
            os.write(fd, b"a")
        finally:
            os.close(fd)

    with pytest.raises(UnsupportedOperationError, match="os.open.*data"):
        record(tmp_path, run)


def test_pathlike_converted_once(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    inside = root / "inside"
    outside.write_bytes(b"outside")
    inside.write_bytes(b"inside")

    class ChangingPath:
        calls = 0

        def __fspath__(self) -> str:
            self.calls += 1
            return str(outside if self.calls == 1 else inside)

    name = ChangingPath()

    def run(folder: Path) -> None:
        fd = os.open(name, os.O_WRONLY | os.O_TRUNC)
        os.close(fd)

    assert not record(root, run).ops
    assert name.calls == 1 and outside.read_bytes() == b"" and inside.read_bytes() == b"inside"


@pytest.mark.parametrize("mode, buffering", [("r+b", 0), ("r+b", -1), ("r+", -1)])
def test_file_truncate_accepts_index_objects(tmp_path: Path, mode: str, buffering: int) -> None:
    class Index:
        def __index__(self) -> int:
            return 2

    (tmp_path / "data").write_bytes(b"abc")

    def run(root: Path) -> None:
        with open(root / "data", mode, buffering) as f:
            f.truncate(Index())  # type: ignore[arg-type]

    (op,) = record(tmp_path, run).ops
    assert isinstance(op, Truncate) and type(op.size) is int and op.size == 2


def test_truncate_accepts_a_path_proxy(tmp_path: Path) -> None:
    class Proxy:
        def __fspath__(self) -> str:
            return str(tmp_path / "data")

        def __getattr__(self, name: str) -> None:
            return None

    (tmp_path / "data").write_bytes(b"abc")
    proxy: Any = Proxy()
    assert len(record(tmp_path, lambda root: os.truncate(proxy, 1)).ops) == 1


def test_working_directory_change_while_opening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "data").write_bytes(b"old")
    monkeypatch.chdir(outside)

    def run(_: Path) -> None:
        # Binary line buffering warns before the file is opened.
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = lambda *args, **kwargs: os.chdir(root)
            with open("data", "wb", buffering=1) as f:
                f.write(b"old")

    with pytest.raises(UnsupportedOperationError):
        record(root, run)


@pytest.mark.skipif(os.name != "nt", reason="Windows device namespace")
@pytest.mark.parametrize("device", ["pipe", "mailslot"])
def test_parent_reference_leaves_the_device_namespace(tmp_path: Path, device: str) -> None:
    (tmp_path / "data").write_bytes(b"old")
    name = f"\\\\.\\{device}\\..\\{tmp_path}\\data"

    def run(root: Path) -> None:
        with open(name, "r+b", buffering=0) as f:
            f.write(b"bad")
            f.seek(0)
            f.write(b"old")

    assert record(tmp_path, run).ops == (Write(1, 0, b"bad"), Write(1, 0, b"old"))


def _start(action: Callable[[], object]) -> tuple[threading.Thread, Future[object]]:
    done: Future[object] = Future()

    def execute() -> None:
        try:
            done.set_result(action())
        except BaseException as exc:
            done.set_exception(exc)

    thread = threading.Thread(target=execute, daemon=True)
    thread.start()
    return thread, done


def _worker(action: Callable[[], object]) -> object:
    thread, done = _start(action)
    thread.join(3)
    assert not thread.is_alive()
    return done.result(0)


def test_worker_file_handoff(tmp_path: Path) -> None:
    release = threading.Event()

    def run(root: Path) -> None:
        pool = ThreadPoolExecutor(2)
        try:
            with (root / "data").open("wb") as stream:
                ready = threading.Event()

                def first() -> None:
                    stream.write(b"first")
                    stream.flush()
                    ready.set()
                    assert release.wait(3)

                writer = pool.submit(first)
                assert ready.wait(3)
                pool.submit(stream.write, b"second").result(3)
                pool.submit(stream.flush).result(3)
                release.set()
                writer.result(3)
        finally:
            release.set()
            pool.shutdown(wait=False)

    result = record(tmp_path, run)
    assert result.threads == 3
    assert result == replace(result, threads=1)
    assert result.ops == (Link(0, "data", 1, False), Write(1, 0, b"first"), Write(1, 5, b"second"))


def test_worker_user_hooks(tmp_path: Path) -> None:
    calls: list[str] = []

    def cooperate(name: str) -> None:
        calls.append(name)
        _worker(lambda: (tmp_path / name).write_bytes(b"x"))

    class Name:
        def __fspath__(self) -> str:
            cooperate("path")
            return str(tmp_path / "data")

    class Index:
        def __index__(self) -> int:
            cooperate("index")
            return 0

    class Buffer:
        def __buffer__(self, flags: int) -> memoryview:
            cooperate("buffer")
            return memoryview(b"data")

    class Buffers:
        def __iter__(self) -> Any:
            cooperate("buffers")
            yield b"v"

    def opener(name: str, flags: int) -> int:
        cooperate("opener")
        return os.open(name, flags)

    def run(root: Path) -> None:
        with open(Name(), "wb", buffering=0, opener=opener) as stream:

            class Handle:
                def fileno(self) -> int:
                    cooperate("fileno")
                    return stream.fileno()

            os.lseek(stream.fileno(), Index(), os.SEEK_SET)
            if sys.version_info >= (3, 12):
                stream.write(Buffer())
            if hasattr(os, "writev"):
                vars(os)["writev"](stream.fileno(), Buffers())
            os.fsync(Handle())

    record(tmp_path, run)
    expected = ["path", "opener", "index"]
    if sys.version_info >= (3, 12):
        expected.append("buffer")
    if hasattr(os, "writev"):
        expected.append("buffers")
    assert calls == [*expected, "fileno"]


@pytest.mark.parametrize("kind", ["read", "write", "fifo"])
def test_worker_blocking_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    if kind == "fifo" and os.name != "posix":
        pytest.skip("POSIX FIFO")
    folder = tmp_path / "root"
    folder.mkdir()
    fifo = tmp_path / "fifo"
    close, write, native_open = os.close, os.write, os.open
    entered = threading.Event()
    if kind == "fifo":
        vars(os)["mkfifo"](fifo)
    reader, writer = os.pipe()
    name = "open" if kind == "fifo" else kind
    native = getattr(os, name)

    def observed(*args: Any, **kw: Any) -> Any:
        if args[0] in (reader, writer, str(fifo)):
            entered.set()
        return native(*args, **kw)

    monkeypatch.setattr(os, name, observed)

    def block() -> None:
        if kind == "read":
            assert os.read(reader, 1) == b"x"
        elif kind == "write":
            os.write(writer, b"x" * (1 << 20))
        else:
            os.close(os.open(fifo, os.O_RDONLY))

    def run(root: Path) -> None:
        thread, done = _start(block)
        try:
            assert entered.wait(3)
            _worker(lambda: (root / "data").write_bytes(b"ok"))
        finally:
            if kind == "read":
                write(writer, b"x")
            elif kind == "write":
                close(reader)
            else:
                peer = native_open(fifo, os.O_RDWR | vars(os)["O_NONBLOCK"])
            thread.join(3)
            if kind == "fifo":
                os.close(peer)
        assert not thread.is_alive()
        try:
            done.result(0)
        except OSError:
            if kind != "write":
                raise

    try:
        assert record(folder, run).ops[-1] == Write(1, 0, b"ok")
    finally:
        if kind != "write":
            os.close(reader)
        os.close(writer)


def test_worker_reuse_after_untracked_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    close = os.close
    target = os.open(os.devnull, os.O_WRONLY)
    closed, reused = threading.Event(), threading.Event()

    def delayed(fd: int) -> None:
        close(fd)
        if fd == target and not closed.is_set():
            closed.set()
            assert reused.wait(3)

    monkeypatch.setattr(os, "close", delayed)

    def run(root: Path) -> None:
        thread, done = _start(lambda: os.close(target))
        assert closed.wait(3)
        fd = os.open(root / "reused", os.O_CREAT | os.O_WRONLY | _BINARY)
        if fd != target:
            os.dup2(fd, target)
            os.close(fd)
        try:
            reused.set()
            thread.join(3)
            done.result(0)
            os.write(target, b"new")
        finally:
            os.close(target)

    assert record(tmp_path, run).ops[-1] == Write(1, 0, b"new")


def test_worker_shared_position(tmp_path: Path) -> None:
    (tmp_path / "data").write_bytes(b"abcdefgh")

    def run(root: Path) -> None:
        with (root / "data").open("r+b", buffering=0) as raw:
            fd = raw.fileno()
            _worker(lambda: os.lseek(fd, 1, os.SEEK_SET))
            assert _worker(lambda: os.read(fd, 2)) == b"bc"
            raw.write(b"X")
            _worker(lambda: raw.seek(2))
            assert _worker(lambda: raw.readinto(bytearray(3))) == 3
            os.write(fd, b"Y")
            assert _worker(raw.readall) == b"gh"
            os.write(fd, b"Z")

    assert record(tmp_path, run).ops == (Write(1, 3, b"X"), Write(1, 5, b"Y"), Write(1, 8, b"Z"))


def test_worker_chdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path.parent)

    def run(root: Path) -> None:
        _worker(lambda: os.chdir(root))
        Path("relative").write_bytes(b"data")
        if hasattr(os, "fchdir"):
            fd = os.open(root.parent, os.O_RDONLY)
            try:
                _worker(lambda: vars(os)["fchdir"](fd))
            finally:
                os.close(fd)

    assert record(tmp_path, run).ops[-1] == Write(1, 0, b"data")


def test_worker_idle_executors(tmp_path: Path) -> None:
    old = ThreadPoolExecutor(1, thread_name_prefix="old")

    def run(root: Path) -> None:
        nonlocal new
        new = ThreadPoolExecutor(1, thread_name_prefix="new")
        old.submit((root / "data").write_bytes, b"x").result(3)
        new.submit(int).result(3)

    new: ThreadPoolExecutor
    try:
        old.submit(int).result(3)
        with pytest.raises(UnsupportedOperationError) as caught:
            record(tmp_path, run)
        message = str(caught.value)
        assert "old_0" in message and "new_0" in message
        assert "join" in message and "shut down" in message
    finally:
        old.shutdown(wait=False)
        new.shutdown(wait=False)


@pytest.mark.parametrize("late", [True, False])
def test_worker_ends_after_return(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, late: bool) -> None:
    returned = threading.Event()
    enumerate_threads = threading.enumerate

    def observe() -> list[threading.Thread]:
        rec = _recorder._active
        if rec and rec.returned:
            returned.set()
        return enumerate_threads()

    monkeypatch.setattr(threading, "enumerate", observe)

    def finish() -> None:
        assert returned.wait(3)
        if late:
            (tmp_path / "late").write_bytes(b"x")

    def run(root: Path) -> None:
        nonlocal thread, done
        (root / "data").write_bytes(b"x")
        thread, done = _start(finish)

    thread: threading.Thread
    done: Future[object]
    if late:
        with pytest.raises(UnsupportedOperationError, match="late.*run returned"):
            record(tmp_path, run)
    else:
        assert record(tmp_path, run).threads == 1
    assert not thread.is_alive()
    done.result(0)


def test_worker_exception_skips_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entered, release = threading.Event(), threading.Event()
    original = os.write
    error = RuntimeError("failed")
    events: list[Op] = []
    joins: list[float | None] = []

    class Name:
        def __fspath__(self) -> str:
            entered.set()
            assert release.wait(3)
            return str(tmp_path / "after")

    def run(root: Path) -> None:
        nonlocal thread, done
        thread, done = _start(lambda: os.close(os.open(Name(), os.O_CREAT | os.O_WRONLY)))
        assert entered.wait(3)
        monkeypatch.setattr(thread, "join", joins.append)
        raise error

    thread: threading.Thread
    done: Future[object]
    try:
        with pytest.raises(RuntimeError) as caught:
            record(tmp_path, run, on_op=lambda _, op: events.append(op))
        assert caught.value is error and not joins and thread.is_alive()
        assert os.write is original and _recorder._active is None
    finally:
        release.set()
        threading.Thread.join(thread, 3)
    done.result(0)
    assert (tmp_path / "after").exists() and not events


def test_worker_raw_thread(tmp_path: Path) -> None:
    done = threading.Event()

    def run(root: Path) -> None:
        _thread.start_new_thread(done.set, ())
        assert done.wait(3)

    with pytest.raises(UnsupportedOperationError, match="_thread.start_new_thread"):
        record(tmp_path, run)


def test_worker_subinterpreter(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedOperationError, match="subinterpreter"):
        record(tmp_path, lambda _: sys.audit("cpython.PyInterpreterState_New"))


@pytest.mark.parametrize("call", ["write", "dup", "dup2", "fullfsync", "sendfile"])
def test_race_untracked_reuse(tmp_path: Path, call: str) -> None:
    root = tmp_path / "root"
    root.mkdir()
    path = root / "data"
    path.write_bytes(b"old")
    write, dup, dup2 = os.write, os.dup, os.dup2

    with path.open("r+b") as held, open(os.devnull, "wb") as outside:
        fd = held.fileno()

        def reuse(number: int) -> None:
            # The syscall succeeded, but its wrapper has not returned.
            os.dup2(outside.fileno(), number)
            path.write_bytes(b"old")

        def delayed(*args: Any) -> int:
            if call in ("dup", "dup2"):
                result = dup(*args) if call == "dup" else dup2(*args)
                _worker(lambda: reuse(result))
            else:
                result = 0 if call == "fullfsync" else write(fd, b"bad")
                _worker(lambda: reuse(fd))
            return result

        def run(_: Path) -> None:
            wrapped = _recorder._intercept(call, delayed)
            if call == "fullfsync":
                _recorder._watch_fullfsync(delayed, 51)(fd, 51)
            elif call == "dup":
                os.close(wrapped(fd))
            elif call == "dup2":
                with open(os.devnull, "wb") as target:
                    wrapped(fd, target.fileno())
            elif call == "sendfile":
                wrapped(fd, outside.fileno(), 0, 3)
            else:
                wrapped(fd, b"bad")

        with pytest.raises(UnsupportedOperationError, match="untracked descriptor.*data"):
            record(root, run)


def test_race_pipe_closed_after_write(tmp_path: Path) -> None:
    read, write = os.pipe()
    native = os.write

    def delayed(fd: int, data: bytes) -> int:
        count = native(fd, data)
        _worker(lambda: os.close(fd))
        return count

    try:
        record(tmp_path, lambda _: _recorder._intercept("write", delayed)(write, b"x"))
    finally:
        os.close(read)


def test_race_double_raw_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    waiting = threading.Event()
    main = threading.current_thread()

    def run(root: Path) -> None:
        raw = (root / "first").open("wb", buffering=0)
        fd = raw.fileno()
        lock = _recorder._state_lock

        class Gate:
            def __enter__(self) -> None:
                if threading.current_thread() is not main:
                    waiting.set()
                assert lock.acquire(timeout=3)

            def __exit__(self, *args: object) -> None:
                lock.release()

        monkeypatch.setattr(_recorder, "_state_lock", Gate())
        # Stop the competing close exactly at its first lock acquisition.
        with lock:
            thread, done = _start(raw.close)
            assert waiting.wait(3)
            raw.close()
            other = os.open(root / "second", os.O_CREAT | os.O_WRONLY | _BINARY)
            if other != fd:
                os.dup2(other, fd)
                os.close(other)
        try:
            thread.join(3)
            done.result(0)
            os.write(fd, b"new")
        finally:
            os.close(fd)

    assert record(tmp_path, run).ops[-1] == Write(2, 0, b"new")


def test_race_preexisting_writable_users(tmp_path: Path) -> None:
    path = tmp_path / "data"
    path.write_bytes(b"old")
    names = ("opening", "reading", "wrapping")
    pools = [ThreadPoolExecutor(1, thread_name_prefix=name) for name in names]

    def run(root: Path) -> None:
        with path.open("r+b", buffering=0) as stream:
            os.close(pools[0].submit(os.open, path, os.O_RDWR).result(3))
            pools[1].submit(stream.read, 1).result(3)
            pools[2].submit(lambda: open(stream.fileno(), "wb", closefd=False).close()).result(3)

    try:
        for pool in pools:
            pool.submit(int).result(3)
        with pytest.raises(UnsupportedOperationError) as caught:
            record(tmp_path, run)
        for name in names:
            assert name in str(caught.value)
    finally:
        for pool in pools:
            pool.shutdown(wait=False)

    def joined(root: Path) -> None:
        with path.open("r+b") as stream:
            _worker(lambda: os.lseek(stream.fileno(), 0, os.SEEK_SET))
            stream.write(b"new")

    assert record(tmp_path, joined).threads == 1


@pytest.mark.parametrize("call", ["posix_fallocate", "sendfile", "copy_file_range", "splice"])
def test_race_failed_unsupported_call(tmp_path: Path, call: str) -> None:
    def failed(*args: Any) -> int:
        raise OSError("failed")

    def run(root: Path) -> None:
        with (root / "data").open("w+b") as stream:
            fd = stream.fileno()
            args = (fd, 0, 1) if call == "posix_fallocate" else (fd, fd, 1)
            if call == "sendfile":
                args = (fd, fd, None, 1)
            with pytest.raises(OSError, match="failed"):
                _recorder._intercept(call, failed)(*args)
            if hasattr(os, call):
                # Exercise the native error path too, where available.
                invalid = (fd, -1, 0, 1) if call == "sendfile" else (-1, fd, 1)
                if call == "posix_fallocate":
                    invalid = (fd, 0, -1)
                with pytest.raises(OSError):
                    getattr(os, call)(*invalid)

    assert record(tmp_path, run).ops == (Link(0, "data", 1, False),)


@pytest.mark.parametrize("call", ["sendfile", "copy_file_range", "splice"])
@pytest.mark.parametrize("keyword", [False, True])
def test_race_explicit_source_offset(tmp_path: Path, call: str, keyword: bool) -> None:
    transfer = _recorder._intercept(call, lambda *args, **kw: 0)

    def run(root: Path) -> None:
        with (root / "data").open("w+b") as stream, open(os.devnull, "wb") as outside:
            src, dst = stream.fileno(), outside.fileno()
            if call == "sendfile":
                if keyword:
                    transfer(dst, src, offset=0, count=1)
                else:
                    transfer(dst, src, 0, 1)
            elif keyword:
                transfer(src, dst, 1, offset_src=0)
            else:
                transfer(src, dst, 1, 0)

    assert record(tmp_path, run).ops == (Link(0, "data", 1, False),)

    def implicit(root: Path) -> None:
        with (root / "data").open("r+b") as stream, open(os.devnull, "wb") as outside:
            src, dst = stream.fileno(), outside.fileno()
            if call == "sendfile":
                transfer(dst, src, None, 1)
            else:
                transfer(src, dst, 1)

    with pytest.raises(UnsupportedOperationError, match="shared file position"):
        record(tmp_path, implicit)


@pytest.mark.parametrize("call", ["raw", "readinto", "readv", "preadv"])
def test_race_release_failed_reads(tmp_path: Path, call: str) -> None:
    def failed(*args: Any) -> int:
        raise OSError("failed")

    def run(root: Path) -> None:
        data = bytearray(4)
        with (root / "write-only").open("wb", buffering=0) as stream:
            fd = stream.fileno()
            with pytest.raises(OSError) as caught:
                if call == "raw":
                    stream.readinto(data)
                else:
                    read = getattr(os, call, _recorder._intercept(call, failed))
                    offset = (0,) if call == "preadv" else ()
                    read(fd, data if call == "readinto" else [data], *offset)
            data.extend(b"resizable")
            assert caught.traceback

    record(tmp_path, run)


def _after_failed_run(
    root: Path,
    action: Callable[[], object],
    entered: threading.Event,
    resume: threading.Event,
    monkeypatch: pytest.MonkeyPatch,
    exercise: Callable[[], None] | None = None,
) -> None:
    # Release only when the next record polls, never on a timer.
    def first(_: Path) -> None:
        nonlocal worker, done
        worker, done = _start(action)
        assert entered.wait(3)
        raise ValueError("stop")

    def release(_: float = 0) -> None:
        if threading.current_thread() is worker:
            return
        resume.set()
        worker.join(3)
        done.result(0)

    def second(path: Path) -> None:
        early = not done.done()
        if exercise is not None:
            exercise()
        else:
            (path / "saved").write_bytes(b"ok")
        assert not early, "started a new recording during an intercepted call"

    worker: threading.Thread
    done: Future[object]
    with pytest.raises(ValueError, match="stop"):
        record(root, first)
    monkeypatch.setattr(_recorder, "time", SimpleNamespace(monotonic=time.monotonic, sleep=release))
    try:
        assert record(root, second).ops[-1] == Write(1, 0, b"ok")
    finally:
        release()


@pytest.mark.parametrize("case", ["reuse", "stat", "move", "sendfile", "dup2", "audit", "pending"])
def test_startup_prior_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    root = tmp_path / "root"
    root.mkdir()
    entered, resume = threading.Event(), threading.Event()
    native_write, native_seek, native_dup2 = os.write, os.lseek, os.dup2
    original_issue = _recorder._Recorder.issue
    stat_fd, native_read = os.fstat, os.read
    performed, closed = threading.Event(), threading.Event()
    reused = threading.Event()

    def pause() -> None:
        entered.set()
        assert resume.wait(3)

    def issue(rec: _recorder._Recorder, message: str) -> None:
        pause()
        original_issue(rec, message)

    def fail(fd: int) -> os.stat_result:
        if fd == number and not entered.is_set():
            raise OSError("no identity")
        return stat_fd(fd)

    def delayed(*args: Any) -> int:
        if case == "pending":
            count = native_write(*args)
            pause()
            return count
        pause()
        if case == "move":
            result = native_seek(*args)
        elif case == "dup2":
            result = native_dup2(*args)
        elif case == "sendfile":
            # Consume from the secondary descriptor without requiring a socket.
            result = len(native_read(args[1], 1))
        else:
            result = native_write(*args)
        performed.set()
        if reused.is_set():
            assert closed.wait(3)
        return result

    def reuse() -> None:
        # On the old recorder the previous worker reaches the new file,
        # then loses its number before the wrapper returns.
        with (root / "saved").open("w+b", buffering=0) as target:
            os.dup2(target.fileno(), number)
            reused.set()
            try:
                resume.set()
                assert performed.wait(3)
            finally:
                os.close(number)
                native_dup2(outside.fileno(), number)
                closed.set()
            target.seek(0)
            target.truncate()
            target.write(b"ok")

    def worker() -> None:
        if case == "audit":
            sys.audit("os.system", "unused")
        elif case == "move":
            _recorder._intercept("lseek", delayed)(number, 0, os.SEEK_SET)
        elif case == "sendfile":
            _recorder._intercept("sendfile", delayed)(outside.fileno(), number, None, 1)
        elif case == "dup2":
            _recorder._intercept("dup2", delayed)(outside.fileno(), number)
        else:
            _recorder._intercept("write", delayed)(number, b"bad")

    with (tmp_path / "other").open("w+b") as held, open(os.devnull, "wb") as outside:
        number = held.fileno()
        if case == "stat":
            monkeypatch.setattr(os, "fstat", fail)
        if case == "audit":
            monkeypatch.setattr(_recorder._Recorder, "issue", issue)
        exercise = None if case in ("audit", "pending") else reuse
        _after_failed_run(root, worker, entered, resume, monkeypatch, exercise)


@pytest.mark.parametrize(
    "call",
    [
        "os.open",
        "open",
        "os.write",
        "os.close",
        "fsync",
        "fullfsync",
        "chdir",
        "raw.write",
        "raw.close",
        "opener",
    ],
)
def test_startup_conversion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str) -> None:
    entered, resume = threading.Event(), threading.Event()
    root = tmp_path / "root"
    root.mkdir()
    path = tmp_path / "data"
    path.touch()
    monkeypatch.chdir(tmp_path)
    payload = _recorder._payload

    def pause() -> None:
        assert not entered.is_set()
        entered.set()
        assert resume.wait(3)

    class Name:
        def __fspath__(self) -> str:
            pause()
            return str(tmp_path if call == "chdir" else path)

    class Number:
        def __index__(self) -> int:
            pause()
            return raw.fileno()

        def fileno(self) -> int:
            return self.__index__()

    def opener(name: str, flags: int) -> int:
        pause()
        return os.dup(raw.fileno())

    def convert(data: Any) -> bytes:
        if data == b"bad":
            pause()
        return payload(data)

    def worker() -> None:
        number: Any = Number()
        if call == "os.open":
            os.close(os.open(Name(), os.O_WRONLY))
        elif call == "open":
            open(Name(), "wb").close()
        elif call == "opener":
            open(path, "r+b", opener=opener).close()
        elif call == "chdir":
            os.chdir(Name())
        elif call == "os.write":
            os.write(number, b"bad")
        elif call == "os.close":
            os.close(number)
        elif call == "fsync":
            os.fsync(number)
        elif call == "fullfsync":
            _recorder._watch_fullfsync(lambda fd, cmd: 0, 51)(number, 51)
        elif call == "raw.write":
            raw.write(b"bad")
        else:
            raw.close()

    fd = os.open(path, os.O_RDWR | _BINARY)
    with _recorder._Raw(fd, "r+b", closefd=call != "os.close") as raw:
        if call == "raw.write":
            monkeypatch.setattr(_recorder, "_payload", convert)
        if call == "raw.close":
            monkeypatch.setattr(raw, "flush", pause)
        _after_failed_run(root, worker, entered, resume, monkeypatch)


@pytest.mark.parametrize("kind", ["pipe", "opener", "path", pytest.param("fifo", marks=_posix)])
def test_startup_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    root = tmp_path / "root"
    root.mkdir()
    fifo = tmp_path / "fifo"
    if kind == "fifo":
        vars(os)["mkfifo"](fifo)
    start, entered, release = threading.Event(), threading.Event(), threading.Event()
    reader, writer = os.pipe()
    read, write, native_open = os.read, os.write, os.open

    def observed(*args: Any, **kw: Any) -> int:
        if args[0] == str(fifo):
            entered.set()
        return native_open(*args, **kw)

    def blocked(fd: int, size: int) -> bytes:
        if fd == reader:
            entered.set()
        return read(fd, size)

    def opener(name: str, flags: int) -> int:
        entered.set()
        assert release.wait(5)
        return native_open(os.devnull, flags)

    class Name:
        def __fspath__(self) -> str:
            entered.set()
            assert release.wait(5)
            return os.devnull

    def worker() -> None:
        assert start.wait(3)
        if kind == "pipe":
            assert os.read(reader, 1) == b"x"
        elif kind == "fifo":
            os.close(os.open(fifo, os.O_RDONLY))
        elif kind == "opener":
            open(os.devnull, "rb", opener=opener).close()
        else:
            os.close(os.open(Name(), os.O_RDONLY))

    def first(_: Path) -> None:
        start.set()
        assert entered.wait(3)

    monkeypatch.setattr(os, "open", observed)
    monkeypatch.setattr(os, "read", blocked)
    thread, done = _start(worker)
    thread.name = f"blocked-{kind}"
    calls: list[Path] = []
    peer = None
    try:
        # Already alive, no writes below root: only the next run must wait.
        assert not record(root, first).ops
        began = time.monotonic()
        with pytest.raises(UnsupportedOperationError, match=thread.name) as error:
            record(root, calls.append)
        assert time.monotonic() - began < 2
        assert "join" in str(error.value)
        assert ("read" if kind == "pipe" else "open") in str(error.value)
        assert not calls and os.open is observed and os.read is blocked
    finally:
        release.set()
        if kind == "pipe":
            write(writer, b"x")
        if kind == "fifo":
            peer = native_open(fifo, os.O_RDWR | vars(os)["O_NONBLOCK"])
        thread.join(3)
        if peer is not None:
            os.close(peer)
        os.close(writer)
        os.close(reader)
    done.result(0)
    record(root, calls.append)
    assert calls == [root]


@pytest.mark.parametrize("kind", ["wrapper", "raw", "loop"])
def test_startup_stale_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    entered, resume, stop = threading.Event(), threading.Event(), threading.Event()
    captured: list[Any] = []

    def capture(root: Path) -> None:
        captured.extend((os.lseek, (root / "data").open("w+b", buffering=0)))

    record(tmp_path, capture)
    root = tmp_path / "next"
    root.mkdir()
    seek, raw = captured

    class Index:
        def __index__(self) -> int:
            entered.set()
            assert resume.wait(3)
            return 0

    def worker() -> None:
        if kind == "raw":
            raw.seek(Index())
        else:
            seek(raw.fileno(), Index(), os.SEEK_SET)
        if kind == "loop":
            deadline = time.monotonic() + 4
            while not stop.is_set() and time.monotonic() < deadline:
                seek(raw.fileno(), 0, os.SEEK_SET)

    def poll(seconds: float) -> None:
        resume.set()
        time.sleep(seconds)

    with raw:
        thread, done = _start(worker)
        try:
            assert entered.wait(3)
            monkeypatch.setattr(_recorder, "time", SimpleNamespace(monotonic=time.monotonic, sleep=poll))
            record(root, lambda _: stop.set())
            assert resume.is_set()
        finally:
            stop.set()
            resume.set()
            thread.join(3)
        done.result(0)


def test_startup_own_nested_calls(tmp_path: Path) -> None:
    captured: list[Any] = []
    record(tmp_path, lambda _: captured.append(os.open))

    class Name:
        def __fspath__(self) -> str:
            assert len(_recorder._inflight) == 1
            result = record(tmp_path, lambda root: (root / "saved").write_bytes(b"ok"))
            assert result.ops[-1] == Write(1, 0, b"ok")
            return os.devnull

    os.close(captured[0](Name(), os.O_RDONLY))
    assert not _recorder._inflight


def test_startup_cleanup(tmp_path: Path) -> None:
    def interrupt(name: str, flags: int) -> int:
        active = _recorder._inflight.copy()
        with pytest.raises(OSError):
            os.close(-1)
        assert _recorder._inflight == active and active
        raise KeyboardInterrupt

    def run(root: Path) -> None:
        with pytest.raises(TypeError):
            os.write(object(), b"x")
        with pytest.raises(KeyboardInterrupt):
            open(root / "file", "wb", opener=interrupt)
        assert not _recorder._inflight

    record(tmp_path, run)
    assert not _recorder._inflight


def test_race_wrapping_untracked_fd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dup2 = os.dup2
    with (tmp_path / "held").open("wb") as held, open(os.devnull, "wb") as outside:

        class Reused(_recorder._Raw):
            def __init__(self, fd: int, mode: str, own: bool):
                super().__init__(fd, mode, own)
                dup2(outside.fileno(), fd)

        def run(root: Path) -> None:
            monkeypatch.setattr(_recorder, "_Raw", Reused)
            open(held.fileno(), "wb", buffering=0, closefd=False).close()

        with pytest.raises(UnsupportedOperationError, match="open.*untracked descriptor.*held"):
            record(tmp_path, run)


def test_race_pending_untracked_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    start, written, resume = threading.Event(), threading.Event(), threading.Event()
    path = tmp_path / "held"
    path.write_bytes(b"old")
    native = os.write

    def delayed(fd: int, data: bytes) -> int:
        count = native(fd, data)
        written.set()
        assert resume.wait(3)
        return count

    def worker() -> None:
        assert start.wait(3)
        _recorder._intercept("write", delayed)(held.fileno(), b"bad")

    def run(root: Path) -> None:
        start.set()
        assert written.wait(3)
        path.write_bytes(b"old")

    def join(timeout: float) -> None:
        resume.set()
        threading.Thread.join(thread, timeout)

    with path.open("r+b") as held:
        thread, done = _start(worker)
        monkeypatch.setattr(thread, "join", join)
        try:
            with pytest.raises(UnsupportedOperationError, match="os.write.*untracked descriptor.*held"):
                record(tmp_path, run)
        finally:
            join(3)
            done.result(0)


@pytest.mark.parametrize("case_only", [False, True])
def test_same_file_replace_with_sibling(tmp_path: Path, case_only: bool) -> None:
    (tmp_path / "Name").write_bytes(b"both")
    (tmp_path / "Alias").hardlink_to(tmp_path / "Name")
    insensitive = (tmp_path / "name").exists()
    if case_only and not insensitive:
        pytest.skip("case-sensitive volume")
    dest = "name" if case_only else "alias" if insensitive else "Alias"
    result = record(
        tmp_path, lambda root: os.replace(root / "NAME" if insensitive else root / "Name", root / dest)
    )
    if case_only:
        assert result.ops == (Rename(0, "Name", 0, "name"),)
        assert replay(result) == {"Alias": b"both", "name": HardLinkTo("Alias")}
    elif os.name == "nt":
        assert result.ops == (Rename(0, "Name", 0, dest, replaced="Alias" if insensitive else ""),)
        assert replay(result) == {dest: b"both"}
    else:
        assert result.ops == ()
        assert replay(result) == {"Alias": b"both", "Name": HardLinkTo("Alias")}


@pytest.mark.parametrize("replace_name", [True, False])
@pytest.mark.parametrize("symbolic", [True, pytest.param(False, marks=_posix)])
def test_open_alias_survives_removal(
    tmp_path: Path, replace_name: bool, symbolic: bool, symlinks: None
) -> None:
    (tmp_path / "b").write_bytes(b"one")
    if symbolic:
        (tmp_path / "a").symlink_to("b")
    else:
        (tmp_path / "a").hardlink_to(tmp_path / "b")
    (tmp_path / "c").write_bytes(b"two")

    def run(root: Path) -> None:
        with (root / "a").open("r+b", buffering=0) as stream:
            if replace_name:
                (root / "c").replace(root / "a")
            else:
                (root / "a").unlink()
            stream.write(b"new")
            os.fsync(stream.fileno())

    result = record(tmp_path, run)
    node = result.dirs[0]["b"]
    assert result.ops[-2:] == (Write(node, 0, b"new"), SyncFile(node))
    assert [op.path for op in result.ops[-2:]] == ["b", "b"]
    assert replay(result) == {"b": b"new", "a" if replace_name else "c": b"two"}


def test_symlink_operations_through_parent(tmp_path: Path, symlinks: None) -> None:
    (tmp_path / "dir").mkdir()
    (tmp_path / "current").symlink_to("dir", target_is_directory=True)
    (tmp_path / "broken").symlink_to("absent")

    def run(root: Path) -> None:
        via = root / "current"
        (via / "data").write_bytes(b"abc")
        early_symlink("data", via / "pointer")
        os.truncate(via / "pointer", 2)
        (via / "alias").hardlink_to(via / "data")
        (via / "pointer").replace(via / "alias")
        (via / "alias").unlink()
        (via / "sub").mkdir()
        (via / "sub").rmdir()
        (root / "broken").rename(root / "moved")
        (root / "moved").unlink()
        via.rename(root / "retired")
        (root / "retired").unlink()

    result = record(tmp_path, run)
    assert result.symlinks == {1: ("absent", False), 2: ("dir", os.name == "nt")}
    assert result.ops[2:7] == (
        Symlink(3, "pointer", 5, "data", False),
        Truncate(4, 2),
        HardLink(3, "alias", 4),
        Rename(3, "pointer", 3, "alias"),
        Unlink(3, "alias"),
    )
    assert replay(result) == {"dir": None, "dir/data": b"ab"}


def test_copy_and_remove_link_tree(tmp_path: Path, symlinks: None) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "f").write_bytes(b"old")
    (src / "s").symlink_to("f")
    (src / "broken").symlink_to("missing")
    (src / "nested").mkdir()
    (src / "d").symlink_to("nested", target_is_directory=True)

    def run(root: Path) -> None:
        shutil.copytree(root / "src", root / "dst", symlinks=True)
        shutil.rmtree(root / "src")
        (root / "dst/s").write_bytes(b"new")

    result = record(tmp_path, run)
    attrs = getattr((tmp_path / "dst/d").lstat(), "st_file_attributes", 0)
    assert replay(result) == {
        "dst": None,
        "dst/f": b"new",
        "dst/s": SymlinkTo("f", False),
        "dst/broken": SymlinkTo("missing", False),
        "dst/nested": None,
        "dst/d": SymlinkTo("nested", bool(attrs & stat.FILE_ATTRIBUTE_DIRECTORY)),
    }


def test_threaded_link_prefixes(tmp_path: Path, symlinks: None) -> None:
    (tmp_path / "seed").write_bytes(b"shared")
    (tmp_path / "pointer").symlink_to("seed")
    start, _ = initial(snapshot(tmp_path, []))
    ops: list[Op] = []
    barrier = threading.Barrier(4)

    def on_op(k: int, op: Op) -> None:
        ops.append(op)
        issues: list[str] = []
        prefix = replace(start, ops=tuple(ops))
        assert snapshot(tmp_path, issues) == apply_ops(prefix, k) == replay(prefix)
        assert not issues

    def worker(i: int) -> None:
        barrier.wait()
        alias = tmp_path / f"a{i}"
        alias.hardlink_to(tmp_path / "seed")
        (tmp_path / f"s{i}").symlink_to(alias.name)
        alias.unlink()

    def run(root: Path) -> None:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))

    result = record(tmp_path, run, on_op=on_op)
    assert result.threads == 4
    assert len(result.ops) == 12 and result.ops == tuple(ops)
