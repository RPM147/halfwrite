from __future__ import annotations

import builtins
import inspect
import io
import mmap
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
from dataclasses import replace
from io import open as early_open
from os import replace as early_replace
from os import write as early_write
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from halfwrite import _recorder
from halfwrite._errors import UnsupportedOperationError, UntrackedIOError
from halfwrite._ops import (
    Link,
    Op,
    Rename,
    SyncAll,
    SyncDir,
    SyncFile,
    Truncate,
    Unlink,
    Write,
)
from halfwrite._recorder import record
from halfwrite._recorder_tree import replay

_BINARY = getattr(os, "O_BINARY", 0)
_posix = pytest.mark.skipif(os.name != "posix", reason="POSIX descriptors")
_windows = pytest.mark.skipif(os.name != "nt", reason="Windows CRT")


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


def test_thread(tmp_path: Path) -> None:
    def run(root: Path) -> None:
        worker = threading.Thread(target=(root / "threaded").write_bytes, args=(b"data",))
        worker.start()
        worker.join()

    with pytest.raises(UnsupportedOperationError, match="threaded.*thread"):
        record(tmp_path, run)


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


@pytest.mark.parametrize("setup", [True, False])
@pytest.mark.parametrize("symlink", [True, False])
def test_links(tmp_path: Path, setup: bool, symlink: bool) -> None:
    source = tmp_path / "data"
    source.touch()

    def link() -> None:
        try:
            (os.symlink if symlink else os.link)(source, tmp_path / "alias")
        except OSError as exc:
            if symlink and getattr(exc, "winerror", None) == 1314:
                pytest.skip("symlink privilege unavailable")
            raise

    if setup:
        link()
    with pytest.raises(UnsupportedOperationError, match="link"):
        record(tmp_path, lambda _: None if setup else link())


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
