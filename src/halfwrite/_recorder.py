"""Intercept ordinary CPython file operations for the duration of a single run."""

from __future__ import annotations

import builtins
import io
import mmap
import operator
import os
import shutil
import stat
import sys
import threading
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from urllib.parse import unquote_to_bytes

from ._errors import UnsupportedOperationError, UntrackedIOError
from ._ops import (
    Link,
    Op,
    Recording,
    Rename,
    SyncAll,
    SyncDir,
    SyncFile,
    Truncate,
    Unlink,
    Write,
)
from ._recorder_tree import diagnostic, initial, replay, snapshot

_original_open = builtins.open
_OS = (
    "open close write writev pwrite pwritev ftruncate truncate fsync fdatasync sync "
    "replace rename unlink remove rmdir mkdir dup dup2 posix_fallocate sendfile copy_file_range splice"
).split()
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC
_SYNC = getattr(os, "O_SYNC", 0) | getattr(os, "O_DSYNC", 0)
_active: _Recorder | None = None
_lock = threading.Lock()
_local = threading.local()
_installed = False


@dataclass(frozen=True)
class _Descriptor:
    node: int
    flags: int
    info: os.stat_result


def _stat(path: Any, dir_fd: int | None = None) -> os.stat_result | None:
    try:
        return os.stat(path, dir_fd=dir_fd)
    except (OSError, ValueError, TypeError):
        return None


def _windows_device(path: Path) -> bool:
    # GetFullPathName expands bare DOS names such as CON. Keep drive, UNC
    # and extended file paths on the normal filesystem resolution path.
    if ".." in path.parts:
        # Windows and ntpath disagree on "..": \\.\pipe\..\C:\file is a file, not a pipe.
        return False
    name = os.path.abspath(path)
    if not name.startswith("\\\\.\\"):
        return False
    device = name[4:].rstrip("\\").upper()
    return (
        device in {"NUL", "CON", "CONIN$", "CONOUT$", "AUX", "PRN"}
        or device.startswith(("PIPE\\", "MAILSLOT\\"))
        or (device.startswith(("COM", "LPT")) and device[3:].isdecimal())
    )


def _stored(path: Path) -> Path:
    # realpath expands Windows short names. On case-insensitive POSIX volumes
    # it preserves the spelling supplied by the caller.
    try:
        resolved = Path(os.path.realpath(path, strict=True))
    except FileNotFoundError:
        # Creation commonly names a missing final component.
        resolved = Path(os.path.realpath(path))
    if os.name == "nt":
        name = str(resolved)
        if name.startswith(("\\\\?\\", "\\\\.\\")):
            tail = name[4:]
            if tail[:4].upper() == "UNC\\":
                return Path("\\\\" + tail[4:])
            if len(tail) >= 3 and tail[1:3] == ":\\":
                return Path(tail)
            raise ValueError(f"unknown Windows namespace {name}")
    if sys.platform == "darwin":
        current = Path(resolved.anchor)
        for part in resolved.parts[1:]:
            child = current / part
            try:
                if child.exists() and part not in os.listdir(current):
                    for candidate in current.iterdir():
                        try:
                            if not candidate.is_symlink() and candidate.samefile(child):
                                child = candidate
                                break
                        except OSError:
                            # A dangling or inaccessible sibling says nothing about child.
                            continue
                    else:
                        raise OSError(f"cannot recover stored spelling of {child}")
            except PermissionError:
                # macOS temp directories can have search-only ancestors.
                pass
            current = child
        return current
    return resolved


class _Recorder:
    def __init__(self, root: Path, on_op: Callable[[int, Op], None] | None):
        self.root = root
        self.thread = threading.get_ident()
        self.on_op = on_op
        self.issues: list[str] = []
        self.ops: list[Op] = []
        self.start, self.nodes = initial(snapshot(root, self.issues))
        self.paths = {node: path for path, node in self.nodes.items()}
        self.fds: dict[int, _Descriptor] = {}
        self.detached: dict[tuple[int, int], str] = {}

    def emit(self, op: Op) -> None:
        if threading.get_ident() != self.thread:
            self.issues.append(f"{type(op).__name__} {op.path or self.root}: use a single thread")
        self.ops.append(op)
        if self.on_op is not None:
            self.on_op(len(self.ops), op)

    def descriptor(self, fd: int) -> _Descriptor | None:
        entry = self.fds.get(fd)
        if entry is not None:
            try:
                if os.path.samestat(entry.info, os.fstat(fd)):
                    return entry
            except OSError:
                pass
            self.fds.pop(fd, None)
        return None

    def _fd_path(self, fd: int) -> str | None:
        entry = self.descriptor(fd)
        if entry:
            return self.paths[entry.node]
        # A descriptor opened before run can bypass the open audit event.
        info = os.fstat(fd)
        if stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode):
            if not info.st_nlink:
                return self.detached.get((info.st_dev, info.st_ino))
            for name in self.nodes:
                if os.path.samestat(info, os.stat(self.root / name)):
                    return name
        return None

    def _directory(self, fd: int) -> Path:
        entry = self.descriptor(fd)
        if entry:
            return self.root / self.paths[entry.node]
        if sys.platform.startswith("linux"):
            directory = Path(os.readlink(f"/proc/self/fd/{fd}"))
        elif sys.platform == "darwin":
            fcntl = import_module("fcntl")
            data = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024))
            directory = Path(os.fsdecode(data.split(b"\0", 1)[0]))
        else:
            name = self._fd_path(fd)
            if name is None:
                raise OSError("unknown directory")
            directory = self.root / name
        if not directory.is_absolute() or not os.path.samestat(directory.stat(), os.fstat(fd)):
            raise OSError("invalid directory descriptor path")
        return directory

    def path(
        self,
        value: Any,
        dir_fd: int | None = None,
        *,
        call: str | None = None,
        pending: list[str] | None = None,
    ) -> str | None:
        try:
            if isinstance(value, int):
                return self._fd_path(value)
            path = Path(os.fsdecode(value))
            if dir_fd is not None and not path.is_absolute():
                path = self._directory(dir_fd) / path
            if os.name == "nt" and _windows_device(path):
                return None
            resolved = _stored(path)
            if not resolved.is_absolute():
                raise ValueError("expected absolute path")
            if resolved.is_relative_to(self.root):
                return "/".join(resolved.relative_to(self.root).parts)
            return None
        except (ValueError, TypeError, OSError, RuntimeError, OverflowError, AttributeError) as exc:
            if call:
                base = f" dir_fd={dir_fd}" if dir_fd is not None else ""
                issues = self.issues if pending is None else pending
                issues.append(f"{call}{base}: cannot resolve {value!r}: {exc}")
            return None

    def untracked(self, call: str, fd: int) -> None:
        path = self.path(fd, call=call)
        if path is not None:
            self.issues.append(f"{call}: untracked descriptor for {self.root / path}; open in run")

    def synced(self, entry: _Descriptor) -> None:
        sync = SyncDir if stat.S_ISDIR(entry.info.st_mode) else SyncFile
        self.emit(sync(entry.node, self.paths[entry.node]))

    def node(self, path: str, call: str) -> int | None:
        node = self.nodes.get(path)
        if node is None:
            self.issues.append(f"{call}: unknown path {self.root / path}")
        return node

    def link(self, path: str, is_dir: bool) -> int | None:
        parent, _, name = path.rpartition("/")
        directory = self.node(parent, "create")
        if directory is None or not name or path in self.nodes:
            self.issues.append(f"create: unexpected entry {self.root / path}")
            return None
        node = len(self.paths)
        self.nodes[path] = node
        self.paths[node] = path
        self.emit(Link(directory, name, node, is_dir, path))
        return node

    def metadata(self, call: str, src: str, dst: str | None = None, before: str | None = None) -> None:
        if not src or dst == "":
            self.issues.append(f"{call}: leave the recording root {self.root} in place")
            return
        if call == "mkdir":
            self.link(src, True)
            return
        parent, _, name = src.rpartition("/")
        directory = self.node(parent, call)
        if directory is None or self.node(src, call) is None:
            return
        if dst is None:
            del self.nodes[src]
            self.emit(Unlink(directory, name, src))
        elif src != dst:
            target, _, leaf = dst.rpartition("/")
            other = self.node(target, call)
            if other is None:
                return
            replaced = ""
            if before and before != src and before != dst and before in self.nodes:
                replaced = before.rpartition("/")[2]
                del self.nodes[before]
            for path in list(self.nodes):
                if path == src or path.startswith(src + "/"):
                    node = self.nodes.pop(path)
                    new = dst + path[len(src) :]
                    self.nodes[new] = node
                    self.paths[node] = new
            self.emit(Rename(directory, name, other, leaf, replaced=replaced, path=src, dst_path=dst))

    def opened(self, fd: int, path: str, flags: int, before: os.stat_result | None) -> None:
        try:
            info = os.fstat(fd)
        except OSError as exc:
            if flags & _WRITE_FLAGS:
                self.issues.append(f"os.open: cannot identify {path}: {exc}")
            return
        if flags & getattr(os, "O_TEMPORARY", 0):
            self.issues.append(f"os.open O_TEMPORARY: {path}; use delete=False and unlink explicitly")
        tmpfile = getattr(os, "O_TMPFILE", 0)
        if tmpfile and flags & tmpfile == tmpfile:
            self.issues.append(f"os.open O_TMPFILE: {path}; use a named temporary file")
            return
        if before is None and path in self.nodes and flags & _WRITE_FLAGS:
            self.issues.append(f"os.open: cannot determine previous size of {path}")
        if before is None and flags & os.O_CREAT and path not in self.nodes:
            node = self.link(path, False)
        else:
            node = self.nodes.get(path)
            if node is None and flags & _WRITE_FLAGS:
                self.node(path, "os.open")
        if node is None:
            return
        self.fds[fd] = _Descriptor(node, flags, info)
        if flags & os.O_TRUNC and before and before.st_size and stat.S_ISREG(info.st_mode):
            self.emit(Truncate(node, 0, path))

    def written(
        self,
        fd: int,
        entry: _Descriptor,
        data: bytes,
        count: int,
        offset: int = -1,
        flags: int = 0,
        size: int = 0,
    ) -> None:
        if not count:
            return
        path = self.paths[entry.node]
        if offset == -1:
            # The actual position also handles append and short writes.
            try:
                offset = os.lseek(fd, 0, os.SEEK_CUR) - count
            except OSError:
                self.issues.append(f"write: cannot determine offset for {path}")
                return
        elif flags & getattr(os, "RWF_APPEND", 0) or (
            sys.platform.startswith("linux")
            and entry.flags & os.O_APPEND
            and not flags & getattr(os, "RWF_NOAPPEND", 0)
        ):
            offset = size
        if offset < 0 or count > len(data):
            self.issues.append(f"write: unknown byte range for {path}")
            return
        self.emit(Write(entry.node, offset, data[:count], path))
        if entry.flags & _SYNC or flags & (getattr(os, "RWF_SYNC", 0) | getattr(os, "RWF_DSYNC", 0)):
            self.emit(SyncFile(entry.node, path))

    def finish(self) -> Recording:
        result = Recording(self.start.files, self.start.dirs, tuple(self.ops))
        actual = snapshot(self.root, self.issues)
        if self.issues:
            raise UnsupportedOperationError(diagnostic("\n".join(dict.fromkeys(self.issues))))
        expected = replay(result)
        different = expected.keys() ^ actual.keys()
        different.update(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])
        if different:
            raise UntrackedIOError(diagnostic("untracked changes: " + ", ".join(sorted(different))))
        return result


@contextmanager
def _expect(event: str) -> Iterator[None]:
    # Consume only our own event. In particular, a custom opener is user code.
    previous = getattr(_local, "event", None)
    _local.event = event
    try:
        yield
    finally:
        _local.event = previous


def _sqlite_path(database: Any) -> str | None:
    name = os.fsdecode(database)
    if name == ":memory:":
        return None
    if not name.startswith("file:"):
        return name
    # SQLite uses URI escapes, not form encoding. A literal '+' stays '+'.
    raw, _, query = name[5:].partition("#")[0].partition("?")
    if raw.startswith("//"):
        host, slash, tail = raw[2:].partition("/")
        if host not in ("", "localhost") or not slash:
            raise ValueError("unknown SQLite file authority")
        raw = "/" + tail
    path = os.fsdecode(unquote_to_bytes(raw))
    modes = []
    for option in query.split("&"):
        key, _, value = option.partition("=")
        if unquote_to_bytes(key) == b"mode":
            modes.append(unquote_to_bytes(value))
    if path == ":memory:" or modes == [b"memory"]:
        return None
    if not path or "\0" in path or path.startswith("//"):
        raise ValueError("ambiguous SQLite URI")
    if os.name == "nt" and path.startswith("/") and path[2:3] == ":":
        path = path[1:]
    return path


def _audit(event: str, args: tuple[Any, ...]) -> None:
    rec = _active
    if rec is None:
        return
    if getattr(_local, "event", None) == event:
        _local.event = None
        return
    if event == "socket.connect":
        server = getattr(sys.modules.get("multiprocessing.forkserver"), "_forkserver", None)
        address = getattr(server, "_forkserver_address", None)
        if address is None or args[1] != address:
            return
        event = "multiprocessing.forkserver"
    if event in (
        "multiprocessing.forkserver",
        "_winapi.CreateProcess",
        "_posixsubprocess.fork_exec",
        "subprocess.Popen",
        "os.system",
        "os.exec",
        "os.posix_spawn",
        "os.fork",
        "os.forkpty",
        "os.spawn",
        "os.startfile",
    ):
        rec.issues.append(f"{event} under {rec.root}: run in the recording process")
        return
    if event == "open":
        if not args[2] & _WRITE_FLAGS:
            return
        # Native os.open omits dir_fd from its audit event. Only our wrapper
        # knows the base of a relative low-level open.
        if (
            os.name == "posix"
            and args[1] is None
            and isinstance(args[0], (str, bytes))
            and not os.path.isabs(args[0])
        ):
            rec.issues.append(f"open: unknown dir_fd for {args[0]!r}; use os.open or an absolute path")
            return
    elif event == "mmap.__new__":
        if args[0] == -1 or args[2] in (mmap.ACCESS_READ, mmap.ACCESS_COPY):
            return
    elif event == "sqlite3.connect":
        try:
            database = _sqlite_path(args[0])
        except (TypeError, ValueError, OSError) as exc:
            rec.issues.append(f"{event}: cannot resolve {args[0]!r}: {exc}")
            return
        if database is None:
            return
        args = (database,)
    elif event not in (
        "os.rename",
        "os.remove",
        "os.rmdir",
        "os.mkdir",
        "os.truncate",
        "os.link",
        "os.symlink",
    ):
        return
    paths = [(args[0], None)]
    if event in ("os.rename", "os.link"):
        paths = [(args[0], args[2]), (args[1], args[3])]
    elif event == "os.symlink":
        paths = [(args[1], args[2])]
    elif event in ("os.remove", "os.rmdir", "os.mkdir"):
        paths = [(args[0], args[-1])]
    for value, directory in paths:
        # CPython uses -1 in audit payloads for an omitted dir_fd.
        path = rec.path(value, None if directory == -1 else directory, call=event)
        if path is not None:
            hint = "use ordinary files" if event in ("os.symlink", "os.link") else "use open or os functions"
            rec.issues.append(f"{event} outside recorder: {rec.root / path}; {hint}")
            break


def _path_call(
    rec: _Recorder, call: str, original: Callable[..., Any], args: tuple[Any, ...], kw: dict[str, Any]
) -> Any:
    rename = call in ("replace", "rename")
    # Classify and execute the same name even for stateful PathLike objects.
    for i, key in enumerate(("src", "dst") if rename else ("path",)):
        value = args[i] if i < len(args) else kw.get(key)
        if isinstance(value, os.PathLike):
            if i < len(args):
                args = (*args[:i], os.fspath(value), *args[i + 1 :])
            else:
                kw[key] = os.fspath(value)
    source = args[0] if args else kw.get("src" if rename else "path")
    target = (args[1] if len(args) > 1 else kw.get("dst")) if rename else None
    directory = kw.get("src_dir_fd" if rename else "dir_fd")
    other = kw.get("dst_dir_fd")
    flags = (args[1] if len(args) > 1 else kw.get("flags", 0)) if call == "open" else 0
    modifying = f"os.{call}" if call != "open" or flags & _WRITE_FLAGS else None
    pending: list[str] = []
    src = rec.path(source, directory, call=modifying, pending=pending)
    dst = rec.path(target, other, call=modifying, pending=pending) if rename else None
    before = _stat(source, directory) if call == "open" and src is not None else None
    # An unlink can be lost in a power failure. Writes through pre-existing
    # descriptors still matter even after the last name disappears.
    removed = src if call in ("unlink", "remove", "rmdir") else None
    if rename and dst != src:
        removed = dst
    if removed not in rec.nodes:
        removed = None
    previous = _stat(rec.root / removed) if removed else None
    event = {"replace": "os.rename", "unlink": "os.remove", "open": "open"}.get(call, "os." + call)
    with _expect(event):
        result = original(*args, **kw)
    rec.issues.extend(pending)
    if src is None and dst is None:
        return result
    if (directory is not None or other is not None) and modifying:
        rec.issues.append(f"os.{call} dir_fd: {source} {target or ''}; pass absolute paths")
    if removed:
        if previous is None:
            rec.issues.append(f"os.{call}: cannot identify removed entry {removed}")
        else:
            rec.detached[previous.st_dev, previous.st_ino] = removed
    if rename:
        if src is None or dst is None:
            rec.issues.append(
                f"os.{call} crosses root: {source} -> {target}; "
                "create the temporary file in the same directory"
            )
        else:
            # Query spelling after a case-only rename or replacement.
            after = rec.path(target, other, call=modifying)
            if after is None:
                rec.issues.append(f"os.{call}: lost destination {target}")
            else:
                rec.metadata(call, src, after, before=dst)
    elif src is not None:
        if call == "open":
            after = rec.path(source, directory, call=modifying)
            if after is None and modifying:
                rec.issues.append(f"os.open: lost path {source}")
            rec.opened(result, after or src, flags, before)
        elif call == "truncate":
            node = rec.node(src, call)
            if node is not None:
                rec.emit(Truncate(node, args[1] if len(args) > 1 else kw["length"], src))
        else:
            rec.metadata(call, src)
    return result


def _intercept(call: str, original: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(original)
    def wrapper(*args: Any, **kw: Any) -> Any:
        rec = _active
        if rec is None:
            return original(*args, **kw)
        if call == "sync":
            result = original(*args, **kw)
            rec.emit(SyncAll())
            return result
        if call in ("open", "mkdir", "rmdir", "remove", "unlink", "rename", "replace"):
            return _path_call(rec, call, original, args, kw)
        position, key = 0, "path" if call == "truncate" else "fd"
        if call in ("copy_file_range", "splice"):
            position, key = 1, "dst"
        fd: Any = args[position] if len(args) > position else kw.get(key)
        if not isinstance(fd, int) and (hasattr(type(fd), "__index__") or call in ("fsync", "fdatasync")):
            fd = (
                fd.fileno()
                if call in ("fsync", "fdatasync") and hasattr(fd, "fileno")
                else operator.index(fd)
            )
            if len(args) > position:
                args = (*args[:position], fd, *args[position + 1 :])
            else:
                kw[key] = fd
        if call in ("truncate", "ftruncate"):
            # Pass the same integer to the OS and the recorder on both paths.
            if len(args) > 1:
                args = (args[0], operator.index(args[1]), *args[2:])
            elif "length" in kw:
                kw["length"] = operator.index(kw["length"])
            if call == "truncate" and not isinstance(fd, int):
                return _path_call(rec, call, original, args, kw)
        entry = rec.descriptor(fd) if isinstance(fd, int) else None
        if call in ("close", "dup", "dup2"):
            result = original(*args, **kw)
            if call == "close":
                rec.fds.pop(fd, None)
            elif entry:
                rec.fds[result] = entry
            else:
                rec.fds.pop(result, None)
                rec.untracked(f"os.{call}", result)
            return result
        if call in ("truncate", "ftruncate"):
            with _expect("os.truncate"):
                result = original(*args, **kw)
            if entry is None:
                rec.untracked(f"os.{call}", fd)
            else:
                size = args[1] if len(args) > 1 else kw["length"]
                rec.emit(Truncate(entry.node, size, rec.paths[entry.node]))
            return result
        if entry is None:
            result = original(*args, **kw)
            rec.untracked(f"os.{call}", fd)
            return result
        path = rec.paths[entry.node]
        if call in ("write", "writev", "pwrite", "pwritev"):
            data = args[1]
            if call.endswith("v"):
                buffers = list(data)
                args = (fd, buffers, *args[2:])
                payload = b"".join(buffers)
            else:
                payload = bytes(memoryview(data))
            offset = args[2] if call.startswith("p") else -1
            flags = args[3] if len(args) > 3 else 0
            size = os.fstat(fd).st_size if offset != -1 else 0
            # Windows CRT descriptors default to text mode. fdopen may switch
            # them to binary, so check the actual advance for newline writes.
            translate = os.name == "nt" and b"\n" in payload
            if translate:
                start = os.fstat(fd).st_size if entry.flags & os.O_APPEND else os.lseek(fd, 0, os.SEEK_CUR)
            result = original(*args, **kw)
            if translate and os.lseek(fd, 0, os.SEEK_CUR) - start != result:
                payload = payload[:result].replace(b"\n", b"\r\n")
                rec.written(fd, entry, payload, len(payload), start)
                return result
            rec.written(fd, entry, payload, result, offset, flags, size)
        elif call in ("fsync", "fdatasync"):
            result = original(*args, **kw)
            rec.synced(entry)
        else:
            result = original(*args, **kw)
            rec.issues.append(f"os.{call}: {path}; use ordinary writes")
        return result

    return wrapper


class _Raw(io.FileIO):
    def write(self, b: Any, /) -> int:
        rec = _active
        if rec is None or self.closed:
            return super().write(b)
        fd = self.fileno()
        entry = rec.descriptor(fd)
        if entry is None:
            count = super().write(b)
            if count:
                rec.untracked("write", fd)
            return count
        data = bytes(memoryview(b))
        count = super().write(b)
        if count:
            rec.written(fd, entry, data, count)
        return count

    def truncate(self, size: Any = None, /) -> int:
        rec = _active
        if rec is None or self.closed:
            return super().truncate(size)
        fd = self.fileno()
        entry = rec.descriptor(fd)
        if size is not None:
            size = operator.index(size)
        with _expect("os.truncate"):
            result = super().truncate(size)
        if entry is None:
            rec.untracked("truncate", fd)
        else:
            rec.emit(Truncate(entry.node, result, rec.paths[entry.node]))
        return result

    def close(self) -> None:
        rec = _active
        fd = self.fileno() if rec and not self.closed and self.closefd else None
        super().close()
        if rec and fd is not None:
            rec.fds.pop(fd, None)


def _opener(path: Any, flags: int) -> int:
    return os.open(path, flags, 0o666)


def _open(
    file: Any,
    mode: str = "r",
    buffering: int = -1,
    encoding: str | None = None,
    errors: str | None = None,
    newline: str | None = None,
    closefd: bool = True,
    opener: Callable[[Any, int], int] | None = None,
) -> Any:
    rec = _active
    if rec is None:
        return _original_open(file, mode, buffering, encoding, errors, newline, closefd, opener)
    if not isinstance(file, int):
        file = os.fspath(file)
    modifying = "open" if any(c in mode for c in "wax+") else None
    pending: list[str] = []
    # An unresolved path still needs the raw layer: creation or truncation
    # can succeed even if setting up the text wrapper later fails.
    if opener is None and rec.path(file, call=modifying, pending=pending) is None and not pending:
        # The audit hook stays armed: it resolves the same path and also notices if the
        # working directory changed in the meantime.
        return _original_open(file, mode, buffering, encoding, errors, newline, closefd, opener)
    binary = "b" in mode
    if len(set(mode)) != len(mode) or (binary and "t" in mode):
        raise ValueError(f"invalid mode: {mode!r}")
    if binary and any(opt is not None for opt in (encoding, errors, newline)):
        raise ValueError("binary mode doesn't take an encoding, errors or newline argument")
    if binary and buffering == 1:
        warnings.warn("line buffering isn't supported in binary mode", RuntimeWarning, stacklevel=2)
        buffering = -1
    # os.open records creation/truncation even if building a later layer fails.
    # tempfile passes its directory here and opens the actual file in its opener.
    with _expect("open"):
        raw = _Raw(
            file,
            mode.replace("t", ""),
            closefd,
            opener=opener if opener is not None or isinstance(file, int) else _opener,
        )
    rec.issues.extend(pending)
    try:
        if rec.descriptor(raw.fileno()) is None and raw.writable():
            rec.untracked("open", raw.fileno())
        if buffering == 0:
            if not binary:
                raise ValueError("can't have unbuffered text I/O")
            return raw
        line = buffering == 1 or (buffering < 0 and raw.isatty())
        if buffering < 0 or line:
            buffering = getattr(raw, "_blksize", io.DEFAULT_BUFFER_SIZE)
            if sys.version_info >= (3, 14):
                buffering = max(min(buffering, 8192 * 1024), io.DEFAULT_BUFFER_SIZE)
        buffer: Any
        if "+" in mode:
            buffer = io.BufferedRandom(raw, buffering)
        elif raw.writable():
            buffer = io.BufferedWriter(raw, buffering)
        else:
            buffer = io.BufferedReader(raw, buffering)
        if binary:
            return buffer
        text: Any = io.TextIOWrapper(buffer, encoding, errors, newline, line_buffering=line)
        text.mode = mode
        return text
    except BaseException:
        raw.close()
        raise


def _aliases(functions: dict[int, Any]) -> Iterator[tuple[dict[str, Any], str, Any]]:
    for name, module in sys.modules.copy().items():
        if name in {"os", "posix", "nt", "io", "_io", "builtins", "halfwrite"} or name.startswith(
            "halfwrite."
        ):
            continue
        if not isinstance(module, ModuleType):
            continue
        namespace = vars(module)
        for key, item in namespace.copy().items():
            replacement = functions.get(id(item))
            if replacement is not None:
                yield namespace, key, replacement


def _watch_fullfsync(original: Callable[..., Any], fullfsync: int) -> Callable[..., Any]:
    @wraps(original)
    def fcntl(fd: Any, cmd: Any, /, *args: Any) -> Any:
        rec = _active
        if rec is None:
            return original(fd, cmd, *args)
        command = operator.index(cmd)
        if command != fullfsync:
            return original(fd, command, *args)
        if not isinstance(fd, int):
            fileno = getattr(fd, "fileno", None)
            if fileno is not None:
                fd = fileno()
        number = operator.index(fd)
        entry = rec.descriptor(number)
        # The audit event precedes the system call, which can still fail.
        result = original(number, command, *args)
        if entry is None:
            rec.untracked("fcntl.F_FULLFSYNC", number)
        else:
            rec.synced(entry)
        return result

    return fcntl


def _watch_fork_exec(original: Callable[..., Any]) -> Callable[..., Any]:
    # multiprocessing.spawn calls this directly without an audit event before 3.14.
    @wraps(original)
    def fork_exec(*args: Any, **kwargs: Any) -> Any:
        _audit("_posixsubprocess.fork_exec", ())
        return original(*args, **kwargs)

    return fork_exec


@contextmanager
def _patches() -> Iterator[None]:
    saved: list[tuple[dict[str, Any], str, Any, Any]] = []
    replacements: dict[int, Any] = {}
    originals: dict[int, Any] = {}

    def patch(namespace: dict[str, Any], name: str, value: Any) -> None:
        if name in namespace:
            saved.append((namespace, name, namespace[name], value))
            namespace[name] = value

    try:
        if os.name == "posix":
            native = import_module("_posixsubprocess")
            wrapped = _watch_fork_exec(native.fork_exec)
            replacements[id(native.fork_exec)] = wrapped
            patch(vars(native), "fork_exec", wrapped)
        if sys.platform == "darwin":
            fcntl = import_module("fcntl")
            wrapped = _watch_fullfsync(fcntl.fcntl, fcntl.F_FULLFSYNC)
            replacements[id(fcntl.fcntl)] = wrapped
            patch(vars(fcntl), "fcntl", wrapped)
        for name in _OS:
            if name in vars(os):
                original = vars(os)[name]
                wrapped = _intercept(name, original)
                replacements[id(original)] = wrapped
                patch(vars(os), name, wrapped)
        for module in (io, builtins):
            replacements[id(vars(module)["open"])] = _open
            patch(vars(module), "open", _open)
        originals = {id(new): old for _, _, old, new in saved}
        for namespace, key, replacement in _aliases(replacements):
            patch(namespace, key, replacement)

        for name in ("_USE_CP_SENDFILE", "_HAS_FCOPYFILE", "_use_fd_functions", "_USE_CP_COPY_FILE_RANGE"):
            patch(vars(shutil), name, False)
        if hasattr(shutil, "_rmtree_impl"):
            patch(vars(shutil), "_rmtree_impl", vars(shutil)["_rmtree_unsafe"])
        winapi = getattr(shutil, "_winapi", None)
        if hasattr(winapi, "CopyFile2"):
            # shutil.which still needs the other Windows helpers.
            portable = SimpleNamespace(**{k: v for k, v in vars(winapi).items() if k != "CopyFile2"})
            patch(vars(shutil), "_winapi", portable)
        helpers = sys.modules.get("pathlib._os")
        if helpers is not None:
            for name in ("_ficlone", "_fcopyfile", "_copy_file_range", "_sendfile"):
                patch(vars(helpers), name, None)
        fallback = getattr(Path, "_copy_from_file_fallback", None)
        if fallback:
            with _portable_copy(fallback):
                yield
        else:
            yield
    finally:
        for namespace, key, original, replacement in reversed(saved):
            if namespace.get(key) is replacement:
                namespace[key] = original
        # Modules imported by run may themselves have used from-imports.
        for namespace, key, original in _aliases(originals):
            namespace[key] = original


@contextmanager
def _portable_copy(fallback: Any) -> Iterator[None]:
    cls: Any = Path
    original = cls._copy_from_file
    try:
        cls._copy_from_file = fallback
        yield
    finally:
        cls._copy_from_file = original


def record(
    root: Path,
    run: Callable[[Path], object],
    *,
    on_op: Callable[[int, Op], None] | None = None,
) -> Recording:
    global _active, _installed
    if not _lock.acquire(blocking=False):
        raise RuntimeError("record is not reentrant")
    try:
        if not _installed:
            sys.addaudithook(_audit)
            _installed = True
        try:
            location = _stored(root)
        except (OSError, ValueError, RuntimeError) as exc:
            raise UntrackedIOError(diagnostic(f"cannot resolve root {root}: {exc}")) from exc
        rec = _Recorder(location, on_op)
        with _patches():
            _active = rec
            try:
                run(root)
            finally:
                _active = None
        return rec.finish()
    finally:
        _lock.release()
