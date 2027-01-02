"""Intercept ordinary CPython file operations for the duration of a single run."""

from __future__ import annotations

import _thread
import builtins
import io
import mmap
import operator
import os
import shutil
import stat
import sys
import threading
import time
import unicodedata
import warnings
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import wraps
from importlib import import_module
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from typing import Any, TypeVar, cast
from urllib.parse import unquote_to_bytes

from ._errors import UnsupportedOperationError, UntrackedIOError
from ._ops import (
    HardLink,
    Link,
    Op,
    Recording,
    Rename,
    Symlink,
    SyncAll,
    SyncDir,
    SyncFile,
    Truncate,
    Unlink,
    Write,
)
from ._recorder_tree import diagnostic, initial, read_symlink, reparse, replay, snapshot

_original_open = builtins.open
_lseek = os.lseek
_OS = (
    "chdir fchdir open close lseek read readinto readv preadv write writev pwrite pwritev "
    "ftruncate truncate fsync fdatasync sync "
    "replace rename unlink remove rmdir mkdir link symlink dup dup2 "
    "posix_fallocate sendfile copy_file_range splice"
).split()
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC
_SYNC = getattr(os, "O_SYNC", 0) | getattr(os, "O_DSYNC", 0)
_active: _Recorder | None = None
_record_guard = threading.Lock()
_state_lock = threading.RLock()
_inflight: set[_Call] = set()
_waiting: threading.Thread | None = None
_local = threading.local()
_installed = False


@dataclass(eq=False, slots=True)
class _Call:
    name: str
    thread: threading.Thread
    unlocked: tuple[int, os.stat_result] | None = None


def _forked() -> None:
    # Only the forking thread lives on. The others can neither finish their
    # calls nor release the lock.
    global _state_lock
    _state_lock = threading.RLock()
    _inflight.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forked)


@contextmanager
def _calling(name: str) -> Iterator[_Call]:
    # Even saved wrappers used between recordings must cover argument
    # conversion. Nested calls have independent lifetimes.
    entry = _Call(name, threading.current_thread())
    try:
        with _state_lock:
            _inflight.add(entry)
        yield entry
    finally:
        with _state_lock:
            _inflight.discard(entry)
        # Threads in tight loops can otherwise overlap so that every poll
        # sees one of them busy.
        if _waiting not in (None, entry.thread):
            time.sleep(0.002)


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


_VERBATIM = "\\\\?\\"
_DOS_NAMES = {"NUL", "CON", "CONIN$", "CONOUT$", "AUX", "PRN"} | {
    prefix + digit for prefix in ("COM", "LPT") for digit in "0123456789¹²³"
}


def _check_windows_parts(name: str) -> None:
    # Check the raw text before Path drops '.' components. These names cannot
    # safely round-trip through the plain paths used for recording and replay.
    for part in name.replace("/", "\\").split("\\"):
        device = part.partition(".")[0].partition(":")[0].rstrip(" ").upper()
        if part.endswith((".", " ")) or device in _DOS_NAMES:
            raise OSError(f"ambiguous Windows component {part!r} in {name}")


def _verbatim(path: Path) -> Path:
    name = str(path)
    if name.startswith("\\??\\") or not path.is_absolute():
        raise OSError(f"unknown Windows namespace {name}")
    if name.startswith(_VERBATIM):
        return path
    if name.startswith("\\\\.\\"):
        name = name[4:]
    elif name.startswith("\\\\"):
        name = "UNC\\" + name[2:]
    return Path(_VERBATIM + name)


def _windows_full(path: Path) -> str:
    # Normalize the entire input before splitting off a leaf. Win32 trims
    # trailing dots and spaces differently on the last component.
    name = str(path)
    if name.startswith((_VERBATIM, "\\??\\")):
        return name
    return os.path.abspath(path)


def _windows_device(path: Path, name: str | None = None) -> bool:
    # GetFullPathName expands bare DOS names such as CON. Keep drive, UNC
    # and extended file paths on the normal filesystem resolution path.
    if ".." in path.parts or str(path).startswith((_VERBATIM, "\\??\\")):
        # Windows and ntpath disagree on "..": \\.\pipe\..\C:\file is a file, not a pipe.
        return False
    name = name or _windows_full(path)
    if not name.startswith("\\\\.\\"):
        return False
    device = name[4:].rstrip("\\").upper()
    return (
        device in {"NUL", "CON", "CONIN$", "CONOUT$", "AUX", "PRN"}
        or device.startswith(("PIPE\\", "MAILSLOT\\"))
        or (device.startswith(("COM", "LPT")) and device[3:].isdecimal())
    )


def _spelling(path: Path) -> Path:
    """Find the stored last component without following a link, even a dangling one."""
    if os.name != "nt" and sys.platform != "darwin":
        return path
    lookup = _verbatim(path) if os.name == "nt" else path
    try:
        info = lookup.lstat()
    except FileNotFoundError:
        return path
    names = os.listdir(lookup.parent)
    if path.name in names:
        return path

    def folded(name: str) -> str:
        return unicodedata.normalize("NFD", name).casefold()

    # Identity alone cannot distinguish multiple hard links in this directory.
    matches = []
    for name in names:
        candidate = lookup.parent / name
        try:
            if os.path.samestat(info, candidate.lstat()):
                matches.append(candidate)
        except OSError:
            continue
    if len(matches) != 1 or (sys.platform == "darwin" and stat.S_ISREG(info.st_mode) and info.st_nlink > 1):
        matches = [p for p in matches if folded(p.name) == folded(path.name)]
    if len(matches) != 1:
        raise OSError(f"cannot recover stored spelling of {path}")
    return path.with_name(matches[0].name)


def _missing_path(path: Path) -> Path:
    if os.name != "nt":
        return Path(os.path.realpath(path))

    # Let Windows resolve the longest existing prefix. Non-strict ntpath
    # can substitute a dangling target before resolving its parent aliases.
    for _ in range(64):
        existing = path
        while True:
            try:
                info = os.lstat(existing)
                break
            except FileNotFoundError:
                if existing.parent == existing:
                    return path  # No existing prefix, e.g. an unknown drive.
                existing = existing.parent

        tail = path.relative_to(existing)
        try:
            return Path(os.path.realpath(existing, strict=True)) / tail
        except FileNotFoundError:
            if not stat.S_ISLNK(info.st_mode):
                raise OSError(f"cannot resolve existing entry {existing}") from None

        raw = os.readlink(existing)
        _check_windows_parts(raw)
        target = Path(raw)
        # readlink cannot distinguish a drive-root-relative name from an NT path.
        if (raw.startswith("\\") and not raw.startswith("\\\\")) or (target.drive and not target.root):
            raise OSError(f"ambiguous symlink target {target} at {existing}")
        parent = _verbatim(Path(os.path.realpath(existing.parent, strict=True)))
        path = _verbatim(parent / target / tail)
    raise OSError(f"path resolution did not converge for {path}")


def _stored(path: Path) -> Path:
    # realpath expands Windows short names. On case-insensitive POSIX volumes
    # it preserves the spelling supplied by the caller.
    if os.name == "nt" and not str(path).startswith(_VERBATIM):
        path = _verbatim(Path(_windows_full(path)))
    if os.name == "nt" and ".." in path.parts:
        # Python and the kernel disagree on ".." after a link in a verbatim path.
        raise OSError(f"ambiguous '..' in {path}")
    try:
        resolved = Path(os.path.realpath(path, strict=True))
    except FileNotFoundError:
        # Creation commonly names a missing final component.
        resolved = _missing_path(path)
    if os.name == "nt":
        name = str(resolved)
        # Do not return a plain path that a subsequent lookup could reinterpret.
        _check_windows_parts(name)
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
                child = _spelling(child)
            except PermissionError:
                # macOS temp directories can have search-only ancestors.
                pass
            current = child
        return current
    return resolved


class _Recorder:
    def __init__(self, root: Path, on_op: Callable[[int, Op], None] | None):
        self.root = root
        # Compare plain paths, but never let a lookup normalize a stored name again.
        self.io_root = _verbatim(root) if os.name == "nt" else root
        self.returned = False
        self.thread = threading.current_thread()
        self.threads: set[threading.Thread] = set()
        self.writable_users: set[threading.Thread] = set()
        self.on_op = on_op
        self.issues: list[str] = []
        self.ops: list[Op] = []
        tree = snapshot(self.io_root, self.issues)
        if os.name == "nt":
            try:
                for name in tree:
                    _check_windows_parts(name)
            except OSError as exc:
                self.issues.append(f"snapshot: {exc}")
        if self.issues:
            raise UnsupportedOperationError(diagnostic("\n".join(self.issues)))
        self.start, self.nodes = initial(tree)
        self.paths = {node: path for path, node in self.nodes.items()}
        self.fds: dict[int, _Descriptor] = {}
        self.detached: dict[tuple[int, int], str] = {}

    def emit(self, op: Op) -> None:
        thread = threading.current_thread()
        self.threads.add(thread)
        if self.returned:
            self.issues.append(
                f"{op.path or self.root}: run returned before the thread finished its file operations"
            )
        self.ops.append(op)
        if self.on_op is not None:
            self.on_op(len(self.ops), op)

    def issue(self, message: str) -> None:
        with _state_lock:
            if _active is self:
                self.issues.append(message)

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

    def use(self, fd: int) -> _Descriptor | None:
        entry = self.descriptor(fd)
        if entry and entry.flags & (os.O_RDWR | os.O_WRONLY):
            self.writable_users.add(threading.current_thread())
        return entry

    def _fd_path(self, fd: int) -> str | None:
        entry = self.descriptor(fd)
        if entry:
            return self.paths[entry.node]
        # A descriptor opened before run can bypass the open audit event.
        return self._file_path(os.fstat(fd))

    def _file_path(self, info: os.stat_result) -> str | None:
        if stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode):
            if info.st_nlink:
                for name in self.nodes:
                    if os.path.samestat(info, os.lstat(self.io_root / name)):
                        return name
            return self.detached.get((info.st_dev, info.st_ino))
        return None

    def _directory(self, fd: int) -> Path:
        entry = self.descriptor(fd)
        if entry:
            return self.root / self.paths[entry.node]
        if sys.platform.startswith("linux"):
            directory = Path(os.readlink(f"/proc/self/fd/{fd}"))
        elif sys.platform == "darwin":
            fcntl = sys.modules["fcntl"]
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
        follow: bool = True,
    ) -> str | None:
        issues = self.issues if pending is None else pending
        try:
            if isinstance(value, int):
                return self._fd_path(value)
            raw = os.fsdecode(value)
            path = Path(raw)
            if os.name == "nt" and str(path).startswith(_VERBATIM):
                _check_windows_parts(raw)
            if dir_fd is not None and not path.is_absolute():
                path = self._directory(dir_fd) / path
            if os.name == "nt":
                name = _windows_full(path)
                if _windows_device(path, name):
                    return None
                path = _verbatim(Path(name))
            if follow or not path.name or path.name == "..":
                resolved = _stored(path)
            else:
                resolved = _spelling(_stored(path.parent) / path.name)
                if os.name == "nt":
                    _check_windows_parts(resolved.name)
            if not resolved.is_absolute():
                raise ValueError("expected absolute path")
            if resolved.is_relative_to(self.root):
                if not follow and raw.endswith((os.sep, os.altsep or os.sep)) and path.is_symlink():
                    issues.append(f"{call}: symlink {raw}; omit the trailing separator")
                return "/".join(resolved.relative_to(self.root).parts)
            return None
        except (ValueError, TypeError, OSError, RuntimeError, OverflowError, AttributeError) as exc:
            if call:
                base = f" dir_fd={dir_fd}" if dir_fd is not None else ""
                issues.append(f"{call}{base}: cannot resolve {value!r}: {exc}")
            return None

    def untracked(self, call: str, fd: int, pending: list[str]) -> os.stat_result | None:
        try:
            info = os.fstat(fd)
            path = self._file_path(info)
        except (OSError, ValueError, OverflowError, TypeError) as exc:
            pending.append(f"{call}: cannot resolve {fd!r}: {exc}")
            return None
        if path is not None:
            # A pre-existing worker can still be between the syscall and
            # reporting its result when run returns.
            self.writable_users.add(threading.current_thread())
            pending.append(f"{call}: untracked descriptor for {self.root / path}; open in run")
        return info

    def synced(self, entry: _Descriptor) -> None:
        sync = SyncDir if stat.S_ISDIR(entry.info.st_mode) else SyncFile
        self.emit(sync(entry.node, self.paths[entry.node]))

    def node(self, path: str, call: str) -> int | None:
        node = self.nodes.get(path)
        if node is None:
            self.issues.append(f"{call}: unknown path {self.root / path}")
        return node

    def link(
        self, path: str, is_dir: bool = False, *, src: str | None = None, symlink: bool = False
    ) -> int | None:
        parent, _, name = path.rpartition("/")
        directory = self.node(parent, "create")
        if directory is None or not name or path in self.nodes:
            self.issues.append(f"create: unexpected entry {self.root / path}")
            return None
        if src is not None:
            existing = self.node(src, "os.link")
            if existing is None:
                return None
            self.nodes[path] = existing
            self.emit(HardLink(directory, name, existing, path, src))
            return existing
        node = len(self.paths)
        self.nodes[path] = node
        self.paths[node] = path
        if symlink:
            entry = self.io_root / path
            try:
                link = read_symlink(entry, entry.lstat())
            except (OSError, UntrackedIOError) as exc:
                self.issues.append(f"os.symlink: {exc}; use a readable relative target")
                return None
            self.emit(Symlink(directory, name, node, link.target, link.is_dir, path))
        else:
            self.emit(Link(directory, name, node, is_dir, path))
        return node

    def forget(self, path: str) -> None:
        node = self.nodes.pop(path)
        if self.paths[node] == path:
            # Keep the last name for descriptors on a now detached file.
            self.paths[node] = next((p for p, n in self.nodes.items() if n == node), path)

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
            self.forget(src)
            self.emit(Unlink(directory, name, src))
        elif src != dst:
            target, _, leaf = dst.rpartition("/")
            other = self.node(target, call)
            if other is None:
                return
            replaced = ""
            if before and before != src and before in self.nodes:
                if before != dst:
                    replaced = before.rpartition("/")[2]
                self.forget(before)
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
        if stat.S_ISLNK(info.st_mode):
            self.issues.append(f"os.open: symlink descriptor; open the target {path} directly")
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
        if flags & (os.O_RDWR | os.O_WRONLY):
            self.writable_users.add(threading.current_thread())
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
                offset = _lseek(fd, 0, os.SEEK_CUR) - count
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

    def wait_for_workers(self, before: set[threading.Thread]) -> None:
        global _active
        with _state_lock:
            self.returned = True
            for entry in _inflight.copy():
                if entry.unlocked is None:
                    continue
                fd, info = entry.unlocked
                try:
                    if fd not in self.fds and self._file_path(info) is None:
                        continue
                except OSError:
                    pass
                self.writable_users.add(entry.thread)
        deadline = time.monotonic() + 1
        # A worker may start another worker while winding down. Never join
        # under the recorder lock, even if the worker looks idle.
        seen = {self.thread}
        while True:
            started = set(threading.enumerate()) - before
            with _state_lock:
                workers = (started | self.threads | self.writable_users) - seen
                # Check for new users and detach atomically.
                if not workers or time.monotonic() >= deadline:
                    if workers:
                        self.issues.append("workers still starting after run returned; join them inside run")
                    _active = None
                    return
            seen.update(workers)
            for worker in workers:
                try:
                    worker.join(max(0, deadline - time.monotonic()))
                    if not worker.is_alive():
                        continue
                except (RuntimeError, AssertionError):
                    # A thread in startup or a dummy thread cannot be joined.
                    pass
                self.issue(
                    f"thread {worker.name} still alive after run returned; "
                    "join it or shut down the executor inside run"
                )

    def finish(self) -> Recording:
        result = replace(self.start, ops=tuple(self.ops), threads=max(1, len(self.threads)))
        actual = snapshot(self.io_root, self.issues)
        if self.issues:
            raise UnsupportedOperationError(diagnostic("\n".join(dict.fromkeys(self.issues))))
        expected = replay(result)
        different = expected.keys() ^ actual.keys()
        different.update(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])
        if different:
            names = ", ".join(sorted(different))
            hint = "let native code such as numpy.save write to an io.BytesIO, then save that with open"
            raise UntrackedIOError(diagnostic(f"untracked changes: {names}; {hint}"))
        return result


@contextmanager
def _current() -> Iterator[_Recorder | None]:
    with _state_lock:
        if _active is not None:
            yield _active
            return
    yield None  # The original call may block.


@contextmanager
def _expect(rec: _Recorder, event: str) -> Iterator[None]:
    # Consume only our own event. In particular, a custom opener is user code.
    previous = getattr(_local, "event", None)
    _local.event = (rec, event)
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


_PROCESS_EVENTS = set(
    (
        "multiprocessing.forkserver _winapi.CreateProcess _posixsubprocess.fork_exec subprocess.Popen "
        "os.system os.exec os.posix_spawn os.fork os.forkpty os.spawn os.startfile"
    ).split()
)
_AUDIT_EVENTS = _PROCESS_EVENTS.union(
    (
        "os.rename os.remove os.rmdir os.mkdir os.truncate os.link os.symlink "
        "_thread.start_new_thread _thread.start_joinable_thread cpython.PyInterpreterState_New "
        "socket.connect open mmap.__new__ sqlite3.connect"
    ).split()
)


def _audit(event: str, args: tuple[Any, ...]) -> None:
    rec = _active
    if rec is None or event not in _AUDIT_EVENTS:
        return
    if getattr(_local, "event", None) == (rec, event):
        _local.event = None
        return
    with _calling(event):
        with _state_lock:
            rec = _active
        if rec is not None:
            _audit_event(rec, event, args)


def _audit_event(rec: _Recorder, event: str, args: tuple[Any, ...]) -> None:
    if event in ("_thread.start_new_thread", "_thread.start_joinable_thread"):
        # Thread.start passes its bound _bootstrap to both primitives.
        target = args[0] if args else None
        if isinstance(target, MethodType) and isinstance(target.__self__, threading.Thread):
            if target.__func__ is getattr(type(target.__self__), "_bootstrap", None):
                return
        rec.issue(f"{event}: raw thread; use threading.Thread and join it inside run")
        return
    if event == "cpython.PyInterpreterState_New":
        rec.issue(f"{event}: subinterpreters are not recorded; use threads in this interpreter")
        return
    if event == "socket.connect":
        server = getattr(sys.modules.get("multiprocessing.forkserver"), "_forkserver", None)
        address = getattr(server, "_forkserver_address", None)
        if address is None or args[1] != address:
            return
        event = "multiprocessing.forkserver"
    if event in _PROCESS_EVENTS:
        rec.issue(f"{event} under {rec.root}: run in the recording process")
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
            rec.issue(f"open: unknown dir_fd for {args[0]!r}; use os.open or an absolute path")
            return
    elif event == "mmap.__new__":
        if args[0] == -1 or args[2] in (mmap.ACCESS_READ, mmap.ACCESS_COPY):
            return
    elif event == "sqlite3.connect":
        try:
            database = _sqlite_path(args[0])
        except (TypeError, ValueError, OSError) as exc:
            rec.issue(f"{event}: cannot resolve {args[0]!r}: {exc}")
            return
        if database is None:
            return
        args = (database,)
    paths = [(args[0], None)]
    if event in ("os.rename", "os.link"):
        paths = [(args[0], args[2]), (args[1], args[3])]
    elif event == "os.symlink":
        paths = [(args[1], args[2])]
    elif event in ("os.remove", "os.rmdir", "os.mkdir"):
        paths = [(args[0], args[-1])]
    for value, directory in paths:
        value = operator.index(value) if isinstance(value, int) else _name(value)
        with _state_lock:
            if _active is not rec:
                return
            # CPython uses -1 in audit payloads for an omitted dir_fd.
            path = rec.path(
                value, None if directory == -1 else directory, call=event, follow=event not in _ENTRY_EVENTS
            )
            if path is not None:
                hint = "use open or os functions"
                if event in ("os.symlink", "os.link"):
                    hint = f"use {event} inside run"
                rec.issues.append(f"{event} outside recorder: {rec.root / path}; {hint}")
                break


def _name(value: Any) -> str | bytes:
    path = os.fspath(value)
    # Drop subclasses before path manipulation under the lock.
    return str.__str__(path) if isinstance(path, str) else bytes.__bytes__(path)


def _fileno(value: Any) -> int:
    if not isinstance(value, int):
        method = getattr(value, "fileno", None)
        if method is not None:
            value = method()
    return operator.index(value)


def _payload(value: Any) -> bytes:
    if type(value) is bytes:
        return value
    with memoryview(value) as view:
        if not view.c_contiguous:
            raise BufferError("memoryview: underlying buffer is not C-contiguous")
        return bytes(view)


_WRITES = ("write", "writev", "pwrite", "pwritev")
_MOVES = ("read", "readinto", "readv", "preadv", "readall", "lseek", "seek")
_ENTRIES = ("mkdir", "rmdir", "remove", "unlink", "rename", "replace", "link", "symlink")
_ENTRY_EVENTS = {f"os.{call}" for call in _ENTRIES}
_PATHS = ("open", *_ENTRIES)
_TRANSFERS = ("sendfile", "copy_file_range", "splice")


def _arguments(call: str, args: tuple[Any, ...], kw: dict[str, Any]) -> tuple[Any, ...]:
    # Only plain names, integers and prepared buffers reach the locked calls.
    def convert(key: int | str, value: Any) -> Any:
        if key in ("dir_fd", "src_dir_fd", "dst_dir_fd") and value is None:
            return None
        if call in ("rename", "replace", "link", "symlink") and key in (0, 1, "src", "dst"):
            return _name(value)
        if (call == "symlink" and key in (2, "target_is_directory")) or (
            call == "link" and key == "follow_symlinks"
        ):
            return bool(value)
        if key in (0, "path", "fd"):
            if call in _PATHS:
                return _name(value)
            if call in ("chdir", "truncate") and not hasattr(type(value), "__index__"):
                return _name(value)
            if call in ("fsync", "fdatasync", "fchdir"):
                return _fileno(value)
        if key == 1:
            if call in _WRITES:
                return [_payload(item) for item in value] if call.endswith("v") else _payload(value)
            if call in ("readv", "preadv", "readinto"):
                return value
        if call == "dup2" and key in (2, "inheritable"):
            return bool(value)
        if call in _TRANSFERS and key not in (0, 1, "src", "dst", "in_fd", "out_fd"):
            return value
        return operator.index(value)

    for key, value in kw.items():
        kw[key] = convert(key, value)
    return tuple(convert(i, value) for i, value in enumerate(args))


def _path_call(
    rec: _Recorder,
    call: str,
    original: Callable[..., Any],
    args: tuple[Any, ...],
    kw: dict[str, Any],
    before: os.stat_result | None,
) -> Any:
    rename = call in ("replace", "rename")
    pair = rename or call in ("link", "symlink")
    source = args[0] if args else kw.get("src" if pair else "path")
    target = (args[1] if len(args) > 1 else kw.get("dst")) if pair else None
    directory = kw.get("src_dir_fd" if pair else "dir_fd")
    other = kw.get("dir_fd" if call == "symlink" else "dst_dir_fd")
    flags = (args[1] if len(args) > 1 else kw.get("flags", 0)) if call == "open" else 0
    modifying = f"os.{call}" if call != "open" or flags & _WRITE_FLAGS else None
    pending: list[str] = []
    src = dst = None
    if call != "symlink":
        # Even a read-only open can succeed on a link whose target cannot be resolved.
        src = rec.path(source, directory, call=f"os.{call}", pending=pending, follow=call not in _ENTRIES)
    if pair:
        dst = rec.path(target, other, call=modifying, pending=pending, follow=False)
    if call == "link" and src is not None and (rec.io_root / src).is_symlink():
        pending.append(f"os.link: hard link of symlink {src}; link the regular file directly")
    # An unlink can be lost in a power failure. Writes through pre-existing
    # descriptors still matter even after the last name disappears.
    removed = src if call in ("unlink", "remove", "rmdir") else None
    if rename and dst != src:
        removed = dst
    if removed not in rec.nodes:
        removed = None
    try:
        previous = os.lstat(rec.io_root / removed) if removed else None
    except OSError:
        previous = None
    event = {"replace": "os.rename", "unlink": "os.remove", "open": "open"}.get(call, "os." + call)
    with _expect(rec, event):
        result = original(*args, **kw)
    rec.issues.extend(pending)
    if src is None and dst is None:
        return result
    if (directory is not None or other is not None) and modifying:
        rec.issues.append(f"os.{call} dir_fd: {source} {target or ''}; pass absolute paths")
    if rename and src and dst and src in rec.nodes and rec.nodes[src] == rec.nodes.get(dst):
        # POSIX preserves both hard links. Windows can remove the source, or
        # change only the spelling. A case-insensitive existence test can't tell.
        try:
            source_path = rec.io_root / src
            if source_path.name in os.listdir(source_path.parent):
                return result
        except OSError as exc:
            rec.issues.append(f"os.{call}: cannot verify source spelling of {src}: {exc}")
            return result
    if removed:
        if previous is None:
            rec.issues.append(f"os.{call}: cannot identify removed entry {removed}")
        else:
            rec.detached[previous.st_dev, previous.st_ino] = removed
    if pair:
        if call != "symlink" and (src is None or dst is None):
            rec.issues.append(
                f"os.{call} crosses root: {source} -> {target}; "
                "create the temporary file in the same directory"
            )
        else:
            # Query spelling after a case-only rename or replacement.
            after = rec.path(target, other, call=modifying, follow=False)
            if after is None:
                rec.issues.append(f"os.{call}: lost destination {target}")
            elif call == "symlink":
                rec.link(after, symlink=True)
            elif call == "link":
                rec.link(after, src=src)
            else:
                assert src is not None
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


def _path_step(call: str, original: Callable[..., Any], args: tuple[Any, ...], kw: dict[str, Any]) -> Any:
    with _current() as rec:
        if rec is None:
            return original(*args, **kw)
        if call != "open":
            return _path_call(rec, call, original, args, kw, None)
        name = args[0] if args else kw["path"]
        directory = kw.get("dir_fd")
        pending: list[str] = []
        if not (os.name == "nt" and _windows_device(Path(os.fsdecode(name)))):
            before = _stat(name, directory)
            if before is None or stat.S_IFMT(before.st_mode) not in (
                stat.S_IFIFO,
                stat.S_IFSOCK,
                stat.S_IFCHR,
            ):
                return _path_call(rec, call, original, args, kw, before)
            path = rec.path(name, directory, call="os.open", pending=pending)
            if path is not None:
                pending.append(f"os.open: special file {rec.root / path}; use ordinary files")
            # Freeze the cwd while classifying a relative FIFO. Its peer
            # may have to change directories before opening the other end.
            if directory is None and not os.path.isabs(name):
                absolute = os.path.join(os.getcwdb() if isinstance(name, bytes) else os.getcwd(), name)
                if args:
                    args = (absolute, *args[1:])
                else:
                    kw["path"] = absolute
    with _expect(rec, "open"):
        result = original(*args, **kw)
    for message in pending:
        rec.issue(message)
    return result


def _write(
    rec: _Recorder,
    fd: int,
    entry: _Descriptor,
    call: str,
    original: Callable[..., Any],
    args: tuple[Any, ...],
    kw: dict[str, Any],
) -> Any:
    payload = b"".join(args[1]) if call.endswith("v") else args[1]
    offset = args[2] if call.startswith("p") else -1
    flags = args[3] if len(args) > 3 else 0
    size = os.fstat(fd).st_size if offset != -1 else 0
    # Windows CRT descriptors default to text mode. fdopen may switch
    # them to binary, so check the actual advance for newline writes.
    translate = os.name == "nt" and b"\n" in payload
    if translate:
        start = os.fstat(fd).st_size if entry.flags & os.O_APPEND else _lseek(fd, 0, os.SEEK_CUR)
    result = original(*args, **kw)
    if translate and _lseek(fd, 0, os.SEEK_CUR) - start != result:
        payload = payload[:result].replace(b"\n", b"\r\n")
        rec.written(fd, entry, payload, len(payload), start)
    else:
        rec.written(fd, entry, payload, result, offset, flags, size)
    return result


def _fd_step(
    flight: _Call,
    fd: int,
    call: str,
    original: Callable[..., Any],
    args: tuple[Any, ...],
    kw: dict[str, Any],
    *,
    raw: bool = False,
) -> Any:
    if call in _MOVES:
        with _current() as rec:
            entry = rec.fds.get(fd) if rec else None
            if rec and entry and entry.flags & (os.O_RDWR | os.O_WRONLY) and rec.use(fd):
                return original(*args, **kw)
        return original(*args, **kw)

    label = call if raw or call.startswith("fcntl.") else f"os.{call}"
    pending: list[str] = []
    with _current() as rec:
        if rec is None:
            return original(*args, **kw)
        if call in _TRANSFERS:
            if call == "sendfile":
                source = args[1] if len(args) > 1 else kw.get("in_fd")
                offset = args[2] if len(args) > 2 else kw.get("offset")
            else:
                source = args[0] if args else kw.get("src")
                offset = args[3] if len(args) > 3 else kw.get("offset_src")
            src = rec.use(source) if source is not None else None
            if src and src.flags & os.O_RDWR and offset is None:
                pending.append(f"{label}: shared file position; use ordinary reads")
        entry = rec.use(fd)
        # Once unlocked, even a successful call may return after fd has
        # been closed and reused. For dup and dup2 classify the source.
        info = entry.info if entry else None
        if entry is None and call != "close":
            info = rec.untracked(label, fd, pending)
        if call == "dup2":
            target = args[1] if len(args) > 1 else kw["fd2"]
            replaced = rec.use(target)
            if entry or replaced:
                result = original(*args, **kw)
                if entry:
                    rec.fds[target] = entry
                else:
                    rec.fds.pop(target, None)
                    rec.issues.extend(pending)
                return result
        if entry is not None:
            if call in _WRITES and not raw:
                return _write(rec, fd, entry, call, original, args, kw)
            elif call in ("truncate", "ftruncate"):
                with _expect(rec, "os.truncate"):
                    result = original(*args, **kw)
                size = result if raw else args[1] if len(args) > 1 else kw["length"]
                rec.emit(Truncate(entry.node, size, rec.paths[entry.node]))
                return result
            elif call in ("close", "dup", "write", "fsync", "fdatasync", "fcntl.F_FULLFSYNC"):
                result = original(*args, **kw)
                if call == "close":
                    rec.fds.pop(fd, None)
                elif call == "dup":
                    rec.fds[result] = entry
                elif call == "write":
                    if result:
                        rec.written(fd, entry, args[0], result)
                else:
                    rec.synced(entry)
                return result
            pending.append(f"{label}: {rec.paths[entry.node]}; use ordinary writes")

        if info is not None:
            flight.unlocked = (fd, info)

    # Pipes, devices and unsupported transfers can block on another worker.
    if call in ("truncate", "ftruncate"):
        with _expect(rec, "os.truncate"):
            result = original(*args, **kw)
    else:
        result = original(*args, **kw)
    if pending:
        with _state_lock:
            if _active is rec:
                rec.issues.extend(pending)
    return result


def _intercept(call: str, original: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(original)
    def wrapper(*args: Any, **kw: Any) -> Any:
        with _calling(f"os.{call}") as flight:
            if _active is None:
                return original(*args, **kw)
            args = _arguments(call, args, kw)
            if call in ("sync", "chdir", "fchdir"):
                with _current() as rec:
                    result = original(*args, **kw)
                    if call == "sync" and rec:
                        rec.emit(SyncAll())
                    return result
            fd: Any = args[0] if args else kw.get("path" if call == "truncate" else "fd")
            if call in _PATHS or (call == "truncate" and not isinstance(fd, int)):
                return _path_step(call, original, args, kw)
            if call == "sendfile":
                fd = args[0] if args else kw.get("out_fd")
            elif call in ("copy_file_range", "splice"):
                fd = args[1] if len(args) > 1 else kw.get("dst")
            elif call in ("readinto", "readv", "preadv"):
                # A traceback can keep args alive. Release every export even if
                # acquiring a later buffer fails, and do it outside the lock.
                with ExitStack() as stack:
                    buffers = [args[1]] if call == "readinto" else args[1]
                    views = [stack.enter_context(memoryview(b)) for b in buffers]
                    prepared = views[0] if call == "readinto" else views
                    return _fd_step(flight, fd, call, original, (fd, prepared, *args[2:]), kw)
            return _fd_step(flight, fd, call, original, args, kw)

    return wrapper


_T = TypeVar("_T")


class _Raw(io.FileIO):
    def _step(self, call: str, method: Callable[..., _T], *args: Any) -> _T:
        with _calling(call) as flight:
            if _active is None or self.closed:
                return method(*args)
            fd = self.fileno()
            if call == "readinto":
                with memoryview(args[0]) as view:
                    return cast(_T, _fd_step(flight, fd, call, method, (view,), {}, raw=True))
            if call == "write":
                args = (_payload(args[0]),)
            else:
                args = tuple(None if arg is None else operator.index(arg) for arg in args)
            return cast(_T, _fd_step(flight, fd, call, method, args, {}, raw=True))

    def write(self, b: Any, /) -> int:
        return self._step("write", super().write, b)

    def truncate(self, size: Any = None, /) -> int:
        return self._step("truncate", super().truncate, size)

    def seek(self, offset: Any, whence: Any = 0, /) -> int:
        return self._step("seek", super().seek, offset, whence)

    def read(self, size: Any = -1, /) -> bytes:
        return self._step("read", super().read, size)

    def readall(self) -> bytes:
        return self._step("readall", super().readall)

    def readinto(self, b: Any, /) -> int:
        return self._step("readinto", super().readinto, b)

    @_calling("close")
    def close(self) -> None:
        with _current() as rec:
            if rec is not None and super().closefd and not super().closed:
                fd = super().fileno()
                if rec.use(fd):
                    super().close()
                    rec.fds.pop(fd, None)
                    return
        super().close()


def _opener(path: Any, flags: int) -> int:
    return os.open(path, flags, 0o666)


@_calling("open")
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
    if _active is None:
        return _original_open(file, mode, buffering, encoding, errors, newline, closefd, opener)
    file = operator.index(file) if hasattr(type(file), "__index__") else _name(file)
    buffering = operator.index(buffering)
    closefd = bool(closefd)
    modifying = "open" if any(c in mode for c in "wax+") else None
    pending: list[str] = []
    # An unresolved path still needs the raw layer: creation or truncation
    # can succeed even if setting up the text wrapper later fails.
    outside = False
    with _current() as rec:
        if rec and not isinstance(file, int) and opener is None:
            outside = rec.path(file, call=modifying, pending=pending) is None and not pending
    # A relative name may move inside the root before the actual open.
    if rec is None or (outside and os.path.isabs(file)):
        return _original_open(file, mode, buffering, encoding, errors, newline, closefd, opener)
    binary = "b" in mode
    if len(set(mode)) != len(mode) or (binary and "t" in mode):
        raise ValueError(f"invalid mode: {mode!r}")
    if binary and any(opt is not None for opt in (encoding, errors, newline)):
        raise ValueError("binary mode doesn't take an encoding, errors or newline argument")
    if binary and buffering == 1:
        warnings.warn("line buffering isn't supported in binary mode", RuntimeWarning, stacklevel=3)
        buffering = -1
    # os.open records creation/truncation even if building a later layer fails.
    # tempfile passes its directory here and opens the actual file in its opener.
    raw_mode = str.__str__(mode.replace("t", ""))
    with _expect(rec, "open"):
        if isinstance(file, int):
            with _state_lock:
                entry = rec.use(file) if _active is rec else None
                if entry:
                    # FileIO can seek to EOF on a shared descriptor in append mode.
                    raw = _Raw(file, raw_mode, closefd)
                elif modifying and _active is rec:
                    rec.untracked("open", file, pending)
            if not entry:
                raw = _Raw(file, raw_mode, closefd)
        else:
            raw = _Raw(file, raw_mode, closefd, opener=opener if opener is not None else _opener)
    try:
        with _state_lock:
            if _active is rec:
                rec.issues.extend(pending)
                if not isinstance(file, int) and raw.writable():
                    if rec.use(raw.fileno()) is None:
                        rec.untracked("open", raw.fileno(), rec.issues)
                    elif outside:
                        rec.issues.append(f"open: working directory changed while opening {file}")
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
        with _calling("fcntl.fcntl") as flight:
            if _active is None:
                return original(fd, cmd, *args)
            command = operator.index(cmd)
            if command != fullfsync:
                return original(fd, command, *args)
            number = _fileno(fd)
            if args and not isinstance(args[0], (int, bytes, str)):
                value = args[0]
                prepared = operator.index(value) if hasattr(type(value), "__index__") else _payload(value)
                args = (prepared, *args[1:])
            return _fd_step(flight, number, "fcntl.F_FULLFSYNC", original, (number, command, *args), {})

    return fcntl


def _watch_start(original: Callable[..., Any], event: str) -> Callable[..., Any]:
    # Older CPython versions omit these thread/process audit events.
    @wraps(original)
    def start(*args: Any, **kw: Any) -> Any:
        _audit(event, args)
        return original(*args, **kw)

    return start


@contextmanager
def _patches() -> Iterator[None]:
    saved: list[tuple[dict[str, Any], str, Any, Any]] = []
    replacements: dict[int, Any] = {}
    originals: dict[int, Any] = {}

    def patch(namespace: dict[str, Any], name: str, value: Any) -> None:
        if name in namespace:
            saved.append((namespace, name, namespace[name], value))
            namespace[name] = value

    def intercept(module: ModuleType, name: str, wrapper: Any) -> None:
        replacements[id(vars(module)[name])] = wrapper
        patch(vars(module), name, wrapper)

    try:
        if sys.version_info < (3, 12):
            for name in ("start_new_thread", "start_new"):
                intercept(_thread, name, _watch_start(vars(_thread)[name], "_thread.start_new_thread"))
        if os.name == "posix":
            native = import_module("_posixsubprocess")
            intercept(native, "fork_exec", _watch_start(native.fork_exec, "_posixsubprocess.fork_exec"))
        if sys.platform == "darwin":
            fcntl = import_module("fcntl")
            intercept(fcntl, "fcntl", _watch_fullfsync(fcntl.fcntl, fcntl.F_FULLFSYNC))
        for name in _OS:
            if name in vars(os):
                intercept(os, name, _intercept(name, vars(os)[name]))
        for module in (io, builtins):
            intercept(module, "open", _open)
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


def _begin(root: Path, on_op: Callable[[int, Op], None] | None) -> tuple[_Recorder, set[threading.Thread]]:
    global _active, _waiting
    owner = threading.current_thread()
    root = Path(os.fsdecode(root))
    deadline = time.monotonic() + 1
    while True:
        # enumerate takes a lock of its own, so never call it under ours.
        before = set(threading.enumerate())
        with _state_lock:
            busy = [c for c in _inflight.copy() if c.thread is not owner]
            _waiting = owner if busy else None
            if not busy:
                try:
                    info = root.lstat()
                    if reparse(info) or stat.S_ISLNK(info.st_mode):
                        raise UnsupportedOperationError(
                            f"symlink or reparse point {root}; use an ordinary root"
                        )
                    location = _stored(root)
                except (OSError, ValueError, RuntimeError) as exc:
                    raise UntrackedIOError(diagnostic(f"cannot resolve root {root}: {exc}")) from exc
                rec = _Recorder(location, on_op)
                _active = rec
                return rec, before
        if time.monotonic() >= deadline:
            calls = ", ".join(sorted({f"{c.thread.name} in {c.name}" for c in busy}))
            raise UnsupportedOperationError(
                diagnostic(f"busy threads: {calls}; let them finish or join them before the next recording")
            )
        time.sleep(0.001)


def record(
    root: Path,
    run: Callable[[Path], object],
    *,
    on_op: Callable[[int, Op], None] | None = None,
) -> Recording:
    """Record one observed order of operations. Other thread interleavings are not explored.

    on_op observes each prefix under the recorder lock and must not wait for other threads.
    """
    global _active, _installed, _waiting
    if not _record_guard.acquire(blocking=False):
        raise RuntimeError("record is not reentrant")
    try:
        if not _installed:
            sys.addaudithook(_audit)
            _installed = True
        # Installing patches may acquire import locks.
        with _patches():
            try:
                rec, before = _begin(root, on_op)
                run(root)
                rec.wait_for_workers(before)
            finally:
                with _state_lock:
                    _waiting = _active = None
        return rec.finish()
    finally:
        _record_guard.release()
