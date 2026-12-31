"""Intercept ordinary CPython file operations for the duration of a single run."""

from __future__ import annotations

import builtins
import io
import mmap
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
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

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


def _stored(path: Path) -> Path:
    # realpath expands Windows short names. On case-insensitive POSIX volumes
    # it preserves the spelling supplied by the caller.
    resolved = Path(os.path.realpath(path))
    if sys.platform == "darwin":
        current = Path(resolved.anchor)
        for part in resolved.parts[1:]:
            child = current / part
            try:
                if child.exists() and part not in os.listdir(current):
                    child = next((p for p in current.iterdir() if p.samefile(child)), child)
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

    def path(self, value: Any, dir_fd: int | None = None) -> str | None:
        if isinstance(value, int):
            entry = self.descriptor(value)
            if entry:
                return self.paths[entry.node]
            # A descriptor opened before run can bypass the open audit event.
            try:
                info = os.fstat(value)
            except (OSError, OverflowError):
                return None
            if stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode):
                for name in self.nodes:
                    candidate = _stat(self.root / name)
                    if candidate and os.path.samestat(info, candidate):
                        return name
            return None
        try:
            path = Path(os.fsdecode(value))
            if dir_fd is not None and dir_fd != -1 and not path.is_absolute():
                directory = self.descriptor(dir_fd)
                if directory:
                    path = self.root / self.paths[directory.node] / path
                elif sys.platform.startswith("linux"):
                    path = Path(os.readlink(f"/proc/self/fd/{dir_fd}")) / path
                else:
                    # A descriptor opened before recording may designate the root.
                    base = self.path(dir_fd)
                    if base is not None:
                        path = self.root / base / path
            resolved = _stored(path)
            if resolved.is_relative_to(self.root):
                return "/".join(resolved.relative_to(self.root).parts)
            return None
        except (ValueError, TypeError, OSError, RuntimeError):
            return None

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

    def metadata(self, call: str, src: str, dst: str | None = None) -> None:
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
            for path in list(self.nodes):
                if path == src or path.startswith(src + "/"):
                    node = self.nodes.pop(path)
                    new = dst + path[len(src) :]
                    self.nodes[new] = node
                    self.paths[node] = new
            self.emit(Rename(directory, name, other, leaf, src, dst))

    def opened(self, fd: int, path: str, flags: int, before: os.stat_result | None) -> None:
        info = os.fstat(fd)
        if flags & getattr(os, "O_TEMPORARY", 0):
            self.issues.append(f"os.open O_TEMPORARY: {path}; use delete=False and unlink explicitly")
        tmpfile = getattr(os, "O_TMPFILE", 0)
        if tmpfile and flags & tmpfile == tmpfile:
            self.issues.append(f"os.open O_TMPFILE: {path}; use a named temporary file")
            return
        if before is None:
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


def _audit(event: str, args: tuple[Any, ...]) -> None:
    rec = _active
    if rec is None:
        return
    if getattr(_local, "event", None) == event:
        _local.event = None
        return
    if event in (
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
    elif event == "mmap.__new__":
        if args[2] in (mmap.ACCESS_READ, mmap.ACCESS_COPY):
            return
    elif event == "sqlite3.connect":
        if args[0] in (":memory:", b":memory:"):
            return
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
        path = rec.path(value, directory)
        if path is not None:
            hint = "use ordinary files" if event in ("os.symlink", "os.link") else "use open or os functions"
            rec.issues.append(f"{event} outside recorder: {rec.root / path}; {hint}")
            break


def _path_call(
    rec: _Recorder, call: str, original: Callable[..., Any], args: tuple[Any, ...], kw: dict[str, Any]
) -> Any:
    rename = call in ("replace", "rename")
    source = args[0] if args else kw.get("src" if rename else "path")
    target = (args[1] if len(args) > 1 else kw.get("dst")) if rename else None
    directory = kw.get("src_dir_fd" if rename else "dir_fd")
    other = kw.get("dst_dir_fd")
    src = rec.path(source, directory)
    dst = rec.path(target, other) if rename else None
    if src is None and dst is None:
        return original(*args, **kw)
    flags = (args[1] if len(args) > 1 else kw.get("flags", 0)) if call == "open" else 0
    if (directory is not None or other is not None) and (call != "open" or flags & _WRITE_FLAGS):
        rec.issues.append(f"os.{call} dir_fd: {source} {target or ''}; pass absolute paths")
    before = _stat(source, directory) if call == "open" else None
    event = {"replace": "os.rename", "unlink": "os.remove", "open": "open"}.get(call, "os." + call)
    with _expect(event):
        result = original(*args, **kw)
    if rename:
        if src is None or dst is None:
            rec.issues.append(
                f"os.{call} crosses root: {source} -> {target}; "
                "create the temporary file in the same directory"
            )
        else:
            # Query spelling after a case-only rename or replacement.
            rec.metadata(call, src, rec.path(target, other) or dst)
    elif src is not None:
        if call == "open":
            rec.opened(result, rec.path(source, directory) or src, flags, before)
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
        fd: Any = args[0] if args else kw.get("fd", kw.get("path"))
        if call in ("open", "mkdir", "rmdir", "remove", "unlink", "rename", "replace") or (
            call == "truncate" and not isinstance(fd, int)
        ):
            return _path_call(rec, call, original, args, kw)
        if call in ("copy_file_range", "splice"):
            fd = args[1] if len(args) > 1 else kw.get("dst")
        entry = rec.descriptor(fd) if isinstance(fd, int) else None
        if call in ("close", "dup", "dup2"):
            result = original(*args, **kw)
            if call == "close":
                rec.fds.pop(fd, None)
            elif entry:
                rec.fds[result] = entry
            else:
                rec.fds.pop(result, None)
            return result
        if entry is None:
            result = original(*args, **kw)
            unknown = rec.path(fd) if isinstance(fd, int) else None
            if unknown is not None:
                rec.issues.append(f"os.{call}: untracked descriptor for {rec.root / unknown}; open in run")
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
        elif call in ("truncate", "ftruncate"):
            with _expect("os.truncate"):
                result = original(*args, **kw)
            rec.emit(Truncate(entry.node, os.fstat(fd).st_size, path))
        elif call in ("fsync", "fdatasync"):
            result = original(*args, **kw)
            sync = SyncDir if stat.S_ISDIR(entry.info.st_mode) else SyncFile
            rec.emit(sync(entry.node, path))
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
            return super().write(b)
        data = bytes(memoryview(b))
        count = super().write(b)
        if count:
            rec.written(fd, entry, data, count)
        return count

    def truncate(self, size: Any = None, /) -> int:
        rec = _active
        if rec is None or self.closed:
            return super().truncate(size)
        entry = rec.descriptor(self.fileno())
        if entry is None:
            return super().truncate(size)
        with _expect("os.truncate"):
            result = super().truncate(size)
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
    if rec is not None and not isinstance(file, int):
        file = os.fspath(file)
    if rec is None or rec.path(file) is None:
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
    try:
        if rec.descriptor(raw.fileno()) is None and raw.writable():
            rec.issues.append(f"open: untracked opener for {file}; use os.open")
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
        rec = _Recorder(_stored(root), on_op)
        with _patches():
            _active = rec
            try:
                run(root)
            finally:
                _active = None
        return rec.finish()
    finally:
        _lock.release()
