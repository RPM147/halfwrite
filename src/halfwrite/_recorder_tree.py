"""Tree snapshots and an independent, all-operations replay for the recording guard."""

from __future__ import annotations

import os
import stat
from pathlib import Path, PureWindowsPath

from ._errors import UntrackedIOError
from ._ops import (
    ROOT,
    HardLink,
    HardLinkTo,
    Link,
    Recording,
    Rename,
    Symlink,
    SymlinkTo,
    Tree,
    Truncate,
    Unlink,
    Write,
)


def diagnostic(message: str) -> str:
    # Preserve native names in operations, escape them only for display.
    return message.encode("ascii", "backslashreplace").decode("ascii")


def _join(parent: str, name: str) -> str:
    return f"{parent}/{name}" if parent else name


def reparse(info: os.stat_result) -> bool:
    return bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def read_symlink(path: Path, info: os.stat_result) -> SymlinkTo:
    try:
        target = os.readlink(path)
    except (OSError, ValueError) as exc:
        raise UntrackedIOError(f"cannot read symlink {path}: {exc}; use a readable relative link") from exc
    # Never resolve the target. It may be dangling, or become dangling after a rename.
    if not target or Path(target).anchor or PureWindowsPath(target).drive or ".." in Path(target).parts:
        raise UntrackedIOError(
            f"symlink {path} -> {target!r}; use a nonempty relative target without a drive or '..'"
        )
    is_dir = os.name == "nt" and bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_DIRECTORY)
    return SymlinkTo(target, is_dir)


def snapshot(root: Path, issues: list[str]) -> Tree:
    tree: Tree = {}
    groups: dict[tuple[int, int], tuple[int, list[str]]] = {}

    def visit(directory: Path, prefix: str) -> None:
        for name in sorted(os.listdir(directory)):
            path = directory / name
            key = _join(prefix, name)
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                if info.st_nlink != 1:
                    issues.append(f"snapshot: hard link of symlink {path}; use separate symlinks")
                try:
                    tree[key] = read_symlink(path, info)
                except UntrackedIOError as exc:
                    issues.append(f"snapshot: {exc}")
            elif reparse(info):
                issues.append(f"snapshot: reparse point {path}; use ordinary files or relative symlinks")
            elif stat.S_ISDIR(info.st_mode):
                tree[key] = None
                visit(path, key)
            elif not stat.S_ISREG(info.st_mode):
                issues.append(f"snapshot: unsupported file {path}; use ordinary files")
            else:
                if not info.st_ino:
                    if info.st_nlink != 1:
                        issues.append(f"snapshot: unknown inode for hard link {path}; use separate files")
                    else:
                        tree[key] = path.read_bytes()
                    continue
                identity = (info.st_dev, info.st_ino)
                count, names = groups.setdefault(identity, (info.st_nlink, []))
                if count != info.st_nlink:
                    issues.append(f"snapshot: inconsistent link count for {path}; use separate files")
                names.append(key)
                tree[key] = None  # retain traversal order until all names are known

    try:
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode) or reparse(info):
            issues.append(f"snapshot: use an ordinary directory at {root}, without reparse points")
        else:
            visit(root, "")
        for count, names in groups.values():
            first = min(names)
            if len(names) != count:
                issues.append(
                    f"snapshot: hard link count mismatch for {first} (possibly outside root); "
                    "keep all names below root"
                )
                continue
            tree[first] = (root / first).read_bytes()
            for other in names:
                if other != first:
                    tree[other] = HardLinkTo(first)
    except OSError as exc:
        raise UntrackedIOError(diagnostic(f"snapshot failed under {root}: {exc}")) from exc
    return tree


def initial(tree: Tree) -> tuple[Recording, dict[str, int]]:
    paths = {"": ROOT}
    files: dict[int, bytes] = {}
    symlinks: dict[int, tuple[str, bool]] = {}
    dirs: dict[int, dict[str, int]] = {ROOT: {}}
    # A depth-first snapshot can visit an alias before the path carrying the bytes.
    for path, data in tree.items():
        if not isinstance(data, HardLinkTo):
            paths[path] = len(paths)
    for path, data in tree.items():
        parent, _, name = path.rpartition("/")
        if isinstance(data, HardLinkTo):
            paths[path] = paths[data.path]
        node = paths[path]
        dirs[paths[parent]][name] = node
        if data is None:
            dirs[node] = {}
        elif isinstance(data, SymlinkTo):
            symlinks[node] = (data.target, data.is_dir)
        elif isinstance(data, bytes):
            files[node] = data
    return Recording(files, dirs, (), symlinks=symlinks), paths


def replay(recording: Recording) -> Tree:
    # Keep detached nodes alive: an open descriptor can still write to them.
    files = {node: bytearray(data) for node, data in recording.files.items()}
    symlinks = recording.symlinks.copy()
    dirs = {node: entries.copy() for node, entries in recording.dirs.items()}
    for op in recording.ops:
        if isinstance(op, Link | HardLink | Symlink):
            dirs[op.parent][op.name] = op.node
            if isinstance(op, Symlink):
                symlinks[op.node] = (op.target, op.is_dir)
            elif isinstance(op, Link):
                if op.is_dir:
                    dirs[op.node] = {}
                else:
                    files[op.node] = bytearray()
        elif isinstance(op, Unlink):
            del dirs[op.parent][op.name]
        elif isinstance(op, Rename):
            if op.replaced:
                del dirs[op.dst_parent][op.replaced]
            dirs[op.dst_parent][op.dst_name] = dirs[op.src_parent].pop(op.src_name)
        elif isinstance(op, (Truncate, Write)):
            data = files[op.node]
            size = op.size if isinstance(op, Truncate) else op.offset + len(op.data)
            if size > len(data):
                data.extend(bytes(size - len(data)))
            if isinstance(op, Truncate):
                del data[size:]
            else:
                data[op.offset : size] = op.data

    tree: Tree = {}
    names: dict[int, list[str]] = {}

    def visit(directory: int, prefix: str) -> None:
        for name, node in dirs[directory].items():
            path = _join(prefix, name)
            if node in dirs:
                tree[path] = None
                visit(node, path)
            elif node in symlinks:
                tree[path] = SymlinkTo(*symlinks[node])
            else:
                tree[path] = None  # preserve traversal order
                names.setdefault(node, []).append(path)

    visit(ROOT, "")
    for node, paths in names.items():
        first = min(paths)
        tree[first] = bytes(files[node])
        for alias in paths:
            if alias != first:
                tree[alias] = HardLinkTo(first)
    return tree
