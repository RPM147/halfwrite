"""Tree snapshots and an independent, all-operations replay for the recording guard."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from ._errors import UntrackedIOError
from ._ops import ROOT, Link, Recording, Rename, Tree, Truncate, Unlink, Write


def diagnostic(message: str) -> str:
    # Preserve native names in operations, escape them only for display.
    return message.encode("ascii", "backslashreplace").decode("ascii")


def _join(parent: str, name: str) -> str:
    return f"{parent}/{name}" if parent else name


def snapshot(root: Path, issues: list[str]) -> Tree:
    tree: Tree = {}

    def visit(directory: Path, prefix: str) -> None:
        for name in sorted(os.listdir(directory)):
            path = directory / name
            key = _join(prefix, name)
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                issues.append(f"snapshot: symlink or reparse point {path}; use ordinary files")
            elif stat.S_ISDIR(info.st_mode):
                tree[key] = None
                visit(path, key)
            elif not stat.S_ISREG(info.st_mode):
                issues.append(f"snapshot: unsupported file {path}; use ordinary files")
            else:
                if info.st_nlink > 1:
                    issues.append(f"snapshot: hard link {path}; use separate files")
                tree[key] = path.read_bytes()

    try:
        if not root.is_dir() or root.is_symlink():
            issues.append(f"snapshot: expected an ordinary directory at {root}")
        else:
            visit(root, "")
    except OSError as exc:
        raise UntrackedIOError(diagnostic(f"snapshot failed under {root}: {exc}")) from exc
    return tree


def initial(tree: Tree) -> tuple[Recording, dict[str, int]]:
    paths = {"": ROOT}
    files: dict[int, bytes] = {}
    dirs: dict[int, dict[str, int]] = {ROOT: {}}
    for node, (path, data) in enumerate(tree.items(), 1):
        parent, _, name = path.rpartition("/")
        paths[path] = node
        dirs[paths[parent]][name] = node
        if data is None:
            dirs[node] = {}
        else:
            files[node] = data
    return Recording(files, dirs, ()), paths


def replay(recording: Recording) -> Tree:
    # Keep detached nodes alive: an open descriptor can still write to them.
    files = {node: bytearray(data) for node, data in recording.files.items()}
    dirs = {node: entries.copy() for node, entries in recording.dirs.items()}
    for op in recording.ops:
        if isinstance(op, Link):
            dirs[op.parent][op.name] = op.node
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

    def visit(directory: int, prefix: str) -> None:
        for name, node in dirs[directory].items():
            path = _join(prefix, name)
            if node in dirs:
                tree[path] = None
                visit(node, path)
            else:
                tree[path] = bytes(files[node])

    visit(ROOT, "")
    return tree
