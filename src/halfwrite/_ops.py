"""Shared vocabulary of the recorder and the crash model. See docs/model.md."""

from __future__ import annotations

from dataclasses import dataclass, field

ROOT = 0  # node id of the root directory


@dataclass(frozen=True)
class Write:
    node: int
    offset: int
    data: bytes
    path: str = field(default="", compare=False)  # path at the time of the operation, for display only


@dataclass(frozen=True)
class Truncate:
    node: int
    size: int
    path: str = field(default="", compare=False)


@dataclass(frozen=True)
class SyncFile:
    node: int
    path: str = field(default="", compare=False)


@dataclass(frozen=True)
class Link:
    """A new, empty file or directory `node` appears as `name` in directory `parent`."""

    parent: int
    name: str
    node: int
    is_dir: bool
    path: str = field(default="", compare=False)


@dataclass(frozen=True)
class HardLink:
    """Another directory entry for an existing file node."""

    parent: int
    name: str
    node: int
    path: str = field(default="", compare=False)
    src_path: str = field(default="", compare=False)


@dataclass(frozen=True)
class Symlink:
    parent: int
    name: str
    node: int
    target: str
    is_dir: bool
    path: str = field(default="", compare=False)


@dataclass(frozen=True)
class Unlink:
    parent: int
    name: str
    path: str = field(default="", compare=False)


@dataclass(frozen=True)
class Rename:
    """Atomic; replaces an existing destination."""

    src_parent: int
    src_name: str
    dst_parent: int
    dst_name: str
    # Entry of dst_parent that the rename also removes. Only set on case-insensitive filesystems,
    # when the replaced file was spelled differently ("Config.json" replaced by "config.json").
    replaced: str = ""
    path: str = field(default="", compare=False)
    dst_path: str = field(default="", compare=False)


@dataclass(frozen=True)
class SyncDir:
    node: int
    path: str = field(default="", compare=False)


@dataclass(frozen=True)
class SyncAll:
    path: str = field(default="", compare=False)


Metadata = Link | HardLink | Symlink | Unlink | Rename
Op = Write | Truncate | SyncFile | Metadata | SyncDir | SyncAll


@dataclass(frozen=True)
class Recording:
    """Initial tree plus the operations performed on it. Paths use '/' and are relative to the root."""

    files: dict[int, bytes]  # file node -> initial content
    dirs: dict[int, dict[str, int]]  # directory node -> entries (name -> node); always contains ROOT
    ops: tuple[Op, ...]
    threads: int = field(default=1, compare=False)
    symlinks: dict[int, tuple[str, bool]] = field(default_factory=dict)


@dataclass(frozen=True)
class HardLinkTo:
    path: str  # lexicographically first full path to the file, which carries its bytes


@dataclass(frozen=True)
class SymlinkTo:
    target: str
    is_dir: bool


# Relative '/' path -> content, link, or None for a directory. The root itself is not listed.
Entry = bytes | None | HardLinkTo | SymlinkTo
Tree = dict[str, Entry]
