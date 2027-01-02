"""Enumerate reachable restart trees under the rules in docs/model.md."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from ._errors import UntrackedIOError
from ._ops import (
    ROOT,
    Entry,
    HardLink,
    HardLinkTo,
    Link,
    Metadata,
    Op,
    Recording,
    Rename,
    Symlink,
    SymlinkTo,
    SyncAll,
    SyncDir,
    SyncFile,
    Tree,
    Truncate,
    Unlink,
    Write,
)

_Data = Write | Truncate
_Pending = list[tuple[int, _Data]]
_Dirs = dict[int, dict[str, int]]
_Undo = tuple[int, str, int | None]


@dataclass(frozen=True)
class CrashState:
    """A tree's simplest witness. In results, done indicates a separate post-return witness."""

    model: str
    crash_after: int
    done: bool
    tree: Tree
    lost: Mapping[int, str]
    done_witness: CrashState | None = None

    def rank(self) -> tuple[int, int, str]:
        return len(self.lost), self.crash_after, self.model


@dataclass(frozen=True)
class Enumeration:
    states: list[CrashState]
    complete: bool


def _apply(data: bytes, op: _Data) -> bytes:
    if isinstance(op, Truncate):
        return data[: op.size].ljust(op.size, b"\0")
    end = op.offset + len(op.data)
    return data[: op.offset].ljust(op.offset, b"\0") + op.data + data[end:]


def _paths(dirs: _Dirs) -> dict[str, int]:
    result: dict[str, int] = {}
    stack = [("", ROOT)]
    while stack:
        prefix, parent = stack.pop()
        for name, node in dirs[parent].items():
            path = prefix + name
            result[path] = node
            if node in dirs:
                stack.append((path + "/", node))
    return result


class _Disk:
    def __init__(self, recording: Recording) -> None:
        self.dirs = {node: entries.copy() for node, entries in recording.dirs.items()}
        self.files = recording.files.copy()
        self.symlinks = recording.symlinks.copy()
        self.durable = recording.files.copy()
        self.pending: dict[int, _Pending] = {}
        self.metadata: list[tuple[int, list[_Undo]]] = []
        self.last_change: dict[int, int] = {}
        self.floor = 0

    def step(self, i: int, op: Op) -> None:
        if isinstance(op, Write | Truncate):
            self.files[op.node] = _apply(self.files[op.node], op)
            self.pending.setdefault(op.node, []).append((i, op))
        elif isinstance(op, SyncFile):
            self.durable[op.node] = self.files[op.node]
            self.pending.pop(op.node, None)
        elif isinstance(op, SyncAll):
            self.durable.update(self.files)
            self.pending.clear()
            self.floor = len(self.metadata)
        elif isinstance(op, SyncDir):
            self.floor = max(self.floor, self.last_change.get(op.node, 0))
        else:
            undo: list[_Undo] = []
            if isinstance(op, Link | HardLink | Symlink):
                if isinstance(op, Link):
                    if op.is_dir:
                        self.dirs[op.node] = {}
                    else:
                        self.files[op.node] = self.durable[op.node] = b""
                elif isinstance(op, Symlink):
                    self.symlinks[op.node] = (op.target, op.is_dir)
                undo.append((op.parent, op.name, None))
                self.dirs[op.parent][op.name] = op.node
            elif isinstance(op, Unlink):
                undo.append((op.parent, op.name, self.dirs[op.parent].pop(op.name)))
            else:
                src = self.dirs[op.src_parent].pop(op.src_name)
                dest = self.dirs[op.dst_parent]
                undo.append((op.src_parent, op.src_name, src))
                if op.replaced:
                    if op.replaced not in dest:
                        raise UntrackedIOError(f"rename step {i} replaced missing entry {op.replaced!a}")
                    undo.append((op.dst_parent, op.replaced, dest.pop(op.replaced)))
                undo.append((op.dst_parent, op.dst_name, dest.get(op.dst_name)))
                dest[op.dst_name] = src
            self.metadata.append((i, undo))
            for parent, _, _ in undo:
                self.last_change[parent] = len(self.metadata)

    def tree(self) -> Tree:
        return self.layout_tree(_paths(self.dirs))[0]

    def layout_tree(self, paths: dict[str, int]) -> tuple[Tree, dict[int, str]]:
        # Preserve traversal order for enumeration. Only the least full path carries data.
        tree: Tree = {}
        first: dict[int, str] = {}
        for path, node in paths.items():
            if node in self.symlinks:
                tree[path] = SymlinkTo(*self.symlinks[node])
            elif node in self.dirs:
                tree[path] = None
            else:
                first[node] = min(path, first.get(node, path))
                tree[path] = self.files[node]
        for path, node in paths.items():
            if node in first and path != first[node]:
                tree[path] = HardLinkTo(first[node])
        return tree, first

    def layouts(self) -> Iterator[tuple[dict[str, int], dict[int, str]]]:
        lost: dict[int, str] = {}
        yield _paths(self.dirs), lost
        if self.floor == len(self.metadata):
            return
        # Undo entries only. An unlinked or replaced node can still have pending data.
        dirs = {node: entries.copy() for node, entries in self.dirs.items()}
        for j in range(len(self.metadata) - 1, self.floor - 1, -1):
            i, undo = self.metadata[j]
            for parent, name, old in reversed(undo):
                if old is None:
                    del dirs[parent][name]
                else:
                    dirs[parent][name] = old
            lost[i] = "lost"
            yield _paths(dirs), lost


def apply_ops(recording: Recording, k: int) -> Tree:
    if not 0 <= k <= len(recording.ops):
        raise ValueError("invalid operation count")
    disk = _Disk(recording)
    for i, op in enumerate(recording.ops[:k], 1):
        disk.step(i, op)
    return disk.tree()


TreeKey = frozenset[tuple[str, Entry]]


def _remap(disk: _Disk, recovery: Recording) -> Iterator[Op]:
    paths = _paths(disk.dirs)
    nodes = {ROOT: ROOT}
    nodes.update({node: paths[path] for path, node in _paths(recovery.dirs).items()})
    # Even invisible nodes can reappear if metadata is lost.
    highest = max(max(disk.dirs), max(disk.files, default=ROOT), max(disk.symlinks, default=ROOT))
    for op in recovery.ops:
        if isinstance(op, Link | Symlink):
            highest += 1
            nodes[op.node] = highest
            yield replace(op, node=highest, parent=nodes[op.parent])
        elif isinstance(op, HardLink):
            yield replace(op, node=nodes[op.node], parent=nodes[op.parent])
        elif isinstance(op, Unlink):
            yield replace(op, parent=nodes[op.parent])
        elif isinstance(op, Rename):
            yield replace(op, src_parent=nodes[op.src_parent], dst_parent=nodes[op.dst_parent])
        elif isinstance(op, SyncAll):
            yield op
        else:
            yield replace(op, node=nodes[op.node])


def kill_sources(
    run: Recording, recoveries: Mapping[TreeKey, Recording]
) -> Iterator[tuple[CrashState, Recording]]:
    disk = _Disk(run)
    for k in range(len(run.ops) + 1):
        if k:
            disk.step(k, run.ops[k - 1])
        tree = disk.tree()
        recovery = recoveries.get(frozenset(tree.items()))
        if recovery is None or tree != apply_ops(recovery, 0):
            raise UntrackedIOError("recover started on a different tree from the run prefix")
        prefix = CrashState("kill", k, k == len(run.ops), tree, {})
        ops = run.ops[:k] + tuple(_remap(disk, recovery))
        yield prefix, replace(run, ops=ops, threads=max(run.threads, recovery.threads))


@dataclass(frozen=True)
class _Variant:
    # Describe losses compactly until the combination is actually visited.
    data: bytes
    count: int
    index: int
    reason: str = "lost"

    def losses(self, pending: _Pending) -> Iterator[tuple[int, str]]:
        if self.reason == "hole":
            yield pending[self.index][0], "lost"
            return
        if self.reason == "size only":
            for i, op in pending[: self.index]:
                if isinstance(op, Write):
                    yield i, self.reason
        for pos in range(self.index, len(pending)):
            torn = pos == self.index and self.reason.startswith("torn")
            yield pending[pos][0], self.reason if torn else "lost"


def _variants(base: bytes, pending: _Pending, limit: int) -> list[_Variant]:
    n = len(pending)
    best: dict[bytes, _Variant] = {}

    def add(v: _Variant) -> None:
        if v.data not in best or v.count < best[v.data].count:
            best[v.data] = v

    data = size = base
    writes = 0
    appends: list[Write] = []
    add(_Variant(base, n, 0))
    for j, (_, op) in enumerate(pending):
        if isinstance(op, Write):
            if op.offset == len(data):
                appends.append(op)
            length = len(op.data)
            boundary = (op.offset + length - 1) // 4096 * 4096 - op.offset
            for cut in (length // 2, boundary):
                if 0 < cut < length:
                    torn = _apply(data, Write(op.node, op.offset, op.data[:cut]))
                    add(_Variant(torn, n - j, j, f"torn at {cut} of {length} bytes"))
            size = size.ljust(op.offset + length, b"\0")
            writes += 1
        else:
            size = _apply(size, op)
        add(_Variant(size, writes + n - j - 1, j + 1, "size only"))
        data = _apply(data, op)
        add(_Variant(data, n - j - 1, j + 1))
        if len(best) > limit:
            break

    # For consecutive appends, the next write fills a missed block with zeros.
    # Use the final content instead of replaying every suffix for every hole.
    if len(appends) == n and len(best) <= limit:
        view = memoryview(data)
        for j, block in enumerate(appends[:-1]):
            end = block.offset + len(block.data)
            hole = b"".join((view[: block.offset], bytes(len(block.data)), view[end:]))
            add(_Variant(hole, 1, j, "hole"))
        return sorted(best.values(), key=lambda v: v.count)

    # Equal hole outcomes stay equal through every subsequent operation.
    holes: dict[bytes, int] = {}
    data = base
    for j, (_, op) in enumerate(pending):
        after = _apply(data, op)
        if len(best) <= limit:
            holes = {_apply(content, op): index for content, index in holes.items()}
            holes.pop(after, None)
            if j + 1 < n and data != after:
                holes[data] = j
        data = after
    for hole, index in holes.items():
        add(_Variant(hole, 1, index, "hole"))
    add(_Variant(data, 0, n))
    return sorted(best.values(), key=lambda v: v.count)


def _combinations(
    options: dict[int, list[_Variant]], minimum: int, single: bool
) -> Iterator[dict[int, _Variant]]:
    """Walk only changed files, in increasing loss count, without expanding the product."""
    if single or len(options) <= 1:
        for node, variants in options.items():
            for variant in variants:
                if single and variant.count > 1:
                    break
                if variant.count >= minimum:
                    yield {node: variant}
        return

    nodes = list(options)
    maximum = sum(vs[-1].count for vs in options.values())

    def choices(start: int, remaining: int) -> Iterator[tuple[int, _Variant]]:
        for j in range(start, len(nodes)):
            for v in options[nodes[j]]:
                if v.count > remaining:
                    break
                yield j, v

    selected: dict[int, _Variant] = {}
    for count in range(minimum, maximum + 1):
        stack = [(choices(0, count), count, -1)]
        while stack:
            candidates, remaining, parent = stack[-1]
            for j, variant in candidates:
                selected[nodes[j]] = variant
                if variant.count == remaining:
                    yield selected
                    del selected[nodes[j]]
                else:
                    left = remaining - variant.count
                    stack.append((choices(j + 1, left), left, j))
                    break
            else:
                stack.pop()
                if parent >= 0:
                    del selected[nodes[parent]]


def _done(k: int, done_from: int | None, durable: bool, metadata: Mapping[int, str]) -> bool:
    return done_from is not None and k >= done_from and (not durable or all(i > done_from for i in metadata))


def _extremes(
    disk: _Disk, sizes: dict[int, bytes], k: int, done_from: int | None, durable: bool
) -> Iterator[CrashState]:
    for paths, metadata in disk.layouts():
        eligible = _done(k, done_from, durable, metadata)
        tree, names = disk.layout_tree(paths)
        pending = {node: path for node, path in names.items() if node in disk.pending}
        if not pending:
            if metadata:
                yield CrashState("power", k, eligible, tree, metadata.copy())
            continue

        # Every pending file damaged, then each one alone.
        groups = [pending]
        if len(pending) > 1:
            groups += [{node: path} for node, path in pending.items()]
        for group in groups:
            for contents, reason in ((disk.durable, "lost"), (sizes, "size only")):
                outcome = tree.copy()
                lost = metadata.copy()
                for node, path in group.items():
                    outcome[path] = contents[node]
                    for i, op in disk.pending[node]:
                        if reason == "lost" or isinstance(op, Write):
                            lost[i] = reason
                yield CrashState("power", k, eligible, outcome, lost)


def _power(
    disk: _Disk, k: int, done_from: int | None, durable: bool, limit: int, single: bool
) -> Iterator[CrashState]:
    for paths, metadata in disk.layouts():
        eligible = _done(k, done_from, durable, metadata)
        tree, names = disk.layout_tree(paths)
        if single and metadata:
            yield CrashState("power", k, eligible, tree, metadata.copy())
            return
        if len(metadata) > 1:
            yield CrashState("power", k, eligible, tree, metadata.copy())

        options: dict[int, list[_Variant]] = {}
        remaining = limit
        for node in names:
            if node in disk.pending:
                variants = _variants(disk.durable[node], disk.pending[node], remaining)
                if len(variants) > 1:
                    options[node] = variants[1:]
                    remaining -= len(variants) - 1
                    # Single-file changes alone now exceed the state limit.
                    if remaining <= 0:
                        break
        minimum = 1 if single or metadata else 2
        for changes in _combinations(options, minimum, single):
            lost = metadata.copy()
            outcome = tree.copy()
            for node, variant in changes.items():
                lost.update(variant.losses(disk.pending[node]))
                outcome[names[node]] = variant.data
            yield CrashState("power", k, eligible, outcome, lost)


def validate(models: Sequence[str], max_states: int) -> None:
    if not models or any(m not in ("kill", "power") for m in models):
        raise ValueError("models must contain 'kill', 'power', or both")
    if max_states < 1:
        raise ValueError("max_states must be positive")


def enumerate_states(
    recording: Recording,
    *,
    models: Sequence[str],
    max_states: int,
    metadata_durable_at_end: bool,
    first: int = 0,
    done_from: int | None = None,
    track_done: bool = False,
) -> Enumeration:
    """Replay the prefix before first without charging it to the state budget.

    done_from marks the return from run. Metadata after that step belongs
    to recovery, so losing it cannot disqualify a post-return witness.
    """
    validate(models, max_states)
    n = len(recording.ops)
    if not 0 <= first <= n:
        raise ValueError("invalid first crash point")
    if track_done:  # Compatibility with the original post-return enumeration.
        done_from = n

    def lossless() -> Iterator[CrashState]:
        # Both models allow the lossless trace. Reserve space for it first.
        model = "kill" if "kill" in models else "power"
        disk = _Disk(recording)
        if first == 0:
            yield CrashState(model, 0, done_from == 0, disk.tree(), {})
        for k, op in enumerate(recording.ops, 1):
            disk.step(k, op)
            if k >= first:
                yield CrashState(model, k, done_from is not None and k >= done_from, disk.tree(), {})

    def power(phase: Literal["extremes", "single", "full"]) -> Iterator[CrashState]:
        # Visit publication points first without keeping a disk snapshot for every k.
        for priority in (True, False):
            disk = _Disk(recording)
            sizes: dict[int, bytes] = {}
            for k, op in enumerate(recording.ops, 1):
                disk.step(k, op)
                if phase == "extremes" and isinstance(op, Write | Truncate):
                    size = sizes[op.node] if len(disk.pending[op.node]) > 1 else disk.durable[op.node]
                    if isinstance(op, Write):
                        sizes[op.node] = size.ljust(op.offset + len(op.data), b"\0")
                    else:
                        sizes[op.node] = _apply(size, op)
                if k < first or (k == n or isinstance(op, Metadata)) != priority:
                    continue
                # Repeating an identical write/truncate cannot add outcomes here.
                # Still retain it in pending: losing a later suffix must count it.
                if (
                    max(first, 1) < k < n
                    and k != done_from
                    and isinstance(op, Write | Truncate)
                    and op == recording.ops[k - 2]
                ):
                    continue
                if phase == "extremes":
                    yield from _extremes(disk, sizes, k, done_from, metadata_durable_at_end)
                else:
                    yield from _power(
                        disk, k, done_from, metadata_durable_at_end, max_states, phase == "single"
                    )

    # The earliest simple explanation may predate the return from run.
    found: dict[TreeKey, tuple[CrashState, CrashState | None]] = {}
    budget = 50 * max_states

    def visit(candidates: Iterator[CrashState], *, previews: bool = False) -> bool:
        nonlocal budget
        repeats = budget
        for state in candidates:
            key = frozenset(state.tree.items())
            if previews and key in found:
                # The later passes visit these states again, so previews may stop early.
                repeats -= 1
                if repeats < 0:
                    return True
            else:
                budget -= 1
            if budget < 0 or (len(found) >= max_states and key not in found):
                return False
            best, done = found.get(key, (state, None))
            # Prefer the ordinary variant's explanation on a tie with a preview.
            if state.rank() <= best.rank():
                best = state
            if state.done and (done is None or state.rank() <= done.rank()):
                done = state
            found[key] = best, done
        return True

    complete = visit(lossless())
    if complete and "power" in models:
        complete = visit(power("extremes"), previews=True) and visit(power("single")) and visit(power("full"))

    states = [
        replace(best, done=True, done_witness=done) if done is not None else best
        for best, done in found.values()
    ]
    if complete:
        states.sort(key=CrashState.rank)
    return Enumeration(states, complete)
