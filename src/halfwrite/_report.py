"""Render a reproducible crash witness without running the check again."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ._model import CrashState, apply_ops
from ._ops import (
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
    SyncDir,
    SyncFile,
    Tree,
    Truncate,
    Unlink,
    Write,
)


def plain(text: str) -> str:
    return "".join(c if " " <= c <= "~" else ascii(c)[1:-1] for c in text)


def describe_error(error: Exception) -> str:
    try:
        message = plain(str(error))
    except Exception:
        message = "<unprintable exception>"
    return f"{plain(type(error).__name__)}: {message}"


def _describe(op: Op) -> str:
    path = op.path or getattr(op, "name", "") or f"node {getattr(op, 'node', '?')}"
    if isinstance(op, Link):
        return f"{'mkdir' if op.is_dir else 'create':8}{path}"
    if isinstance(op, HardLink):
        return f"hardlink {path} -> {op.src_path or f'node {op.node}'}"
    if isinstance(op, Symlink):
        return f"symlink {path} -> {op.target}"
    if isinstance(op, Rename):
        return f"rename  {op.path or op.src_name} -> {op.dst_path or op.dst_name}"
    if isinstance(op, Unlink):
        return f"unlink  {path}"
    if isinstance(op, Write):
        return f"write   {path}  {len(op.data)} bytes at {op.offset}"
    if isinstance(op, Truncate):
        return f"truncate {path} to {op.size} bytes"
    if isinstance(op, SyncFile):
        return f"fsync   {path}"
    if isinstance(op, SyncDir):
        return f"syncdir {op.path or '.'}"
    return "sync all"


def _hint(recording: Recording, state: CrashState, initial: Tree, done_check: bool, first: int = 0) -> str:
    ops = recording.ops[: state.crash_after]
    if state.model == "kill" and len(ops) > first:
        last = ops[-1]
        if isinstance(last, Truncate) and last.size == 0:
            before = initial.get(last.path)
            if isinstance(before, HardLinkTo):
                before = initial.get(before.path)
            if isinstance(before, bytes) and before:
                return "write to a temp file and use os.replace instead of truncating in place"
    # Python cannot sync a directory on Windows.
    if os.name != "nt" and done_check:
        if any(i > first and isinstance(ops[i - 1], Metadata) for i in state.lost):
            return "sync the directory after changing its entries"

    # Match the renamed node, since the same path may have been reused.
    dirs = {node: entries.copy() for node, entries in recording.dirs.items()}
    writes: set[int] = set()
    for i, op in enumerate(ops, 1):
        if isinstance(op, Write) and i in state.lost:
            writes.add(op.node)
        elif isinstance(op, Link | HardLink | Symlink):
            dirs[op.parent][op.name] = op.node
            if isinstance(op, Link) and op.is_dir:
                dirs[op.node] = {}
            if isinstance(op, HardLink) and i > first and i not in state.lost and op.node in writes:
                return f"sync {op.src_path or op.name} (flush, then os.fsync) before linking it"
        elif isinstance(op, Unlink):
            del dirs[op.parent][op.name]
        elif isinstance(op, Rename):
            node = dirs[op.src_parent].pop(op.src_name)
            if op.replaced:
                del dirs[op.dst_parent][op.replaced]
            dirs[op.dst_parent][op.dst_name] = node
            if i > first and i not in state.lost and node in writes:
                return f"sync {op.path or op.src_name} (flush, then os.fsync) before renaming it"
    return ""


def _detail(data: Entry) -> str:
    if data is None:
        return "directory"
    if isinstance(data, HardLinkTo):
        return f"hard link of {plain(data.path)}"
    if isinstance(data, SymlinkTo):
        return f"symlink to {plain(data.target)}"
    return f"{len(data)} bytes"


def _files(tree: Tree, initial: Tree) -> list[str]:
    lines = []
    for path in sorted(tree.keys() | initial.keys()):
        detail = _detail(tree[path]) if path in tree else "missing"
        before = initial.get(path)
        if before is not None and before != tree.get(path):
            detail += f" (before: {_detail(before)})"
        content = tree.get(path)
        if isinstance(content, bytes) and content and content != before and len(content) <= 64:
            preview = repr(content[:24])
            detail += "  " + preview + ("..." if len(content) > 24 else "")
        lines.append(f"   {plain(path)}  {detail}")
    return lines or ["   (empty)"]


@dataclass(frozen=True)
class Restart:
    run: Recording
    source: CrashState


def _event(state: CrashState) -> str:
    return "power loss" if state.model == "power" else "process kill"


def _steps(ops: tuple[Op, ...], k: int, lost: Mapping[int, str], event: str, offset: int = 0) -> list[str]:
    lines: list[str] = []
    relevant = sorted(i for i in lost if offset < i <= k)
    show = set(range(k - 4, k + 3)) | {offset + 1, offset + 2}
    for i in relevant[:4] + relevant[-4:]:
        show.update((i - 1, i, i + 1))
    if k == offset:
        lines.append(f" >>> {event}")
    omitted = False
    for i, op in enumerate(ops, offset + 1):
        if len(ops) > 18 and i not in show:
            if not omitted:
                lines.append("      ... (not executed)" if i > k else "      ...")
            omitted = True
            continue
        omitted = False
        line = f"{i:4}  {plain(_describe(op))}"
        if i > k:
            line += "  (not executed)"
        elif i in lost:
            reason = lost[i]
            if reason == "lost":
                reason = "not synced before the crash"
            line = f"{line:<48}  LOST: {reason}"
        lines.append(line)
        if i == k:
            lines.append(f" >>> {event}")

    return lines


def _timeline(restart: Restart, recording: Recording, state: CrashState, done_check: bool) -> list[str]:
    later: Mapping[int, str]
    source = restart.source
    if source.model == "power":
        witness = source.done_witness if done_check and source.done_witness else source
        split = witness.crash_after
        lost = witness.lost
        event = "power loss"
        recovery = recording.ops
        k = split + state.crash_after
        later = {i + split: reason for i, reason in state.lost.items()}
    else:
        split = source.crash_after
        lost = state.lost
        event = f"process kill after step {split} of {len(restart.run.ops)}"
        recovery = recording.ops[split:]
        k = state.crash_after
        later = state.lost
    lines = _steps(restart.run.ops[:split], split, lost, event)
    lines.append("recover starts")
    lines.extend(_steps(recovery, k, later, _event(state), split))
    return lines


def failure_report(
    recording: Recording,
    state: CrashState,
    directory: Path,
    error: Exception,
    done_check: bool,
    *,
    recovered: bool = False,
    recover_failed: bool = False,
    restart: Restart | None = None,
) -> str:
    name = "check_done" if done_check else "check"
    target = "recover" if recover_failed else f"the {name}"
    when = "during recovery" if restart else f"after step {state.crash_after} of {len(recording.ops)}"
    lines = [f"a {_event(state)} {when} breaks {target}", ""]
    threads = max(recording.threads, restart.run.threads) if restart else recording.threads
    if threads > 1:
        lines.insert(1, f"operations of {threads} threads, in the observed order")
    if restart:
        lines.extend(_timeline(restart, recording, state, done_check))
    else:
        lines.extend(_steps(recording.ops, state.crash_after, state.lost, _event(state)))

    initial = apply_ops(restart.run if restart else recording, 0)
    label = "second restart" if restart else "restart"
    lines.extend(["", f"files after the {label}:", *_files(state.tree, initial), ""])
    failure = "recover failed" if recover_failed else f"{name} failed"
    if recovered and not recover_failed:
        failure += " after recover"
    lines.append(f"{failure}: {describe_error(error)}")
    first = restart.source.crash_after if restart and restart.source.model == "kill" else 0
    hint = _hint(recording, state, restart.source.tree if restart else initial, done_check, first)
    if hint:
        phase = " (in recover)" if restart else ""
        lines.append(f"hint: {plain(hint)}{phase}")
    lines.append(f"state kept in: {plain(str(directory))}")
    return "\n".join(lines)
