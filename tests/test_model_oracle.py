"""Brute-force reading of docs/model.md, compared with the real enumerator.

This file deliberately shares no code with halfwrite._model. It favours being obviously right over
being fast: it lists everything, for every crash point, and never optimises.
"""

from __future__ import annotations

import itertools

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from halfwrite._model import enumerate_states
from halfwrite._ops import (
    ROOT,
    HardLink,
    HardLinkTo,
    Link,
    Recording,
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


def directories_after(rec, metadata):
    dirs = {node: dict(entries) for node, entries in rec.dirs.items()}
    for op in metadata:
        if isinstance(op, Link):
            dirs[op.parent][op.name] = op.node
            if op.is_dir:
                dirs[op.node] = {}
        elif isinstance(op, HardLink | Symlink):
            dirs[op.parent][op.name] = op.node
        elif isinstance(op, Unlink):
            del dirs[op.parent][op.name]
        else:
            node = dirs[op.src_parent].pop(op.src_name)
            if op.replaced:
                del dirs[op.dst_parent][op.replaced]
            dirs[op.dst_parent][op.dst_name] = node
    return dirs


def write(content, offset, data):
    if not data:
        return content
    content = content.ljust(offset, b"\0")
    return content[:offset] + data + content[offset + len(data):]


def persist(content, op):
    if isinstance(op, Truncate):
        return content[: op.size].ljust(op.size, b"\0")
    return write(content, op.offset, op.data)


def persist_all(content, ops):
    for op in ops:
        content = persist(content, op)
    return content


def size_only(content, ops):
    for op in ops:
        if isinstance(op, Truncate):
            content = persist(content, op)
        elif op.data:
            content = content.ljust(op.offset + len(op.data), b"\0")
    return content


def cuts(op):
    if isinstance(op, Truncate):
        return []
    n = len(op.data)
    aligned = [c for c in range(1, n) if (op.offset + c) % 4096 == 0]
    return [c for c in {n // 2, *aligned[-1:]} if 0 < c < n]


def contents(rec, node, done_ops):
    """Every content that the file may have when the machine dies after done_ops."""
    mine = [op for op in done_ops
            if isinstance(op, SyncAll) or isinstance(op, Write | Truncate | SyncFile) and op.node == node]
    last_sync = max((i for i, op in enumerate(mine) if isinstance(op, SyncAll | SyncFile)), default=-1)
    durable = [op for op in mine[: last_sync + 1] if isinstance(op, Write | Truncate)]
    pending = mine[last_sync + 1:]
    base = persist_all(rec.files.get(node, b""), durable)
    n = len(pending)
    found = {persist_all(base, pending[:j]) for j in range(n + 1)}
    for j, op in enumerate(pending):
        for c in cuts(op):
            found.add(write(persist_all(base, pending[:j]), op.offset, op.data[:c]))
        found.add(size_only(base, pending[: j + 1]))
        if j < n - 1:
            found.add(persist_all(base, pending[:j] + pending[j + 1:]))
    return found


def is_metadata(op):
    return isinstance(op, Link | HardLink | Symlink | Unlink | Rename)


def touched(op):
    return {op.src_parent, op.dst_parent} if isinstance(op, Rename) else {op.parent}


def durable_metadata(done_ops):
    """How many of the metadata operations are certainly on disk."""
    must = 0
    for i, barrier in enumerate(done_ops):
        for j, op in enumerate(done_ops[:i]):
            if is_metadata(op) and (
                isinstance(barrier, SyncAll) or isinstance(barrier, SyncDir) and barrier.node in touched(op)
            ):
                must = max(must, sum(map(is_metadata, done_ops[: j + 1])))
    return must


def all_symlinks(rec):
    return {**rec.symlinks, **{op.node: (op.target, op.is_dir) for op in rec.ops if isinstance(op, Symlink)}}


def trees(dirs, variants, symlinks):
    """All trees for one directory structure, given the possible contents of each file node."""
    listing = []

    def walk(node, prefix):
        for name, child in dirs[node].items():
            listing.append((prefix + name, child))
            if child in dirs:
                walk(child, prefix + name + "/")

    walk(ROOT, "")
    fixed = [(path, None) for path, node in listing if node in dirs]
    fixed += [(path, SymlinkTo(*symlinks[node])) for path, node in listing if node in symlinks]
    files = {}
    for path, node in sorted(listing):
        if node not in dirs and node not in symlinks:
            files.setdefault(node, []).append(path)
    fixed += [(path, HardLinkTo(names[0])) for names in files.values() for path in names[1:]]
    for combo in itertools.product(*map(variants, files)):
        yield frozenset(fixed + [(names[0], data) for names, data in zip(files.values(), combo, strict=True)])


def brute_force(rec, models, metadata_durable_at_end):
    """(all trees, trees on which check_done must run)"""
    everything, done = set(), set()
    n = len(rec.ops)
    for k in range(n + 1):
        ops = rec.ops[:k]
        meta = [op for op in ops if is_metadata(op)]
        if "kill" in models:
            def exact(node, ops=ops):
                own = [op for op in ops if isinstance(op, Write | Truncate) and op.node == node]
                return {persist_all(rec.files.get(node, b""), own)}

            found = set(trees(directories_after(rec, meta), exact, all_symlinks(rec)))
            everything |= found
            if k == n:
                done |= found
        if "power" in models:
            for m in range(durable_metadata(ops), len(meta) + 1):
                layout = directories_after(rec, meta[:m])
                found = set(trees(layout, lambda x, ops=ops: contents(rec, x, ops), all_symlinks(rec)))
                everything |= found
                if k == n and (m == len(meta) or not metadata_durable_at_end):
                    done |= found
    return everything, done


@st.composite
def recordings(draw):
    dirs = {ROOT: {}}
    files = {}
    names = ["a", "b", "c", "d-"]  # "d-" sorts between "d" and "d/a"
    fresh = itertools.count(1)
    if draw(st.booleans()):
        node = next(fresh)
        dirs[ROOT]["a"] = node
        files[node] = draw(st.sampled_from([b"", b"old", b"0123456789"]))
    if draw(st.booleans()):
        node = next(fresh)
        dirs[ROOT]["d"] = node
        dirs[node] = {}
    symlinks = {}
    if files and draw(st.booleans()):
        dirs[draw(st.sampled_from(sorted(dirs)))]["b"] = 1  # a second name of the first file
    if draw(st.booleans()):
        node = next(fresh)
        dirs[ROOT]["c"] = node
        symlinks[node] = ("a", False)
    initial = Recording(dict(files), {k: dict(v) for k, v in dirs.items()}, (), symlinks=symlinks)
    live_files = set(files)
    ops = []

    def is_ancestor(node, of):
        return node == of or any(is_ancestor(c, of) for c in dirs[node].values() if c in dirs)

    for _ in range(draw(st.integers(0, 8))):
        kind = draw(st.sampled_from(
            ["link", "link", "hardlink", "hardlink", "symlink", "write", "write", "write", "write",
             "truncate", "fsync", "fsync", "unlink", "rename", "rename", "mkdir", "syncdir", "syncall"]))
        parent = draw(st.sampled_from(sorted(dirs)))
        if kind in ("link", "mkdir"):
            free = [x for x in names if x not in dirs[parent]]
            if free:
                node, name = next(fresh), draw(st.sampled_from(free))
                dirs[parent][name] = node
                if kind == "mkdir":
                    dirs[node] = {}
                else:
                    live_files.add(node)
                ops.append(Link(parent, name, node, kind == "mkdir"))
        elif kind in ("hardlink", "symlink"):
            free = [x for x in names if x not in dirs[parent]]
            # Only a file that still has a name can get another one.
            named = sorted({c for entries in dirs.values() for c in entries.values() if c in live_files})
            if free and kind == "symlink":
                node, name = next(fresh), draw(st.sampled_from(free))
                dirs[parent][name] = node
                ops.append(Symlink(parent, name, node, draw(st.sampled_from(["a", "d"])), False))
            elif free and named:
                node, name = draw(st.sampled_from(named)), draw(st.sampled_from(free))
                dirs[parent][name] = node
                ops.append(HardLink(parent, name, node))
        elif kind in ("write", "truncate", "fsync"):
            if live_files:
                node = draw(st.sampled_from(sorted(live_files)))
                if kind == "write":
                    offset = draw(st.sampled_from([0, 0, 2, 3, 6, 4094]))
                    ops.append(Write(node, offset, draw(st.sampled_from([b"X", b"new", b"hello!", b"\0\0"]))))
                elif kind == "truncate":
                    ops.append(Truncate(node, draw(st.sampled_from([0, 0, 2, 12]))))
                else:
                    ops.append(SyncFile(node))
        elif kind == "unlink":
            gone = [x for x, c in dirs[parent].items() if not dirs.get(c)]
            if gone:
                name = draw(st.sampled_from(gone))
                node = dirs[parent].pop(name)
                dirs.pop(node, None)
                ops.append(Unlink(parent, name))
        elif kind == "rename":
            if dirs[parent]:
                name = draw(st.sampled_from(sorted(dirs[parent])))
                node = dirs[parent][name]
                target = draw(st.sampled_from(sorted(dirs)))
                new = draw(st.sampled_from(names))
                old = dirs[target].get(new)
                # Renaming one name of a file over another one removes the source on Windows.
                if (parent, name) == (target, new) or node in dirs and is_ancestor(node, target):
                    continue
                if old is not None and ((old in dirs) != (node in dirs) or dirs.get(old)):
                    continue
                replaced = ""
                dirs[parent].pop(name)
                if old is not None and draw(st.booleans()):  # replaced under another spelling
                    replaced = new
                    del dirs[target][new]
                    new = new.swapcase()
                    if new in dirs[target]:
                        new += "2"
                    if new in dirs[target]:
                        new = f"x{len(ops)}"
                dirs[target][new] = node
                if old is not None:
                    dirs.pop(old, None)
                ops.append(Rename(parent, name, target, new, replaced))
        elif kind == "syncdir":
            ops.append(SyncDir(parent))
        else:
            ops.append(SyncAll())
    return Recording(initial.files, initial.dirs, tuple(ops), symlinks=symlinks)


@settings(max_examples=1500, deadline=None)
@given(recordings(), st.sampled_from([("kill",), ("power",), ("kill", "power")]), st.booleans())
def test_same_states_as_brute_force(rec, models, durable):
    everything, done = brute_force(rec, models, durable)
    result = enumerate_states(rec, models=models, max_states=10**6, metadata_durable_at_end=durable,
                              track_done=True)
    assert result.complete
    assert {frozenset(s.tree.items()) for s in result.states} == everything
    assert {frozenset(s.tree.items()) for s in result.states if s.done} == done
    assert all((s.done_witness is not None) == s.done for s in result.states)

    plain = enumerate_states(rec, models=models, max_states=10**6, metadata_durable_at_end=durable,
                             track_done=False)
    assert len(plain.states) == len(everything), "each distinct state exactly once"
    assert {frozenset(s.tree.items()) for s in plain.states} == everything
    assert not any(s.done for s in plain.states)


@settings(max_examples=400, deadline=None)
@given(recordings(), st.integers(1, 12))
def test_a_limited_enumeration_is_sound_and_says_so(rec, limit):
    everything, _ = brute_force(rec, ("kill", "power"), False)
    result = enumerate_states(rec, models=("kill", "power"), max_states=limit, metadata_durable_at_end=False,
                              track_done=False)
    found = {frozenset(s.tree.items()) for s in result.states}
    assert found <= everything
    if result.complete:
        assert found == everything
    if len(everything) > limit:
        assert not result.complete


def explained(rec, k, lost):
    """The tree that remains if exactly the operations in `lost` are damaged as described."""
    done_ops = list(enumerate(rec.ops[:k], 1))
    meta = [op for i, op in done_ops if is_metadata(op) and i not in lost]
    files = {node: data for node, data in rec.files.items()}
    for i, op in done_ops:
        if isinstance(op, Write | Truncate):
            content, reason = files.get(op.node, b""), lost.get(i)
            if reason is None:
                content = persist(content, op)
            elif reason == "size only":
                content = size_only(content, [op])
            elif reason.startswith("torn at "):
                content = write(content, op.offset, op.data[: int(reason.split()[2])])
            else:
                assert reason == "lost"
            files[op.node] = content
    layout = directories_after(rec, meta)
    return frozenset(next(trees(layout, lambda node: [files.get(node, b"")], all_symlinks(rec))))


@settings(max_examples=600, deadline=None)
@given(recordings(), st.sampled_from([3, 12, 10**6]), st.booleans())
def test_every_witness_explains_its_state(rec, limit, durable):
    result = enumerate_states(rec, models=("kill", "power"), max_states=limit,
                              metadata_durable_at_end=durable, track_done=True)
    for state in result.states:
        for witness in filter(None, (state, state.done_witness)):
            assert explained(rec, witness.crash_after, witness.lost) == frozenset(state.tree.items())
            assert witness.model == "power" or not witness.lost


def test_check_done_does_not_hide_the_simplest_witness():
    """Tracking crashes after run returned must not change how a state is explained."""
    rec = Recording({1: b"old"}, {ROOT: {"cfg": 1}}, (Truncate(1, 0), Write(1, 0, b"ab"), Write(1, 2, b"cd")))
    seen = []
    for track in (False, True):
        result = enumerate_states(rec, models=("kill", "power"), max_states=1000,
                                  metadata_durable_at_end=False, track_done=track)
        seen.append([(s.model, s.crash_after, s.tree, dict(s.lost)) for s in result.states])
    assert seen[0] == seen[1]
    assert [s[0] for s in seen[0][:4]] == ["kill"] * 4


def test_the_oracle_itself_on_the_classic_bug():
    """temp file + rename without fsync: the rename may survive while the data does not."""
    rec = Recording({1: b"old"}, {ROOT: {"cfg": 1}},
                    (Link(ROOT, "tmp", 2, False), Write(2, 0, b"new!"), Rename(ROOT, "tmp", ROOT, "cfg")))
    everything, _ = brute_force(rec, ("power",), False)
    assert {dict(t)["cfg"] for t in everything} == {b"old", b"", b"ne", b"\0" * 4, b"new!"}
    synced = Recording(rec.files, rec.dirs, (*rec.ops[:2], SyncFile(2), rec.ops[2]))
    everything, _ = brute_force(synced, ("power",), False)
    assert {dict(t)["cfg"] for t in everything} == {b"old", b"new!"}


if __name__ == "__main__":
    pytest.main([__file__])
