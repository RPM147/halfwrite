from __future__ import annotations

from dataclasses import replace
from itertools import product

import pytest

from halfwrite import UntrackedIOError
from halfwrite._model import CrashState, apply_ops, enumerate_states, kill_sources
from halfwrite._ops import (
    HardLink,
    HardLinkTo,
    Link,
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


def _file(*ops: Op, initial: bytes = b"") -> Recording:
    return Recording({1: initial}, {0: {"f": 1}}, ops)


def _states(
    rec: Recording,
    *,
    done: bool = False,
    durable: bool = False,
    models: tuple[str, ...] = ("kill", "power"),
) -> list[CrashState]:
    result = enumerate_states(
        rec, models=models, max_states=2000, metadata_durable_at_end=durable, track_done=done
    )
    assert result.complete
    keys = [frozenset(s.tree.items()) for s in result.states]
    assert len(keys) == len(set(keys))
    ranks = [(len(s.lost), s.crash_after, s.model) for s in result.states]
    assert ranks == sorted(ranks)
    assert all(s.done == (s.done_witness is not None) for s in result.states)
    if done:
        witnesses = [s.done_witness for s in result.states if s.done_witness is not None]
        assert all(s.done and s.crash_after == len(rec.ops) for s in witnesses)
        return sorted(witnesses, key=lambda s: (len(s.lost), s.crash_after, s.model))
    assert not any(s.done for s in result.states)
    return result.states


def _done(rec: Recording, durable: bool = False) -> list[Tree]:
    return [s.tree for s in _states(rec, done=True, durable=durable)]


def test_kill_replays_exact_prefixes_without_changing_input() -> None:
    rec = _file(
        Link(0, "d", 2, True),
        Rename(0, "f", 2, "g"),
        Write(1, 2, b"z"),
        Truncate(1, 0),
        Truncate(1, 3),
        Unlink(2, "g"),
        Unlink(0, "d"),
        initial=b"x",
    )
    expected: list[Tree] = [
        {"f": b"x"},
        {"f": b"x", "d": None},
        {"d": None, "d/g": b"x"},
        {"d": None, "d/g": b"x\0z"},
        {"d": None, "d/g": b""},
        {"d": None, "d/g": bytes(3)},
        {"d": None},
        {},
    ]
    for k, tree in enumerate(expected):
        assert apply_ops(rec, k) == tree
    assert _states(rec, models=("kill",)) == [
        CrashState("kill", k, False, tree, {}) for k, tree in enumerate(expected)
    ]
    assert rec.dirs == {0: {"f": 1}} and rec.files == {1: b"x"}


def test_prefix_hole_and_size_only_with_truncate() -> None:
    rec = _file(Write(1, 0, b"a"), Truncate(1, 2), Write(1, 1, b"b"), initial=b"XYZ")
    by_data = {s.tree["f"]: s.lost for s in _states(rec, done=True)}
    assert by_data == {
        b"XYZ": {1: "lost", 2: "lost", 3: "lost"},
        b"aYZ": {2: "lost", 3: "lost"},
        b"aY": {3: "lost"},
        b"ab": {},
        b"XY": {1: "size only", 3: "lost"},
        b"Xb": {1: "lost"},
        b"abZ": {2: "lost"},
    }


def test_size_only_and_torn_write_lose_the_suffix() -> None:
    rec = _file(Write(1, 2, b"abcd"), Write(1, 6, b"Z"))
    by_data = {s.tree["f"]: s.lost for s in _states(rec, done=True)}
    assert by_data == {
        b"": {1: "lost", 2: "lost"},
        b"\0\0abcd": {2: "lost"},
        b"\0\0abcdZ": {},
        b"\0\0ab": {1: "torn at 2 of 4 bytes", 2: "lost"},
        bytes(6): {1: "size only", 2: "lost"},
        bytes(7): {1: "size only", 2: "size only"},
        bytes(6) + b"Z": {1: "lost"},
    }


def test_append_holes_keep_durable_prefix_and_later_blocks() -> None:
    rec = _file(Write(1, 3, b"ab"), Write(1, 5, b"x"), Write(1, 6, b"yz"), initial=b"old")
    by_data = {s.tree["f"]: s.lost for s in _states(rec, done=True)}
    assert by_data[b"old\0\0xyz"] == {1: "lost"}
    assert by_data[b"oldab\0yz"] == {2: "lost"}
    assert by_data[b"oldabx"] == {3: "lost"}


@pytest.mark.parametrize("offset,length,aligned", [(4095, 5, 1), (1, 8191, 4095), (9, 9000, 8183)])
def test_cuts_strictly_inside_write(offset: int, length: int, aligned: int) -> None:
    rec = _file(Write(1, offset, b"a" * length))
    assert {s.tree["f"] for s in _states(rec, models=("power",))} == {
        b"",
        bytes(offset + length),
        *(bytes(offset) + b"a" * c for c in (aligned, length // 2, length)),
    }


def test_data_barriers_and_independent_file_product() -> None:
    ops = (Write(1, 0, b"A"), Write(2, 0, b"B"), SyncFile(1), Write(1, 1, b"C"))
    rec = Recording({1: b"", 2: b""}, {0: {"a": 1, "b": 2}}, ops)
    expected = set(product((b"A", b"AC", b"A\0"), (b"", b"B", b"\0")))
    assert {(t["a"], t["b"]) for t in _done(rec)} == expected
    synced = Recording(rec.files, rec.dirs, (*ops, SyncAll()))
    assert _done(synced) == [{"a": b"AC", "b": b"B"}]


@pytest.mark.parametrize("directory", [1, 2])
def test_either_parent_sync_pins_rename_and_earlier_entries_only(directory: int) -> None:
    rec = Recording(
        {3: b"X"},
        {0: {"a": 1, "b": 2}, 1: {"f": 3}, 2: {}},
        (Link(0, "x", 4, False), Rename(1, "f", 2, "g"), Unlink(0, "x"), SyncDir(directory)),
    )
    base: Tree = {"a": None, "b": None, "b/g": b"X"}
    assert _done(rec) == [base, {**base, "x": b""}]


def test_sync_file_does_not_pin_metadata_and_sync_all_does() -> None:
    ops = (Link(0, "a", 1, False), Write(1, 0, b"x"), SyncFile(1), Link(0, "b", 2, False))
    rec = Recording({}, {0: {}}, ops)
    both = {"a": b"x", "b": b""}
    assert _done(rec) == [both, {"a": b"x"}, {}]
    assert _done(rec, durable=True) == [both]
    assert _done(Recording({}, {0: {}}, (*ops, SyncAll()))) == [both]


def test_lost_metadata_at_n_still_checked_when_done_requires_durability() -> None:
    rec = _file(Unlink(0, "f"), Write(1, 0, b"x"))
    states = _states(rec, durable=True)
    assert [s.tree for s in states] == [{"f": b""}, {}, {"f": b"x"}, {"f": b"\0"}]
    assert _done(rec, durable=True) == [{}]
    assert _done(rec) == [{}, {"f": b"x"}, {"f": b""}, {"f": b"\0"}]
    assert states[2].lost == {1: "lost"}


def test_replace_can_survive_without_data_and_restores_old_destination() -> None:
    rec = _file(Link(0, "t", 2, False), Write(2, 0, b"x"), Rename(0, "t", 0, "f"), initial=b"old")
    assert {t["f"] for t in _done(rec)} == {b"old", b"", b"x", b"\0"}
    assert _done(rec, durable=True) == [{"f": b"x"}, {"f": b""}, {"f": b"\0"}]
    assert {"f": b"old", "t": b"x"} in _done(rec)


def test_rename_replaces_other_spelling_and_undo_restores_both_entries() -> None:
    rec = Recording(
        {1: b"new", 2: b"old"},
        {0: {"temp": 1, "dir": 3}, 3: {"Config": 2}},
        (Rename(0, "temp", 3, "config", replaced="Config"),),
    )
    before: Tree = {"temp": b"new", "dir": None, "dir/Config": b"old"}
    after: Tree = {"dir": None, "dir/config": b"new"}
    assert apply_ops(rec, 1) == after
    assert [s.tree for s in _states(rec)] == [before, after]
    assert _states(rec, done=True) == [
        CrashState("kill", 1, True, after, {}),
        CrashState("power", 1, True, before, {1: "lost"}),
    ]
    assert _done(rec, durable=True) == [after]


def test_rename_cannot_ignore_an_unrecorded_destination() -> None:
    rec = _file(Rename(0, "f", 0, "new", replaced="New"))
    with pytest.raises(UntrackedIOError, match="missing entry"):
        apply_ops(rec, 1)


@pytest.mark.parametrize("limit", [4, 100])
def test_tracking_done_keeps_overall_order_and_separate_witnesses(limit: int) -> None:
    rec = _file(Truncate(1, 0), Write(1, 0, b"ab"), Write(1, 2, b"cd"), initial=b"old")
    tracked = enumerate_states(
        rec, models=("kill", "power"), max_states=limit, metadata_durable_at_end=True, track_done=True
    )
    assert tracked.complete == (limit == 100)
    assert [replace(s, done=False, done_witness=None) for s in tracked.states] == _states(rec)[:limit]
    assert all(s.done == (s.done_witness is not None) for s in tracked.states)
    empty, partial, final = tracked.states[1:4]
    assert final.done_witness == CrashState("kill", 3, True, {"f": b"abcd"}, {})
    if tracked.complete:
        assert empty.done_witness == CrashState("power", 3, True, {"f": b""}, {2: "lost", 3: "lost"})
        assert partial.done_witness == CrashState("power", 3, True, {"f": b"ab"}, {3: "lost"})


def test_best_done_witness_depends_on_metadata_durability() -> None:
    rec = _file(
        Unlink(0, "f"),
        Link(0, "f", 2, False),
        Write(2, 0, b"x"),
        Write(2, 1, b"y"),
        Write(2, 2, b"z"),
    )
    # The original and replacement files can both explain an empty f.
    for durable, losses in [(False, {1, 2}), (True, {3, 4, 5})]:
        witnesses = _states(rec, done=True, durable=durable)
        empty = next(s for s in witnesses if s.tree == {"f": b""})
        assert empty.lost == dict.fromkeys(losses, "lost")


def test_no_op_write_counts_as_lost_and_kill_wins_ties() -> None:
    rec = _file(Write(1, 0, b"ab"), Write(1, 0, b"ab"))
    torn = next(s for s in _states(rec, done=True) if s.tree["f"] == b"a")
    assert torn.lost == {1: "torn at 1 of 2 bytes", 2: "lost"}
    states = _states(rec, models=("power", "kill"))
    assert states[:2] == [
        CrashState("kill", 0, False, {"f": b""}, {}),
        CrashState("kill", 1, False, {"f": b"ab"}, {}),
    ]
    assert all(s.crash_after == 2 for s in _states(rec, done=True))


def test_earlier_torn_write_superseded_by_later_lossless_tree() -> None:
    rec = _file(Write(1, 0, b"ab"), Truncate(1, 1))
    assert next(s for s in _states(rec) if s.tree["f"] == b"a") == CrashState(
        "kill", 2, False, {"f": b"a"}, {}
    )


def test_lazy_product_keeps_kill_and_prefers_single_losses() -> None:
    rec = Recording(
        {i: b"0" for i in range(1, 81)},
        {0: {str(i): i for i in range(1, 81)}},
        tuple(Write(i, 0, b"1") for i in range(1, 81)),
    )
    result = enumerate_states(
        rec, models=("power", "kill"), max_states=110, metadata_durable_at_end=False, track_done=False
    )
    assert not result.complete and len(result.states) == 110
    assert result.states[:81] == _states(rec, models=("kill",))
    assert all(len(s.lost) == 1 for s in result.states[81:])


def test_candidate_limit_and_per_file_deduplication() -> None:
    for count, complete in [(40, True), (49, True), (50, False)]:
        rec = _file(*([Write(1, 0, b"x")] * count), initial=b"x")
        result = enumerate_states(
            rec, models=("kill", "power"), max_states=1, metadata_durable_at_end=False, track_done=False
        )
        assert result.complete is complete
        assert len(result.states) == 1


def test_repeated_previews_stop_without_ending_the_enumeration() -> None:
    # The ordinary passes fit into the budget of 50 candidates, the repeated previews alone do not.
    rec = _file(*[op for _ in range(6) for op in (Write(1, 0, b"x"), Rename(0, "f", 0, "f"))], initial=b"x")
    result = enumerate_states(
        rec, models=("power",), max_states=1, metadata_durable_at_end=False, track_done=False
    )
    assert result.complete and len(result.states) == 1


def test_single_loss_improves_early_all_lost_witness() -> None:
    rec = _file(Write(1, 0, b"old"), Write(1, 0, b"new"), Rename(0, "f", 0, "g"), initial=b"old")
    for done in (False, True):
        state = next(s for s in _states(rec, done=done) if s.tree == {"g": b"old"})
        assert state == CrashState("power", 3, done, {"g": b"old"}, {2: "lost"})


@pytest.mark.parametrize("durable", [True, False])
def test_early_losses_for_each_layout_and_file(durable: bool) -> None:
    rec = Recording(
        {1: b"", 2: b""},
        {0: {"a": 1, "b": 2}},
        (
            Write(1, 0, b"AA"),
            Write(1, 2, b"BB"),
            Rename(0, "a", 0, "c"),
            Write(2, 0, b"CC"),
            Write(2, 2, b"DD"),
        ),
    )
    result = enumerate_states(
        rec, models=("power",), max_states=20, metadata_durable_at_end=durable, track_done=True
    )
    assert not result.complete
    for name in ("a", "c"):
        for a, b, losses, reason in [
            (b"", b"", [1, 2, 4, 5], "lost"),
            (bytes(4), bytes(4), [1, 2, 4, 5], "size only"),
            (b"", b"CCDD", [1, 2], "lost"),
            (b"AABB", b"", [4, 5], "lost"),
            (bytes(4), b"CCDD", [1, 2], "size only"),
            (b"AABB", bytes(4), [4, 5], "size only"),
        ]:
            state = next(s for s in result.states if s.tree == {name: a, "b": b})
            if name == "a" and durable:
                assert not state.done
            else:
                lost = dict.fromkeys(losses, reason)
                if name == "a":
                    lost[3] = "lost"
                assert state.done_witness == CrashState("power", 5, True, state.tree, lost)


def test_metadata_and_end_before_early_holes() -> None:
    rec = _file(*(Write(1, i * 2, b"ab") for i in range(10)), Rename(0, "f", 0, "g"), Write(1, 20, b"xy"))
    result = enumerate_states(
        rec, models=("power",), max_states=55, metadata_durable_at_end=False, track_done=False
    )
    assert not result.complete
    trees = [s.tree for s in result.states]
    assert {"g": b"ab" * 9 + b"a"} in trees
    assert {"g": b"ab" * 10 + b"x"} in trees
    assert trees.index({"g": b""}) < trees.index({"g": b"ab" * 9 + b"a"})


@pytest.mark.parametrize("durable", [False, True])
def test_done_from_ignores_only_lost_recovery_metadata(durable: bool) -> None:
    rec = Recording({}, {0: {}}, (Link(0, "run", 1, False), Link(0, "recover", 2, False)))
    result = enumerate_states(
        rec, models=("power",), max_states=10, metadata_durable_at_end=durable, first=1, done_from=1
    )
    assert result.complete
    assert [s.tree for s in result.states] == [{"run": b""}, {"run": b"", "recover": b""}, {}]
    assert [s.done for s in result.states] == [True, True, not durable]
    assert result.states[-1].lost == {1: "lost"}

    # Make the loss of the recovery rename uniquely observable at step 3.
    rec = _file(Link(0, "run", 2, False), Rename(0, "run", 0, "recover"), Write(1, 0, b"x"))
    result = enumerate_states(
        rec, models=("power",), max_states=20, metadata_durable_at_end=durable, first=1, done_from=1
    )
    assert result.complete
    lost_recovery = next(s for s in result.states if s.tree == {"run": b"", "f": b"x"})
    assert lost_recovery.done_witness == CrashState("power", 3, True, lost_recovery.tree, {2: "lost"})
    lost_both = next(s for s in result.states if s.tree == {"f": b"x"})
    assert lost_both.lost == {1: "lost", 2: "lost"} and lost_both.done != durable
    all_done = enumerate_states(
        rec, models=("power",), max_states=20, metadata_durable_at_end=durable, done_from=0
    )
    assert all_done.complete and all(s.done for s in all_done.states)


def test_first_skips_budget_but_keeps_pending_data() -> None:
    rec = _file(*([SyncFile(1)] * 300), Write(1, 0, b"ab"), Write(1, 0, b"ab"), SyncFile(1))
    result = enumerate_states(
        rec, models=("power",), max_states=4, metadata_durable_at_end=True, first=302, done_from=302
    )
    assert result.complete
    assert {s.tree["f"] for s in result.states} == {b"", b"ab", b"\0\0", b"a"}
    assert all(s.crash_after == 302 and s.done for s in result.states)
    assert next(s for s in result.states if s.tree["f"] == b"a").lost == {
        301: "torn at 1 of 2 bytes",
        302: "lost",
    }


@pytest.mark.parametrize("durable", [False, True])
def test_legacy_enumeration_matches_done_from_n(durable: bool) -> None:
    rec = _file(Write(1, 0, b"ab"), Rename(0, "f", 0, "g"))
    for limit in (3, 100):
        for track in (False, True):
            args = dict(models=("kill", "power"), max_states=limit, metadata_durable_at_end=durable)
            assert enumerate_states(rec, **args, track_done=track) == enumerate_states(
                rec, **args, done_from=len(rec.ops) if track else None
            )
    result = enumerate_states(rec, models=("kill", "power"), max_states=100, metadata_durable_at_end=durable)
    assert result.states == [
        CrashState("kill", 0, False, {"f": b""}, {}),
        CrashState("kill", 1, False, {"f": b"ab"}, {}),
        CrashState("kill", 2, False, {"g": b"ab"}, {}),
        CrashState("power", 1, False, {"f": b"\0\0"}, {1: "size only"}),
        CrashState("power", 1, False, {"f": b"a"}, {1: "torn at 1 of 2 bytes"}),
        CrashState("power", 2, False, {"g": b""}, {1: "lost"}),
        CrashState("power", 2, False, {"g": b"\0\0"}, {1: "size only"}),
        CrashState("power", 2, False, {"g": b"a"}, {1: "torn at 1 of 2 bytes"}),
    ]


def test_join_maps_nodes_and_reserves_detached_ids() -> None:
    run = Recording({7: b"old", 9: b"gone"}, {0: {"gone": 9, "dir": 5}, 5: {"f": 7}}, (Unlink(0, "gone"),))
    recovery = Recording(
        {2: b"old"},
        {0: {"dir": 1}, 1: {"f": 2}},
        (
            Link(1, "sub", 3, True),
            Link(3, "tmp", 4, False),
            Write(4, 0, b"x"),
            SyncFile(4),
            Rename(3, "tmp", 1, "f"),
            SyncDir(1),
            Unlink(1, "sub"),
            SyncAll(),
        ),
    )
    recordings = {
        frozenset(apply_ops(run, 0).items()): replace(run, ops=()),
        frozenset(apply_ops(run, 1).items()): recovery,
    }
    (_, first), (source, joined) = kill_sources(run, recordings)
    assert not first.ops and source.done
    assert joined.ops == (
        *run.ops,
        Link(5, "sub", 10, True),
        Link(10, "tmp", 11, False),
        Write(11, 0, b"x"),
        SyncFile(11),
        Rename(10, "tmp", 5, "f"),
        SyncDir(5),
        Unlink(5, "sub"),
        SyncAll(),
    )
    assert apply_ops(joined, len(joined.ops)) == {"dir": None, "dir/f": b"x"}


@pytest.mark.parametrize(
    "tree", [Recording({2: b"x"}, {0: {"f": 2}}, ()), Recording({}, {0: {"f": 2}, 2: {}}, ())]
)
def test_join_requires_identical_trees(tree: Recording) -> None:
    with pytest.raises(UntrackedIOError, match="different tree"):
        list(kill_sources(_file(), {frozenset({("f", b"")}): tree}))


def test_hard_link_changes_the_tree_even_for_equal_content() -> None:
    rec = Recording(
        {1: b"x", 2: b"x"},
        {0: {"f": 1, "g": 2}},
        (Unlink(0, "g"), HardLink(0, "g", 1)),
    )
    assert [s.tree for s in _states(rec)] == [
        {"f": b"x", "g": b"x"},
        {"f": b"x"},
        {"f": b"x", "g": HardLinkTo("f")},
    ]


def test_linked_data_outcomes_and_reappearing_names() -> None:
    rec = _file(
        Write(1, 0, b"ab"),
        HardLink(0, "a", 1),
        SyncDir(0),
        Unlink(0, "f"),
        Write(1, 2, b"cd"),
    )
    choices = {b"", b"ab", b"abcd", b"a", b"abc", bytes(2), bytes(4), b"\0\0cd"}
    trees = _done(rec)
    assert len(trees) == 2 * len(choices)
    for data in choices:
        assert {"a": data, "f": HardLinkTo("a")} in trees
        assert {"a": data} in trees
    assert _done(replace(rec, ops=(*rec.ops, SyncFile(1)))) == [
        {"a": b"abcd"},
        {"a": b"abcd", "f": HardLinkTo("a")},
    ]


def test_links_only_pinned_by_parent_sync() -> None:
    rec = _file(
        Link(0, "d", 2, True),
        HardLink(2, "g", 1),
        Symlink(2, "s", 3, "g", False),
        SyncFile(1),
        SyncDir(0),
        initial=b"x",
    )
    base = {"d": None, "f": b"x"}
    linked = {"d": None, "d/g": b"x", "f": HardLinkTo("d/g")}
    both = {**linked, "d/s": SymlinkTo("g", False)}
    assert _done(rec) == [both, linked, base]
    assert _done(replace(rec, ops=(*rec.ops, SyncDir(2)))) == [both]


def test_recovery_reserves_invisible_symlinks_and_maps_hard_links() -> None:
    run = Recording(
        {7: b"x"},
        {0: {"dir": 5}, 5: {"a": 7, "b": 7}},
        (Symlink(5, "gone", 12, "a", False), Unlink(5, "gone")),
    )
    recovery = Recording(
        {2: b"x"},
        {0: {"dir": 1}, 1: {"a": 2, "b": 2}},
        (
            HardLink(1, "c", 2),
            Symlink(1, "s", 3, "b", False),
            Link(1, "new", 4, False),
            HardLink(1, "other", 4),
            Write(2, 0, b"y"),
        ),
    )
    recordings = {
        frozenset(apply_ops(run, 0).items()): recovery,
        frozenset(apply_ops(run, 1).items()): replace(
            recovery,
            dirs={0: {"dir": 1}, 1: {"a": 2, "b": 2, "gone": 3}},
            symlinks={3: ("a", False)},
            ops=(),
        ),
    }
    (_, joined) = list(kill_sources(run, recordings))[-1]
    assert joined.ops[2:] == (
        HardLink(5, "c", 7),
        Symlink(5, "s", 13, "b", False),
        Link(5, "new", 14, False),
        HardLink(5, "other", 14),
        Write(7, 0, b"y"),
    )
    assert any(tree.get("dir/gone") == SymlinkTo("a", False) for tree in _done(joined))


@pytest.mark.parametrize(
    "op,entry",
    [(HardLink(0, "g", 1), HardLinkTo("f")), (Symlink(0, "g", 2, "f", False), SymlinkTo("f", False))],
)
def test_link_publication_previews_precede_unpublished_losses(op: Op, entry: object) -> None:
    rec = _file(Write(1, 0, b"ab"), op, SyncFile(1), SyncDir(0))
    result = enumerate_states(rec, models=("kill", "power"), max_states=4, metadata_durable_at_end=False)
    assert not result.complete
    assert result.states[-1] == CrashState("power", 2, False, {"f": b"", "g": entry}, {1: "lost"})


def test_plain_save_keeps_state_order_and_witnesses() -> None:
    rec = _file(Write(1, 0, b"x"), Link(0, "d", 2, True), SyncFile(1))
    assert _states(rec) == [
        CrashState("kill", 0, False, {"f": b""}, {}),
        CrashState("kill", 1, False, {"f": b"x"}, {}),
        CrashState("kill", 2, False, {"f": b"x", "d": None}, {}),
        CrashState("power", 1, False, {"f": bytes(1)}, {1: "size only"}),
        CrashState("power", 2, False, {"f": b"", "d": None}, {1: "lost"}),
        CrashState("power", 2, False, {"f": bytes(1), "d": None}, {1: "size only"}),
    ]
