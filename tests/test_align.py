from __future__ import annotations

import difflib
import logging

from grammophone.align import (
    Alignment,
    OpDecision,
    Seg,
    build_W,
    build_bmap,
    validate_edits,
    w_edit_to_o,
)
from grammophone.types import FRAME_O, FRAME_W, Edit


def _ops(T0: list[str], T1: list[str]) -> list[tuple[str, int, int, int, int]]:
    matcher = difflib.SequenceMatcher(None, T0, T1, autojunk=False)
    return [tuple(op) for op in matcher.get_opcodes()]


def test_nonazhu_merge_and_boundary_mapping() -> None:
    T0 = ["Я", "незнаю", "."]
    T1 = ["Я", "не", "знаю", "."]
    ops = _ops(T0, T1)
    decisions = [
        OpDecision(action="reject") if tag == "equal"
        else OpDecision(action="accept", repl=["не", "знаю"])
        for tag, *_ in ops
    ]
    alignment = Alignment.from_ops(T0, ops, decisions)
    assert alignment.W == ["Я", "не", "знаю", "."]
    assert alignment.segs == [
        Seg(0, 1, 0, 1, "EQ"),
        Seg(1, 2, 1, 3, "SAGE"),
        Seg(2, 3, 3, 4, "EQ"),
    ]
    assert alignment.bmap == [0, 1, None, 2, 3]

    insertion = Edit(3, 3, [","], "punct.comma", "punct", 0.9, frame=FRAME_W)
    converted = w_edit_to_o(insertion, alignment)
    assert converted is not None
    assert (converted.start, converted.end, converted.repl) == (2, 2, [","])
    assert converted.frame == FRAME_O


def test_insertion_at_boundary_inside_sage_seg_is_dropped() -> None:
    T0 = ["Я", "незнаю", "."]
    T1 = ["Я", "не", "знаю", "."]
    ops = _ops(T0, T1)
    decisions = [
        OpDecision(action="reject") if tag == "equal"
        else OpDecision(action="accept", repl=["не", "знаю"])
        for tag, *_ in ops
    ]
    alignment = Alignment.from_ops(T0, ops, decisions)
    inside = Edit(2, 2, [","], "punct.comma", "punct", 0.9, frame=FRAME_W)
    assert alignment.bmap[2] is None
    assert alignment.w_edit_to_o(inside) is None


def test_edit_covering_sage_seg_supersedes_it() -> None:
    T0 = ["Я", "незнаю", "."]
    T1 = ["Я", "не", "знаю", "."]
    ops = _ops(T0, T1)
    decisions = [
        OpDecision(action="reject") if tag == "equal"
        else OpDecision(action="accept", repl=["не", "знаю"])
        for tag, *_ in ops
    ]
    alignment = Alignment.from_ops(T0, ops, decisions)
    rule_edit = Edit(
        1, 3, ["незнаю"], "spell.lexeme", "rules:x", 0.9, frame=FRAME_W
    )
    converted = alignment.w_edit_to_o(rule_edit)
    assert converted is not None
    assert (converted.start, converted.end, converted.repl) == (
        1,
        2,
        ["незнаю"],
    )
    final = alignment.final_edits([rule_edit])
    assert len(final) == 1
    assert (final[0].start, final[0].end, final[0].repl) == (1, 2, ["незнаю"])


def test_edit_half_covering_sage_seg_is_dropped() -> None:
    T0 = ["Я", "незнаю", "."]
    T1 = ["Я", "не", "знаю", "."]
    ops = _ops(T0, T1)
    decisions = [
        OpDecision(action="reject") if tag == "equal"
        else OpDecision(action="accept", repl=["не", "знаю"])
        for tag, *_ in ops
    ]
    alignment = Alignment.from_ops(T0, ops, decisions)
    partial = Edit(1, 2, ["не"], "rules:x", "rules:x", 0.9, frame=FRAME_W)
    assert alignment.w_edit_to_o(partial) is None
    final = alignment.final_edits([partial])
    assert len(final) == 1
    assert final[0].repl == ["не", "знаю"]


def test_pure_insertion_sage_seg_both_adjacent_boundaries_unsafe() -> None:
    T0 = ["дом"]
    T1 = ["дом", "ещё"]
    ops = _ops(T0, T1)
    decisions = [
        OpDecision(action="reject") if tag == "equal"
        else OpDecision(action="accept", repl=["ещё"])
        for tag, *_ in ops
    ]
    W, segs = build_W(T0, ops, decisions)
    assert W == ["дом", "ещё"]
    assert segs == [Seg(0, 1, 0, 1, "EQ"), Seg(1, 1, 1, 2, "SAGE")]
    bmap = build_bmap(W, segs)
    assert bmap[1] is None and bmap[2] is None
    alignment = Alignment(W=W, segs=segs, bmap=bmap)
    for boundary in (1, 2):
        edit = Edit(boundary, boundary, [","], "punct", "punct", 0.9, frame=FRAME_W)
        assert alignment.w_edit_to_o(edit) is None
    safe = Edit(0, 0, ["!"], "punct", "punct", 0.9, frame=FRAME_W)
    assert alignment.w_edit_to_o(safe) is not None
    sage_edits = alignment.final_edits([])
    assert len(sage_edits) == 1
    assert (sage_edits[0].start, sage_edits[0].end) == (1, 1)


def test_rejected_sage_op_leaves_eq_and_w_equals_t0() -> None:
    T0 = ["малоко"]
    T1 = ["молоко"]
    ops = _ops(T0, T1)
    decisions = [OpDecision(action="reject", repl=["молоко"])]
    W, segs = build_W(T0, ops, decisions)
    assert W == T0
    assert segs == [Seg(0, 1, 0, 1, "EQ")]
    alignment = Alignment(W=W, segs=segs)
    assert alignment.final_edits([]) == []


def test_validate_edits_overlaps_and_boundary_insertions(caplog) -> None:
    replace = Edit(2, 4, ["a"], "t", "s", 1.0, frame=FRAME_O)
    insert_start = Edit(2, 2, [","], "t", "s", 1.0, frame=FRAME_O)
    insert_end = Edit(4, 4, ["!"], "t", "s", 1.0, frame=FRAME_O)
    insert_probe = Edit(3, 3, ["x"], "t", "s", 1.0, frame=FRAME_O)
    overlapping = Edit(3, 5, ["b"], "t", "s", 1.0, frame=FRAME_O)
    with caplog.at_level(logging.WARNING):
        kept = validate_edits(
            [replace, insert_start, insert_end, insert_probe, overlapping]
        )
    assert [(e.start, e.end, e.repl) for e in kept] == [
        (2, 2, [","]),
        (2, 4, ["a"]),
        (4, 4, ["!"]),
    ]
    assert any("dropping overlapping edit" in rec.message for rec in caplog.records)


def test_validate_edits_two_insertions_same_boundary_drops_second() -> None:
    first = Edit(1, 1, [","], "t", "s", 1.0, frame=FRAME_O)
    second = Edit(1, 1, [";"], "t", "s", 1.0, frame=FRAME_O)
    kept = validate_edits([first, second])
    assert len(kept) == 1
    assert kept[0].repl == [","]
