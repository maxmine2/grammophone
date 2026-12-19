from __future__ import annotations

from grammophone.config import Config
from grammophone.merge import edit_priority, edits_conflict, merge_edits, merge_sentence
from grammophone.types import FRAME_W, Edit


def _edit(
    start: int,
    end: int,
    repl: list[str],
    source: str,
    conf: float = 0.9,
    *,
    type: str = "t",
    ambiguous: bool = False,
) -> Edit:
    return Edit(
        start=start,
        end=end,
        repl=repl,
        type=type,
        source=source,
        conf=conf,
        frame=FRAME_W,
        ambiguous=ambiguous,
    )


def test_priority_order_rules_det_punct_rules_arb_sage() -> None:
    config = Config()
    rules_det = _edit(1, 2, ["a"], "rules:tsya", 0.1, ambiguous=False)
    punct = _edit(1, 2, ["b"], "punct", 0.99, type="punct.comma")
    rules_arb = _edit(1, 2, ["c"], "rules:agree", 0.99, ambiguous=True)
    sage = _edit(1, 2, ["d"], "sage", 0.99, type="spell.lexeme")
    assert (
        edit_priority(rules_det, config)
        > edit_priority(punct, config)
        > edit_priority(rules_arb, config)
        > edit_priority(sage, config)
    )


def test_rules_det_wins_conflict_over_punct() -> None:
    config = Config()
    rule = _edit(2, 4, ["a"], "rules:tsya", 0.5, ambiguous=False)
    punct = _edit(2, 4, ["b"], "punct", 0.99, type="punct.comma")
    kept = merge_sentence([punct, rule], config)
    assert len(kept) == 1
    assert kept[0].source == "rules:tsya"


def test_punct_wins_over_sage_lexeme() -> None:
    config = Config()
    punct = _edit(2, 4, ["a"], "punct", 0.5, type="punct.comma")
    sage = _edit(2, 4, ["b"], "sage", 0.99, type="spell.lexeme")
    kept = merge_sentence([sage, punct], config)
    assert len(kept) == 1
    assert kept[0].source == "punct"


def test_same_priority_higher_confidence_wins() -> None:
    config = Config()
    low = _edit(2, 4, ["a"], "punct", 0.61, type="punct.comma")
    high = _edit(2, 4, ["b"], "punct", 0.95, type="punct.comma")
    kept = merge_sentence([low, high], config)
    assert len(kept) == 1
    assert kept[0].repl == ["b"]


def test_insertion_inside_replace_conflicts() -> None:
    config = Config()
    replace = _edit(2, 4, ["a"], "rules:x", 0.9, ambiguous=False)
    insertion = _edit(3, 3, [","], "punct", 0.99, type="punct.comma")
    assert edits_conflict(replace, insertion)
    kept = merge_sentence([insertion, replace], config)
    assert [(e.start, e.end, e.repl) for e in kept] == [(2, 4, ["a"])]


def test_insertion_at_replace_boundary_is_allowed() -> None:
    config = Config()
    replace = _edit(2, 4, ["a"], "rules:x", 0.9, ambiguous=False)
    left = _edit(2, 2, [","], "punct", 0.9, type="punct.comma")
    right = _edit(4, 4, ["!"], "punct", 0.9, type="punct.terminal")
    assert not edits_conflict(replace, left)
    assert not edits_conflict(replace, right)
    kept = merge_sentence([right, replace, left], config)
    assert [(e.start, e.end, e.repl) for e in kept] == [
        (2, 2, [","]),
        (2, 4, ["a"]),
        (4, 4, ["!"]),
    ]


def test_two_insertions_same_boundary_conflict_priority_wins() -> None:
    config = Config()
    punct = _edit(2, 2, [","], "punct", 0.99, type="punct.comma")
    rule = _edit(2, 2, ["!"], "rules:x", 0.4, ambiguous=False)
    kept = merge_sentence([punct, rule], config)
    assert len(kept) == 1
    assert kept[0].source == "rules:x"
    assert edits_conflict(punct, _edit(2, 2, [";"], "punct", 0.9))
    assert not edits_conflict(punct, _edit(3, 3, [","], "punct", 0.9))


def test_merge_edits_per_sentence() -> None:
    config = Config()
    a = _edit(1, 2, ["a"], "punct", 0.9, type="punct.comma")
    b = _edit(1, 2, ["b"], "punct", 0.7, type="punct.comma")
    c = _edit(0, 1, ["c"], "punct", 0.8, type="punct.comma")
    merged = merge_edits({0: [a, b], 1: [c]}, config)
    assert merged[0][0].repl == ["a"]
    assert merged[1][0].repl == ["c"]
