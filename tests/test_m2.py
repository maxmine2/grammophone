from __future__ import annotations

from pathlib import Path

import pytest

from grammophone.m2 import (
    NOOP_LINE,
    apply_edits,
    detokenize,
    format_m2,
    parse_m2,
    read_m2,
    write_m2,
)
from grammophone.types import FRAME_O, Edit, Sentence

TOKENS = ["Он", "сказал", "что", "придёт", "завтра", "."]
TYPE = "punct.comma"


def _sentence(tokens: list[str] | None = None) -> Sentence:
    return Sentence(idx=0, text=" ".join(tokens or TOKENS), o_tokens=list(tokens or TOKENS))


def _edit(start: int, end: int, repl: list[str], slug: str = TYPE) -> Edit:
    return Edit(start=start, end=end, repl=repl, type=slug, source="punct", conf=0.9)


def test_comma_insertion_before_chto() -> None:
    text = format_m2([_sentence()], {0: [_edit(2, 2, [","])]})
    assert "S Он сказал что придёт завтра ." in text
    assert "A 2 2|||punct.comma|||,|||REQUIRED|||-NONE-|||0" in text


def test_replace_token_3() -> None:
    text = format_m2([_sentence()], {0: [_edit(3, 4, ["пришёл"], "spell")]})
    assert "A 3 4|||spell|||пришёл|||REQUIRED|||-NONE-|||0" in text


def test_noop_line_and_noop_style_none() -> None:
    line_text = format_m2([_sentence()], {0: []})
    assert NOOP_LINE in line_text
    none_text = format_m2([_sentence()], {0: []}, noop_style="none")
    assert "noop" not in none_text
    assert none_text == "S Он сказал что придёт завтра .\n\n"


def test_deletion_empty_repl_roundtrip() -> None:
    edit = _edit(3, 4, [], "spell")
    text = format_m2([_sentence()], {0: [edit]})
    assert "A 3 4|||spell||||||REQUIRED|||-NONE-|||0" in text
    parsed = parse_m2(text)
    assert len(parsed) == 1
    assert parsed[0].edits[0].repl == []
    assert parsed[0].edits[0].start == 3
    assert parsed[0].edits[0].end == 4


def test_roundtrip_tokens_and_edits() -> None:
    edits = [
        _edit(2, 2, [","]),
        _edit(3, 4, ["приедет"], "et_it"),
    ]
    text = format_m2([_sentence()], {0: edits})
    parsed = parse_m2(text)
    assert len(parsed) == 1
    assert parsed[0].tokens == TOKENS
    assert [(e.start, e.end, e.repl, e.type) for e in parsed[0].edits] == [
        (2, 2, [","], "punct.comma"),
        (3, 4, ["приедет"], "et_it"),
    ]


def test_write_read_m2(tmp_path: Path) -> None:
    path = tmp_path / "out.m2"
    write_m2(path, [_sentence()], {0: [_edit(2, 2, [","])]})
    assert read_m2(path)[0].tokens == TOKENS


def test_reader_ignores_noop_and_handles_multiple_sentences() -> None:
    text = (
        "S Он сказал что придёт завтра .\n"
        "A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n\n"
        "S Второе предложение .\n"
        "A 1 2|||spell|||слово|||REQUIRED|||-NONE-|||0\n\n"
    )
    parsed = parse_m2(text)
    assert [s.idx for s in parsed] == [0, 1]
    assert parsed[0].edits == []
    assert len(parsed[1].edits) == 1
    assert parsed[1].edits[0].type == "spell"


def test_reader_rejects_malformed_line() -> None:
    with pytest.raises(ValueError):
        parse_m2("A 1 2|||x|||y|||REQUIRED|||-NONE-|||0\n")


def test_apply_edits_insert_replace_delete() -> None:
    edits = [
        _edit(2, 2, [","]),
        _edit(3, 4, ["пришёл"]),
    ]
    out = apply_edits(TOKENS, edits)
    assert out == ["Он", "сказал", ",", "что", "пришёл", "завтра", "."]


def test_detokenize_commas_and_brackets() -> None:
    assert detokenize(["Привет", ",", "мир", "!"]) == "Привет, мир!"
    assert detokenize(["Он", "(", "улыбнулся", ")", "."]) == "Он (улыбнулся)."
    assert detokenize(["«", "цитата", "»", "…"]) == "«цитата»…"
