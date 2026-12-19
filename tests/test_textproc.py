from __future__ import annotations

from grammophone.config import parse_csv
from grammophone.textproc import (
    BRACKETS,
    PUNCT_SET,
    drop_noise_edits,
    edit_touches_protected,
    is_noise_edit,
    is_protected_token,
    is_word_token,
    norm,
    preprocess,
    split_sentences,
)
from grammophone.types import FRAME_O, FRAME_W, Edit, Sentence


def test_norm_replaces_yo_and_lowercases() -> None:
    assert norm("ЁЖИК") == "ежик"
    assert norm("Придёт") == "придет"


def test_is_word_token() -> None:
    assert is_word_token("привет")
    assert not is_word_token(",")
    assert not is_word_token("123")
    assert "(" in BRACKETS and "," in PUNCT_SET


def test_is_protected_token() -> None:
    for tok in [
        "https://example.com",
        "www.example.com",
        "a@b.ru",
        "@user",
        "#tag",
        "abc",
        "42",
    ]:
        assert is_protected_token(tok), tok
    for tok in ["Привет", ",", "дом", "ёж"]:
        assert not is_protected_token(tok), tok


def test_split_sentences_skips_blank_lines_and_strips() -> None:
    text = "  Привет, мир!  \n\nВторая строка.\n"
    sentences = split_sentences(text)
    assert [s for s, _ in sentences] == ["Привет, мир!", "Вторая строка."]
    assert sentences[0][1] == ["Привет", ",", "мир", "!"]


def test_preprocess_protected_indices() -> None:
    text = "Привет, мир!\n\nЭто https://example.com и test@example.com.\n@user #tag 42 abc\n"
    sentences = preprocess(text)
    assert [s.idx for s in sentences] == [0, 1, 2]
    assert sentences[0].protected_o == set()
    protected_1 = {sentences[1].o_tokens[i] for i in sentences[1].protected_o}
    assert {"https", "example", "com", "test", "@"} <= protected_1
    assert "и" not in protected_1
    assert sentences[2].protected_o == set(range(len(sentences[2].o_tokens)))


def test_is_noise_edit_rules() -> None:
    old = ["привет", "ёж", "дом"]
    assert is_noise_edit(old, 0, 1, ["Привет"]) is False
    assert is_noise_edit(old, 2, 3, ["Дом"]) is True
    assert is_noise_edit(old, 1, 2, ["еж"]) is True
    assert is_noise_edit(old, 2, 3, ["том"]) is False
    assert is_noise_edit(old, 3, 3, ["!"]) is False
    assert is_noise_edit(old, 0, 1, ["привет"]) is False


def test_edit_touches_protected() -> None:
    protected = {2, 3}
    assert edit_touches_protected(
        Edit(1, 3, ["x"], "t", "s", 1.0), protected, 5
    )
    assert edit_touches_protected(
        Edit(2, 3, ["x"], "t", "s", 1.0), protected, 5
    )
    assert not edit_touches_protected(
        Edit(0, 1, ["x"], "t", "s", 1.0), protected, 5
    )
    assert not edit_touches_protected(
        Edit(1, 2, ["x"], "t", "s", 1.0), protected, 5
    )
    assert edit_touches_protected(
        Edit(2, 2, ["x"], "t", "s", 1.0), protected, 5
    )
    assert edit_touches_protected(
        Edit(4, 4, ["x"], "t", "s", 1.0), protected, 5
    )
    assert not edit_touches_protected(
        Edit(1, 1, ["x"], "t", "s", 1.0), protected, 5
    )


def test_drop_noise_edits_filters_and_frames() -> None:
    sent = Sentence(
        idx=0,
        text="привет дом abc",
        o_tokens=["привет", "дом", "abc"],
        protected_o={2},
    )
    edits = [
        Edit(0, 1, ["Привет"], "caps", "s", 1.0, frame=FRAME_O),
        Edit(1, 2, ["Дом"], "caps", "s", 1.0, frame=FRAME_O),
        Edit(2, 3, ["ABC"], "spell", "s", 1.0, frame=FRAME_O),
        Edit(1, 1, ["x"], "ins", "s", 1.0, frame=FRAME_O),
        Edit(2, 2, ["y"], "ins", "s", 1.0, frame=FRAME_O),
        Edit(1, 2, ["том"], "spell", "s", 1.0, frame=FRAME_W),
    ]
    kept = drop_noise_edits([sent], {0: edits})[0]
    assert [(e.start, e.end, e.repl) for e in kept] == [
        (0, 1, ["Привет"]),
        (1, 1, ["x"]),
    ]


def test_parse_csv() -> None:
    assert parse_csv("a, b,,c") == ("a", "b", "c")
    assert parse_csv(None) == ()
