from __future__ import annotations

import pytest
from pymorphy3 import MorphAnalyzer

from grammophone.modules.context import SentenceCtx, StanzaData
from grammophone.modules.rules import affixes, typos
from grammophone.modules.rules.ortho_util import is_known, is_known_candidate


@pytest.fixture(scope="module")
def morph() -> MorphAnalyzer:
    return MorphAnalyzer()


def _ctx(tokens: list[str], morph: MorphAnalyzer) -> SentenceCtx:
    return SentenceCtx(
        sentence_idx=0,
        tokens=list(tokens),
        protected=set(),
        morph_analyzer=morph,
    )


def _ctx_stanza(
    tokens: list[str],
    morph: MorphAnalyzer,
    upos: list[str],
    feats: list[dict[str, str]],
    head: list[int],
    deprel: list[str],
) -> SentenceCtx:
    return SentenceCtx(
        sentence_idx=0,
        tokens=list(tokens),
        protected=set(),
        morph_analyzer=morph,
        stanza=StanzaData(
            upos=upos,
            lemma=[""] * len(upos),
            feats=feats,
            head=head,
            deprel=deprel,
        ),
    )


def _repls(edits) -> list[list[str]]:
    return [edit.repl for edit in edits]


def test_duplicate_positive_and_negative(morph: MorphAnalyzer) -> None:
    for tokens, expected in [
        (["Он", "соообщил"], "сообщил"),
        (["положитеельное"], "положительное"),
        (["Лююбопытство"], "Любопытство"),
    ]:
        assert _repls(typos.duplicate(_ctx(tokens, morph))) == [[expected]]
    for tokens in [["класс"], ["сообщил"]]:
        assert typos.duplicate(_ctx(tokens, morph)) == []


def test_typo_context_selects_truncated_and_pronoun_candidates(
    morph: MorphAnalyzer,
) -> None:
    ctx = _ctx_stanza(
        ["М", "долго", "искали", "нужную", "улицу", "."],
        morph,
        ["PROPN", "ADV", "VERB", "ADJ", "NOUN", "PUNCT"],
        [
            {"NameType": "Geo", "Number": "Sing"},
            {"Degree": "Pos"},
            {"Tense": "Past", "Number": "Plur"},
            {"Case": "Acc", "Gender": "Fem", "Number": "Sing"},
            {"Case": "Acc", "Gender": "Fem", "Number": "Sing"},
            {},
        ],
        [2, 2, -1, 4, 2, 2],
        ["nsubj", "advmod", "root", "amod", "obj", "punct"],
    )
    assert _repls(typos.drop_vowel(ctx)) == [["Мы"]]

    ctx = _ctx_stanza(
        ["Врач", "посоветовал", "еу", "боьше", "одыхать", "."],
        morph,
        ["NOUN", "VERB", "PRON", "ADV", "VERB", "PUNCT"],
        [
            {"Case": "Nom", "Gender": "Masc", "Number": "Sing"},
            {"Tense": "Past", "Gender": "Masc", "Number": "Sing"},
            {"Case": "Dat", "Number": "Sing", "Person": "1"},
            {"Degree": "Cmp"},
            {"VerbForm": "Inf"},
            {},
        ],
        [1, -1, 1, 4, 1, 1],
        ["nsubj", "root", "obj", "advmod", "xcomp", "punct"],
    )
    assert _repls(typos.replace_keyboard(ctx)) == []
    assert [e.repl for e in typos.drop_consonant(ctx)][:2] == [
        ["ему"],
        ["больше"],
    ]

    ctx = _ctx_stanza(
        ["Он", "мнаго", "читает", "и", "знает", "историю", "."],
        morph,
        ["PRON", "ADV", "VERB", "CCONJ", "VERB", "NOUN", "PUNCT"],
        [
            {"Case": "Nom", "Gender": "Masc", "Number": "Sing"},
            {"Degree": "Pos"},
            {"Tense": "Pres", "Number": "Sing", "Person": "3"},
            {},
            {"Tense": "Pres", "Number": "Sing", "Person": "3"},
            {"Case": "Acc", "Number": "Sing"},
            {},
        ],
        [1, 2, -1, 2, 2, 4, 2],
        ["nsubj", "advmod", "root", "cc", "conj", "obj", "punct"],
    )
    assert _repls(typos.unstressed_dict(ctx)) == [["много"]]
    assert _repls(typos.swap_adj(ctx)) == []


def test_drop_vowel_positive_and_negative(morph: MorphAnalyzer) -> None:
    for tokens, expected in [
        (["вдовль"], "вдоволь"),
        (["гистграммы"], "гистограммы"),
        (["лтературное"], "литературное"),
        (["Врч"], "Врач"),
    ]:
        assert _repls(typos.drop_vowel(_ctx(tokens, morph))) == [[expected]]
    for tokens in [["вдоволь"], ["кот"], ["пьяняще"]]:
        assert typos.drop_vowel(_ctx(tokens, morph)) == []


def test_drop_consonant_positive_and_negative(morph: MorphAnalyzer) -> None:
    for tokens, expected in [
        (["машинално"], "машинально"),
        (["стабилность"], "стабильность"),
        (["Вероято"], "Вероятно"),
    ]:
        assert _repls(typos.drop_consonant(_ctx(tokens, morph))) == [[expected]]
    for tokens in [["машинально"], ["стол"]]:
        assert typos.drop_consonant(_ctx(tokens, morph)) == []


def test_swap_positive_and_negative(morph: MorphAnalyzer) -> None:
    for tokens, expected in [
        (["плнаы"], "планы"),
        (["траткире"], "трактире"),
        (["рбаоту"], "работу"),
    ]:
        assert _repls(typos.swap_adj(_ctx(tokens, morph))) == [[expected]]
    assert _repls(typos.swap_dist(_ctx(["Поюнм"], morph))) == [["Помню"]]
    assert typos.swap_adj(_ctx(["коучем"], morph)) == []
    assert typos.swap_dist(_ctx(["планы"], morph)) == []


def test_substitution_rules_positive_and_negative(morph: MorphAnalyzer) -> None:
    for tokens, expected in [
        (["митодика"], "методика"),
        (["влеяние"], "влияние"),
        (["камода"], "комода"),
        (["ат"], "от"),
    ]:
        assert _repls(typos.unstressed_dict(_ctx(tokens, morph))) == [
            [expected]
        ]
    for tokens, expected in [
        (["нушно"], "нужно"),
        (["препядствует"], "препятствует"),
        (["присудствует"], "присутствует"),
    ]:
        assert _repls(typos.replace_phonetic(_ctx(tokens, morph))) == [
            [expected]
        ]
    assert _repls(typos.replace_keyboard(_ctx(["вилом"], morph))) == [
        ["видом"]
    ]
    assert _repls(typos.translit_phonetic(_ctx(["кофэ"], morph))) == [
        ["кофе"]
    ]
    assert _repls(typos.name_translit(_ctx(["Дэтройте"], morph))) == [
        ["Детройте"]
    ]
    assert typos.replace_phonetic(_ctx(["Бопре"], morph)) == []
    assert typos.replace_keyboard(_ctx(["вобщем"], morph))[0].repl == [
        "воющем"
    ]
    assert typos.unstressed_dict(_ctx(["методика"], morph)) == []
    assert typos.replace_keyboard(_ctx(["ПС"], morph)) == []


def test_extra_dictionary_validation(
    morph: MorphAnalyzer, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    words = tmp_path / "words.txt"
    words.write_text("эссенциальный\nкоуч\n", encoding="utf-8")
    monkeypatch.setenv("GRAMMOPHONE_EXTRA_DICT", str(words))
    ctx = _ctx(["эсенциальные", "коучем"], morph)
    assert not is_known(ctx, "эссенциальные")
    assert is_known_candidate(ctx, "эссенциальные")
    assert not is_known(ctx, "коучем")
    edits = affixes.single_double(ctx)
    assert [
        (edit.start, edit.end, edit.repl) for edit in edits
    ] == [(0, 1, ["эссенциальные"])]
    monkeypatch.delenv("GRAMMOPHONE_EXTRA_DICT", raising=False)
    assert not is_known_candidate(ctx, "эссенциальные")
