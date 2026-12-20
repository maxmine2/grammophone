from __future__ import annotations

import pytest
from pymorphy3 import MorphAnalyzer

from grammophone.modules.context import SentenceCtx, StanzaData
from grammophone.modules.rules import agreement, government


@pytest.fixture(scope="module")
def morph() -> MorphAnalyzer:
    return MorphAnalyzer()


def _ctx(tokens, morph, stanza=None, protected=None):
    return SentenceCtx(
        sentence_idx=0,
        tokens=list(tokens),
        protected=protected or set(),
        morph_analyzer=morph,
        stanza=stanza,
    )


def _stanza(upos, feats, head, deprel):
    return StanzaData(
        upos=upos,
        lemma=[""] * len(upos),
        feats=feats,
        head=head,
        deprel=deprel,
    )


# agree.adj_noun: 3 positive / 3 negative
def test_agree_adj_noun_positive(morph: MorphAnalyzer) -> None:
    cases = [
        (
            ["красная", "стол"],
            [
                {"Case": "Nom", "Number": "Sing", "Gender": "Femn"},
                {"Case": "Nom", "Number": "Sing", "Gender": "Masc"},
            ],
            ["красный"],
        ),
        (
            ["красный", "книга"],
            [
                {"Case": "Nom", "Number": "Sing", "Gender": "Masc"},
                {"Case": "Nom", "Number": "Sing", "Gender": "Femn"},
            ],
            ["красная"],
        ),
        (
            ["красные", "стол"],
            [
                {"Case": "Nom", "Number": "Plur", "Gender": "Femn"},
                {"Case": "Nom", "Number": "Sing", "Gender": "Masc"},
            ],
            ["красный"],
        ),
    ]
    for tokens, feats, expected in cases:
        stanza = _stanza(
            ["ADJ", "NOUN"], feats, [1, -1], ["amod", "root"]
        )
        edits = agreement.agree_adj_noun(_ctx(tokens, morph, stanza))
        assert len(edits) == 1, tokens
        edit = edits[0]
        assert (edit.start, edit.end, edit.repl) == (0, 1, expected)
        assert edit.type == "agree.adj_noun"
        assert edit.ambiguous is True
        assert edit.triggers == ["agree"]


def test_agree_adj_noun_negative(morph: MorphAnalyzer) -> None:
    matching = _stanza(
        ["ADJ", "NOUN"],
        [
            {"Case": "Nom", "Number": "Sing", "Gender": "Masc"},
            {"Case": "Nom", "Number": "Sing", "Gender": "Masc"},
        ],
        [1, -1],
        ["amod", "root"],
    )
    assert agreement.agree_adj_noun(_ctx(["красный", "стол"], morph, matching)) == []

    proper = _stanza(
        ["ADJ", "PROPN"],
        [
            {"Case": "Nom", "Number": "Sing", "Gender": "Femn"},
            {"Case": "Nom", "Number": "Sing", "Gender": "Masc"},
        ],
        [1, -1],
        ["amod", "root"],
    )
    assert agreement.agree_adj_noun(_ctx(["красная", "Иван"], morph, proper)) == []

    with_conj = _stanza(
        ["ADJ", "NOUN", "NOUN"],
        [
            {"Case": "Nom", "Number": "Sing", "Gender": "Femn"},
            {"Case": "Nom", "Number": "Sing", "Gender": "Masc"},
            {},
        ],
        [1, -1, 1],
        ["amod", "root", "conj"],
    )
    assert (
        agreement.agree_adj_noun(
            _ctx(["красная", "стол", "стул"], morph, with_conj)
        )
        == []
    )
    assert (
        agreement.agree_adj_noun(
            _ctx(
                ["красная", "стол"],
                morph,
                _stanza(
                    ["ADJ", "NOUN"],
                    [
                        {"Case": "Nom", "Number": "Sing", "Gender": "Femn"},
                        {"Case": "Nom", "Number": "Sing", "Gender": "Masc"},
                    ],
                    [1, -1],
                    ["amod", "root"],
                ),
            )
        )
        != []
    )


# agree.subj_verb: 3 positive / 3 negative
def test_agree_subj_verb_positive(morph: MorphAnalyzer) -> None:
    cases = [
        (
            ["Они", "идёт"],
            [
                {"Case": "Nom", "Number": "Plur", "Person": "3"},
                {"Tense": "Pres", "Number": "Sing", "Person": "3"},
            ],
            ["идут"],
        ),
        (
            ["Она", "пришёл"],
            [
                {"Case": "Nom", "Number": "Sing", "Gender": "Femn"},
                {"Tense": "Past", "Number": "Sing", "Gender": "Masc"},
            ],
            ["пришла"],
        ),
        (
            ["Я", "идёт"],
            [
                {"Case": "Nom", "Number": "Sing", "Person": "1"},
                {"Tense": "Pres", "Number": "Sing", "Person": "3"},
            ],
            ["иду"],
        ),
    ]
    for tokens, feats, expected in cases:
        stanza = _stanza(
            ["PRON", "VERB"], feats, [1, -1], ["nsubj", "root"]
        )
        edits = agreement.agree_subj_verb(_ctx(tokens, morph, stanza))
        assert len(edits) == 1, tokens
        edit = edits[0]
        assert (edit.start, edit.end, edit.repl) == (1, 2, expected)
        assert edit.type == "agree.subj_verb"
        assert edit.ambiguous is True
        assert edit.triggers == ["agree"]

    stanza = _stanza(
        ["PRON", "VERB"],
        [
            {"Case": "Nom", "Number": "Sing", "Gender": "Masc"},
            {"Tense": "Past", "Number": "Sing", "Gender": "Fem"},
        ],
        [1, -1],
        ["nsubj", "root"],
    )
    edits = agreement.agree_subj_verb(
        _ctx(["Он", "написала"], morph, stanza)
    )
    assert len(edits) == 1
    assert (edits[0].start, edits[0].end, edits[0].repl) == (0, 1, ["Она"])


def test_agree_subj_verb_negative(morph: MorphAnalyzer) -> None:
    matching = _stanza(
        ["PRON", "VERB"],
        [
            {"Case": "Nom", "Number": "Sing", "Person": "3"},
            {"Tense": "Pres", "Number": "Sing", "Person": "3"},
        ],
        [1, -1],
        ["nsubj", "root"],
    )
    assert agreement.agree_subj_verb(_ctx(["Он", "идёт"], morph, matching)) == []

    conj_subj = _stanza(
        ["PRON", "PROPN", "VERB"],
        [
            {"Case": "Nom", "Number": "Sing", "Person": "3"},
            {},
            {"Tense": "Pres", "Number": "Plur", "Person": "3"},
        ],
        [2, 0, -1],
        ["nsubj", "conj", "root"],
    )
    assert (
        agreement.agree_subj_verb(
            _ctx(["Он", "Петя", "идёт"], morph, conj_subj)
        )
        == []
    )

    collective = _stanza(
        ["NOUN", "VERB"],
        [
            {"Case": "Nom", "Number": "Sing", "Person": "3"},
            {"Tense": "Pres", "Number": "Plur", "Person": "3"},
        ],
        [1, -1],
        ["nsubj", "root"],
    )
    assert (
        agreement.agree_subj_verb(
            _ctx(["Большинство", "идёт"], morph, collective)
        )
        == []
    )
    assert agreement.agree_subj_verb(_ctx(["Он", "идёт"], morph, None)) == []


# gov.prep_case: 3 positive / 3 negative
def test_gov_prep_case_positive(morph: MorphAnalyzer) -> None:
    cases = [
        (["к", "стол"], "столу"),
        (["согласно", "договор"], "договору"),
        (["без", "дом"], "дома"),
    ]
    for tokens, expected in cases:
        stanza = _stanza(
            ["ADP", "NOUN"],
            [{}, {"Case": "Nom", "Number": "Sing"}],
            [1, -1],
            ["case", "root"],
        )
        edits = government.gov_prep_case(_ctx(tokens, morph, stanza))
        assert len(edits) == 1, tokens
        edit = edits[0]
        assert (edit.start, edit.end, edit.repl) == (1, 2, [expected])
        assert edit.type == "gov.prep_case"
        assert edit.ambiguous is True
        assert edit.triggers == ["gov"]
        assert edit.alts[0] == [expected]


def test_gov_prep_case_negative(morph: MorphAnalyzer) -> None:
    for tokens, case in [
        (["в", "доме"], "Loc"),
        (["на", "стол"], "Acc"),
    ]:
        stanza = _stanza(
            ["ADP", "NOUN"],
            [{}, {"Case": case, "Number": "Sing"}],
            [1, -1],
            ["case", "root"],
        )
        assert government.gov_prep_case(_ctx(tokens, morph, stanza)) == []

    no_case_dep = _stanza(
        ["ADP", "NOUN"],
        [{}, {"Case": "Nom", "Number": "Sing"}],
        [1, -1],
        ["dep", "root"],
    )
    assert (
        government.gov_prep_case(_ctx(["в", "стол"], morph, no_case_dep)) == []
    )
    assert (
        government.gov_prep_case(
            _ctx(
                ["к", "стол"],
                morph,
                _stanza(
                    ["ADP", "NOUN"],
                    [{}, {"Case": "Nom", "Number": "Sing"}],
                    [1, -1],
                    ["case", "root"],
                ),
                protected={1},
            )
        )
        == []
    )
