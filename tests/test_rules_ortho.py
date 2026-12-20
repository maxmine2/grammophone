from __future__ import annotations

import pytest
from pymorphy3 import MorphAnalyzer

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules import (
    affixes,
    hyphens,
    negation,
    phrases,
    pol,
    signs,
)
from grammophone.modules.rules_registry import get_registry


@pytest.fixture(scope="module")
def morph() -> MorphAnalyzer:
    return MorphAnalyzer()


def _ctx(tokens, morph, protected=None):
    return SentenceCtx(
        sentence_idx=0,
        tokens=list(tokens),
        protected=protected or set(),
        morph_analyzer=morph,
    )


def test_new_rules_registered() -> None:
    registry = get_registry()
    expected = {
        "pre_pri",
        "alternating_vowel",
        "s_z_prefix",
        "z_s_prefix",
        "schik_chik",
        "ik_ek",
        "ashch_ushch",
        "et_it",
        "yt_it",
        "yy_iy",
        "single_double",
        "double_single",
        "soft_hard",
        "hard_soft",
        "pol_fused",
        "pol_hyphen",
        "ne_split",
        "ne_fused",
        "hyphen_fused",
        "fused_hyphen",
        "particle_no_hyphen",
        "adv_split",
        "adv_fused",
        "prep_fused",
        "ii_ie_prep",
    }
    assert expected <= set(registry)


def test_pre_pri_positive_and_negative(morph: MorphAnalyzer) -> None:
    for token, expected in [
        ("превет", "привет"),
        ("преехать", "приехать"),
        ("прерода", "природа"),
    ]:
        edits = affixes.pre_pri(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
        assert edits[0].type == "pre_pri"
        assert edits[0].ambiguous is False
    assert affixes.pre_pri(_ctx(["привет"], morph)) == []
    assert affixes.pre_pri(_ctx(["прекрасный"], morph)) == []
    assert affixes.pre_pri(_ctx(["превет"], morph, protected={0})) == []


def test_alternating_vowel_positive_and_negative(morph: MorphAnalyzer) -> None:
    for token, expected in [
        ("полагить", "положить"),
        ("замерать", "замирать"),
        ("сберать", "сбирать"),
    ]:
        edits = affixes.alternating_vowel(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert affixes.alternating_vowel(_ctx(["положить"], morph)) == []
    assert affixes.alternating_vowel(_ctx(["собирать"], morph)) == []
    assert affixes.alternating_vowel(_ctx(["полагить"], morph, protected={0})) == []


def test_prefix_rules_positive_and_negative(morph: MorphAnalyzer) -> None:
    for token, expected in [
        ("зделать", "сделать"),
        ("здать", "сдать"),
        ("збить", "сбить"),
    ]:
        edits = affixes.s_z_prefix(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert affixes.s_z_prefix(_ctx(["сделать"], morph)) == []
    assert affixes.s_z_prefix(_ctx(["здоровый"], morph)) == []

    for token, expected in [
        ("разписать", "расписать"),
        ("безполезный", "бесполезный"),
        ("исбить", "избить"),
    ]:
        edits = affixes.z_s_prefix(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert affixes.z_s_prefix(_ctx(["расписать"], morph)) == []
    assert affixes.z_s_prefix(_ctx(["бесполезный"], morph)) == []
    assert affixes.z_s_prefix(_ctx(["разписать"], morph, protected={0})) == []


def test_suffix_rules_positive_and_negative(morph: MorphAnalyzer) -> None:
    for token, expected in [
        ("переводщик", "переводчик"),
        ("рассказщик", "рассказчик"),
        ("сварчик", "сварщик"),
    ]:
        edits = affixes.schik_chik(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert affixes.schik_chik(_ctx(["переводчик"], morph)) == []
    assert affixes.schik_chik(_ctx(["сварщик"], morph)) == []

    for token, expected in [
        ("ключек", "ключик"),
        ("замочик", "замочек"),
        ("платочик", "платочек"),
    ]:
        edits = affixes.ik_ek(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert affixes.ik_ek(_ctx(["ключик"], morph)) == []
    assert affixes.ik_ek(_ctx(["замочек"], morph)) == []

    for token, expected in [
        ("ищащий", "ищущий"),
        ("пишащий", "пишущий"),
        ("борящийся", "борющийся"),
    ]:
        edits = affixes.ashch_ushch(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert affixes.ashch_ushch(_ctx(["ищущий"], morph)) == []
    assert affixes.ashch_ushch(_ctx(["пишущий"], morph)) == []


def test_ending_rules_positive_and_negative(morph: MorphAnalyzer) -> None:
    for token, expected in [
        ("делаит", "делает"),
        ("видет", "видит"),
        ("смотрет", "смотрит"),
    ]:
        edits = affixes.et_it(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert affixes.et_it(_ctx(["делает"], morph)) == []
    assert affixes.et_it(_ctx(["делаит"], morph, protected={0})) == []

    for token, expected in [
        ("слышыт", "слышит"),
        ("дышыт", "дышит"),
    ]:
        edits = affixes.yt_it(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert affixes.yt_it(_ctx(["слышит"], morph)) == []
    assert affixes.yt_it(_ctx(["дышит"], morph)) == []

    for token, expected in [
        ("хорошый", "хороший"),
        ("русскый", "русский"),
        ("свежый", "свежий"),
    ]:
        edits = affixes.yy_iy(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert affixes.yy_iy(_ctx(["красный"], morph)) == []
    assert affixes.yy_iy(_ctx(["синий"], morph)) == []


def test_geminate_rules_positive_and_negative(morph: MorphAnalyzer) -> None:
    for token, expected in [
        ("граматика", "грамматика"),
        ("програма", "программа"),
        ("коректор", "корректор"),
    ]:
        edits = affixes.single_double(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert affixes.single_double(_ctx(["грамматика"], morph)) == []
    assert affixes.single_double(_ctx(["урок"], morph)) == []

    for token, expected in [
        ("ппрограмма", "программа"),
        ("ррусский", "русский"),
        ("ккорректор", "корректор"),
        ("ВВ", "В"),
    ]:
        edits = affixes.double_single(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert affixes.double_single(_ctx(["программа"], morph)) == []
    assert affixes.double_single(_ctx(["урок"], morph)) == []
    assert affixes.single_double(_ctx(["М"], morph)) == []


def test_sign_rules_positive_and_negative(morph: MorphAnalyzer) -> None:
    for token, expected in [
        ("обьявление", "объявление"),
        ("обьём", "объём"),
    ]:
        edits = signs.soft_hard(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert signs.soft_hard(_ctx(["семья"], morph)) == []
    assert signs.soft_hard(_ctx(["объявление"], morph)) == []

    for token, expected in [("семъя", "семья"), ("платъе", "платье")]:
        edits = signs.hard_soft(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert signs.hard_soft(_ctx(["подъезд"], morph)) == []
    assert signs.hard_soft(_ctx(["семья"], morph)) == []


def test_pol_rules_positive_and_negative(morph: MorphAnalyzer) -> None:
    for token, expected in [
        ("поллимона", "пол-лимона"),
        ("полоборота", "пол-оборота"),
        ("полМосквы", "пол-Москвы"),
    ]:
        edits = pol.pol_fused(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert pol.pol_fused(_ctx(["полдома"], morph)) == []
    assert pol.pol_fused(_ctx(["полиция"], morph)) == []

    for token, expected in [
        ("пол-дома", "полдома"),
        ("пол-часа", "полчаса"),
    ]:
        edits = pol.pol_hyphen(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert pol.pol_hyphen(_ctx(["пол-лимона"], morph)) == []
    assert pol.pol_hyphen(_ctx(["пол-оборота"], morph)) == []


def test_ne_rules_positive_and_negative(morph: MorphAnalyzer) -> None:
    for tokens, expected, ambiguous in [
        (["не", "льзя"], ["нельзя"], False),
        (["не", "навидеть"], ["ненавидеть"], False),
        (["не", "правильно"], ["неправильно"], True),
    ]:
        edits = negation.ne_split(_ctx(tokens, morph))
        assert len(edits) == 1, tokens
        assert edits[0].repl == expected
        assert edits[0].ambiguous is ambiguous
    assert negation.ne_split(_ctx(["не", "знаю"], morph)) == []
    assert negation.ne_split(_ctx(["не", "льзя"], morph, protected={1})) == []

    for token, expected in [
        ("незнаю", ["не", "знаю"]),
        ("Незнаю", ["Не", "знаю"]),
        ("нехочу", ["не", "хочу"]),
    ]:
        edits = negation.ne_fused(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == expected
    assert negation.ne_fused(_ctx(["неправильно"], morph)) == []
    assert negation.ne_fused(_ctx(["неделя"], morph)) == []


def test_hyphen_rules_positive_and_negative(morph: MorphAnalyzer) -> None:
    for token, expected in [
        ("ктото", "кто-то"),
        ("изза", "из-за"),
        ("коекто", "кое-кто"),
    ]:
        edits = hyphens.hyphen_fused(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == [expected]
    assert hyphens.hyphen_fused(_ctx(["кто-то"], morph)) == []
    assert hyphens.hyphen_fused(_ctx(["потом"], morph)) == []

    edits = hyphens.fused_hyphen(_ctx(["за-то"], morph))
    assert len(edits) == 1 and edits[0].repl == ["зато"]
    assert hyphens.fused_hyphen(_ctx(["кто-то"], morph)) == []
    assert hyphens.fused_hyphen(_ctx(["пол-дома"], morph)) == []

    for tokens, expected in [
        (["кто", "то"], ["кто-то"]),
        (["кое", "кто"], ["кое-кто"]),
        (["кое", "какие"], ["кое-какие"]),
        (["из", "за"], ["из-за"]),
    ]:
        edits = hyphens.particle_no_hyphen(_ctx(tokens, morph))
        assert len(edits) == 1, tokens
        assert edits[0].repl == expected
    assert hyphens.particle_no_hyphen(_ctx(["кто", "пришёл"], morph)) == []
    assert (
        hyphens.particle_no_hyphen(_ctx(["кто", "то"], morph, protected={0}))
        == []
    )


def test_phrase_rules_positive_and_negative(morph: MorphAnalyzer) -> None:
    edits = phrases.adv_split(_ctx(["в", "близи"], morph))
    assert len(edits) == 1 and edits[0].repl == ["вблизи"]
    assert edits[0].ambiguous is True
    assert phrases.adv_split(_ctx(["в", "доме"], morph)) == []

    for token, expected in [
        ("вобщем", ["в", "общем"]),
        ("вотличие", ["в", "отличие"]),
        ("всвязи", ["в", "связи"]),
    ]:
        edits = phrases.adv_fused(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == expected
    assert phrases.adv_fused(_ctx(["в", "общем"], morph)) == []

    for token, expected in [
        ("втечение", ["в", "течение"]),
        ("впродолжение", ["в", "продолжение"]),
        ("взаключение", ["в", "заключение"]),
    ]:
        edits = phrases.prep_fused(_ctx([token], morph))
        assert len(edits) == 1, token
        assert edits[0].repl == expected
    ambiguous = phrases.prep_fused(_ctx(["не", "смотря", "на"], morph))
    assert len(ambiguous) == 1
    assert ambiguous[0].repl == ["несмотря"]
    assert ambiguous[0].ambiguous is True
    assert phrases.prep_fused(_ctx(["в", "течение"], morph)) == []

    edits = phrases.ii_ie_prep(_ctx(["в", "течение"], morph))
    assert len(edits) == 1 and edits[0].repl == ["течении"]
    assert edits[0].ambiguous is True
    assert phrases.ii_ie_prep(_ctx(["в", "течении"], morph))[0].repl == [
        "течение"
    ]
    assert phrases.ii_ie_prep(_ctx(["течение"], morph)) == []
