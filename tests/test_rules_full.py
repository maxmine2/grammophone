from __future__ import annotations

import pytest
from pymorphy3 import MorphAnalyzer

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules import (
    abbrev_num_rules,
    affixes,
    caps_rules,
    compound_rules,
    ending_rules,
    hyphens,
    loan_rules,
    negation,
    prefix_rules,
    root_rules,
    suffix_rules,
    technical_rules,
)
from grammophone.modules.rules_registry import get_registry


@pytest.fixture(scope="module")
def morph() -> MorphAnalyzer:
    return MorphAnalyzer()


def _ctx(tokens, morph):
    if isinstance(tokens, str):
        tokens = [tokens]
    return SentenceCtx(
        sentence_idx=0,
        tokens=list(tokens),
        protected=set(),
        morph_analyzer=morph,
    )


def _repls(edits) -> list[list[str]]:
    return [e.repl for e in edits]


def test_full_rule_slugs_registered() -> None:
    registry = get_registry()
    expected = {
        "silent_consonant", "sibilant_letters", "y_i_after_c",
        "o_yo_after_sibilant", "shch_cluster", "soft_sign_hush",
        "soft_sign_inside", "raz_roz_prefix", "i_y_after_prefix",
        "hard_sign_prefix", "foreign_prefix", "prefix_vowel_variant",
        "ec_ic_suffix", "ichk_echk_suffix", "enk_onk_suffix",
        "k_sk_adjective", "ev_ov_suffix", "eva_ova_suffix",
        "iva_yva_suffix", "em_im_participle", "vsh_sh_suffix",
        "ink_enk_suffix", "comparative_suffix", "adv_suffix",
        "noun_case_ending", "ii_ie_case", "ending_after_hush",
        "adj_ending", "pron_ending", "verb_esh_ish", "ut_yut",
        "at_yat", "imperative_ending", "short_adj_hush", "gen_plural",
        "plural_form", "numeral_case", "prep_derived",
        "particle_hyphen_extra", "compound_words", "reduplication",
        "compound_numeral", "caps.proper_name", "caps.earth_moon",
        "caps.org_phrase", "caps.position", "caps.vy",
        "caps.lower_common", "caps.religion", "caps.abbr",
        "caps.after_colon_quote", "caps.excessive_all",
        "caps.alternating", "loan_double", "loan_indeclinable",
        "loan_name", "surname_ending", "compound_name", "abbrev_dot",
        "numeral_ordinal", "numeral_roman", "abbrev_lower_case",
        "keyboard_layout", "foreign_symbol", "hyphen_dash", "ellipsis",
        "quotes_guillemets", "fused_split_fixed", "word_repeat",
        "yo.semantic",
    }
    assert expected <= set(registry)


def test_root_rules(morph: MorphAnalyzer) -> None:
    for token, expected in [
        ("чесный", "честный"), ("празник", "праздник"),
        ("чуство", "чувство"), ("сонце", "солнце"), ("серце", "сердце"),
    ]:
        assert _repls(root_rules.silent_consonant(_ctx(token, morph))) == [[expected]]
    for token in ("костный", "хвастливый", "солнце"):
        assert root_rules.silent_consonant(_ctx(token, morph)) == []

    for token, expected in [
        ("жызнь", "жизнь"), ("чяй", "чай"), ("шырокий", "широкий"),
    ]:
        assert _repls(root_rules.sibilant_letters(_ctx(token, morph))) == [[expected]]
    for token in ("жизнь", "чай", "широкий"):
        assert root_rules.sibilant_letters(_ctx(token, morph)) == []

    for token, expected in [
        ("цырк", "цирк"), ("циган", "цыган"), ("цыркуль", "циркуль"),
    ]:
        assert _repls(root_rules.y_i_after_c(_ctx(token, morph))) == [[expected]]
    for token in ("цирк", "цыган", "циркуль"):
        assert root_rules.y_i_after_c(_ctx(token, morph)) == []

    for token, expected in [
        ("жолтый", "жёлтый"), ("шопот", "шёпот"), ("чорный", "чёрный"),
    ]:
        assert _repls(root_rules.o_yo_after_sibilant(_ctx(token, morph))) == [[expected]]
    for token in ("жёлтый", "шёпот", "чёрный"):
        assert root_rules.o_yo_after_sibilant(_ctx(token, morph)) == []

    for token, expected in [
        ("мущина", "мужчина"), ("веснущатый", "веснушчатый"),
        ("извощик", "извозчик"), ("расскащик", "рассказчик"),
    ]:
        assert _repls(root_rules.shch_cluster(_ctx(token, morph))) == [[expected]]
    for token in ("мужчина", "веснушчатый", "извозчик"):
        assert root_rules.shch_cluster(_ctx(token, morph)) == []

    for token, expected in [
        ("мыш", "мышь"), ("ноч", "ночь"), ("реж", "режь"),
        ("товарищь", "товарищ"), ("читаеш", "читаешь"),
        ("вскач", "вскачь"), ("настеж", "настежь"),
    ]:
        assert _repls(root_rules.soft_sign_hush(_ctx(token, morph))) == [[expected]]
    for token in ("мышь", "ночь", "режь", "товарищ", "молодёжь"):
        assert root_rules.soft_sign_hush(_ctx(token, morph)) == []

    for token, expected in [
        ("палто", "пальто"), ("спичьки", "спички"), ("буд", "будь"),
    ]:
        assert _repls(root_rules.soft_sign_inside(_ctx(token, morph))) == [[expected]]
    for token in ("пальто", "спички", "будь"):
        assert root_rules.soft_sign_inside(_ctx(token, morph)) == []

    assert _repls(affixes.alternating_vowel(_ctx("загарать", morph))) == [["загорать"]]
    assert affixes.alternating_vowel(_ctx("загорать", morph)) == []


def test_prefix_rules(morph: MorphAnalyzer) -> None:
    for token, expected in [
        ("разыск", "розыск"),
        ("разыгрыш", "розыгрыш"),
    ]:
        assert _repls(prefix_rules.raz_roz_prefix(_ctx(token, morph))) == [[expected]]
    for token in ("розыск", "розыгрыш", "рассказ"):
        assert prefix_rules.raz_roz_prefix(_ctx(token, morph)) == []

    for token, expected in [
        ("предистория", "предыстория"), ("безидейный", "безыдейный"),
        ("контрыгра", "контригра"),
    ]:
        assert _repls(prefix_rules.i_y_after_prefix(_ctx(token, morph))) == [[expected]]
    assert prefix_rules.i_y_after_prefix(_ctx("предыстория", morph)) == []

    for token, expected in [
        ("подезд", "подъезд"), ("обём", "объём"), ("сёмка", "съёмка"),
    ]:
        assert _repls(prefix_rules.hard_sign_prefix(_ctx(token, morph))) == [[expected]]
    for token in ("подъезд", "объём", "съезд"):
        assert prefix_rules.hard_sign_prefix(_ctx(token, morph)) == []

    for token, expected in [
        ("экспрезидент", "экс-президент"),
        ("вицепрезидент", "вице-президент"),
        ("оберлейтенант", "обер-лейтенант"),
    ]:
        assert _repls(prefix_rules.foreign_prefix(_ctx(token, morph))) == [[expected]]
    for token in ("президент", "экспресс", "лейтенант"):
        assert prefix_rules.foreign_prefix(_ctx(token, morph)) == []

    assert _repls(
        prefix_rules.prefix_vowel_variant(_ctx("соделать", morph))
    ) == [["сделать"]]
    assert prefix_rules.prefix_vowel_variant(_ctx("сделать", morph)) == []


def test_suffix_rules(morph: MorphAnalyzer) -> None:
    for fn, token, expected in [
        (suffix_rules.ec_ic_suffix, "братиц", "братец"),
        (suffix_rules.enk_onk_suffix, "малонький", "маленький"),
        (suffix_rules.k_sk_adjective, "узский", "узкий"),
        (suffix_rules.k_sk_adjective, "тюрский", "тюркский"),
        (suffix_rules.ev_ov_suffix, "делевой", "деловой"),
        (suffix_rules.eva_ova_suffix, "танцовать", "танцевать"),
        (suffix_rules.iva_yva_suffix, "рассказивать", "рассказывать"),
        (suffix_rules.em_im_participle, "любемый", "любимый"),
        (suffix_rules.comparative_suffix, "громчее", "громче"),
        (suffix_rules.adv_suffix, "слево", "слева"),
        (suffix_rules.adv_suffix, "справо", "справа"),
    ]:
        assert _repls(fn(_ctx(token, morph))) == [[expected]], token
    for fn, token in [
        (suffix_rules.ec_ic_suffix, "братец"),
        (suffix_rules.k_sk_adjective, "узкий"),
        (suffix_rules.k_sk_adjective, "тюркский"),
        (suffix_rules.ev_ov_suffix, "деловой"),
        (suffix_rules.eva_ova_suffix, "танцевать"),
        (suffix_rules.iva_yva_suffix, "рассказывать"),
        (suffix_rules.em_im_participle, "любимый"),
        (suffix_rules.comparative_suffix, "быстрее"),
        (suffix_rules.adv_suffix, "слева"),
    ]:
        assert fn(_ctx(token, morph)) == [], token


def test_ending_rules(morph: MorphAnalyzer) -> None:
    assert _repls(
        ending_rules.noun_case_ending(_ctx("санаторие", morph))
    ) == [["санатории"]]
    assert _repls(
        ending_rules.noun_case_ending(_ctx(["о", "земли"], morph))
    ) == [["земле"]]
    assert ending_rules.noun_case_ending(_ctx("санаторий", morph)) == []

    edit = ending_rules.ii_ie_case(_ctx(["о", "сочетание"], morph))
    assert len(edit) == 1 and edit[0].repl == ["сочетании"]
    assert ending_rules.ii_ie_case(_ctx(["о", "сочетании"], morph)) == []

    assert _repls(
        ending_rules.ending_after_hush(_ctx("свежого", morph))
    ) == [["свежего"]]
    assert _repls(
        ending_rules.ending_after_hush(_ctx(["плечой"], morph))
    ) == [["плечей"]]
    assert ending_rules.ending_after_hush(_ctx("большого", morph)) == []

    assert _repls(ending_rules.adj_ending(_ctx("синая", morph))) == [["синяя"]]
    assert ending_rules.adj_ending(_ctx("синяя", morph)) == []
    assert _repls(ending_rules.pron_ending(_ctx("ево", morph))) == [["его"]]
    assert ending_rules.pron_ending(_ctx("его", morph)) == []

    assert _repls(
        ending_rules.verb_esh_ish(_ctx("делаишь", morph))
    ) == [["делаешь"]]
    assert ending_rules.verb_esh_ish(_ctx("делаешь", morph)) == []
    assert _repls(ending_rules.ut_yut(_ctx("читаут", morph))) == [["читают"]]
    assert _repls(ending_rules.at_yat(_ctx("ходют", morph))) == [["ходят"]]
    assert ending_rules.at_yat(_ctx("ходят", morph)) == []

    for token, expected in [("положь", "положи"), ("ляжь", "ляг")]:
        assert _repls(ending_rules.imperative_ending(_ctx(token, morph))) == [[expected]]
    assert ending_rules.imperative_ending(_ctx("положи", morph)) == []
    assert _repls(
        ending_rules.short_adj_hush(_ctx("свежь", morph))
    ) == [["свеж"]]
    for token in ("свеж", "молодёжь", "мышь"):
        assert ending_rules.short_adj_hush(_ctx(token, morph)) == []

    assert _repls(ending_rules.gen_plural(_ctx("сапогов", morph))) == [["сапог"]]
    assert _repls(ending_rules.gen_plural(_ctx("яблоков", morph))) == [["яблок"]]
    assert ending_rules.gen_plural(_ctx("носков", morph)) == []

    assert _repls(
        ending_rules.plural_form(_ctx("директоры", morph))
    ) == [["директора"]]
    amb = ending_rules.plural_form(_ctx("договора", morph))
    assert len(amb) == 1 and amb[0].ambiguous is True
    assert ending_rules.plural_form(_ctx("директора", morph)) == []

    assert _repls(
        ending_rules.numeral_case(_ctx("пятидесятью", morph))
    ) == [["пятьюдесятью"]]
    assert ending_rules.numeral_case(_ctx("пятьюдесятью", morph)) == []


def test_compound_rules(morph: MorphAnalyzer) -> None:
    assert _repls(
        compound_rules.prep_derived(_ctx("всилу", morph))
    ) == [["в", "силу"]]
    amb = compound_rules.prep_derived(_ctx(["на", "счет"], morph))
    assert len(amb) == 1 and amb[0].ambiguous is True
    assert compound_rules.prep_derived(_ctx(["в", "силу"], morph)) == []

    for token, expected in [
        ("всетаки", "всё-таки"), ("койкто", "кой-кто"), ("давайка", "давай-ка"),
    ]:
        assert _repls(
            compound_rules.particle_hyphen_extra(_ctx(token, morph))
        ) == [[expected]]
    assert compound_rules.particle_hyphen_extra(_ctx("давай-ка", morph)) == []

    for token, expected in [
        ("югозапад", "юго-запад"), ("полу-остров", "полуостров"),
        ("диванкровать", "диван-кровать"),
    ]:
        assert _repls(compound_rules.compound_words(_ctx(token, morph))) == [[expected]]
    assert compound_rules.compound_words(_ctx("полуостров", morph)) == []

    assert _repls(
        compound_rules.reduplication(_ctx("елееле", morph))
    ) == [["еле-еле"]]
    assert _repls(
        compound_rules.reduplication(_ctx(["чуть", "чуть"], morph))
    ) == [["чуть-чуть"]]
    assert compound_rules.reduplication(_ctx("еле-еле", morph)) == []
    assert _repls(
        compound_rules.compound_numeral(_ctx("полторо", morph))
    ) == [["полтора"]]

    ni = negation.ne_ni(_ctx(["ни", "кто"], morph))
    assert len(ni) == 1 and ni[0].ambiguous is True
    assert negation.ne_ni(_ctx("никто", morph)) == []
    nedo = negation.nedo_prefix(_ctx(["не", "договорить"], morph))
    assert len(nedo) == 1 and nedo[0].ambiguous is True
    assert negation.nedo_prefix(_ctx(["не", "знаю"], morph)) == []

    assert _repls(
        hyphens.hyphen_fused(_ctx("поновому", morph))
    ) == [["по-новому"]]
    assert hyphens.hyphen_fused(_ctx(["по-новому"], morph)) == []


def test_caps_rules(morph: MorphAnalyzer) -> None:
    assert _repls(caps_rules.caps_proper_name(_ctx("москва", morph))) == [["Москва"]]
    assert caps_rules.caps_proper_name(_ctx("Москва", morph)) == []
    assert caps_rules.caps_proper_name(_ctx("земля", morph)) == []
    assert caps_rules.caps_proper_name(_ctx("вдовль", morph)) == []

    assert _repls(
        caps_rules.caps_earth_moon(_ctx(["планета", "земля"], morph))
    ) == [["Земля"]]
    assert caps_rules.caps_earth_moon(_ctx(["земля", "мокрая"], morph)) == []

    assert _repls(
        caps_rules.caps_org_phrase(_ctx(["новый", "год"], morph))
    ) == [["Новый", "год"]]
    assert _repls(
        caps_rules.caps_position(_ctx(["президент", "рф"], morph))
    ) == [["Президент", "РФ"]]

    assert _repls(
        caps_rules.caps_vy(
            _ctx(["уважаемый", "иван", ",", "вы", "пришли"], morph)
        )
    ) == [["Вы"]]
    assert caps_rules.caps_vy(_ctx(["он", "вы"], morph)) == []

    assert _repls(
        caps_rules.caps_lower_common(_ctx(["он", "Русский"], morph))
    ) == [["русский"]]
    assert _repls(
        caps_rules.caps_lower_common(_ctx(["в", "Январе"], morph))
    ) == [["январе"]]
    assert caps_rules.caps_lower_common(_ctx(["он", "русский"], morph)) == []

    assert _repls(
        caps_rules.upper_lower(_ctx(["дом", "Много", "В", "Он"], morph))
    ) == [["много"], ["в"], ["он"]]
    assert _repls(
        caps_rules.upper_lower(_ctx(["дом", "Москва", "Роман"], morph))
    ) == []
    assert _repls(
        caps_rules.upper_lower(_ctx(["дом", "Ивановичем"], morph))
    ) == []
    assert _repls(
        caps_rules.upper_lower(_ctx(["дом", "Петербургско-Варшавской"], morph))
    ) == []
    assert caps_rules.upper_lower(_ctx(["Много", "лет"], morph)) == []
    assert caps_rules.upper_lower(_ctx(["дом", "Я"], morph)) == []

    assert _repls(caps_rules.caps_religion(_ctx("библия", morph))) == [["Библия"]]
    amb = caps_rules.caps_religion(_ctx("бог", morph))
    assert len(amb) == 1 and amb[0].ambiguous is True

    assert _repls(caps_rules.caps_abbr(_ctx("мгу", morph))) == [["МГУ"]]
    assert _repls(caps_rules.caps_abbr(_ctx(["он", "ВУЗ"], morph))) == [["вуз"]]
    assert caps_rules.caps_abbr(_ctx("МГУ", morph)) == []

    assert _repls(
        caps_rules.caps_after_colon_quote(
            _ctx(["он", "сказал", ":", "«", "привет", "»"], morph)
        )
    ) == [["Привет"]]
    assert _repls(
        caps_rules.caps_excessive_all(_ctx(["ПРИВЕТ", "мир"], morph))
    ) == [["Привет"]]
    assert _repls(
        caps_rules.caps_alternating(_ctx(["ПрИвЕт"], morph))
    ) == [["Привет"]]


def test_loan_and_abbrev_rules(morph: MorphAnalyzer) -> None:
    assert _repls(loan_rules.loan_double(_ctx("тенис", morph))) == [["теннис"]]
    assert loan_rules.loan_double(_ctx("теннис", morph)) == []
    assert _repls(
        loan_rules.loan_indeclinable(_ctx("пальтом", morph))
    ) == [["пальто"]]
    assert loan_rules.loan_indeclinable(_ctx("метро", morph)) == []
    assert _repls(loan_rules.loan_name(_ctx("гете", morph))) == [["Гёте"]]
    assert loan_rules.loan_name(_ctx("Гёте", morph)) == []
    assert _repls(
        loan_rules.compound_name(_ctx("ньюйорк", morph))
    ) == [["Нью-Йорк"]]
    assert loan_rules.compound_name(_ctx("Нью-Йорк", morph)) == []

    assert _repls(
        abbrev_num_rules.abbrev_dot(_ctx(["и", "др"], morph))
    ) == [["др."]]
    assert _repls(
        abbrev_num_rules.numeral_ordinal(_ctx("3-ий", morph))
    ) == [["3-й"]]
    assert abbrev_num_rules.numeral_ordinal(_ctx("3-й", morph)) == []
    assert _repls(
        abbrev_num_rules.numeral_roman(_ctx(["xix", "век"], morph))
    ) == [["XIX"]]
    assert abbrev_num_rules.numeral_roman(_ctx(["XIX", "век"], morph)) == []
    assert _repls(
        abbrev_num_rules.abbrev_lower_case(_ctx(["он", "ВУЗ"], morph))
    ) == [["вуз"]]


def test_technical_rules(morph: MorphAnalyzer) -> None:
    assert _repls(
        technical_rules.keyboard_layout(_ctx(["п", "p", "ивет"], morph))
    ) == [["привет"]]
    assert technical_rules.keyboard_layout(_ctx(["привет"], morph)) == []
    assert _repls(
        technical_rules.foreign_symbol(_ctx("αрбуз", morph))
    ) == [["арбуз"]]
    assert technical_rules.foreign_symbol(_ctx("арбуз", morph)) == []

    assert _repls(
        technical_rules.hyphen_dash(_ctx(["из", "-", "за"], morph))
    ) == [["из-за"]]
    assert _repls(
        technical_rules.hyphen_dash(_ctx(["слово", "-", "слово"], morph))
    ) == [["—"]]
    assert _repls(
        technical_rules.hyphen_dash(
            _ctx(["Кто", "-", "то"], morph)
        )
    ) == [["Кто-то"]]
    assert _repls(
        technical_rules.hyphen_dash(
            _ctx(["кое", "-", "какие"], morph)
        )
    ) == [["кое-какие"]]
    assert _repls(
        technical_rules.hyphen_dash(
            _ctx(["пол", "-", "лимона"], morph)
        )
    ) == [["пол-лимона"]]
    assert _repls(
        technical_rules.hyphen_dash(
            _ctx(["пол", "-", "дома"], morph)
        )
    ) == [["полдома"]]
    assert _repls(
        technical_rules.hyphen_dash(
            _ctx(["по", "-", "быстрому"], morph)
        )
    ) == [["по-быстрому"]]
    assert _repls(technical_rules.ellipsis(_ctx("...", morph))) == [["…"]]
    assert _repls(
        technical_rules.quotes_guillemets(_ctx(["\"", "привет", "\""], morph))
    ) == [["«"], ["»"]]
    assert _repls(
        technical_rules.fused_split_fixed(_ctx("какбудто", morph))
    ) == [["как", "будто"]]
    assert _repls(
        technical_rules.word_repeat(_ctx(["это", "это"], morph))
    ) == [[]]
    assert technical_rules.word_repeat(_ctx(["это", "дом"], morph)) == []
    yo = technical_rules.yo_semantic(_ctx("все", morph))
    assert len(yo) == 1 and yo[0].ambiguous is True
