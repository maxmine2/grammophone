"""Loanword, proper-name and toponym spelling rules."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import (
    is_known,
    is_known_candidate,
    is_proper_only,
    iter_words,
    match_case,
    variant_edit,
)
from grammophone.modules.rules_registry import register
from grammophone.types import FRAME_W, Edit

_GEMINATE = "бвгджзйклмнпрстфхцчшщ"
_COMMON_TAGS = {"NOUN", "ADJF", "ADJS", "VERB", "INFN", "ADVB", "PRTF"}
_INDECLINABLE = (
    "кофе", "метро", "такси", "кенгуру", "тбилиси", "пальто", "шоссе",
    "кино", "кафе", "меню", "жюри", "интервью", "депо", "рагу", "желе",
    "какао", "алиби", "конферансье", "пони", "шимпанзе",
)
_LOAN_NAMES = {
    "гете": "Гёте", "гёте": "Гёте", "шекспир": "Шекспир",
    "брюссель": "Брюссель", "хьюстон": "Хьюстон", "йорк": "Йорк",
    "джордж": "Джордж",
}
_COMPOUND_NAMES = {
    "маминсибиряк": "Мамин-Сибиряк",
    "салтыковщедрин": "Салтыков-Щедрин",
    "римскийкорсаков": "Римский-Корсаков",
    "жанжак": "Жан-Жак",
    "ньюйорк": "Нью-Йорк",
    "санктпетербург": "Санкт-Петербург",
    "ростовнадону": "Ростов-на-Дону",
}


def _has_common_parse(ctx: SentenceCtx, token: str) -> bool:
    for parse in ctx.morph_analyzer.parse(token.lower()):
        bag = set(getattr(parse.tag, "grammemes", set()))
        if bag & _COMMON_TAGS and not (
            bag & {"Name", "Surn", "Geox", "Orgn", "Trad"}
        ):
            return True
    return False


@register("loan_double", needs=("pymorphy",), kind="det", default_on=True)
def loan_double(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if not low[:1].isalpha() or token[:1].isupper():
            continue
        if is_known(ctx, token) and _has_common_parse(ctx, token):
            continue
        candidates: list[str] = []
        for pos, char in enumerate(low):
            if char not in _GEMINATE:
                continue
            if pos + 1 < len(low) and low[pos + 1] == char:
                candidates.append(low[:pos] + low[pos + 1:])
            candidates.append(low[:pos + 1] + char + low[pos + 1:])
        for candidate in candidates:
            if candidate == low or not is_known_candidate(ctx, candidate):
                continue
            if is_proper_only(ctx, candidate) or not _has_common_parse(
                ctx, candidate
            ):
                continue
            edits.append(
                Edit(
                    start=i,
                    end=i + 1,
                    repl=[match_case(token, candidate)],
                    type="loan_double",
                    source="rules:loan_double",
                    conf=0.65,
                    frame=FRAME_W,
                    triggers=["loan"],
                )
            )
            break
    return edits


@register("loan_indeclinable", needs=("pymorphy",), kind="det", default_on=True)
def loan_indeclinable(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if is_known(ctx, token):
            continue
        for base in _INDECLINABLE:
            if len(low) > len(base) and low.startswith(base):
                edit = variant_edit(
                    ctx, i, token, base, "loan_indeclinable", conf=0.65
                )
                if edit is not None:
                    edits.append(edit)
                break
    return edits


@register("loan_name", needs=(), kind="det", default_on=True)
def loan_name(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i, token in enumerate(tokens):
        if i in ctx.protected:
            continue
        low = token.lower()
        target = _LOAN_NAMES.get(low)
        if target is not None and token != target:
            if token[:1].islower() or token.lower() == low:
                edits.append(
                    Edit(
                        start=i,
                        end=i + 1,
                        repl=[target],
                        type="loan_name",
                        source="rules:loan_name",
                        conf=0.75,
                        frame=FRAME_W,
                        triggers=["loan", "caps"],
                    )
                )
    return edits


@register("surname_ending", needs=("pymorphy",), kind="det", default_on=True)
def surname_ending(ctx: SentenceCtx) -> list[Edit]:
    endings = ["ов", "ова", "ову", "овым", "овой", "овом", "ев", "ева",
               "ин", "ина", "ину", "иным", "иной", "ский", "ского",
               "скому", "ским", "ская", "ской", "скую"]
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        if not token[:1].isupper() or is_known(ctx, token):
            continue
        low = token.lower()
        candidates: list[str] = []
        for end in endings:
            if not low.endswith(end):
                continue
            stem = low[:-len(end)]
            for other in endings:
                if other == end:
                    continue
                candidate = stem + other
                if candidate not in candidates:
                    candidates.append(candidate)
        for candidate in candidates:
            if not is_known_candidate(ctx, candidate):
                continue
            parses = ctx.morph_analyzer.parse(candidate)
            if not any(
                set(getattr(p.tag, "grammemes", set())) & {"Surn", "Name"}
                for p in parses
            ):
                continue
            edits.append(
                Edit(
                    start=i,
                    end=i + 1,
                    repl=[candidate[:1].upper() + candidate[1:]],
                    type="surname_ending",
                    source="rules:surname_ending",
                    conf=0.65,
                    frame=FRAME_W,
                    triggers=["loan", "name"],
                )
            )
            break
    return edits


@register("compound_name", needs=(), kind="det", default_on=True)
def compound_name(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower().replace("-", "").replace(" ", "")
        target = _COMPOUND_NAMES.get(low)
        if target is None:
            continue
        if token == target:
            continue
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[target],
                type="compound_name",
                source="rules:compound_name",
                conf=0.8,
                frame=FRAME_W,
                triggers=["loan", "name", "hyphen"],
            )
        )
    return edits
