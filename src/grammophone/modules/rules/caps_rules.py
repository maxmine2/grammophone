"""Capitalization rules for names, titles, acronyms and register errors."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import (
    is_known,
    iter_words,
    match_case,
)
from grammophone.modules.rules_registry import register
from grammophone.textproc import is_word_token
from grammophone.types import FRAME_W, Edit

_PROPER_TAGS = {"Name", "Surn", "Geox", "Orgn", "Trad", "Patr"}
_ASTRONOMY_TRIGGERS = {
    "планета", "спутник", "орбита", "космос", "вселенная", "солнечный",
    "система", "астроном", "галактика",
}
_ORG_PHRASES: list[list[str]] = [
    ["Новый", "год"],
    ["День", "Победы"],
    ["Конституция", "РФ"],
    ["Московский", "государственный", "университет"],
    ["Большой", "театр"],
    ["Красная", "площадь"],
    ["Тихий", "океан"],
]
_POSITION_PHRASES: list[list[str]] = [
    ["Президент", "Российской", "Федерации"],
    ["Президент", "РФ"],
]
_POLITE_MARKERS = {"уважаемый", "уважаемая", "уважаемые", "уважаемое"}
_POLITE_FORMS = {
    "вы", "вас", "вам", "вами", "ваш", "ваша", "ваше", "ваши",
    "вашего", "вашему", "вашим", "вашем", "вашей", "вашу", "ваших",
    "вашими",
}
_COMMON_LEMMAS = {
    "январь", "февраль", "март", "апрель", "май", "июнь", "июль",
    "август", "сентябрь", "октябрь", "ноябрь", "декабрь",
    "понедельник", "вторник", "среда", "четверг", "пятница",
    "суббота", "воскресенье",
    "русский", "английский", "немецкий", "французский", "испанский",
    "итальянский", "китайский", "японский", "арабский", "татарский",
    "украинский", "польский", "чешский", "греческий", "латинский",
    "москвич", "петербуржец", "европеец", "россиянин", "американец",
    "француз", "немец", "англичанин", "испанец", "итальянец",
    "китаец", "японец", "татарин", "украинец", "поляк",
}
_ABBR_UPPER = {
    "мгу": "МГУ", "сми": "СМИ", "рф": "РФ", "ссср": "СССР",
    "оон": "ООН", "вднх": "ВДНХ", "мхат": "МХАТ", "гэс": "ГЭС",
    "загс": "ЗАГС", "егэ": "ЕГЭ", "огэ": "ОГЭ", "ржд": "РЖД",
    "фсб": "ФСБ", "мвд": "МВД", "нию": "НИУ",
}
_ABBR_LOWER = {"вуз": "вуз"}
_BOUNDARY_PUNCT = {".", "!", "?", "…", ":", ";", ",", "—", "–"}
_UPPER_LOWER_POS = {
    "NOUN", "ADJF", "ADJS", "VERB", "INFN", "ADVB", "NPRO", "PREP",
    "CONJ", "PRCL", "NUMR", "PRED", "GRND", "COMP", "INTJ",
}
_UPPER_LOWER_KEEP = {
    "я", "бог", "господь", "библия", "коран", "талмуд",
}
_SINGLE_LETTER_LOWER = {"А", "В", "И", "К", "О", "С", "У"}


def _proper_only(parses) -> bool:
    if not parses:
        return False
    for parse in parses:
        bag = set(getattr(parse.tag, "grammemes", set()))
        if not (bag & _PROPER_TAGS):
            return False
    return True


def _common_parse(ctx: SentenceCtx, token: str) -> bool:
    for parse in ctx.morph_analyzer.parse(token.lower()):
        bag = set(getattr(parse.tag, "grammemes", set()))
        if bag & {"NOUN", "ADJF", "ADJS", "VERB", "INFN", "ADVB"}:
            if not (bag & _PROPER_TAGS):
                return True
    return False


@register("caps.proper_name", needs=("pymorphy",), kind="det", default_on=True)
def caps_proper_name(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected or not is_word_token(token):
            continue
        if len(token) < 3 or not token[:1].islower():
            continue
        if token.isupper() or not is_known(ctx, token):
            continue
        parses = ctx.morph_analyzer.parse(token.lower())
        if not _proper_only(parses):
            continue
        repl = token[:1].upper() + token[1:]
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[repl],
                type="caps.proper_name",
                source="rules:caps.proper_name",
                conf=0.75,
                frame=FRAME_W,
                triggers=["caps"],
            )
        )
    return edits


@register("caps.earth_moon", needs=("pymorphy",), kind="det", default_on=True)
def caps_earth_moon(ctx: SentenceCtx) -> list[Edit]:
    if not any(tok.lower() in _ASTRONOMY_TRIGGERS for tok in ctx.tokens):
        return []
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if low not in {"земля", "луна", "солнце"} or not token[:1].islower():
            continue
        repl = token[:1].upper() + token[1:]
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[repl],
                type="caps.earth_moon",
                source="rules:caps.earth_moon",
                conf=0.7,
                frame=FRAME_W,
                triggers=["caps", "context"],
            )
        )
    return edits


def _phrase_matches(ctx: SentenceCtx, i: int, target: list[str]) -> bool:
    if i + len(target) > len(ctx.tokens):
        return False
    for offset, word in enumerate(target):
        token = ctx.tokens[i + offset]
        if i + offset in ctx.protected:
            return False
        if token.lower() != word.lower():
            return False
    return True


def _phrase_rules(ctx: SentenceCtx, phrases: list[list[str]], slug: str) -> list[Edit]:
    edits: list[Edit] = []
    for phrase in phrases:
        for i in range(len(ctx.tokens) - len(phrase) + 1):
            if not _phrase_matches(ctx, i, phrase):
                continue
            current = ctx.tokens[i:i + len(phrase)]
            if current == phrase:
                continue
            edits.append(
                Edit(
                    start=i,
                    end=i + len(phrase),
                    repl=list(phrase),
                    type=slug,
                    source="rules:" + slug,
                    conf=0.8,
                    frame=FRAME_W,
                    triggers=["caps"],
                )
            )
    return edits


@register("caps.org_phrase", needs=(), kind="det", default_on=True)
def caps_org_phrase(ctx: SentenceCtx) -> list[Edit]:
    return _phrase_rules(ctx, _ORG_PHRASES, "caps.org_phrase")


@register("caps.position", needs=(), kind="det", default_on=True)
def caps_position(ctx: SentenceCtx) -> list[Edit]:
    return _phrase_rules(ctx, _POSITION_PHRASES, "caps.position")


@register("caps.vy", needs=(), kind="det", default_on=True)
def caps_vy(ctx: SentenceCtx) -> list[Edit]:
    if not any(tok.lower() in _POLITE_MARKERS for tok in ctx.tokens):
        return []
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected:
            continue
        if token.lower() not in _POLITE_FORMS or not token[:1].islower():
            continue
        repl = token[:1].upper() + token[1:]
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[repl],
                type="caps.vy",
                source="rules:caps.vy",
                conf=0.8,
                frame=FRAME_W,
                triggers=["caps", "letter"],
            )
        )
    return edits


@register("caps.lower_common", needs=("pymorphy",), kind="det", default_on=True)
def caps_lower_common(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i == 0 or i in ctx.protected or not is_word_token(token):
            continue
        if not token[:1].isupper() or token.isupper() or len(token) < 3:
            continue
        parses = ctx.morph_analyzer.parse(token.lower())
        if not parses:
            continue
        if not any(p.normal_form.lower() in _COMMON_LEMMAS for p in parses):
            continue
        if not _common_parse(ctx, token):
            continue
        repl = token[:1].lower() + token[1:]
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[repl],
                type="caps.lower_common",
                source="rules:caps.lower_common",
                conf=0.7,
                frame=FRAME_W,
                triggers=["caps"],
            )
        )
    return edits


def _capitalized_proper_like(ctx: SentenceCtx, i: int) -> bool:
    token = ctx.tokens[i]
    if len(token) > 1 and token[:1].isupper():
        parses = ctx.morph_analyzer.parse(token.lower())
        if any(
            set(getattr(p.tag, "grammemes", set())) & _PROPER_TAGS
            for p in parses
        ):
            return True
    data = ctx.stanza
    if data is not None and i < len(data.upos):
        if data.upos[i] == "PROPN":
            return True
        for step in (-1, 1):
            j = i + step
            if 0 <= j < len(ctx.tokens) and j < len(data.upos):
                if data.upos[j] == "PROPN":
                    return True
    return False


@register("upper_lower", needs=("pymorphy",), kind="det", default_on=True)
def upper_lower(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    boundary = {".", "!", "?", "…", ":", ";", "—", "–", "-", "«", "»", '"', "(", ")"}
    for i, token in enumerate(ctx.tokens):
        if i == 0 or i in ctx.protected or not is_word_token(token):
            continue
        if not token[:1].isupper():
            continue
        low = token.lower()
        if low in _UPPER_LOWER_KEEP or low in _POLITE_FORMS:
            continue
        if "-" in token:
            continue
        if i > 0 and ctx.tokens[i - 1] in boundary:
            continue
        if len(token) == 1:
            if token not in _SINGLE_LETTER_LOWER:
                continue
        elif token.isupper():
            continue
        parses = ctx.morph_analyzer.parse(low)
        if not parses:
            continue
        bags = [set(getattr(p.tag, "grammemes", set())) for p in parses]
        if any(bag & _PROPER_TAGS for bag in bags):
            continue
        if not any(bag & _UPPER_LOWER_POS for bag in bags):
            continue
        if len(token) > 1:
            if _capitalized_proper_like(ctx, i):
                continue
            if i > 0 and _capitalized_proper_like(ctx, i - 1):
                continue
            if i + 1 < len(ctx.tokens) and _capitalized_proper_like(
                ctx, i + 1
            ):
                continue
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[low],
                type="upper_lower",
                source="rules:upper_lower",
                conf=0.65,
                frame=FRAME_W,
                triggers=["caps"],
            )
        )
    return edits


@register("caps.religion", needs=(), kind="det", default_on=True)
def caps_religion(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected:
            continue
        low = token.lower()
        if low in {"библия", "коран", "талмуд"} and token[:1].islower():
            repl = token[:1].upper() + token[1:]
            edits.append(
                Edit(
                    start=i,
                    end=i + 1,
                    repl=[repl],
                    type="caps.religion",
                    source="rules:caps.religion",
                    conf=0.85,
                    frame=FRAME_W,
                    triggers=["caps"],
                )
            )
        elif low in {"бог", "господь"} and token[:1].islower():
            repl = token[:1].upper() + token[1:]
            edits.append(
                Edit(
                    start=i,
                    end=i + 1,
                    repl=[repl],
                    type="caps.religion",
                    source="rules:caps.religion",
                    conf=0.5,
                    frame=FRAME_W,
                    ambiguous=True,
                    alts=[[repl]],
                    triggers=["caps", "context"],
                )
            )
    return edits


@register("caps.abbr", needs=(), kind="det", default_on=True)
def caps_abbr(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected:
            continue
        low = token.lower()
        if low in _ABBR_UPPER:
            target = _ABBR_UPPER[low]
            if token != target:
                edits.append(
                    Edit(
                        start=i,
                        end=i + 1,
                        repl=[target],
                        type="caps.abbr",
                        source="rules:caps.abbr",
                        conf=0.85,
                        frame=FRAME_W,
                        triggers=["caps", "abbr"],
                    )
                )
            continue
        if low in _ABBR_LOWER:
            target = "Вуз" if i == 0 else "вуз"
            if low == "загс":
                target = "ЗАГС"
            if token != target and token.lower() == low:
                edits.append(
                    Edit(
                        start=i,
                        end=i + 1,
                        repl=[target],
                        type="caps.abbr",
                        source="rules:caps.abbr",
                        conf=0.75,
                        frame=FRAME_W,
                        triggers=["caps", "abbr"],
                    )
                )
    return edits


@register("caps.after_colon_quote", needs=(), kind="det", default_on=True)
def caps_after_colon_quote(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i in range(2, len(tokens) - 1):
        if i in ctx.protected or tokens[i - 1] not in {"«", '"'}:
            continue
        if tokens[i - 2] not in {":", "!", "?", "…"}:
            continue
        token = tokens[i]
        if not is_word_token(token) or not token[:1].islower():
            continue
        repl = token[:1].upper() + token[1:]
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[repl],
                type="caps.after_colon_quote",
                source="rules:caps.after_colon_quote",
                conf=0.8,
                frame=FRAME_W,
                triggers=["caps"],
            )
        )
    return edits


@register("caps.excessive_all", needs=("pymorphy",), kind="det", default_on=True)
def caps_excessive_all(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    acronyms = {v.upper() for v in _ABBR_UPPER.values()}
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected or not is_word_token(token):
            continue
        if len(token) < 4 or not token.isupper() or token in acronyms:
            continue
        low = token.lower()
        if not is_known(ctx, low):
            continue
        repl = low[:1].upper() + low[1:] if i == 0 else low
        if repl == token:
            continue
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[repl],
                type="caps.excessive_all",
                source="rules:caps.excessive_all",
                conf=0.7,
                frame=FRAME_W,
                triggers=["caps"],
            )
        )
    return edits


@register("caps.alternating", needs=("pymorphy",), kind="det", default_on=True)
def caps_alternating(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected or not is_word_token(token) or len(token) < 3:
            continue
        if token.isupper() or token.islower():
            continue
        if not any(ch.isupper() for ch in token[1:]) or not any(
            ch.islower() for ch in token
        ):
            continue
        low = token.lower()
        if not is_known(ctx, low):
            continue
        repl = low[:1].upper() + low[1:] if i == 0 else low
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[repl],
                type="caps.alternating",
                source="rules:caps.alternating",
                conf=0.75,
                frame=FRAME_W,
                triggers=["caps"],
            )
        )
    return edits
