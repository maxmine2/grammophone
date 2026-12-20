"""Technical and typographic error rules (layout, spacing signs, repeats)."""

from __future__ import annotations

import re

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import (
    is_known,
    is_known_candidate,
    match_case,
)
from grammophone.modules.rules_registry import register
from grammophone.textproc import is_word_token
from grammophone.types import FRAME_W, Edit

_LAYOUT_MAP = str.maketrans({
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х",
    "y": "у", "k": "к", "m": "м", "t": "т", "h": "н", "b": "в",
    "A": "А", "C": "С", "E": "Е", "O": "О", "P": "Р", "X": "Х",
    "Y": "У", "K": "К", "M": "М", "T": "Т", "H": "Н", "B": "В",
})
_GREEK_MAP = str.maketrans({
    "α": "а", "β": "в", "ε": "е", "ο": "о", "ρ": "р", "τ": "т",
    "υ": "у", "χ": "х", "κ": "к", "μ": "м", "ν": "п",
    "Α": "А", "Β": "В", "Ε": "Е", "Ο": "О", "Ρ": "Р", "Τ": "Т",
    "Υ": "У", "Χ": "Х", "Κ": "К", "Μ": "М",
})
_CYR_RE = re.compile(r"[А-Яа-яЁё]")
_LAT_RE = re.compile(r"[A-Za-z]")
_GREEK_RE = re.compile(r"[\u0370-\u03ff]")
_PARTICLE_FIRST = {
    "кто", "что", "какой", "какая", "какое", "какие", "чей", "где",
    "когда", "куда", "откуда", "почему", "зачем", "как", "сколько",
}
_FIXED_SPLIT = {
    "какбудто": ["как", "будто"],
    "потомучто": ["потому", "что"],
    "таккак": ["так", "как"],
    "потому-что": ["потому", "что"],
    "такимобразом": ["таким", "образом"],
}
_YO_AMBIG = {"все": "всё", "всём": "всём", "совершенный": "совершённый"}
_POL_VOWELS = "аеёиоуыэюя"


@register("keyboard_layout", needs=("pymorphy",), kind="det", default_on=True)
def keyboard_layout(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if i in ctx.protected:
            i += 1
            continue
        if _LAT_RE.search(token) and _CYR_RE.search(token):
            mapped = token.translate(_LAYOUT_MAP)
            if is_known_candidate(ctx, mapped):
                edits.append(
                    Edit(
                        start=i,
                        end=i + 1,
                        repl=[mapped],
                        type="keyboard_layout",
                        source="rules:keyboard_layout",
                        conf=0.8,
                        frame=FRAME_W,
                        triggers=["layout"],
                    )
                )
                i += 1
                continue
        if len(token) == 1 and _LAT_RE.match(token):
            left = tokens[i - 1] if i > 0 else ""
            right = tokens[i + 1] if i + 1 < len(tokens) else ""
            mapped = token.translate(_LAYOUT_MAP)
            if _CYR_RE.search(left) and _CYR_RE.search(right):
                combined = left + mapped + right
                if len(combined) >= 4 and is_known_candidate(ctx, combined):
                    edits.append(
                        Edit(
                            start=i - 1,
                            end=i + 2,
                            repl=[combined],
                            type="keyboard_layout",
                            source="rules:keyboard_layout",
                            conf=0.8,
                            frame=FRAME_W,
                            triggers=["layout"],
                        )
                    )
                    i += 2
                    continue
            if _CYR_RE.search(right) and len(right) >= 4:
                combined = mapped + right
                if is_known_candidate(ctx, combined):
                    edits.append(
                        Edit(
                            start=i,
                            end=i + 2,
                            repl=[combined],
                            type="keyboard_layout",
                            source="rules:keyboard_layout",
                            conf=0.75,
                            frame=FRAME_W,
                            triggers=["layout"],
                        )
                    )
                    i += 2
                    continue
            if _CYR_RE.search(left) and len(left) >= 4:
                combined = left + mapped
                if is_known_candidate(ctx, combined):
                    edits.append(
                        Edit(
                            start=i - 1,
                            end=i + 1,
                            repl=[combined],
                            type="keyboard_layout",
                            source="rules:keyboard_layout",
                            conf=0.75,
                            frame=FRAME_W,
                            triggers=["layout"],
                        )
                    )
                    i += 1
                    continue
        i += 1
    return edits


@register("foreign_symbol", needs=("pymorphy",), kind="det", default_on=True)
def foreign_symbol(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected or not _GREEK_RE.search(token):
            continue
        mapped = token.translate(_GREEK_MAP)
        if mapped == token or not is_known_candidate(ctx, mapped):
            continue
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[mapped],
                type="foreign_symbol",
                source="rules:foreign_symbol",
                conf=0.75,
                frame=FRAME_W,
                triggers=["layout"],
            )
        )
    return edits


@register("hyphen_dash", needs=(), kind="det", default_on=True)
def hyphen_dash(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i, token in enumerate(tokens):
        if i in ctx.protected or token != "-":
            continue
        left = tokens[i - 1].lower() if i > 0 else ""
        right = tokens[i + 1].lower() if i + 1 < len(tokens) else ""
        if not left or not right:
            continue
        if left == "из" and right in {"за", "под"}:
            edits.append(
                Edit(
                    start=i - 1,
                    end=i + 2,
                    repl=[tokens[i - 1] + "-" + tokens[i + 1]],
                    type="hyphen_dash",
                    source="rules:hyphen_dash",
                    conf=0.85,
                    frame=FRAME_W,
                    triggers=["hyphen"],
                )
            )
            continue
        if left in _PARTICLE_FIRST and right in {"то", "либо", "нибудь"}:
            edits.append(
                Edit(
                    start=i - 1,
                    end=i + 2,
                    repl=[tokens[i - 1] + "-" + tokens[i + 1]],
                    type="hyphen_dash",
                    source="rules:hyphen_dash",
                    conf=0.85,
                    frame=FRAME_W,
                    triggers=["hyphen"],
                )
            )
            continue
        if left in {"кое", "кой"} and is_word_token(tokens[i + 1]):
            edits.append(
                Edit(
                    start=i - 1,
                    end=i + 2,
                    repl=[tokens[i - 1] + "-" + tokens[i + 1]],
                    type="hyphen_dash",
                    source="rules:hyphen_dash",
                    conf=0.85,
                    frame=FRAME_W,
                    triggers=["hyphen"],
                )
            )
            continue
        if left == "пол" and is_word_token(tokens[i + 1]):
            right_token = tokens[i + 1]
            needs_hyphen = (
                right_token[:1].lower() in _POL_VOWELS
                or right_token[:1].lower() == "л"
                or right_token[:1].isupper()
            )
            separator = "-" if needs_hyphen else ""
            edits.append(
                Edit(
                    start=i - 1,
                    end=i + 2,
                    repl=[tokens[i - 1] + separator + right_token],
                    type="hyphen_dash",
                    source="rules:hyphen_dash",
                    conf=0.85,
                    frame=FRAME_W,
                    triggers=["hyphen"],
                )
            )
            continue
        if left == "по" and len(right) > 3 and right.endswith(
            ("ому", "ему", "ски", "ьи")
        ):
            edits.append(
                Edit(
                    start=i - 1,
                    end=i + 2,
                    repl=[tokens[i - 1] + "-" + tokens[i + 1]],
                    type="hyphen_dash",
                    source="rules:hyphen_dash",
                    conf=0.75,
                    frame=FRAME_W,
                    triggers=["hyphen"],
                )
            )
            continue
        if is_word_token(tokens[i - 1]) or is_word_token(tokens[i + 1]):
            edits.append(
                Edit(
                    start=i,
                    end=i + 1,
                    repl=["—"],
                    type="hyphen_dash",
                    source="rules:hyphen_dash",
                    conf=0.7,
                    frame=FRAME_W,
                    triggers=["punct"],
                )
            )
    return edits


@register("ellipsis", needs=(), kind="det", default_on=True)
def ellipsis(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected:
            continue
        if len(token) >= 2 and set(token) == {"."}:
            edits.append(
                Edit(
                    start=i,
                    end=i + 1,
                    repl=["…"],
                    type="ellipsis",
                    source="rules:ellipsis",
                    conf=0.75,
                    frame=FRAME_W,
                    triggers=["punct"],
                )
            )
    return edits


@register("quotes_guillemets", needs=(), kind="det", default_on=True)
def quotes_guillemets(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    opened = False
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected or token != '"':
            continue
        repl = "»" if opened else "«"
        opened = not opened
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[repl],
                type="quotes_guillemets",
                source="rules:quotes_guillemets",
                conf=0.75,
                frame=FRAME_W,
                triggers=["punct"],
            )
        )
    return edits


@register("fused_split_fixed", needs=("pymorphy",), kind="det", default_on=True)
def fused_split_fixed(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected:
            continue
        parts = _FIXED_SPLIT.get(token.lower())
        if parts is None or is_known(ctx, token):
            continue
        if not all(is_known(ctx, part) for part in parts):
            continue
        repl = [match_case(token, parts[0]), *parts[1:]]
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=repl,
                type="fused_split_fixed",
                source="rules:fused_split_fixed",
                conf=0.8,
                frame=FRAME_W,
                triggers=["ortho"],
            )
        )
    return edits


@register("word_repeat", needs=(), kind="det", default_on=True)
def word_repeat(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i in range(len(tokens) - 1):
        if i in ctx.protected or (i + 1) in ctx.protected:
            continue
        first, second = tokens[i], tokens[i + 1]
        if not is_word_token(first) or not is_word_token(second):
            continue
        if len(first) < 2 or first.lower() != second.lower():
            continue
        edits.append(
            Edit(
                start=i + 1,
                end=i + 2,
                repl=[],
                type="word_repeat",
                source="rules:word_repeat",
                conf=0.75,
                frame=FRAME_W,
                triggers=["repeat"],
            )
        )
    return edits


@register("yo.semantic", needs=(), kind="ambiguous", default_on=True)
def yo_semantic(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected:
            continue
        fixed = _YO_AMBIG.get(token.lower())
        if fixed is None:
            continue
        repl = match_case(token, fixed)
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[repl],
                type="yo.semantic",
                source="rules:yo.semantic",
                conf=0.5,
                frame=FRAME_W,
                ambiguous=True,
                alts=[[repl]],
                triggers=["yo"],
            )
        )
    return edits
