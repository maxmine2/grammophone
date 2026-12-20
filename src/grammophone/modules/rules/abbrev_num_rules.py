"""Abbreviation, acronym and numeric notation rules."""

from __future__ import annotations

import re

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules_registry import register
from grammophone.textproc import is_word_token
from grammophone.types import FRAME_W, Edit

_ORDINAL_BAD_RE = re.compile(r"^(\d+)-(ий|ый|ой|ая|ое|ые|ых|ым|ими)$")
_ORDINAL_MAP = {
    "ий": "й", "ый": "й", "ой": "й",
    "ая": "я", "ое": "е", "ые": "е",
    "ых": "х", "ым": "м", "ими": "ми",
}
_ROMAN_RE = re.compile(r"^[ivxlcdm]+$")
_CENTURY_WORDS = {"век", "века", "веке", "веков", "столетие", "столетия", "тысячелетие"}


@register("abbrev_dot", needs=(), kind="det", default_on=True)
def abbrev_dot(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i, token in enumerate(tokens):
        if i in ctx.protected:
            continue
        low = token.lower()
        add = False
        if low == "др" and i > 0 and tokens[i - 1].lower() in {"и", ","}:
            add = True
        elif low == "им" and i + 1 < len(tokens) and tokens[i + 1][:1].isupper():
            add = True
        elif low == "ул" and i + 1 < len(tokens) and tokens[i + 1][:1].isupper():
            add = True
        elif low == "руб" and i > 0 and tokens[i - 1][:1].isdigit():
            add = True
        if not add or token.endswith("."):
            continue
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[token + "."],
                type="abbrev_dot",
                source="rules:abbrev_dot",
                conf=0.75,
                frame=FRAME_W,
                triggers=["abbr"],
            )
        )
    return edits


@register("numeral_ordinal", needs=(), kind="det", default_on=True)
def numeral_ordinal(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected:
            continue
        match = _ORDINAL_BAD_RE.match(token)
        if match is None:
            continue
        number, suffix = match.group(1), match.group(2)
        target = f"{number}-{_ORDINAL_MAP[suffix]}"
        if target == token:
            continue
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[target],
                type="numeral_ordinal",
                source="rules:numeral_ordinal",
                conf=0.85,
                frame=FRAME_W,
                triggers=["number"],
            )
        )
    return edits


@register("numeral_roman", needs=(), kind="det", default_on=True)
def numeral_roman(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i, token in enumerate(tokens):
        if i in ctx.protected or i + 1 >= len(tokens):
            continue
        if not _ROMAN_RE.match(token) or token != token.lower():
            continue
        if tokens[i + 1].lower() not in _CENTURY_WORDS:
            continue
        if len(token) < 2:
            continue
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[token.upper()],
                type="numeral_roman",
                source="rules:numeral_roman",
                conf=0.8,
                frame=FRAME_W,
                triggers=["number", "caps"],
            )
        )
    return edits


@register("abbrev_lower_case", needs=(), kind="det", default_on=True)
def abbrev_lower_case(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected or not is_word_token(token):
            continue
        low = token.lower()
        if low not in {"вуз", "загс"}:
            continue
        if low == "загс" and token != "ЗАГС":
            target = "ЗАГС"
        else:
            target = "Вуз" if i == 0 else "вуз"
        if token == target:
            continue
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[target],
                type="abbrev_lower_case",
                source="rules:abbrev_lower_case",
                conf=0.75,
                frame=FRAME_W,
                triggers=["abbr", "caps"],
            )
        )
    return edits
