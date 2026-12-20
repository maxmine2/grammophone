"""Fused/separate не spelling rules."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import (
    is_known,
    iter_words,
    match_case,
)
from grammophone.modules.rules_registry import register
from grammophone.types import FRAME_W, Edit

_ALWAYS_FUSED = {
    "нельзя",
    "ненавидеть",
    "негодовать",
    "недоумевать",
    "недомогать",
    "невзлюбить",
    "несдобровать",
    "нехотя",
    "невзначай",
    "невпопад",
    "неистовствовать",
}


@register("ne_split", needs=("pymorphy",), kind="det", default_on=True)
def ne_split(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i in range(len(tokens) - 1):
        if i in ctx.protected or (i + 1) in ctx.protected:
            continue
        if tokens[i].lower() != "не":
            continue
        second = tokens[i + 1]
        if not second or second[:1].isupper():
            continue
        candidate = tokens[i] + second
        if not is_known(ctx, candidate):
            continue
        ambiguous = candidate.lower() not in _ALWAYS_FUSED
        repl = candidate
        edits.append(
            Edit(
                start=i,
                end=i + 2,
                repl=[repl],
                type="ne_split",
                source="rules:ne_split",
                conf=0.8 if not ambiguous else 0.5,
                frame=FRAME_W,
                ambiguous=ambiguous,
                alts=[[repl]] if ambiguous else [],
                triggers=["ne"],
            )
        )
    return edits


@register("ne_fused", needs=("pymorphy",), kind="det", default_on=True)
def ne_fused(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if len(low) <= 3 or not low.startswith("не"):
            continue
        if is_known(ctx, token):
            continue
        rest = token[2:]
        if not rest or not is_known(ctx, rest):
            continue
        first = match_case(token, "не")
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[first, rest],
                type="ne_fused",
                source="rules:ne_fused",
                conf=0.7,
                frame=FRAME_W,
                triggers=["ne"],
            )
        )
    return edits


_NI_SPLIT = {
    ("ни", "кто"): "никто",
    ("ни", "что"): "ничто",
    ("ни", "какой"): "никакой",
    ("ни", "какая"): "никакая",
    ("ни", "какое"): "никакое",
    ("ни", "какие"): "никакие",
    ("ни", "чей"): "ничей",
    ("ни", "чья"): "ничья",
    ("ни", "кого"): "никого",
    ("ни", "чего"): "ничего",
    ("ни", "кому"): "никому",
    ("ни", "чему"): "ничему",
    ("ни", "кем"): "никем",
    ("ни", "чем"): "ничем",
}


@register("ne_ni", needs=(), kind="ambiguous", default_on=True)
def ne_ni(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i in range(len(tokens) - 1):
        if i in ctx.protected or (i + 1) in ctx.protected:
            continue
        fused = _NI_SPLIT.get((tokens[i].lower(), tokens[i + 1].lower()))
        if fused is None:
            continue
        repl = [match_case(tokens[i], fused)]
        edits.append(
            Edit(
                start=i,
                end=i + 2,
                repl=repl,
                type="ne_ni",
                source="rules:ne_ni",
                conf=0.5,
                frame=FRAME_W,
                ambiguous=True,
                alts=[repl],
                triggers=["ne", "ni"],
            )
        )
    return edits


@register("nedo_prefix", needs=("pymorphy",), kind="ambiguous", default_on=True)
def nedo_prefix(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i in range(len(tokens) - 1):
        if i in ctx.protected or (i + 1) in ctx.protected:
            continue
        if tokens[i].lower() != "не":
            continue
        second = tokens[i + 1]
        if not second.lower().startswith("до") or len(second) <= 2:
            continue
        fused = tokens[i] + second
        if not is_known(ctx, fused):
            continue
        repl = [fused]
        edits.append(
            Edit(
                start=i,
                end=i + 2,
                repl=repl,
                type="nedo_prefix",
                source="rules:nedo_prefix",
                conf=0.5,
                frame=FRAME_W,
                ambiguous=True,
                alts=[repl],
                triggers=["ne", "prefix"],
            )
        )
    return edits
