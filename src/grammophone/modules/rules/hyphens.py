"""Fixed-table hyphen and particle spelling rules."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import (
    has_grammeme,
    iter_words,
    match_case,
    variant_edit,
)
from grammophone.modules.rules_registry import register
from grammophone.textproc import is_word_token
from grammophone.types import FRAME_W, Edit

HYPHENATED = [
    "кто-то",
    "что-то",
    "какой-то",
    "какая-то",
    "какое-то",
    "какие-то",
    "чей-то",
    "где-то",
    "когда-то",
    "куда-то",
    "откуда-то",
    "почему-то",
    "зачем-то",
    "как-то",
    "сколько-то",
    "кто-либо",
    "что-либо",
    "какой-либо",
    "где-либо",
    "когда-либо",
    "куда-либо",
    "кто-нибудь",
    "что-нибудь",
    "какой-нибудь",
    "где-нибудь",
    "когда-нибудь",
    "куда-нибудь",
    "кое-кто",
    "кое-что",
    "кое-какой",
    "кое-где",
    "кое-когда",
    "кое-как",
    "кой-кто",
    "кой-что",
    "кой-какой",
    "кой-где",
    "кой-когда",
    "кой-как",
    "из-за",
    "из-под",
    "по-моему",
    "по-твоему",
    "по-нашему",
    "по-вашему",
    "по-новому",
    "по-старому",
    "по-русски",
    "по-английски",
    "по-немецки",
    "по-французски",
    "во-первых",
    "во-вторых",
    "в-третьих",
    "в-четвёртых",
]
_FUSED_TO_HYPHEN = {word.replace("-", ""): word for word in HYPHENATED}
_HYPHEN_SET = set(HYPHENATED)
_PARTICLE_FIRST = [
    "кто",
    "что",
    "кому",
    "кого",
    "кем",
    "ком",
    "чему",
    "чего",
    "чем",
    "какой",
    "какая",
    "какое",
    "какие",
    "чей",
    "где",
    "когда",
    "куда",
    "откуда",
    "почему",
    "зачем",
    "как",
    "сколько",
]
_PAIR_TO_HYPHEN: dict[tuple[str, str], str] = {
    ("из", "за"): "из-за",
    ("из", "под"): "из-под",
    ("кое", "кто"): "кое-кто",
    ("кое", "что"): "кое-что",
    ("кое", "какой"): "кое-какой",
    ("кое", "где"): "кое-где",
    ("кое", "когда"): "кое-когда",
    ("кое", "как"): "кое-как",
}
for _first in _PARTICLE_FIRST:
    for _suffix in ("то", "либо", "нибудь"):
        _PAIR_TO_HYPHEN[(_first, _suffix)] = f"{_first}-{_suffix}"


@register("hyphen_fused", needs=("pymorphy",), kind="det", default_on=True)
def hyphen_fused(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        hyphenated = _FUSED_TO_HYPHEN.get(token.lower())
        if hyphenated is None:
            continue
        edit = variant_edit(
            ctx,
            i,
            token,
            hyphenated,
            "hyphen_fused",
            conf=0.85,
            require_known=False,
            triggers=["hyphen"],
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("fused_hyphen", needs=("pymorphy",), kind="det", default_on=True)
def fused_hyphen(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if "-" not in token or low in _HYPHEN_SET or low.startswith("пол-"):
            continue
        candidate = token.replace("-", "")
        edit = variant_edit(
            ctx,
            i,
            token,
            candidate,
            "fused_hyphen",
            conf=0.8,
            triggers=["hyphen"],
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("particle_no_hyphen", needs=("pymorphy",), kind="det", default_on=True)
def particle_no_hyphen(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i in range(len(tokens) - 1):
        if i in ctx.protected or (i + 1) in ctx.protected:
            continue
        pair = (tokens[i].lower(), tokens[i + 1].lower())
        hyphenated = _PAIR_TO_HYPHEN.get(pair)
        if (
            hyphenated is None
            and pair[0] in {"кое", "кой"}
            and is_word_token(tokens[i + 1])
        ):
            hyphenated = f"{pair[0]}-{tokens[i + 1].lower()}"
        if hyphenated is None:
            continue
        if (
            pair in {("что", "то"), ("кто", "то")}
            and i + 2 < len(tokens)
            and is_word_token(tokens[i + 2])
            and has_grammeme(ctx, tokens[i + 2], "NOUN", "ADJF", "ADJS", "PRTF")
        ):
            continue
        target = match_case(tokens[i], hyphenated)
        edits.append(
            Edit(
                start=i,
                end=i + 2,
                repl=[target],
                type="particle_no_hyphen",
                source="rules:particle_no_hyphen",
                conf=0.75,
                frame=FRAME_W,
                triggers=["hyphen"],
            )
        )
    return edits
