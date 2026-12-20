"""Short participle н/нн rule."""

from __future__ import annotations

import re
from typing import Any

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import is_known, is_known_candidate
from grammophone.modules.rules_registry import register
from grammophone.textproc import is_word_token
from grammophone.types import FRAME_W, Edit

SLUG = "nn.short_participle"
GENERIC_SLUG = "nn.generic"
_N_CLUSTER = re.compile(r"[нН]+")
_ADJ_TAGS = {"ADJF", "PRTF", "ADJS"}
_NN_ADJ_TAGS = _ADJ_TAGS | {"PRTS"}


def _has_prts(parses: list[Any]) -> bool:
    return any(
        "PRTS" in getattr(parse.tag, "grammemes", set()) for parse in parses
    )


@register(SLUG, needs=("pymorphy",), kind="det", default_on=True)
def nn_short_participle(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected or not is_word_token(token):
            continue
        if "нн" not in token.lower():
            continue
        if is_known(ctx, token):
            if any(
                not (set(getattr(p.tag, "grammemes", set())) & _NN_ADJ_TAGS)
                for p in ctx.morph(i)
            ):
                continue
        variant = token.replace("нн", "н").replace("НН", "Н")
        if variant == token:
            continue
        if not is_known_candidate(ctx, variant):
            continue
        current_has_prts = _has_prts(ctx.morph(i))
        variant_has_prts = _has_prts(ctx.morph_analyzer.parse(variant.lower()))
        if variant_has_prts and not current_has_prts:
            edits.append(
                Edit(
                    start=i,
                    end=i + 1,
                    repl=[variant],
                    type=SLUG,
                    source="rules:" + SLUG,
                    conf=0.85,
                    frame=FRAME_W,
                )
            )
    return edits


def _toggle_last_n_cluster(token: str) -> str | None:
    matches = list(_N_CLUSTER.finditer(token))
    if not matches:
        return None
    match = matches[-1]
    cluster = match.group(0)
    if len(cluster) >= 2:
        replacement = cluster[:-1]
    else:
        replacement = cluster + cluster
    variant = token[:match.start()] + replacement + token[match.end():]
    return variant if variant != token else None


def _tag_set(parses: list[Any]) -> set[str]:
    return {str(getattr(parse.tag, "grammemes", parse.tag)) for parse in parses}


@register(GENERIC_SLUG, needs=("pymorphy",), kind="ambiguous", default_on=True)
def nn_generic(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected or not is_word_token(token):
            continue
        parses = ctx.morph(i)
        grammemes = set()
        for parse in parses:
            grammemes |= set(getattr(parse.tag, "grammemes", set()))
        if not (grammemes & _ADJ_TAGS):
            continue
        variant = _toggle_last_n_cluster(token)
        if variant is None:
            continue
        if not (
            ctx.morph_analyzer.word_is_known(token.lower())
            and ctx.morph_analyzer.word_is_known(variant.lower())
        ):
            continue
        variant_parses = ctx.morph_analyzer.parse(variant.lower())
        if _tag_set(parses) == _tag_set(variant_parses):
            continue
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[variant],
                type=GENERIC_SLUG,
                source="rules:" + GENERIC_SLUG,
                conf=0.5,
                frame=FRAME_W,
                ambiguous=True,
                alts=[[variant]],
                triggers=["nn"],
            )
        )
    return edits
