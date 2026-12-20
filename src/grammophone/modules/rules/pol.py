"""Rules for hyphenation after пол-."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import (
    is_known,
    iter_words,
    variant_edit,
)
from grammophone.modules.rules_registry import register
from grammophone.types import Edit

_VOWELS = "аеёиоуыэюя"


def _needs_hyphen(rest: str, lower_rest: str) -> bool:
    return (
        lower_rest[:1] in _VOWELS
        or lower_rest[:1] == "л"
        or rest[:1].isupper()
    )


@register("pol_fused", needs=("pymorphy",), kind="det", default_on=True)
def pol_fused(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if "-" in token or len(low) <= 3:
            continue
        if not low.startswith("пол") or low.startswith("полу"):
            continue
        rest = token[3:]
        if not _needs_hyphen(rest, low[3:]):
            continue
        if is_known(ctx, token) or not is_known(ctx, rest):
            continue
        candidate = token[:3] + "-" + rest
        edit = variant_edit(
            ctx,
            i,
            token,
            candidate,
            "pol_fused",
            conf=0.85,
            require_known=False,
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("pol_hyphen", needs=("pymorphy",), kind="det", default_on=True)
def pol_hyphen(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if not low.startswith("пол-") or len(low) <= 4:
            continue
        rest = token[4:]
        if _needs_hyphen(rest, low[4:]):
            continue
        candidate = token[:3] + rest
        edit = variant_edit(ctx, i, token, candidate, "pol_hyphen", conf=0.85)
        if edit is not None:
            edits.append(edit)
    return edits
