"""Hard/soft sign spelling rules."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import iter_words, variant_edit
from grammophone.modules.rules_registry import register
from grammophone.types import Edit

_HARD_SIGN_VOWELS = "еёюя"


@register("soft_hard", needs=("pymorphy",), kind="det", default_on=True)
def soft_hard(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if "ъ" in low or "ь" not in low:
            continue
        for pos, char in enumerate(low):
            if char != "ь":
                continue
            if pos + 1 >= len(low) or low[pos + 1] not in _HARD_SIGN_VOWELS:
                continue
            candidate = low[:pos] + "ъ" + low[pos + 1:]
            edit = variant_edit(ctx, i, token, candidate, "soft_hard")
            if edit is not None:
                edits.append(edit)
                break
    return edits


@register("hard_soft", needs=("pymorphy",), kind="det", default_on=True)
def hard_soft(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if "ъ" not in low:
            continue
        candidate = low.replace("ъ", "ь", 1)
        edit = variant_edit(ctx, i, token, candidate, "hard_soft")
        if edit is not None:
            edits.append(edit)
    return edits
