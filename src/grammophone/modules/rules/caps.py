"""Sentence-initial capitalization rule."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules_registry import register
from grammophone.textproc import is_word_token
from grammophone.types import FRAME_W, Edit

SLUG = "caps.sent_start"


@register(SLUG, needs=(), kind="det", default_on=True)
def caps_sent_start(ctx: SentenceCtx) -> list[Edit]:
    if not ctx.tokens or 0 in ctx.protected:
        return []
    token = ctx.tokens[0]
    if not is_word_token(token) or not token[0].islower():
        return []
    replacement = token[0].upper() + token[1:]
    if replacement == token:
        return []
    return [
        Edit(
            start=0,
            end=1,
            repl=[replacement],
            type=SLUG,
            source="rules:" + SLUG,
            conf=0.95,
            frame=FRAME_W,
        )
    ]
