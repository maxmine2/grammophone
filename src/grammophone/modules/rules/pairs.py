"""Fixed fused/split pair confusion rules (ambiguous)."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules_registry import register
from grammophone.types import FRAME_W, Edit

PAIRS: list[tuple[str, tuple[str, str]]] = [
    ("тоже", ("то", "же")),
    ("также", ("так", "же")),
    ("чтобы", ("что", "бы")),
    ("чтоб", ("что", "б")),
    ("зато", ("за", "то")),
    ("зачем", ("за", "чем")),
    ("затем", ("за", "тем")),
    ("отчего", ("от", "чего")),
    ("почему", ("по", "чему")),
    ("потому", ("по", "тому")),
    ("притом", ("при", "том")),
    ("причём", ("при", "чём")),
    ("причем", ("при", "чем")),
    ("поэтому", ("по", "этому")),
    ("оттого", ("от", "того")),
    ("итак", ("и", "так")),
]
_FUSED_TO_SPLIT = {fused: split for fused, split in PAIRS}
_SPLIT_TO_FUSED = {split: fused for fused, split in PAIRS}
SPLIT_SLUG = "conj_split"
FUSED_SLUG = "conj_fused"


def _match_case(source: str, target: str) -> str:
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


@register(SPLIT_SLUG, needs=(), kind="ambiguous", default_on=True)
def pair_split(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected:
            continue
        split = _FUSED_TO_SPLIT.get(token.lower())
        if split is None:
            continue
        first = _match_case(token, split[0])
        alts = [[first, split[1]]]
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=list(alts[0]),
                type=SPLIT_SLUG,
                source="rules:" + SPLIT_SLUG,
                conf=0.5,
                frame=FRAME_W,
                ambiguous=True,
                alts=alts,
                triggers=["pairs"],
            )
        )
    return edits


@register(FUSED_SLUG, needs=(), kind="ambiguous", default_on=True)
def pair_fused(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    n = len(ctx.tokens)
    for i in range(n - 1):
        if i in ctx.protected or (i + 1) in ctx.protected:
            continue
        pair = (ctx.tokens[i].lower(), ctx.tokens[i + 1].lower())
        fused = _SPLIT_TO_FUSED.get(pair)
        if fused is None:
            continue
        target = _match_case(ctx.tokens[i], fused)
        alts = [[target]]
        edits.append(
            Edit(
                start=i,
                end=i + 2,
                repl=list(alts[0]),
                type=FUSED_SLUG,
                source="rules:" + FUSED_SLUG,
                conf=0.5,
                frame=FRAME_W,
                ambiguous=True,
                alts=alts,
                triggers=["pairs"],
            )
        )
    return edits
