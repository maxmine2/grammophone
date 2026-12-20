"""Fixed-table adverb and preposition spelling rules."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import (
    is_known,
    iter_words,
    match_case,
)
from grammophone.modules.rules_registry import register
from grammophone.types import FRAME_W, Edit

_ADV_SPLIT_PAIRS: dict[tuple[str, str], str] = {
    ("в", "близи"): "вблизи",
    ("в", "последствии"): "впоследствии",
    ("в", "начале"): "вначале",
    ("испод", "тишка"): "исподтишка",
    ("не", "взначай"): "невзначай",
    ("не", "впопад"): "невпопад",
    ("во", "время"): "вовремя",
    ("в", "двойне"): "вдвойне",
    ("в", "двое"): "вдвое",
    ("на", "перекор"): "наперекор",
}
_ADV_FUSED_SPLITS: dict[str, list[str]] = {
    "вобщем": ["в", "общем"],
    "вотличие": ["в", "отличие"],
    "всвязи": ["в", "связи"],
    "наднях": ["на", "днях"],
    "подстать": ["под", "стать"],
    "вобнимку": ["в", "обнимку"],
    "подмышкой": ["под", "мышкой"],
    "вупор": ["в", "упор"],
    "заграницей": ["за", "границей"],
}
_PREP_FUSED_SPLITS: dict[str, list[str]] = {
    "втечение": ["в", "течение"],
    "впродолжение": ["в", "продолжение"],
    "взаключение": ["в", "заключение"],
}
_PREP_AMBIGUOUS_FUSED: dict[tuple[str, str], str] = {
    ("не", "смотря"): "несмотря",
    ("не", "взирая"): "невзирая",
}
_II_IE_PREP = {
    "течение": "течении",
    "течении": "течение",
    "продолжение": "продолжении",
    "продолжении": "продолжение",
    "заключение": "заключении",
    "заключении": "заключение",
}


@register("adv_split", needs=(), kind="ambiguous", default_on=True)
def adv_split(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i in range(len(tokens) - 1):
        if i in ctx.protected or (i + 1) in ctx.protected:
            continue
        pair = (tokens[i].lower(), tokens[i + 1].lower())
        fused = _ADV_SPLIT_PAIRS.get(pair)
        if fused is None:
            continue
        target = match_case(tokens[i], fused)
        edits.append(
            Edit(
                start=i,
                end=i + 2,
                repl=[target],
                type="adv_split",
                source="rules:adv_split",
                conf=0.5,
                frame=FRAME_W,
                ambiguous=True,
                alts=[[target]],
                triggers=["pairs", "ortho"],
            )
        )
    return edits


@register("adv_fused", needs=("pymorphy",), kind="det", default_on=True)
def adv_fused(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        parts = _ADV_FUSED_SPLITS.get(token.lower())
        if parts is None or is_known(ctx, token):
            continue
        if not all(is_known(ctx, part) for part in parts):
            continue
        target = [match_case(token, parts[0]), *parts[1:]]
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=target,
                type="adv_fused",
                source="rules:adv_fused",
                conf=0.75,
                frame=FRAME_W,
                triggers=["ortho"],
            )
        )
    return edits


@register("prep_fused", needs=("pymorphy",), kind="det", default_on=True)
def prep_fused(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i, token in iter_words(ctx):
        parts = _PREP_FUSED_SPLITS.get(token.lower())
        if parts is not None and not is_known(ctx, token):
            if all(is_known(ctx, part) for part in parts):
                target = [match_case(token, parts[0]), *parts[1:]]
                edits.append(
                    Edit(
                        start=i,
                        end=i + 1,
                        repl=target,
                        type="prep_fused",
                        source="rules:prep_fused",
                        conf=0.75,
                        frame=FRAME_W,
                        triggers=["ortho"],
                    )
                )
                continue
        if i + 2 >= len(tokens) or tokens[i + 2].lower() != "на":
            continue
        fused = _PREP_AMBIGUOUS_FUSED.get((token.lower(), tokens[i + 1].lower()))
        if fused is None:
            continue
        if (i + 1) in ctx.protected:
            continue
        target = match_case(token, fused)
        edits.append(
            Edit(
                start=i,
                end=i + 2,
                repl=[target],
                type="prep_fused",
                source="rules:prep_fused",
                conf=0.5,
                frame=FRAME_W,
                ambiguous=True,
                alts=[[target]],
                triggers=["gov", "pairs"],
            )
        )
    return edits


@register("ii_ie_prep", needs=(), kind="ambiguous", default_on=True)
def ii_ie_prep(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i in range(1, len(tokens)):
        if i in ctx.protected or tokens[i - 1].lower() != "в":
            continue
        target = _II_IE_PREP.get(tokens[i].lower())
        if target is None:
            continue
        repl = match_case(tokens[i], target)
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[repl],
                type="ii_ie_prep",
                source="rules:ii_ie_prep",
                conf=0.5,
                frame=FRAME_W,
                ambiguous=True,
                alts=[[repl]],
                triggers=["gov"],
            )
        )
    return edits
