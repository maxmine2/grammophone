"""Deterministic rule-based comma checks in the W frame."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import has_grammeme, iter_words
from grammophone.modules.rules_registry import register
from grammophone.textproc import is_word_token
from grammophone.types import FRAME_W, Edit

SUBORDINATE_WORDS = {
    "что",
    "чтобы",
    "если",
    "когда",
    "пока",
    "хотя",
    "который",
    "которая",
    "которое",
    "которые",
    "которого",
    "которой",
    "которых",
    "которым",
    "которую",
    "котором",
    "которыми",
    "которому",
    "которою",
    "где",
    "куда",
    "откуда",
    "зачем",
    "почему",
    "чей",
    "чья",
    "чьё",
    "чьи",
}
COMPOUND_SKIP_AFTER = {"потому", "так"}
COORDINATING_STOP = {"и", "а", "но", "или", "да", "либо"}
INTRO_WORDS = {
    "конечно",
    "наверное",
    "например",
    "во-первых",
    "во-вторых",
    "в-третьих",
    "пожалуй",
    "видимо",
    "по-моему",
    "по-твоему",
    "кстати",
    "впрочем",
    "итак",
    "следовательно",
}
INTRO_PAIRS = {
    ("к", "сожалению"),
    ("к", "счастью"),
    ("к", "удивлению"),
}
COORD_CONJUNCTIONS = {"а", "но"}
GERUND_PREV_SKIP = {"и", "а", "но", "или", "да", "либо"}
GERUND_NEGATIONS = {"не", "ни"}
PREDICATE_TAGS = ("VERB", "INFN", "PRED", "nomn")


def _gap_free(ctx: SentenceCtx, i: int) -> bool:
    if i in ctx.protected:
        return False
    if i > 0 and (i - 1) in ctx.protected:
        return False
    return True


def _prev_word(ctx: SentenceCtx, i: int) -> bool:
    if i <= 0 or (i - 1) in ctx.protected:
        return False
    return is_word_token(ctx.tokens[i - 1])


def _insert(
    i: int, slug: str, conf: float, triggers: list[str]
) -> Edit:
    return Edit(
        start=i,
        end=i,
        repl=[","],
        type=slug,
        source="rules:" + slug,
        conf=conf,
        frame=FRAME_W,
        triggers=triggers,
    )


@register("comma.subordinate", needs=("pymorphy",), kind="det", default_on=True)
def comma_subordinate(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i, token in iter_words(ctx):
        if i == 0 or not _prev_word(ctx, i):
            continue
        low = token.lower()
        prev = tokens[i - 1].lower()
        if prev in COORDINATING_STOP:
            continue
        if has_grammeme(ctx, tokens[i - 1], "PREP"):
            continue
        if low == "что" and prev in {"не", "ни", "то", "всё", "все"}:
            continue
        if (
            low.startswith("котор")
            and i >= 2
            and has_grammeme(ctx, tokens[i - 2], "PREP")
            and has_grammeme(ctx, tokens[i - 1], "NOUN")
        ):
            continue
        next_low = tokens[i + 1].lower() if i + 1 < len(tokens) else ""
        if low == "потому" and next_low == "что":
            edits.append(
                _insert(i, "comma.subordinate", 0.75, ["comma", "subordinate"])
            )
            continue
        if low not in SUBORDINATE_WORDS:
            continue
        if low == "что" and prev in COMPOUND_SKIP_AFTER:
            continue
        if low == "что" and next_low == "ли":
            continue
        edits.append(
            _insert(i, "comma.subordinate", 0.75, ["comma", "subordinate"])
        )
    return edits


def _intro_edits(
    ctx: SentenceCtx, start: int, end: int
) -> list[Edit]:
    tokens = ctx.tokens
    if any(i in ctx.protected for i in range(start, end)):
        return []
    edits: list[Edit] = []
    if start > 0 and is_word_token(tokens[start - 1]) and (start - 1) not in ctx.protected:
        edits.append(
            _insert(start, "comma.intro", 0.7, ["comma", "intro"])
        )
    if end < len(tokens) and is_word_token(tokens[end]) and end not in ctx.protected:
        edits.append(
            _insert(end, "comma.intro", 0.7, ["comma", "intro"])
        )
    return edits


@register("comma.intro", needs=("pymorphy",), kind="det", default_on=True)
def comma_intro(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i, token in iter_words(ctx):
        low = token.lower()
        if low in INTRO_WORDS:
            edits.extend(_intro_edits(ctx, i, i + 1))
            continue
        if i + 1 < len(tokens) and (low, tokens[i + 1].lower()) in INTRO_PAIRS:
            edits.extend(_intro_edits(ctx, i, i + 2))
    return edits


def _clause_has_verb(ctx: SentenceCtx, indices: range) -> bool:
    for idx in indices:
        if idx in ctx.protected:
            continue
        token = ctx.tokens[idx]
        if not is_word_token(token):
            break
        if has_grammeme(ctx, token, "VERB", "INFN"):
            return True
    return False


@register("comma.coord", needs=("pymorphy",), kind="det", default_on=True)
def comma_coord(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i, token in iter_words(ctx):
        if token.lower() not in COORD_CONJUNCTIONS:
            continue
        if not _prev_word(ctx, i) or i + 1 >= len(tokens):
            continue
        if not is_word_token(tokens[i + 1]):
            continue
        left = range(i - 1, -1, -1)
        right = range(i + 1, len(tokens))
        if _clause_has_verb(ctx, left) and _clause_has_verb(ctx, right):
            edits.append(
                _insert(i, "comma.coord", 0.7, ["comma", "coord"])
            )
    return edits


@register("comma.gerund", needs=("pymorphy",), kind="det", default_on=True)
def comma_gerund(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i, token in iter_words(ctx):
        if not has_grammeme(ctx, token, "GRND"):
            continue
        if has_grammeme(ctx, token, "PREP", "Name"):
            continue
        next_idx = i + 1
        next_is_word = (
            next_idx < len(tokens)
            and is_word_token(tokens[next_idx])
            and next_idx not in ctx.protected
        )
        next_is_predicate = False
        if next_is_word:
            next_token = tokens[next_idx]
            next_is_predicate = has_grammeme(ctx, next_token, "VERB", "PRED")
            if not next_is_predicate:
                if i == 0 and has_grammeme(ctx, next_token, "NPRO", "NOUN"):
                    next_is_predicate = True
                else:
                    continue
        if _prev_word(ctx, i):
            prev_low = tokens[i - 1].lower()
            if prev_low in GERUND_PREV_SKIP:
                pass
            elif prev_low in GERUND_NEGATIONS:
                if i >= 2 and is_word_token(tokens[i - 2]) and (i - 2) not in ctx.protected:
                    edits.append(
                        _insert(
                            i - 1,
                            "comma.gerund",
                            0.7,
                            ["comma", "gerund"],
                        )
                    )
            elif not has_grammeme(
                ctx, tokens[i - 1], "NOUN", "ADJF", "ADJS", "PRTF", "PRTS", "NUMR"
            ):
                edits.append(
                    _insert(i, "comma.gerund", 0.7, ["comma", "gerund"])
                )
        if next_is_word and next_is_predicate:
            edits.append(
                _insert(
                    next_idx,
                    "comma.gerund",
                    0.7,
                    ["comma", "gerund"],
                )
            )
    return edits


@register("comma.dangling", needs=("pymorphy",), kind="det", default_on=True)
def comma_dangling(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i, token in enumerate(tokens):
        if token != "," or i == 0 or i + 1 >= len(tokens):
            continue
        if not _gap_free(ctx, i) or (i + 1) in ctx.protected:
            continue
        prev = tokens[i - 1]
        nxt = tokens[i + 1]
        if not is_word_token(prev) or not is_word_token(nxt):
            continue
        if not has_grammeme(ctx, prev, "PREP"):
            continue
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[],
                type="comma.dangling",
                source="rules:comma.dangling",
                conf=0.85,
                frame=FRAME_W,
                triggers=["comma", "dangling"],
            )
        )
    return edits
