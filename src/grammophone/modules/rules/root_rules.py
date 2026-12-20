"""Root spelling rules: consonants, sibilants, signs and clusters."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import (
    first_variant_edit,
    has_grammeme,
    is_known,
    iter_words,
    match_case,
    toggle_substrings,
    variant_edit,
)
from grammophone.modules.rules_registry import register
from grammophone.types import Edit

HUSHING = "жшчщ"
_SILENT_CLUSTERS: list[tuple[str, str]] = [
    ("стн", "сн"), ("сн", "стн"),
    ("здн", "зн"), ("зн", "здн"),
    ("стл", "сл"), ("сл", "стл"),
    ("вств", "ств"), ("ств", "вств"),
    ("лнц", "нц"), ("нц", "лнц"),
    ("рдц", "рц"), ("рц", "рдц"),
    ("ртц", "рц"), ("ндц", "нц"),
]
_SIBILANT_WRONG = [
    ("жы", "жи"),
    ("шы", "ши"),
    ("чя", "ча"),
    ("щя", "ща"),
    ("чю", "чу"),
    ("щю", "щу"),
]
_C_AFTER = [("цы", "ци"), ("ци", "цы")]
_OYO_PAIRS = [
    ("жо", "жё"),
    ("жё", "жо"),
    ("шо", "шё"),
    ("шё", "шо"),
    ("чо", "чё"),
    ("чё", "чо"),
    ("що", "щё"),
    ("щё", "що"),
]
_SHCH_PAIRS = [
    ("щ", "шч"),
    ("щ", "сч"),
    ("щ", "зч"),
    ("щ", "жч"),
    ("сч", "щ"),
    ("зч", "щ"),
    ("шч", "щ"),
    ("жж", "зж"),
    ("зж", "жж"),
]


@register("silent_consonant", needs=("pymorphy",), kind="det", default_on=True)
def silent_consonant(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        candidates = toggle_substrings(token.lower(), _SILENT_CLUSTERS)
        edit = first_variant_edit(
            ctx, i, token, candidates, "silent_consonant", conf=0.85
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("sibilant_letters", needs=("pymorphy",), kind="det", default_on=True)
def sibilant_letters(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        candidates = toggle_substrings(token.lower(), _SIBILANT_WRONG)
        edit = first_variant_edit(
            ctx, i, token, candidates, "sibilant_letters", conf=0.85
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("y_i_after_c", needs=("pymorphy",), kind="det", default_on=True)
def y_i_after_c(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    fixed = {"циган": "цыган"}
    for i, token in iter_words(ctx):
        low = token.lower()
        if low in fixed:
            candidate = fixed[low]
            edits.append(
                Edit(
                    start=i,
                    end=i + 1,
                    repl=[match_case(token, candidate)],
                    type="y_i_after_c",
                    source="rules:y_i_after_c",
                    conf=0.8,
                    frame="W",
                    triggers=["root"],
                )
            )
            continue
        candidates = toggle_substrings(low, _C_AFTER)
        edit = first_variant_edit(
            ctx, i, token, candidates, "y_i_after_c", conf=0.75
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("o_yo_after_sibilant", needs=("pymorphy",), kind="det", default_on=True)
def o_yo_after_sibilant(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        candidates = toggle_substrings(token.lower(), _OYO_PAIRS)
        edit = first_variant_edit(
            ctx, i, token, candidates, "o_yo_after_sibilant", conf=0.75
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("shch_cluster", needs=("pymorphy",), kind="det", default_on=True)
def shch_cluster(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        candidates: list[str] = []
        for source, target in _SHCH_PAIRS:
            if source not in low:
                continue
            start = 0
            while True:
                pos = low.find(source, start)
                if pos < 0:
                    break
                candidate = low[:pos] + target + low[pos + len(source):]
                if candidate != low and candidate not in candidates:
                    candidates.append(candidate)
                start = pos + 1
        edit = first_variant_edit(
            ctx, i, token, candidates, "shch_cluster", conf=0.75
        )
        if edit is not None:
            edits.append(edit)
    return edits


def _has_any(ctx: SentenceCtx, token: str, *grammemes: str) -> bool:
    return has_grammeme(ctx, token, *grammemes)


@register("soft_sign_hush", needs=("pymorphy",), kind="det", default_on=True)
def soft_sign_hush(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if len(low) < 2 or low[-1] not in "ь" + HUSHING:
            continue
        if low[-1] == "ь":
            if low[-2] not in HUSHING:
                continue
            candidate = low[:-1]
            edit = variant_edit(
                ctx, i, token, candidate, "soft_sign_hush", conf=0.75
            )
            if edit is not None:
                edits.append(edit)
            continue
        if low[-1] not in HUSHING:
            continue
        candidate = low + "ь"
        if not is_known(ctx, candidate):
            continue
        source_proper = bool(ctx.morph_analyzer.parse(low)) and all(
            set(getattr(p.tag, "grammemes", set()))
            & {"Name", "Surn", "Geox", "Orgn", "Trad"}
            for p in ctx.morph_analyzer.parse(low)
        )
        edit = variant_edit(
            ctx,
            i,
            token,
            candidate,
            "soft_sign_hush",
            conf=0.7,
            require_unknown=not source_proper,
        )
        if edit is None:
            continue
        allowed = _has_any(
            ctx, edit.repl[0], "NOUN", "VERB", "ADVB"
        )
        if not allowed:
            continue
        if _has_any(ctx, edit.repl[0], "NOUN") and not _has_any(
            ctx, edit.repl[0], "femn"
        ):
            continue
        edits.append(edit)
    return edits


@register("soft_sign_inside", needs=("pymorphy",), kind="det", default_on=True)
def soft_sign_inside(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if is_known(ctx, token):
            continue
        candidates: list[str] = []
        for pos, char in enumerate(low):
            if char == "ь":
                candidate = low[:pos] + low[pos + 1:]
                if candidate not in candidates:
                    candidates.append(candidate)
        for pos, char in enumerate(low):
            if char not in "ьъ":
                continue
            if pos == 0 or low[pos - 1] in "ьъ":
                continue
            if low[pos - 1] in "бвгджзклмнпрстфхцчшщ":
                candidates.append(low[:pos] + "ь" + low[pos:])
        for pos in range(1, len(low)):
            if low[pos] in "ьъ" or low[pos - 1] in "ьъ":
                continue
            if low[pos - 1] in "бвгджзклмнпрстфхцчшщ":
                candidates.append(low[:pos] + "ь" + low[pos:])
        if low[-1] in "бвгджзклмнпрстфхцчшщ":
            candidates.append(low + "ь")
        edit = first_variant_edit(
            ctx, i, token, candidates, "soft_sign_inside", conf=0.65
        )
        if edit is not None:
            edits.append(edit)
    return edits
