"""Dictionary-validated affix, ending and geminate spelling rules."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import (
    has_grammeme,
    has_all_grammemes,
    is_known,
    is_known_candidate,
    is_proper_only,
    iter_words,
    variant_edit,
)
from grammophone.modules.rules_registry import register
from grammophone.types import Edit

ALT_PAIRS: list[tuple[str, str]] = [
    ("лаг", "лож"),
    ("раст", "рос"),
    ("кас", "кос"),
    ("бер", "бир"),
    ("мер", "мир"),
    ("пер", "пир"),
    ("стел", "стил"),
    ("тер", "тир"),
    ("дер", "дир"),
    ("блест", "блист"),
    ("жег", "жиг"),
    ("чет", "чит"),
    ("клан", "клон"),
    ("твар", "твор"),
    ("плав", "плов"),
    ("равн", "ровн"),
    ("мак", "мок"),
    ("гор", "гар"),
    ("зор", "зар"),
    ("скак", "скоч"),
]
ZS_PREFIXES: list[tuple[str, str]] = [
    ("раз", "рас"),
    ("без", "бес"),
    ("воз", "вос"),
    ("из", "ис"),
    ("низ", "нис"),
    ("через", "черес"),
]
VOICELESS = "кпстфхцчшщ"
VOICED = "бвгджзлмнр"
DTZSZH = "дтзсж"
HUSHING = "жшчщ"
_GEMINATE_CONSONANTS = "бвгджзйклмнпрстфхцчшщ"
_ASCH_PATTERNS = [("ущ", "ащ"), ("ющ", "ящ"), ("ащ", "ущ"), ("ящ", "ющ")]


@register("pre_pri", needs=("pymorphy",), kind="det", default_on=True)
def pre_pri(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if len(low) <= 3:
            continue
        for source, target in (("пре", "при"), ("при", "пре")):
            if not low.startswith(source):
                continue
            candidate = target + low[len(source):]
            edit = variant_edit(ctx, i, token, candidate, "pre_pri")
            if edit is not None:
                edits.append(edit)
            break
    return edits


@register("alternating_vowel", needs=("pymorphy",), kind="det", default_on=True)
def alternating_vowel(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        edit = None
        for first, second in ALT_PAIRS:
            for source, target in ((first, second), (second, first)):
                if source not in low:
                    continue
                candidate = low.replace(source, target, 1)
                edit = variant_edit(
                    ctx, i, token, candidate, "alternating_vowel"
                )
                if edit is not None:
                    break
            if edit is not None:
                break
        if edit is not None:
            edits.append(edit)
    return edits


@register("s_z_prefix", needs=("pymorphy",), kind="det", default_on=True)
def s_z_prefix(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if not low.startswith("з") or len(low) <= 2:
            continue
        edit = variant_edit(
            ctx, i, token, "с" + low[1:], "s_z_prefix"
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("z_s_prefix", needs=("pymorphy",), kind="det", default_on=True)
def z_s_prefix(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        candidate = None
        for z_pref, s_pref in ZS_PREFIXES:
            if low.startswith(z_pref) and len(low) > len(z_pref):
                next_char = low[len(z_pref)]
                if next_char in VOICELESS:
                    candidate = s_pref + low[len(z_pref):]
                    break
            if low.startswith(s_pref) and len(low) > len(s_pref):
                next_char = low[len(s_pref)]
                if next_char in VOICED:
                    candidate = z_pref + low[len(s_pref):]
                    break
        if candidate is None:
            continue
        edit = variant_edit(ctx, i, token, candidate, "z_s_prefix")
        if edit is not None:
            edits.append(edit)
    return edits


@register("schik_chik", needs=("pymorphy",), kind="det", default_on=True)
def schik_chik(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if len(low) <= 3 or not (low.endswith("щик") or low.endswith("чик")):
            continue
        stem = low[:-3]
        if not stem:
            continue
        if low.endswith("щик") and stem[-1] in DTZSZH:
            candidate = stem + "чик"
        elif low.endswith("чик") and stem[-1] not in DTZSZH:
            candidate = stem + "щик"
        else:
            continue
        edit = variant_edit(ctx, i, token, candidate, "schik_chik")
        if edit is not None:
            edits.append(edit)
    return edits


@register("ik_ek", needs=("pymorphy",), kind="det", default_on=True)
def ik_ek(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if len(low) <= 2:
            continue
        if low.endswith("ик"):
            candidate = low[:-2] + "ек"
        elif low.endswith("ек"):
            candidate = low[:-2] + "ик"
        else:
            continue
        edit = variant_edit(ctx, i, token, candidate, "ik_ek")
        if edit is not None:
            edits.append(edit)
    return edits


@register("ashch_ushch", needs=("pymorphy",), kind="det", default_on=True)
def ashch_ushch(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        edit = None
        for source, target in _ASCH_PATTERNS:
            if source not in low:
                continue
            candidate = low.replace(source, target, 1)
            edit = variant_edit(ctx, i, token, candidate, "ashch_ushch")
            if edit is not None:
                break
        if edit is not None:
            edits.append(edit)
    return edits


@register("et_it", needs=("pymorphy",), kind="det", default_on=True)
def et_it(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if low.endswith("ит"):
            candidate = low[:-2] + "ет"
        elif low.endswith("ет"):
            candidate = low[:-2] + "ит"
        else:
            continue
        edit = variant_edit(ctx, i, token, candidate, "et_it")
        if edit is None:
            continue
        if has_all_grammemes(ctx, edit.repl[0], "VERB", "3per", "sing"):
            edits.append(edit)
    return edits


@register("yt_it", needs=("pymorphy",), kind="det", default_on=True)
def yt_it(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if len(low) < 4 or not low.endswith("ыт") or low[-3] not in HUSHING:
            continue
        candidate = low[:-2] + "ит"
        edit = variant_edit(ctx, i, token, candidate, "yt_it")
        if edit is None:
            continue
        if has_all_grammemes(ctx, edit.repl[0], "VERB", "3per", "sing"):
            edits.append(edit)
    return edits


@register("yy_iy", needs=("pymorphy",), kind="det", default_on=True)
def yy_iy(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if low.endswith("ый"):
            candidate = low[:-2] + "ий"
        elif low.endswith("ий"):
            candidate = low[:-2] + "ый"
        else:
            continue
        edit = variant_edit(ctx, i, token, candidate, "yy_iy")
        if edit is None:
            continue
        if has_grammeme(ctx, edit.repl[0], "ADJF", "ADJS", "PRTF", "PRTS"):
            edits.append(edit)
    return edits


def _abbr_only(ctx: SentenceCtx, token: str) -> bool:
    parses = ctx.morph_analyzer.parse(token.lower())
    return bool(parses) and all(
        "Abbr" in getattr(getattr(p, "tag", None), "grammemes", set())
        for p in parses
    )


@register("single_double", needs=("pymorphy",), kind="det", default_on=True)
def single_double(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        if len(token) < 2:
            continue
        if is_known(ctx, token) and not _abbr_only(ctx, token):
            continue
        for pos, char in enumerate(token):
            if char.lower() not in _GEMINATE_CONSONANTS:
                continue
            candidate = token[:pos + 1] + char + token[pos + 1:]
            if not is_known_candidate(ctx, candidate):
                continue
            if is_proper_only(ctx, candidate) and not has_grammeme(ctx, token, "Name"):
                continue
            edit = variant_edit(
                ctx, i, token, candidate, "single_double",
                require_unknown=not _abbr_only(ctx, token),
            )
            if edit is not None:
                edits.append(edit)
                break
    return edits


@register("double_single", needs=("pymorphy",), kind="det", default_on=True)
def double_single(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        if is_known(ctx, token) and not _abbr_only(ctx, token):
            continue
        for pos in range(len(token) - 1):
            if token[pos].lower() != token[pos + 1].lower():
                continue
            if token[pos].lower() not in _GEMINATE_CONSONANTS:
                continue
            candidate = token[:pos] + token[pos + 1:]
            if not is_known_candidate(ctx, candidate):
                continue
            if is_proper_only(ctx, candidate) and not has_grammeme(ctx, token, "Name"):
                continue
            edit = variant_edit(
                ctx, i, token, candidate, "double_single",
                require_unknown=not _abbr_only(ctx, token),
            )
            if edit is not None:
                edits.append(edit)
                break
    return edits
