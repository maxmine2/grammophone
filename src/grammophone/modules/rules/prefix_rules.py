"""Additional prefix spelling rules."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import (
    first_variant_edit,
    has_grammeme,
    is_known,
    iter_words,
    toggle_substrings,
    variant_edit,
)
from grammophone.modules.rules_registry import register
from grammophone.types import FRAME_W, Edit

_CONS = "бвгджзклмнпрстфхцчшщ"
_RAZ_ROZ = [("раз", "роз"), ("рас", "рос"), ("воз", "вз"), ("вос", "вс")]
_NATIVE_PREFIXES = (
    "без", "вз", "воз", "из", "над", "об", "от", "под", "пред",
    "раз", "рас", "с", "через", "черес", "низ", "нис",
)
_FOREIGN_PREFIXES = (
    "дез", "де", "контр", "пан", "пост", "супер", "транс", "интер",
)
_HARD_PREFIXES = (
    "об", "под", "раз", "рас", "без", "воз", "вз", "из", "ис",
    "над", "с", "в", "пред", "от", "через", "черес", "меж", "сверх",
    "низ", "нис", "вс",
)
_HARD_VOWELS = "еёюя"
_HYPHEN_PREFIXES = ("экс", "вице", "обер", "унтер", "лейб", "штаб")
_FUSED_PREFIXES = ("анти", "архи", "ультра", "супер", "интер", "транс", "пост")
_VOWEL_PAIRS = [
    ("с", "со"), ("со", "с"), ("в", "во"), ("во", "в"),
    ("к", "ко"), ("ко", "к"), ("над", "надо"), ("надо", "над"),
    ("под", "подо"), ("подо", "под"), ("об", "обо"), ("обо", "об"),
    ("от", "ото"), ("ото", "от"), ("пред", "предо"), ("предо", "пред"),
    ("из", "изо"), ("изо", "из"), ("без", "безо"), ("безо", "без"),
]


@register("raz_roz_prefix", needs=("pymorphy",), kind="det", default_on=True)
def raz_roz_prefix(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        candidates = toggle_substrings(token.lower(), _RAZ_ROZ)
        edit = first_variant_edit(
            ctx, i, token, candidates, "raz_roz_prefix", conf=0.75
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("i_y_after_prefix", needs=("pymorphy",), kind="det", default_on=True)
def i_y_after_prefix(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        candidates: list[str] = []
        for prefix in _NATIVE_PREFIXES:
            if not low.startswith(prefix) or len(low) <= len(prefix) + 1:
                continue
            rest = low[len(prefix):]
            if rest.startswith("и"):
                candidates.append(prefix + "ы" + rest[1:])
        for prefix in _FOREIGN_PREFIXES:
            if not low.startswith(prefix) or len(low) <= len(prefix) + 1:
                continue
            rest = low[len(prefix):]
            if rest.startswith("ы"):
                candidates.append(prefix + "и" + rest[1:])
        edit = first_variant_edit(
            ctx, i, token, candidates, "i_y_after_prefix", conf=0.8
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("hard_sign_prefix", needs=("pymorphy",), kind="det", default_on=True)
def hard_sign_prefix(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if is_known(ctx, token):
            continue
        candidates: list[str] = []
        for prefix in _HARD_PREFIXES:
            if not low.startswith(prefix) or len(low) <= len(prefix):
                continue
            rest = low[len(prefix):]
            if rest[:1] in _HARD_VOWELS:
                candidates.append(prefix + "ъ" + rest)
        edit = first_variant_edit(
            ctx, i, token, candidates, "hard_sign_prefix", conf=0.85
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("foreign_prefix", needs=("pymorphy",), kind="det", default_on=True)
def foreign_prefix(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if "-" in token:
            for prefix in _FUSED_PREFIXES:
                if not low.startswith(prefix + "-") or len(low) <= len(prefix) + 1:
                    continue
                candidate = token[:len(prefix)] + token[len(prefix) + 1:]
                edit = variant_edit(
                    ctx, i, token, candidate, "foreign_prefix", conf=0.75
                )
                if edit is not None:
                    edits.append(edit)
            continue
        if is_known(ctx, token):
            continue
        for prefix in _HYPHEN_PREFIXES:
            if not low.startswith(prefix) or len(low) <= len(prefix) + 1:
                continue
            rest = token[len(prefix):]
            if not rest:
                continue
            if not rest[:1].isupper() and not is_known(ctx, rest):
                continue
            candidate = token[:len(prefix)] + "-" + rest
            edits.append(
                Edit(
                    start=i,
                    end=i + 1,
                    repl=[candidate],
                    type="foreign_prefix",
                    source="rules:foreign_prefix",
                    conf=0.8,
                    frame=FRAME_W,
                    triggers=["prefix"],
                )
            )
            break
    return edits


@register("prefix_vowel_variant", needs=("pymorphy",), kind="det", default_on=True)
def prefix_vowel_variant(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if is_known(ctx, token):
            continue
        candidates: list[str] = []
        for source, target in _VOWEL_PAIRS:
            if not low.startswith(source) or len(low) <= len(source) + 1:
                continue
            rest = low[len(source):]
            if rest[:1] in _CONS:
                candidates.append(target + rest)
        edit = first_variant_edit(
            ctx, i, token, candidates, "prefix_vowel_variant", conf=0.7
        )
        if edit is not None:
            edits.append(edit)
    return edits
