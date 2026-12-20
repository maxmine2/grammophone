"""Additional suffix spelling rules for nouns, adjectives, verbs and adverbs."""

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
from grammophone.types import Edit

_EC_IC = [
    ("ец", "иц"), ("иц", "ец"), ("еца", "ица"), ("ица", "еца"),
    ("ецу", "ицу"), ("ицу", "ецу"), ("ецом", "ицом"), ("ицом", "ецом"),
    ("еце", "ице"), ("ице", "еце"),
]
_ICHK_ECHK = [
    ("ичка", "ечка"), ("ечка", "ичка"), ("ички", "ечки"),
    ("ечки", "ички"), ("ичку", "ечку"), ("ечку", "ичку"),
    ("ичке", "ечке"), ("ечке", "ичке"), ("ичко", "ечко"),
    ("ечко", "ичко"), ("ичек", "ечек"), ("ечек", "ичек"),
]
_ENK_ONK = [
    ("еньк", "оньк"), ("оньк", "еньк"),
]
_K_SK = [("ский", "ский")]
_EV_OV = [
    ("евый", "овый"), ("овый", "евый"), ("евой", "овой"),
    ("овой", "евой"), ("евая", "овая"), ("овая", "евая"),
    ("евые", "овые"), ("овые", "евые"), ("евую", "овую"),
    ("овую", "евую"), ("евом", "овом"), ("овом", "евом"),
]
_OVA_EVA = [
    ("ова", "ева"), ("ева", "ова"), ("овать", "евать"),
    ("евать", "овать"), ("овал", "евал"), ("евал", "овал"),
    ("овать", "ывать"), ("ывать", "овать"),
]
_IVA_YVA = [
    ("ива", "ыва"), ("ыва", "ива"), ("ивать", "ывать"),
    ("ывать", "ивать"), ("ивал", "ывал"), ("ывал", "ивал"),
    ("иваю", "ываю"), ("ываю", "иваю"),
]
_EM_IM = [
    ("емый", "имый"), ("имый", "емый"), ("емые", "имые"),
    ("имые", "емые"), ("емая", "имая"), ("имая", "емая"),
    ("емым", "имым"), ("имым", "емым"),
]
_VSH_SH = [("вший", "ший"), ("вшая", "шая"), ("вшие", "шие")]
_INK_ENK = [("инк", "енк"), ("енк", "инк")]


def _rule_suffix(
    ctx: SentenceCtx,
    slug: str,
    pairs: list[tuple[str, str]],
    *,
    conf: float = 0.75,
    grammemes: tuple[str, ...] = (),
) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        candidates: list[str] = []
        for source, target in pairs:
            if not low.endswith(source):
                continue
            candidate = low[:-len(source)] + target
            if candidate != low and candidate not in candidates:
                candidates.append(candidate)
        edit = first_variant_edit(
            ctx,
            i,
            token,
            candidates,
            slug,
            conf=conf,
            require_grammemes=grammemes,
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("ec_ic_suffix", needs=("pymorphy",), kind="det", default_on=True)
def ec_ic_suffix(ctx: SentenceCtx) -> list[Edit]:
    return _rule_suffix(ctx, "ec_ic_suffix", _EC_IC, grammemes=("NOUN",))


@register("ichk_echk_suffix", needs=("pymorphy",), kind="det", default_on=True)
def ichk_echk_suffix(ctx: SentenceCtx) -> list[Edit]:
    return _rule_suffix(ctx, "ichk_echk_suffix", _ICHK_ECHK, grammemes=("NOUN",))


@register("enk_onk_suffix", needs=("pymorphy",), kind="det", default_on=True)
def enk_onk_suffix(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        candidates = toggle_substrings(low, _ENK_ONK)
        edit = first_variant_edit(
            ctx, i, token, candidates, "enk_onk_suffix", conf=0.7
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("k_sk_adjective", needs=("pymorphy",), kind="det", default_on=True)
def k_sk_adjective(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if low.endswith("ский"):
            stem = low[:-4]
        elif low.endswith("кий"):
            stem = low[:-3]
        else:
            continue
        if len(stem) < 2:
            continue
        candidates = [stem + "кский", stem + "ский", stem + "кий"]
        edit = first_variant_edit(
            ctx,
            i,
            token,
            candidates,
            "k_sk_adjective",
            conf=0.75,
            require_grammemes=("ADJF", "ADJS", "PRTF"),
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("ev_ov_suffix", needs=("pymorphy",), kind="det", default_on=True)
def ev_ov_suffix(ctx: SentenceCtx) -> list[Edit]:
    return _rule_suffix(
        ctx, "ev_ov_suffix", _EV_OV, conf=0.65,
        grammemes=("ADJF", "ADJS", "NOUN"),
    )


@register("eva_ova_suffix", needs=("pymorphy",), kind="det", default_on=True)
def eva_ova_suffix(ctx: SentenceCtx) -> list[Edit]:
    return _rule_suffix(
        ctx, "eva_ova_suffix", _OVA_EVA, conf=0.65, grammemes=("VERB", "INFN")
    )


@register("iva_yva_suffix", needs=("pymorphy",), kind="det", default_on=True)
def iva_yva_suffix(ctx: SentenceCtx) -> list[Edit]:
    return _rule_suffix(
        ctx, "iva_yva_suffix", _IVA_YVA, conf=0.65, grammemes=("VERB", "INFN")
    )


@register("em_im_participle", needs=("pymorphy",), kind="det", default_on=True)
def em_im_participle(ctx: SentenceCtx) -> list[Edit]:
    return _rule_suffix(
        ctx, "em_im_participle", _EM_IM, conf=0.7, grammemes=("PRTF", "ADJF")
    )


@register("vsh_sh_suffix", needs=("pymorphy",), kind="det", default_on=True)
def vsh_sh_suffix(ctx: SentenceCtx) -> list[Edit]:
    return _rule_suffix(
        ctx, "vsh_sh_suffix", _VSH_SH, conf=0.7, grammemes=("PRTF", "PRTS")
    )


@register("ink_enk_suffix", needs=("pymorphy",), kind="det", default_on=True)
def ink_enk_suffix(ctx: SentenceCtx) -> list[Edit]:
    return _rule_suffix(ctx, "ink_enk_suffix", _INK_ENK, conf=0.7, grammemes=("NOUN",))


@register("comparative_suffix", needs=("pymorphy",), kind="det", default_on=True)
def comparative_suffix(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if len(low) < 5:
            continue
        candidates: list[str] = []
        if low.endswith("еее"):
            candidates.append(low[:-1])
        if low.endswith("ее"):
            candidates.extend([low[:-1], low[:-2] + "ей"])
        if low.endswith("ей"):
            candidates.append(low[:-2] + "ее")
        edit = first_variant_edit(
            ctx,
            i,
            token,
            candidates,
            "comparative_suffix",
            conf=0.65,
            require_grammemes=("COMP", "ADJF", "ADVB"),
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("adv_suffix", needs=("pymorphy",), kind="det", default_on=True)
def adv_suffix(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if len(low) < 4 or low[-1] not in "аои":
            continue
        candidates = [low[:-1] + ch for ch in "аои" if ch != low[-1]]
        edit = first_variant_edit(
            ctx,
            i,
            token,
            candidates,
            "adv_suffix",
            conf=0.6,
            require_grammemes=("ADVB",),
        )
        if edit is not None:
            edits.append(edit)
    return edits
