"""Fused/split/hyphen rules for compounds, particles, adverbs and prepositions."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import (
    is_known,
    iter_words,
    match_case,
    variant_edit,
)
from grammophone.modules.rules_registry import register
from grammophone.types import FRAME_W, Edit

_PREP_FUSED_FIX = {
    "всилу": ["в", "силу"],
    "всоответствии": ["в", "соответствии"],
    "помере": ["по", "мере"],
    "ввиде": ["в", "виде"],
    "вделе": ["в", "деле"],
}
_PREP_AMBIGUOUS_SPLIT = {
    ("на", "счёт"): "насчёт",
    ("на", "счет"): "насчёт",
    ("в", "виду"): "ввиду",
    ("на", "подобие"): "наподобие",
    ("в", "следствие"): "вследствие",
}
_TAKI_FIX = {
    "всетаки": "всё-таки",
    "всётаки": "всё-таки",
    "тактаки": "так-таки",
    "прямотаки": "прямо-таки",
    "всё-равно": "всё равно",
    "всеравно": "всё равно",
}
_KOI_FUSED = {
    "койкто": "кой-кто",
    "койчто": "кой-что",
    "койкакой": "кой-какой",
    "койгде": "кой-где",
    "койкогда": "кой-когда",
    "койкак": "кой-как",
}
_COMPOUND_DET = {
    "диванкровать": "диван-кровать",
    "платьекомбинезон": "платье-комбинезон",
    "креслокровать": "кресло-кровать",
    "вагонресторан": "вагон-ресторан",
    "генералмайор": "генерал-майор",
    "югозапад": "юго-запад",
    "северовосток": "северо-восток",
    "северовосточный": "северо-восточный",
    "югозападный": "юго-западный",
    "горнообогатительный": "горно-обогатительный",
    "научноисследовательский": "научно-исследовательский",
    "учебнометодический": "учебно-методический",
}
_COMPOUND_AMBIG_SPLIT = {
    ("диван", "кровать"): "диван-кровать",
    ("платье", "комбинезон"): "платье-комбинезон",
    ("кресло", "кровать"): "кресло-кровать",
    ("вагон", "ресторан"): "вагон-ресторан",
    ("генерал", "майор"): "генерал-майор",
    ("юго", "запад"): "юго-запад",
    ("северо", "восток"): "северо-восток",
}
_COMPOUND_PREFIX = (
    "около", "авто", "мото", "аэро", "радио", "фото", "видео",
    "мини", "макси", "псевдо", "квази", "полу",
)
_REDUP = {
    "елееле": "еле-еле",
    "чутьчуть": "чуть-чуть",
    "давнымдавно": "давным-давно",
    "белымбело": "белым-бело",
    "маломало": "мало-мало",
    "крепкокрепко": "крепко-крепко",
}
_REDUP_PAIRS = {
    ("еле", "еле"): "еле-еле",
    ("чуть", "чуть"): "чуть-чуть",
    ("давным", "давно"): "давным-давно",
    ("белым", "бело"): "белым-бело",
    ("мало", "мало"): "мало-мало",
}


def _phrase_edit(
    ctx: SentenceCtx, start: int, end: int, repl: list[str], slug: str,
    *, conf: float, ambiguous: bool = False, triggers: list[str] | None = None,
) -> Edit:
    return Edit(
        start=start,
        end=end,
        repl=repl,
        type=slug,
        source="rules:" + slug,
        conf=conf,
        frame=FRAME_W,
        ambiguous=ambiguous,
        alts=[list(repl)] if ambiguous else [],
        triggers=list(triggers or ["ortho"]),
    )


@register("prep_derived", needs=("pymorphy",), kind="det", default_on=True)
def prep_derived(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i, token in iter_words(ctx):
        parts = _PREP_FUSED_FIX.get(token.lower())
        if parts is not None and not is_known(ctx, token):
            if all(is_known(ctx, part) for part in parts):
                repl = [match_case(token, parts[0]), *parts[1:]]
                edits.append(
                    _phrase_edit(
                        ctx, i, i + 1, repl, "prep_derived", conf=0.75
                    )
                )
    for i in range(len(tokens) - 1):
        if i in ctx.protected or (i + 1) in ctx.protected:
            continue
        fused = _PREP_AMBIGUOUS_SPLIT.get(
            (tokens[i].lower(), tokens[i + 1].lower())
        )
        if fused is None:
            continue
        repl = [match_case(tokens[i], fused)]
        edits.append(
            _phrase_edit(
                ctx, i, i + 2, repl, "prep_derived", conf=0.5,
                ambiguous=True, triggers=["gov", "pairs"],
            )
        )
    return edits


@register("particle_hyphen_extra", needs=("pymorphy",), kind="det", default_on=True)
def particle_hyphen_extra(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        fixed = _KOI_FUSED.get(low) or _TAKI_FIX.get(low)
        if fixed is not None:
            edit = variant_edit(
                ctx, i, token, fixed, "particle_hyphen_extra", conf=0.8
            )
            if edit is not None:
                edits.append(edit)
            continue
        if len(low) > 5 and low.endswith("таки"):
            stem = token[:-4]
            if is_known(ctx, stem):
                candidate = stem + "-таки"
                edits.append(
                    _phrase_edit(
                        ctx, i, i + 1, [candidate],
                        "particle_hyphen_extra", conf=0.65,
                        triggers=["hyphen"],
                    )
                )
                continue
        if len(low) > 4 and low.endswith("ка"):
            stem = token[:-2]
            if is_known(ctx, stem) and stem[-1:] in "йь":
                candidate = stem + "-ка"
                edits.append(
                    _phrase_edit(
                        ctx, i, i + 1, [candidate],
                        "particle_hyphen_extra", conf=0.65,
                        triggers=["hyphen"],
                    )
                )
    return edits


@register("compound_words", needs=("pymorphy",), kind="det", default_on=True)
def compound_words(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i, token in iter_words(ctx):
        low = token.lower()
        fixed = _COMPOUND_DET.get(low)
        if fixed is not None:
            edit = variant_edit(
                ctx, i, token, fixed, "compound_words", conf=0.8,
                require_unknown=False, require_known=False,
            )
            if edit is not None:
                edits.append(edit)
            continue
        if low.startswith("полу-") and len(low) > 5:
            candidate = token[:4] + token[5:]
            edit = variant_edit(
                ctx, i, token, candidate, "compound_words", conf=0.8
            )
            if edit is not None:
                edits.append(edit)
            continue
        if "-" in token:
            for prefix in _COMPOUND_PREFIX:
                if low.startswith(prefix + "-") and len(low) > len(prefix) + 1:
                    candidate = token[:len(prefix)] + token[len(prefix) + 1:]
                    edit = variant_edit(
                        ctx, i, token, candidate, "compound_words", conf=0.7
                    )
                    if edit is not None:
                        edits.append(edit)
                    break
    for i in range(len(tokens) - 1):
        if i in ctx.protected or (i + 1) in ctx.protected:
            continue
        pair = (tokens[i].lower(), tokens[i + 1].lower())
        fused = _COMPOUND_AMBIG_SPLIT.get(pair)
        if fused is None:
            continue
        repl = [match_case(tokens[i], fused)]
        edits.append(
            _phrase_edit(
                ctx, i, i + 2, repl, "compound_words", conf=0.5,
                ambiguous=True, triggers=["hyphen"],
            )
        )
    return edits


@register("reduplication", needs=(), kind="det", default_on=True)
def reduplication(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    tokens = ctx.tokens
    for i, token in iter_words(ctx):
        fixed = _REDUP.get(token.lower())
        if fixed is not None:
            edit = variant_edit(
                ctx, i, token, fixed, "reduplication", conf=0.8,
                require_known=False,
            )
            if edit is not None:
                edits.append(edit)
                continue
    for i in range(len(tokens) - 1):
        if i in ctx.protected or (i + 1) in ctx.protected:
            continue
        fixed = _REDUP_PAIRS.get(
            (tokens[i].lower(), tokens[i + 1].lower())
        )
        if fixed is None:
            continue
        repl = [match_case(tokens[i], fixed)]
        edits.append(
            _phrase_edit(
                ctx, i, i + 2, repl, "reduplication", conf=0.7,
                triggers=["hyphen"],
            )
        )
    return edits


@register("compound_numeral", needs=("pymorphy",), kind="det", default_on=True)
def compound_numeral(ctx: SentenceCtx) -> list[Edit]:
    fixes = {
        "полторо": "полтора",
        "четыресто": "четыреста",
        "тристо": "триста",
        "двести": "двести",
    }
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        fixed = fixes.get(token.lower())
        if fixed is None or fixed == token.lower():
            continue
        edit = variant_edit(
            ctx, i, token, fixed, "compound_numeral", conf=0.8
        )
        if edit is not None:
            edits.append(edit)
    return edits
