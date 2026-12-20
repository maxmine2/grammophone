"""Ending and inflection spelling rules."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import (
    case_allowed,
    first_variant_edit,
    has_all_grammemes,
    has_grammeme,
    is_known,
    is_known_only_proper,
    iter_words,
    toggle_substrings,
    variant_edit,
)
from grammophone.modules.rules_registry import register
from grammophone.types import FRAME_W, Edit

_HUSH = "жшчщц"
_HUSH_ENDINGS = [
    ("ого", "его"), ("его", "ого"), ("ому", "ему"), ("ему", "ому"),
    ("ом", "ем"), ("ем", "ом"), ("ой", "ей"), ("ей", "ой"),
    ("ов", "ев"), ("ев", "ов"),
]
_ADJ_ENDINGS = [
    ("ая", "яя"), ("яя", "ая"), ("ое", "ее"), ("ее", "ое"),
    ("ые", "ие"), ("ие", "ые"), ("ую", "юю"), ("юю", "ую"),
    ("ой", "ый"), ("ой", "ий"), ("ым", "им"), ("им", "ым"),
]
_PRON_FIX = [
    ("ево", "его"), ("чево", "чего"), ("каго", "кого"),
    ("тово", "того"), ("каково", "каково"),
]
_THIRD_PLURAL = ("ут", "ют", "ат", "ят")
_IMPERATIVE_FIX = {
    "положь": "положи",
    "положьте": "положите",
    "ляжь": "ляг",
    "ляжьте": "лягте",
    "покладите": "положите",
}
_GEN_PLURAL_FIX = {
    "чулков": "чулок",
    "яблоков": "яблок",
    "сапогов": "сапог",
    "граммов": "граммов",
}
_PLURAL_DET = {
    "директоры": "директора",
    "профессоры": "профессора",
    "докторы": "доктора",
}
_PLURAL_AMBIG = {
    "договора": "договоры",
    "учители": "учителя",
    "инженера": "инженеры",
}
_NUMERAL_LEMMAS = (
    "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят",
    "двести", "триста", "четыреста",
)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = row[0]
        row[0] = i
        for j, cb in enumerate(b, 1):
            cur = row[j]
            row[j] = min(
                row[j] + 1,
                row[j - 1] + 1,
                prev + (ca != cb),
            )
            prev = cur
    return row[-1]


_PREP_CASES = {
    "в": ("loct", "accs"), "во": ("loct", "accs"),
    "на": ("loct", "accs"), "о": ("loct",), "об": ("loct",),
    "при": ("loct",), "по": ("datv", "loct", "accs"),
    "из": ("gent",), "изо": ("gent",), "от": ("gent",), "до": ("gent",),
    "с": ("gent", "ablt"), "со": ("gent", "ablt"), "у": ("gent",),
    "без": ("gent",), "безо": ("gent",), "для": ("gent",),
    "около": ("gent",), "после": ("gent",), "вокруг": ("gent",),
    "к": ("datv",), "ко": ("datv",),
    "через": ("accs",), "про": ("accs",), "сквозь": ("accs",),
    "над": ("ablt", "accs"), "под": ("ablt", "accs"),
    "перед": ("ablt",), "между": ("ablt", "gent"), "за": ("ablt", "accs"),
}


@register("noun_case_ending", needs=("pymorphy",), kind="det", default_on=True)
def noun_case_ending(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if len(low) < 3 or low[-1] not in "еи":
            continue
        candidate = low[:-1] + ("и" if low[-1] == "е" else "е")
        if not is_known(ctx, token):
            edit = variant_edit(
                ctx, i, token, candidate, "noun_case_ending", conf=0.65
            )
            if edit is not None and has_grammeme(ctx, edit.repl[0], "NOUN"):
                edits.append(edit)
            continue
        if i == 0:
            continue
        prep = ctx.tokens[i - 1].lower()
        allowed = _PREP_CASES.get(prep)
        if not allowed or not is_known(ctx, candidate):
            continue
        source_parses = ctx.morph_analyzer.parse(low)
        candidate_parses = ctx.morph_analyzer.parse(candidate)
        if case_allowed(source_parses, *allowed):
            continue
        if not case_allowed(candidate_parses, *allowed):
            continue
        edit = variant_edit(
            ctx,
            i,
            token,
            candidate,
            "noun_case_ending",
            conf=0.65,
            require_unknown=False,
        )
        if edit is not None and has_grammeme(ctx, edit.repl[0], "NOUN"):
            edits.append(edit)
    return edits


@register("ii_ie_case", needs=("pymorphy",), kind="ambiguous", default_on=True)
def ii_ie_case(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i in range(1, len(ctx.tokens)):
        if i in ctx.protected:
            continue
        prev = ctx.tokens[i - 1].lower()
        if prev not in {"в", "во", "на", "о", "об", "при", "по"}:
            continue
        token = ctx.tokens[i]
        low = token.lower()
        if not (low.endswith("ие") or low.endswith("ии")):
            continue
        base = low[:-2]
        toggled = base + ("ии" if low.endswith("ие") else "ие")
        if not is_known(ctx, base + low[-2:]) or not is_known(ctx, toggled):
            continue
        if prev in {"о", "об", "при"} and low.endswith("ие"):
            edit = variant_edit(
                ctx,
                i,
                token,
                toggled,
                "ii_ie_case",
                conf=0.75,
                require_unknown=False,
            )
            if edit is not None:
                edits.append(edit)
            continue
        if prev in {"в", "во", "на"}:
            repl = token[:-2] + ("ии" if low.endswith("ие") else "ие")
            edits.append(
                Edit(
                    start=i,
                    end=i + 1,
                    repl=[repl],
                    type="ii_ie_case",
                    source="rules:ii_ie_case",
                    conf=0.5,
                    frame=FRAME_W,
                    ambiguous=True,
                    alts=[[repl]],
                    triggers=["gov"],
                )
            )
    return edits


@register("ending_after_hush", needs=("pymorphy",), kind="det", default_on=True)
def ending_after_hush(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        candidates: list[str] = []
        for source, target in _HUSH_ENDINGS:
            if not low.endswith(source) or len(low) <= len(source):
                continue
            if low[-len(source) - 1] not in _HUSH:
                continue
            candidates.append(low[:-len(source)] + target)
        edit = first_variant_edit(
            ctx, i, token, candidates, "ending_after_hush", conf=0.75
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("adj_ending", needs=("pymorphy",), kind="det", default_on=True)
def adj_ending(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        candidates: list[str] = []
        for source, target in _ADJ_ENDINGS:
            if low.endswith(source):
                candidates.append(low[:-len(source)] + target)
        require_unknown = not is_known_only_proper(ctx, token)
        edit = first_variant_edit(
            ctx,
            i,
            token,
            candidates,
            "adj_ending",
            conf=0.7,
            require_grammemes=("ADJF", "ADJS", "PRTF"),
            require_unknown=require_unknown,
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("pron_ending", needs=("pymorphy",), kind="det", default_on=True)
def pron_ending(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        candidates = toggle_substrings(token.lower(), _PRON_FIX)
        edit = first_variant_edit(
            ctx,
            i,
            token,
            candidates,
            "pron_ending",
            conf=0.8,
            require_grammemes=("NPRO", "ADJF"),
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("verb_esh_ish", needs=("pymorphy",), kind="det", default_on=True)
def verb_esh_ish(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if low.endswith("ешь"):
            candidates = [low[:-3] + "ишь"]
        elif low.endswith("ишь"):
            candidates = [low[:-3] + "ешь"]
        else:
            continue
        edit = first_variant_edit(
            ctx, i, token, candidates, "verb_esh_ish", conf=0.65
        )
        if edit is None:
            continue
        if not has_all_grammemes(ctx, edit.repl[0], "VERB", "2per"):
            continue
        edits.append(edit)
    return edits


def _third_plural(ctx: SentenceCtx, slug: str) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if len(low) < 4 or not low.endswith(_THIRD_PLURAL):
            continue
        source_parses = ctx.morph_analyzer.parse(low)
        has_distortion = any(
            "Dist" in set(getattr(p.tag, "grammemes", set()))
            or "UNKN" in set(getattr(p.tag, "grammemes", set()))
            for p in source_parses
        )
        source_ok = not is_known(ctx, token) or has_distortion
        if not source_ok:
            continue
        base = low[:-2]
        candidates = [base + end for end in _THIRD_PLURAL if not low.endswith(end)]
        edit = first_variant_edit(
            ctx,
            i,
            token,
            candidates,
            slug,
            conf=0.65,
            require_unknown=not has_distortion,
        )
        if edit is None:
            continue
        if not has_all_grammemes(ctx, edit.repl[0], "VERB", "3per", "plur"):
            continue
        edits.append(edit)
    return edits


@register("ut_yut", needs=("pymorphy",), kind="det", default_on=True)
def ut_yut(ctx: SentenceCtx) -> list[Edit]:
    return _third_plural(ctx, "ut_yut")


@register("at_yat", needs=("pymorphy",), kind="det", default_on=True)
def at_yat(ctx: SentenceCtx) -> list[Edit]:
    return _third_plural(ctx, "at_yat")


@register("imperative_ending", needs=("pymorphy",), kind="det", default_on=True)
def imperative_ending(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        fixed = _IMPERATIVE_FIX.get(low)
        if fixed is not None:
            edit = variant_edit(
                ctx, i, token, fixed, "imperative_ending", conf=0.8
            )
            if edit is not None:
                edits.append(edit)
            continue
        if low.endswith("ите"):
            candidates = [low[:-4] + "ьте"]
        elif low.endswith("ьте"):
            candidates = [low[:-3] + "ите"]
        else:
            continue
        edit = first_variant_edit(
            ctx, i, token, candidates, "imperative_ending", conf=0.65
        )
        if edit is None:
            continue
        if not has_grammeme(ctx, edit.repl[0], "impr"):
            continue
        edits.append(edit)
    return edits


@register("short_adj_hush", needs=("pymorphy",), kind="det", default_on=True)
def short_adj_hush(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if len(low) < 2 or not low.endswith("ь") or low[-2] not in _HUSH:
            continue
        candidate = low[:-1]
        edit = variant_edit(
            ctx, i, token, candidate, "short_adj_hush", conf=0.75
        )
        if edit is None:
            continue
        if not has_grammeme(ctx, edit.repl[0], "ADJS"):
            continue
        edits.append(edit)
    return edits


@register("gen_plural", needs=("pymorphy",), kind="det", default_on=True)
def gen_plural(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        fixed = _GEN_PLURAL_FIX.get(low)
        if fixed is not None and fixed != low:
            edit = variant_edit(
                ctx, i, token, fixed, "gen_plural", conf=0.8,
                require_unknown=False,
            )
            if edit is not None:
                edits.append(edit)
            continue
        if is_known(ctx, token):
            continue
        candidates = []
        for end in ("ов", "ев", "ей"):
            if low.endswith(end) and len(low) > len(end) + 1:
                candidates.append(low[:-len(end)])
        edit = first_variant_edit(
            ctx, i, token, candidates, "gen_plural", conf=0.65
        )
        if edit is None:
            continue
        parses = ctx.morph_analyzer.parse(edit.repl[0].lower())
        if not any(
            {"gent", "plur"} <= set(getattr(p.tag, "grammemes", set()))
            for p in parses
        ):
            continue
        edits.append(edit)
    return edits


@register("plural_form", needs=("pymorphy",), kind="det", default_on=True)
def plural_form(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        fixed = _PLURAL_DET.get(low)
        if fixed is not None:
            edit = variant_edit(
                ctx, i, token, fixed, "plural_form", conf=0.7
            )
            if edit is not None:
                edits.append(edit)
            continue
        amb = _PLURAL_AMBIG.get(low)
        if amb is None:
            continue
        repl = token[:1].upper() + amb[1:] if token[:1].isupper() else amb
        edits.append(
            Edit(
                start=i,
                end=i + 1,
                repl=[repl],
                type="plural_form",
                source="rules:plural_form",
                conf=0.5,
                frame=FRAME_W,
                ambiguous=True,
                alts=[[repl]],
                triggers=["number"],
            )
        )
    return edits


@register("numeral_case", needs=("pymorphy",), kind="det", default_on=True)
def numeral_case(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in iter_words(ctx):
        low = token.lower()
        if len(low) < 4 or "десят" not in low and "сот" not in low and "ста" not in low:
            continue
        if is_known(ctx, token):
            continue
        best: tuple[int, str] | None = None
        desired_end = low[-2:] if low[-2:] in {"ью", "и", "я", "и"} else ""
        for lemma in _NUMERAL_LEMMAS:
            parses = ctx.morph_analyzer.parse(lemma)
            if not parses:
                continue
            for form in parses[0].lexeme:
                word = form.word
                if desired_end and not word.endswith(desired_end):
                    continue
                dist = _levenshtein(low, word)
                if dist == 0 or dist > 2:
                    continue
                if best is None or dist < best[0]:
                    best = (dist, word)
        if best is None:
            continue
        candidate = best[1]
        edit = variant_edit(
            ctx, i, token, candidate, "numeral_case", conf=0.7
        )
        if edit is not None:
            edits.append(edit)
    return edits
