"""Preposition government candidate rule (ambiguous)."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules_registry import register
from grammophone.types import FRAME_W, Edit

SLUG = "gov.prep_case"

PREP_CASES: dict[str, list[str]] = {
    "в": ["Acc", "Loc"],
    "на": ["Acc", "Loc"],
    "с": ["Gen", "Ins", "Acc"],
    "по": ["Dat", "Acc", "Loc"],
    "к": ["Dat"],
    "от": ["Gen"],
    "из": ["Gen"],
    "у": ["Gen"],
    "о": ["Loc", "Acc"],
    "об": ["Loc"],
    "обо": ["Loc"],
    "за": ["Acc", "Ins"],
    "под": ["Acc", "Ins"],
    "над": ["Ins"],
    "перед": ["Ins"],
    "для": ["Gen"],
    "без": ["Gen"],
    "до": ["Gen"],
    "при": ["Loc"],
    "через": ["Acc"],
    "про": ["Acc"],
    "между": ["Ins", "Gen"],
    "около": ["Gen"],
    "кроме": ["Gen"],
    "благодаря": ["Dat"],
    "согласно": ["Dat"],
    "вопреки": ["Dat"],
}
CASE_PY = {"Nom": "nomn", "Gen": "gent", "Dat": "datv", "Acc": "accs", "Ins": "ablt", "Loc": "loct"}


def _match_case(source: str, target: str) -> str:
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


@register(SLUG, needs=("pymorphy", "stanza"), kind="ambiguous", default_on=True)
def gov_prep_case(ctx: SentenceCtx) -> list[Edit]:
    data = ctx.stanza
    if data is None:
        return []
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected:
            continue
        if i >= len(data.upos) or data.upos[i] not in {"NOUN", "PRON"}:
            continue
        feats = data.feats[i] if i < len(data.feats) else {}
        case = feats.get("Case")
        if not case:
            continue
        for adp in data.children(i, "case"):
            if adp >= len(ctx.tokens):
                continue
            allowed = PREP_CASES.get(ctx.tokens[adp].lower())
            if not allowed or case in allowed:
                continue
            parses = ctx.morph(i)
            if not parses:
                break
            alts: list[list[str]] = []
            for allowed_case in allowed[:3]:
                case_py = CASE_PY.get(allowed_case)
                if not case_py:
                    continue
                inflected = parses[0].inflect({case_py})
                if inflected is None:
                    continue
                alt = _match_case(token, inflected.word)
                if alt.lower() == token.lower():
                    continue
                alt_tokens = [alt]
                if alt_tokens not in alts:
                    alts.append(alt_tokens)
            if alts:
                edits.append(
                    Edit(
                        start=i, end=i + 1, repl=list(alts[0]),
                        type=SLUG, source="rules:" + SLUG, conf=0.5,
                        frame=FRAME_W, ambiguous=True, alts=alts,
                        triggers=["gov"],
                    )
                )
            break
    return edits
