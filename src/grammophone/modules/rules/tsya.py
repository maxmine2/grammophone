"""-тся/-ться rule with context triggers and optional Stanza re-parsing."""

from __future__ import annotations

from grammophone.modules.context import SentenceCtx, StanzaData
from grammophone.modules.rules.ortho_util import has_grammeme
from grammophone.modules.rules_registry import register
from grammophone.textproc import is_word_token
from grammophone.types import FRAME_W, Edit

SLUG = "tsya"

INF_EXACT = {
    "нужно", "надо", "можно", "нельзя", "пора", "чтобы",
    "необходимо", "следует", "стоит", "важно", "пришлось",
    "удалось",
}
INF_PREFIXES = (
    "хочет", "начал", "стал", "пытал", "мог", "должен", "будет", "будут",
    "буду", "будешь", "может", "могут", "можешь", "можем", "могу",
    "хотел", "хотела", "хочу", "хочешь", "хотим", "хотят",
)
SUBJECT_LIKE = {
    "он", "она", "оно", "они", "кто", "что", "который",
    "где", "куда", "откуда", "почему", "зачем",
}
VALID_INF_DEPRELS = {"xcomp", "csubj", "advcl", "ccomp", "acl", "root"}


def _is_inf_trigger(token: str) -> bool:
    lower = token.lower()
    return lower in INF_EXACT or any(lower.startswith(p) for p in INF_PREFIXES)


def _has_subject(data: StanzaData, idx: int) -> bool:
    if any(
        j == idx and deprel.startswith("nsubj")
        or parent == idx and deprel.startswith("nsubj")
        for j, (parent, deprel) in enumerate(zip(data.head, data.deprel))
    ):
        return True
    if idx >= len(data.deprel) or data.deprel[idx] not in {"root", "conj"}:
        return False
    seen: set[int] = set()
    cur = idx
    while 0 <= cur < len(data.head) and cur not in seen:
        seen.add(cur)
        parent = data.head[cur]
        if parent == -1:
            break
        if any(
            child == parent and deprel.startswith("nsubj")
            for child, (_head, deprel) in enumerate(
                zip(data.head, data.deprel)
            )
        ):
            return True
        cur = parent
    return False


def _variant_valid(data: StanzaData, idx: int, is_inf: bool) -> bool:
    if idx >= len(data.feats):
        return False
    verb_form = data.feats[idx].get("VerbForm")
    if is_inf:
        return verb_form == "Inf" and data.deprel[idx] in VALID_INF_DEPRELS
    return verb_form == "Fin" and _has_subject(data, idx)


def _variants(token: str) -> tuple[str, str] | None:
    lower = token.lower()
    if lower.endswith("ться"):
        finite = token[:-4] + "тся"
        return finite, token
    if lower.endswith("тся"):
        infinitive = token[:-3] + "ться"
        return token, infinitive
    return None


@register(SLUG, needs=("pymorphy",), kind="det", default_on=True)
def tsya(ctx: SentenceCtx) -> list[Edit]:
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected or not is_word_token(token):
            continue
        variants = _variants(token)
        if variants is None:
            continue
        finite_token, inf_token = variants
        original_is_finite = token.lower().endswith("тся")
        recent = ctx.tokens[max(0, i - 3):i]
        inf_trigger = any(
            _is_inf_trigger(prev) or has_grammeme(ctx, prev, "INFN")
            for prev in recent
        )
        if i > 0:
            prev_direct = ctx.tokens[i - 1]
            if (
                is_word_token(prev_direct)
                and has_grammeme(ctx, prev_direct, "VERB")
                and not has_grammeme(
                    ctx, prev_direct, "INFN", "GRND", "PRTF", "PRTS"
                )
            ):
                inf_trigger = True
        subject_trigger = (
            i > 0 and ctx.tokens[i - 1].lower() in SUBJECT_LIKE
        )
        if not subject_trigger and not inf_trigger:
            for prev_idx in range(max(0, i - 2), i):
                prev_token = ctx.tokens[prev_idx]
                if not is_word_token(prev_token):
                    break
                if (
                    has_grammeme(ctx, prev_token, "NOUN")
                    and has_grammeme(ctx, prev_token, "nomn")
                    and not has_grammeme(ctx, prev_token, "PREP")
                ):
                    subject_trigger = True
                    break
        if (
            not subject_trigger
            and not inf_trigger
            and i + 1 < len(ctx.tokens)
            and is_word_token(ctx.tokens[i + 1])
            and has_grammeme(ctx, ctx.tokens[i + 1], "NOUN")
            and has_grammeme(ctx, ctx.tokens[i + 1], "nomn")
        ):
            subject_trigger = True
        heuristic: str | None = None
        if inf_trigger and not subject_trigger:
            heuristic = "inf"
        elif subject_trigger and not inf_trigger:
            heuristic = "finite"
        if heuristic is not None:
            chosen = inf_token if heuristic == "inf" else finite_token
            if chosen != token:
                edits.append(
                    Edit(
                        i, i + 1, [chosen], SLUG, "rules:" + SLUG, 0.8,
                        frame=FRAME_W, triggers=["tsya"],
                    )
                )
            continue
        if ctx.stanza is not None:
            finite_tokens = list(ctx.tokens)
            finite_tokens[i] = finite_token
            inf_tokens = list(ctx.tokens)
            inf_tokens[i] = inf_token
            finite_data = ctx.reparse(finite_tokens)
            inf_data = ctx.reparse(inf_tokens)
            if finite_data is None or inf_data is None:
                continue
            valid_finite = _variant_valid(finite_data, i, is_inf=False)
            valid_inf = _variant_valid(inf_data, i, is_inf=True)
            if valid_finite != valid_inf:
                chosen = finite_token if valid_finite else inf_token
                if chosen != token:
                    edits.append(
                        Edit(
                            start=i,
                            end=i + 1,
                            repl=[chosen],
                            type=SLUG,
                            source="rules:" + SLUG,
                            conf=0.8,
                            frame=FRAME_W,
                            triggers=["tsya"],
                        )
                    )
            else:
                other = inf_token if original_is_finite else finite_token
                edits.append(
                    Edit(
                        start=i,
                        end=i + 1,
                        repl=[other],
                        type=SLUG,
                        source="rules:" + SLUG,
                        conf=0.8,
                        frame=FRAME_W,
                        ambiguous=True,
                        alts=[[other]],
                        triggers=["tsya"],
                    )
                )
            continue
        if inf_trigger and not subject_trigger:
            if original_is_finite:
                edits.append(
                    Edit(
                        i, i + 1, [inf_token], SLUG, "rules:" + SLUG, 0.8,
                        frame=FRAME_W, triggers=["tsya"],
                    )
                )
        elif subject_trigger and not inf_trigger:
            if not original_is_finite:
                edits.append(
                    Edit(
                        i, i + 1, [finite_token], SLUG, "rules:" + SLUG, 0.8,
                        frame=FRAME_W, triggers=["tsya"],
                    )
                )
    return edits
