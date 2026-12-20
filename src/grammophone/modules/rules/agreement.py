"""Adjective-noun and subject-verb agreement candidate rules (ambiguous)."""

from __future__ import annotations

from typing import Any

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules_registry import register
from grammophone.types import FRAME_W, Edit

ADJ_SLUG = "agree.adj_noun"
VERB_SLUG = "agree.subj_verb"

CASE_PY = {"Nom": "nomn", "Gen": "gent", "Dat": "datv", "Acc": "accs", "Ins": "ablt", "Loc": "loct"}
NUMBER_PY = {"Sing": "sing", "Plur": "plur"}
GENDER_PY = {"Masc": "masc", "Fem": "femn", "Femn": "femn", "Neut": "neut"}
COLLECTIVE = {"большинство", "часть", "ряд", "множество", "меньшинство", "масса"}
QUANTIFIERS = {"много", "мало", "несколько", "сколько", "столько", "немало"}
PERSON_PY = {"1": "1per", "2": "2per", "3": "3per"}


def _has_tag(ctx: SentenceCtx, i: int, tag: str) -> bool:
    return any(tag in parse.tag.grammemes for parse in ctx.morph(i))


def _best_parse(ctx: SentenceCtx, i: int, tags: set[str]) -> Any:
    parses = ctx.morph(i)
    for parse in parses:
        if set(parse.tag.grammemes) & tags:
            return parse
    return parses[0] if parses else None


def _match_case(source: str, target: str) -> str:
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


@register(ADJ_SLUG, needs=("pymorphy", "stanza"), kind="ambiguous", default_on=True)
def agree_adj_noun(ctx: SentenceCtx) -> list[Edit]:
    data = ctx.stanza
    if data is None:
        return []
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected:
            continue
        if i >= len(data.head) or i >= len(data.deprel) or i >= len(data.upos):
            continue
        deprel = data.deprel[i]
        head = data.head[i]
        if head < 0 or head >= len(ctx.tokens) or head in ctx.protected:
            continue
        if deprel not in {"amod", "det"} and not _has_tag(ctx, i, "PRTF"):
            continue
        if data.upos[head] != "NOUN":
            continue
        if data.children(head, "conj"):
            continue
        dep_feats = data.feats[i] if i < len(data.feats) else {}
        head_feats = data.feats[head] if head < len(data.feats) else {}
        number = head_feats.get("Number")
        case = head_feats.get("Case")
        if not number or not case:
            continue
        keys = ["Case", "Number"]
        if number == "Sing":
            keys.append("Gender")
        mismatch = any(
            dep_feats.get(key)
            and head_feats.get(key)
            and dep_feats.get(key) != head_feats.get(key)
            for key in keys
        )
        if not mismatch:
            continue
        target: dict[str, str] = {}
        case_py = CASE_PY.get(case)
        number_py = NUMBER_PY.get(number)
        if not case_py or not number_py:
            continue
        target["case"] = case_py
        target["number"] = number_py
        if number == "Sing":
            gender_py = GENDER_PY.get(head_feats.get("Gender", ""))
            if not gender_py:
                continue
            target["gender"] = gender_py
        parse = _best_parse(ctx, i, {"ADJF", "PRTF"})
        if parse is None:
            continue
        inflected = parse.inflect(set(target.values()))
        if inflected is None:
            continue
        alt = _match_case(token, inflected.word)
        if alt.lower() == token.lower():
            continue
        edits.append(
            Edit(
                start=i, end=i + 1, repl=[alt], type=ADJ_SLUG,
                source="rules:" + ADJ_SLUG, conf=0.5, frame=FRAME_W,
                ambiguous=True, alts=[[alt]], triggers=["agree"],
            )
        )
    return edits


@register(VERB_SLUG, needs=("pymorphy", "stanza"), kind="ambiguous", default_on=True)
def agree_subj_verb(ctx: SentenceCtx) -> list[Edit]:
    data = ctx.stanza
    if data is None:
        return []
    edits: list[Edit] = []
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected:
            continue
        if i >= len(data.upos) or data.upos[i] not in {"VERB", "AUX"}:
            continue
        nsubj = data.children(i, "nsubj")
        if not nsubj:
            continue
        j = nsubj[0]
        if j in ctx.protected or j >= len(ctx.tokens):
            continue
        if data.children(j, "conj"):
            continue
        subj_feats = data.feats[j] if j < len(data.feats) else {}
        if subj_feats.get("Case") != "Nom":
            continue
        if data.upos[j] == "NUM" or _has_tag(ctx, j, "NUMR"):
            continue
        subj_parse = _best_parse(ctx, j, {"NOUN", "NPRO", "PRON"})
        subj_lemma = (
            subj_parse.normal_form.lower() if subj_parse is not None else ""
        )
        if subj_lemma in COLLECTIVE or subj_lemma in QUANTIFIERS:
            continue
        verb_feats = data.feats[i] if i < len(data.feats) else {}
        tense = verb_feats.get("Tense")
        verb_parse = _best_parse(ctx, i, {"VERB"})
        if tense is None and verb_parse is not None:
            tense = "Past" if "past" in verb_parse.tag.grammemes else "Pres"
        target: dict[str, str] = {}
        number = subj_feats.get("Number")
        number_py = NUMBER_PY.get(number or "")
        if not number_py:
            continue
        mismatch = False
        if tense == "Past":
            verb_number = verb_feats.get("Number")
            verb_gender = verb_feats.get("Gender")
            subj_gender = subj_feats.get("Gender")
            if verb_number and verb_number != number:
                mismatch = True
            if (
                number == "Sing"
                and subj_gender
                and verb_gender
                and subj_gender != verb_gender
            ):
                mismatch = True
                subj_low = ctx.tokens[j].lower()
                if (
                    subj_low == "он"
                    and verb_gender in {"Fem", "Femn"}
                    and ctx.morph_analyzer.word_is_known(
                        ctx.tokens[i].lower()
                    )
                ):
                    alt = _match_case(ctx.tokens[j], "она")
                    edits.append(
                        Edit(
                            start=j, end=j + 1, repl=[alt],
                            type=VERB_SLUG,
                            source="rules:" + VERB_SLUG, conf=0.5,
                            frame=FRAME_W, ambiguous=True, alts=[[alt]],
                            triggers=["agree"],
                        )
                    )
                    continue
            target["number"] = number_py
            if number == "Sing":
                gender_py = GENDER_PY.get(subj_gender or "")
                if not gender_py:
                    continue
                target["gender"] = gender_py
        else:
            person = str(subj_feats.get("Person", "3"))
            verb_number = verb_feats.get("Number")
            verb_person = verb_feats.get("Person")
            if verb_number and verb_number != number:
                mismatch = True
            if verb_person and verb_person != person:
                mismatch = True
            person_py = PERSON_PY.get(person)
            if not person_py:
                continue
            target["number"] = number_py
            target["person"] = person_py
        if not mismatch or verb_parse is None:
            continue
        inflected = verb_parse.inflect(set(target.values()))
        if inflected is None:
            continue
        alt = _match_case(token, inflected.word)
        if alt.lower() == token.lower():
            continue
        edits.append(
            Edit(
                start=i, end=i + 1, repl=[alt], type=VERB_SLUG,
                source="rules:" + VERB_SLUG, conf=0.5, frame=FRAME_W,
                ambiguous=True, alts=[[alt]], triggers=["agree"],
            )
        )
    return edits
