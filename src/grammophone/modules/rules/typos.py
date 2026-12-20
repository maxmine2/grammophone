"""Dictionary-validated typo rules for swaps, omissions and substitutions."""

from __future__ import annotations

from collections.abc import Callable
from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules.ortho_util import (
    has_grammeme,
    is_known,
    is_known_candidate,
    is_known_only_proper,
    is_proper_only,
    iter_words,
    variant_edit,
)
from grammophone.modules.rules_registry import register
from grammophone.types import Edit

_VOWELS = "аеёиоуыэюя"
_CONSONANTS = "бвгджзйклмнпрстфхцчшщ"
_INSERT_CONSONANTS = _CONSONANTS + "ьъ"
_DUPLICATE_CHARS = set(_VOWELS + "ьъ")
_UNSTRESSED_PAIRS = {
    "а": ("о",), "о": ("а",), "е": ("и", "я"), "и": ("е",), "я": ("е",),
}
_PHONETIC_PAIRS = {
    "д": "т", "т": "д", "з": "с", "с": "з", "в": "ф", "ф": "в",
    "ж": "ш", "ш": "ж", "б": "п", "п": "б", "г": "к", "к": "г",
}
_TRANSLIT_PAIRS = {
    "е": ("э",), "э": ("е",), "и": ("ы",), "ы": ("и",), "а": ("э",),
}
_NAME_PAIRS = {
    "ш": ("с",), "с": ("ш",), "э": ("е",), "е": ("э", "и"),
    "й": ("и",), "и": ("й",), "о": ("а",), "а": ("о",),
}
_KEYBOARD_NEIGHBORS = {
    "й": "цу", "ц": "йук", "у": "цке", "к": "уен", "е": "укнг",
    "н": "егш", "г": "ншщ", "ш": "гщз", "щ": "шзх", "з": "щхъ",
    "х": "зъ", "ъ": "з", "ф": "ыв", "ы": "фва", "в": "ыап",
    "а": "впр", "п": "аро", "р": "пол", "о": "рлд", "л": "одж",
    "д": "лжэ", "ж": "дэ", "э": "дж", "я": "чс", "ч": "ясм",
    "с": "чми", "м": "сит", "и": "мть", "т": "иьб", "ь": "тбю",
    "б": "ью", "ю": "ьб",
}
_ADJ_FAMILY = {"ADJF", "ADJS", "PRTF", "PRTS"}
_PROPER_TAGS = {"Name", "Geox", "Sgtm", "Orgn"}
_NO_POS_CHECK = {"duplicate", "drop_vowel", "drop_consonant"}
_CONF = {
    "duplicate": 0.8,
    "unstressed_dict": 0.75,
    "replace_phonetic": 0.75,
    "replace_keyboard": 0.7,
    "translit_phonetic": 0.7,
    "drop_vowel": 0.7,
    "drop_consonant": 0.7,
    "swap_adj": 0.7,
    "swap_dist": 0.65,
    "name_translit": 0.65,
}


def _single_char_subs(
    low: str, pairs: dict[str, tuple[str, ...] | str]
) -> set[str]:
    out: set[str] = set()
    for pos in range(len(low)):
        targets = pairs.get(low[pos])
        if targets is None:
            continue
        if isinstance(targets, str):
            targets = (targets,)
        for target in targets:
            out.add(low[:pos] + target + low[pos + 1:])
    return out


def _duplicate_candidates(low: str) -> set[str]:
    return {
        low[:pos] + low[pos + 1:]
        for pos in range(1, len(low))
        if low[pos] in _DUPLICATE_CHARS and low[pos] == low[pos - 1]
    }


def _insert_candidates(low: str, chars: str) -> set[str]:
    positions = range(1, len(low))
    if len(low) <= 4:
        positions = range(1, len(low) + 1)
    out: set[str] = set()
    for pos in positions:
        left = low[pos - 1] if pos > 0 else ""
        right = low[pos] if pos < len(low) else ""
        for ch in chars:
            if ch == left or ch == right:
                continue
            out.add(low[:pos] + ch + low[pos:])
    return out


def _swap_adj_candidates(low: str) -> set[str]:
    return {
        low[:pos] + low[pos + 1] + low[pos] + low[pos + 2:]
        for pos in range(len(low) - 1)
        if low[pos] != low[pos + 1]
    }


def _swap_dist_candidates(low: str) -> set[str]:
    out: set[str] = set()
    for first in range(len(low)):
        for second in range(first + 2, len(low)):
            if low[first] == low[second]:
                continue
            chars = list(low)
            chars[first], chars[second] = chars[second], chars[first]
            out.add("".join(chars))
    return out


def _translit_candidates(low: str) -> set[str]:
    out = _single_char_subs(low, _TRANSLIT_PAIRS)
    for pos in range(1, len(low) - 1):
        chunk = low[pos:pos + 2]
        for source, target in (("ер", "ор"), ("ор", "ер")):
            if chunk == source:
                out.add(low[:pos] + target + low[pos + 2:])
    return out


def _keyboard_candidates(low: str) -> set[str]:
    out: set[str] = set()
    for pos in range(1, len(low)):
        for target in _KEYBOARD_NEIGHBORS.get(low[pos], ""):
            out.add(low[:pos] + target + low[pos + 1:])
    return out


_STANZA_UPOS = {
    "NOUN": "NOUN", "PROPN": "NOUN", "VERB": "VERB", "AUX": "VERB",
    "ADJ": "ADJF", "ADV": "ADVB", "PRON": "NPRO", "NUM": "NUMR",
    "ADP": "PREP", "CCONJ": "CONJ", "SCONJ": "CONJ", "PART": "PRCL",
    "INTJ": "INTJ", "DET": "ADJF",
}
_STANZA_FEATS = {
    "Case": {
        "Nom": "nomn", "Gen": "gent", "Dat": "datv", "Acc": "accs",
        "Ins": "ablt", "Loc": "loct",
    },
    "Number": {"Sing": "sing", "Plur": "plur"},
    "Gender": {"Masc": "masc", "Femn": "femn", "Neut": "neut"},
    "Tense": {"Past": "past", "Pres": "pres", "Futr": "futr"},
    "Person": {"1": "1per", "2": "2per", "3": "3per"},
    "Degree": {"Cmp": "COMP", "Sup": "Supr"},
}


_POS_VALUES = {
    "PRTS", "INFN", "COMP", "ADJF", "GRND", "PRED", "ADVB", "NUMR",
    "CONJ", "PRTF", "PREP", "NOUN", "VERB", "PRCL", "ADJS", "INTJ", "NPRO",
}


def _pos_set(ctx: SentenceCtx, token: str) -> set[str]:
    tags: set[str] = set()
    for parse in ctx.morph_analyzer.parse(token.lower()):
        grammemes = getattr(getattr(parse, "tag", None), "grammemes", set())
        tags.update(str(g) for g in grammemes if str(g) in _POS_VALUES)
    return tags


def _grammemes(ctx: SentenceCtx, token: str) -> list[set[str]]:
    return [
        set(getattr(getattr(p, "tag", None), "grammemes", set()))
        for p in ctx.morph_analyzer.parse(token.lower())
    ]


def _number_compatible(ctx: SentenceCtx, source: str, candidate: str) -> bool:
    src_nums = {g for bag in _grammemes(ctx, source) for g in bag if g in {"sing", "plur"}}
    dst_nums = {g for bag in _grammemes(ctx, candidate) for g in bag if g in {"sing", "plur"}}
    if not src_nums or not dst_nums:
        return True
    return bool(src_nums & dst_nums)


def _is_abbr_only(ctx: SentenceCtx, token: str) -> bool:
    parses = ctx.morph_analyzer.parse(token.lower())
    return bool(parses) and all(
        "Abbr" in getattr(getattr(p, "tag", None), "grammemes", set())
        for p in parses
    )


def _source_is_known(ctx: SentenceCtx, token: str) -> bool:
    if not is_known(ctx, token):
        return False
    return not is_known_only_proper(ctx, token)


def _pos_compatible(
    ctx: SentenceCtx, source: str, candidate: str, i: int | None = None
) -> bool:
    if is_known_only_proper(ctx, source) or _is_abbr_only(ctx, source):
        return True
    data = getattr(ctx, "stanza", None)
    if i is not None and data is not None and i < len(data.upos):
        upos = data.upos[i]
        if upos in {"PRON", "ADV", "VERB"}:
            required = _STANZA_UPOS.get(upos)
            if required and required in _pos_set(ctx, candidate):
                return True
    parses = ctx.morph_analyzer.parse(source.lower())
    if any(
        "Abbr" in getattr(getattr(p, "tag", None), "grammemes", set())
        for p in parses
    ):
        return True
    src = _pos_set(ctx, source)
    if not src:
        return True
    dst = _pos_set(ctx, candidate)
    if not dst:
        return False
    if src & dst:
        return True
    return bool(src & _ADJ_FAMILY) and bool(dst & _ADJ_FAMILY)


_FAMILIES: tuple[tuple[str, Callable[[str], set[str]]], ...] = (
    ("duplicate", _duplicate_candidates),
    ("unstressed_dict", lambda low: _single_char_subs(low, _UNSTRESSED_PAIRS)),
    ("replace_phonetic", lambda low: _single_char_subs(low, _PHONETIC_PAIRS)),
    ("drop_vowel", lambda low: _insert_candidates(low, _VOWELS)),
    ("replace_keyboard", _keyboard_candidates),
    ("translit_phonetic", _translit_candidates),
    ("drop_consonant", lambda low: _insert_candidates(low, _INSERT_CONSONANTS)),
    ("swap_adj", _swap_adj_candidates),
    ("swap_dist", _swap_dist_candidates),
)


def _stanza_match_score(
    ctx: SentenceCtx, i: int, candidate: str
) -> int:
    data = getattr(ctx, "stanza", None)
    if data is None or i < 0 or i >= len(data.upos):
        return 0
    upos = data.upos[i]
    if upos not in {"PRON", "ADV", "VERB"}:
        return 0
    tags: set[str] = set()
    if upos in _STANZA_UPOS:
        tags.add(_STANZA_UPOS[upos])
    feats = data.feats[i] if i < len(data.feats) else {}
    for key, mapping in _STANZA_FEATS.items():
        value = feats.get(key)
        if value in mapping:
            tags.add(mapping[value])
    if not tags:
        return 0
    required = _STANZA_UPOS.get(upos)
    best = 0
    for parse in ctx.morph_analyzer.parse(candidate.lower()):
        bag = set(getattr(getattr(parse, "tag", None), "grammemes", set()))
        if required and required not in bag:
            continue
        best = max(best, len(bag & tags))
    return best


def _tag_score(
    ctx: SentenceCtx, i: int, source: str, candidate: str
) -> int:
    if is_known_only_proper(ctx, source):
        return 0
    base = 0
    if not _is_abbr_only(ctx, source):
        src = [
            set(getattr(getattr(p, "tag", None), "grammemes", set()))
            for p in ctx.morph_analyzer.parse(source.lower())
        ]
        dst = [
            set(getattr(getattr(p, "tag", None), "grammemes", set()))
            for p in ctx.morph_analyzer.parse(candidate.lower())
        ]
        if src and dst:
            base = max(len(a & b) for a in src for b in dst)
    return base + 5 * _stanza_match_score(ctx, i, candidate)


def _has_proper_tags(ctx: SentenceCtx, token: str) -> bool:
    for parse in ctx.morph_analyzer.parse(token.lower()):
        grammemes = getattr(getattr(parse, "tag", None), "grammemes", set())
        if set(grammemes) & _PROPER_TAGS:
            return True
    return False


def _propose_token(
    ctx: SentenceCtx, i: int, token: str, families
) -> tuple[str, str] | None:
    low = token.lower()
    if len(low) < 2 or any(ch.isdigit() for ch in token) or "-" in token:
        return None
    if _source_is_known(ctx, token):
        return None
    if token.isupper():
        return None
    if token[:1].isupper() and _has_proper_tags(ctx, token):
        families = (
            ("name_translit", lambda w: _single_char_subs(w, _NAME_PAIRS)),
        )
    best: tuple[int, int, float, str, str] | None = None
    for order, (slug, gen) in enumerate(families):
        if slug == "swap_adj" and len(low) < 4:
            continue
        if slug == "swap_dist" and len(low) < 5:
            continue
        for candidate in gen(low):
            if candidate == low:
                continue
            if not is_known_candidate(ctx, candidate):
                continue
            source_name = has_grammeme(
                ctx, token, "Name", "Geox", "Surn", "Orgn", "Trad", "Patr"
            ) and not is_known_only_proper(ctx, token)
            if is_known_only_proper(ctx, candidate) and not source_name:
                continue
            if slug not in _NO_POS_CHECK and not _pos_compatible(
                ctx, token, candidate, i
            ):
                continue
            if not _number_compatible(ctx, token, candidate):
                continue
            score = _tag_score(ctx, i, token, candidate)
            parse_score = max(
                (
                    float(getattr(parse, "score", 0.0) or 0.0)
                    for parse in ctx.morph_analyzer.parse(candidate.lower())
                ),
                default=0.0,
            )
            key = (score, -order, parse_score, slug, candidate)
            if best is None or key > best:
                best = key
    if best is None:
        return None
    return best[3], best[4]


def _verb_tags(ctx: SentenceCtx, idx: int) -> set[str]:
    if idx < 0 or idx >= len(ctx.tokens):
        return set()
    tags: set[str] = set()
    for parse in ctx.morph_analyzer.parse(ctx.tokens[idx].lower()):
        bag = set(getattr(getattr(parse, "tag", None), "grammemes", set()))
        if bag & {"VERB", "past"}:
            tags |= bag
    return tags


def _is_subject_pronoun_candidate(
    ctx: SentenceCtx, candidate: str, verb_tags: set[str]
) -> bool:
    if is_proper_only(ctx, candidate):
        return False
    for parse in ctx.morph_analyzer.parse(candidate.lower()):
        bag = set(getattr(getattr(parse, "tag", None), "grammemes", set()))
        if "NPRO" not in bag or "nomn" not in bag:
            continue
        v_num = {g for g in verb_tags if g in {"sing", "plur"}}
        c_num = {g for g in bag if g in {"sing", "plur"}}
        if v_num and c_num and not (v_num & c_num):
            continue
        v_gen = {g for g in verb_tags if g in {"masc", "femn", "neut"}}
        c_gen = {g for g in bag if g in {"masc", "femn", "neut"}}
        if v_gen and c_gen and not (v_gen & c_gen):
            continue
        return True
    return False


def _truncated_proposal(
    ctx: SentenceCtx, i: int, token: str
) -> tuple[str, str] | None:
    low = token.lower()
    if i != 0 or len(low) != 1 or not low.isalpha():
        return None
    verb_idx: int | None = None
    data = getattr(ctx, "stanza", None)
    if data is not None and i < len(data.deprel):
        if data.deprel[i] == "nsubj":
            head = data.head[i]
            if 0 <= head < len(ctx.tokens):
                verb_idx = head
    if verb_idx is None and i + 1 < len(ctx.tokens):
        verb_idx = i + 1
    if verb_idx is None or verb_idx == i:
        return None
    verb_tags = _verb_tags(ctx, verb_idx)
    if not verb_tags:
        return None
    for slug, chars in (
        ("drop_vowel", _VOWELS),
        ("drop_consonant", _INSERT_CONSONANTS),
    ):
        for candidate in _insert_candidates(low, chars):
            if candidate == low or not is_known_candidate(ctx, candidate):
                continue
            if not _is_subject_pronoun_candidate(ctx, candidate, verb_tags):
                continue
            return slug, candidate
    return None


def _all_proposals(ctx: SentenceCtx) -> list[tuple[int, str, str, str]]:
    cached = getattr(ctx, "_typo_proposals", None)
    if cached is not None:
        return cached
    proposals: list[tuple[int, str, str, str]] = []
    for i, token in iter_words(ctx):
        if len(token) == 1:
            proposed = _truncated_proposal(ctx, i, token)
            if proposed is not None:
                slug, candidate = proposed
                proposals.append((i, token, slug, candidate))
                continue
        if token[:1].isupper():
            families = _FAMILIES + (
                ("name_translit", lambda low: _single_char_subs(low, _NAME_PAIRS)),
            )
        else:
            families = _FAMILIES
        proposed = _propose_token(ctx, i, token, families)
        if proposed is not None:
            slug, candidate = proposed
            proposals.append((i, token, slug, candidate))
    setattr(ctx, "_typo_proposals", proposals)
    return proposals


def _rule_edits(ctx: SentenceCtx, slug: str) -> list[Edit]:
    edits: list[Edit] = []
    for i, token, proposed_slug, candidate in _all_proposals(ctx):
        if proposed_slug != slug:
            continue
        edit = variant_edit(
            ctx,
            i,
            token,
            candidate,
            slug,
            conf=_CONF.get(slug, 0.7),
            require_unknown=not (
                is_known_only_proper(ctx, token)
                or len(token) == 1
                or _is_abbr_only(ctx, token)
            ),
        )
        if edit is not None:
            edits.append(edit)
    return edits


@register("duplicate", needs=("pymorphy",), kind="det", default_on=True)
def duplicate(ctx: SentenceCtx) -> list[Edit]:
    return _rule_edits(ctx, "duplicate")


@register("drop_vowel", needs=("pymorphy",), kind="det", default_on=True)
def drop_vowel(ctx: SentenceCtx) -> list[Edit]:
    return _rule_edits(ctx, "drop_vowel")


@register("drop_consonant", needs=("pymorphy",), kind="det", default_on=True)
def drop_consonant(ctx: SentenceCtx) -> list[Edit]:
    return _rule_edits(ctx, "drop_consonant")


@register("swap_adj", needs=("pymorphy",), kind="det", default_on=True)
def swap_adj(ctx: SentenceCtx) -> list[Edit]:
    return _rule_edits(ctx, "swap_adj")


@register("swap_dist", needs=("pymorphy",), kind="det", default_on=True)
def swap_dist(ctx: SentenceCtx) -> list[Edit]:
    return _rule_edits(ctx, "swap_dist")


@register("unstressed_dict", needs=("pymorphy",), kind="det", default_on=True)
def unstressed_dict(ctx: SentenceCtx) -> list[Edit]:
    return _rule_edits(ctx, "unstressed_dict")


@register("replace_phonetic", needs=("pymorphy",), kind="det", default_on=True)
def replace_phonetic(ctx: SentenceCtx) -> list[Edit]:
    return _rule_edits(ctx, "replace_phonetic")


@register("replace_keyboard", needs=("pymorphy",), kind="det", default_on=True)
def replace_keyboard(ctx: SentenceCtx) -> list[Edit]:
    return _rule_edits(ctx, "replace_keyboard")


@register("translit_phonetic", needs=("pymorphy",), kind="det", default_on=True)
def translit_phonetic(ctx: SentenceCtx) -> list[Edit]:
    return _rule_edits(ctx, "translit_phonetic")


@register("name_translit", needs=("pymorphy",), kind="det", default_on=True)
def name_translit(ctx: SentenceCtx) -> list[Edit]:
    return _rule_edits(ctx, "name_translit")
