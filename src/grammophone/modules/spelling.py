"""SAGE spelling corrector and §6 opcode filtering."""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from razdel import tokenize as razdel_tokenize

from grammophone.align import Alignment, OpDecision, Seg, build_W
from grammophone.config import Config
from grammophone.logging_utils import get_logger
from grammophone.modules.sage_model import (
    DEFAULT_SAGE_MODEL,
    release_model,
    sage_correct,
)
from grammophone.textproc import is_word_token, norm
from grammophone.types import Edit, Sentence, Span

logger = get_logger(__name__)

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_MORPH_SINGLETON: Any = None


def get_morph() -> Any:
    """Lazily create the shared pymorphy3 analyzer."""

    global _MORPH_SINGLETON
    if _MORPH_SINGLETON is None:
        from pymorphy3 import MorphAnalyzer

        _MORPH_SINGLETON = MorphAnalyzer()
    return _MORPH_SINGLETON


def _has_cyrillic(token: str) -> bool:
    return bool(_CYRILLIC_RE.search(token))


def _is_capitalized(token: str) -> bool:
    return bool(token) and token[:1].isupper()


def _punct_only(tokens: Sequence[str]) -> bool:
    return all(not is_word_token(token) for token in tokens)


def _yo_equal(old: Sequence[str], new: Sequence[str]) -> bool:
    def fold(tokens: Sequence[str]) -> list[str]:
        return [t.replace("ё", "е").replace("Ё", "Е") for t in tokens]

    return len(old) == len(new) and fold(old) == fold(new)


def _case_only(old: Sequence[str], new: Sequence[str]) -> bool:
    return (
        len(old) == len(new)
        and list(old) != list(new)
        and all(a.lower() == b.lower() for a, b in zip(old, new))
    )


def _known(morph: Any, token: str) -> bool:
    return bool(morph.word_is_known(token.lower()))


def _known_word_or_parts(morph: Any, token: str) -> bool:
    if _known(morph, token):
        return True
    parts = [part for part in token.split("-") if part]
    return len(parts) > 1 and all(_known(morph, part) for part in parts)


def _normal_form(parse: Any) -> str:
    return str(
        getattr(parse, "normal_form", None)
        or getattr(parse, "lemma", "")
        or parse.word
    )


def _lemmas(morph: Any, token: str) -> set[str]:
    return {_normal_form(p) for p in morph.parse(token.lower())}


def _dl(a: str, b: str) -> int:
    a, b = norm(a), norm(b)
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(
                min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            )
        prev = cur
    return prev[-1]


def decide_op(
    T0: Sequence[str],
    T1: Sequence[str],
    op: tuple[str, int, int, int, int],
    protected_o: set[int],
    morph: Any,
) -> OpDecision:
    """Apply the nine spelling filters from §6 in order."""

    tag, i1, i2, j1, j2 = op[:5]
    old = list(T0[i1:i2])
    new = list(T1[j1:j2])
    if tag == "equal":
        return OpDecision(action="equal", repl=new, reason="equal")

    # 1. protected or non-Cyrillic word tokens (punctuation may be edited)
    if any(
        i in protected_o
        or (is_word_token(T0[i]) and not _has_cyrillic(T0[i]))
        for i in range(i1, i2)
    ):
        return OpDecision(action="reject", repl=new, reason="protected/non-Cyrillic")
    # 2. punctuation-only on both sides: allow SAGE to edit punctuation
    if _punct_only(old) and _punct_only(new):
        return OpDecision(
            action="accept",
            repl=new,
            type="spell",
            source="sage",
            conf=1.0,
            reason="punctuation",
        )
    # 3. е/ё only
    if _yo_equal(old, new):
        return OpDecision(action="reject", repl=new, reason="yo/e only")
    # 4. case-only at sentence start
    if _case_only(old, new):
        if i1 == 0:
            return OpDecision(
                action="accept",
                repl=new,
                type="spell",
                source="sage",
                conf=1.0,
                reason="case at sentence start",
            )
        return OpDecision(action="reject", repl=new, reason="case mid-sentence")
    # 5. capitalized mid-sentence guard
    if any(_is_capitalized(t) for t in old) and i1 != 0:
        special = False
        if len(old) == 1 and len(new) == 1:
            special = (
                not _known(morph, old[0])
                and _known(morph, new[0])
                and _dl(old[0], new[0]) <= 1
            )
        if not special:
            return OpDecision(
                action="reject", repl=new, reason="capitalized mid-sentence"
            )
    # 6. 1:1 replacement unknown -> known
    if len(old) == 1 and len(new) == 1:
        orig, repl = old[0], new[0]
        if not _known(morph, orig) and _known_word_or_parts(morph, repl):
            threshold = max(2, round(0.34 * len(orig)))
            if _dl(orig, repl) <= threshold:
                return OpDecision(
                    action="accept",
                    repl=[repl],
                    type="spell",
                    source="sage",
                    conf=1.0,
                    reason="unknown->known",
                )
    # 7. merge/split with known resulting words
    if (
        len(old) != len(new)
        and "".join(norm(t) for t in old) == "".join(norm(t) for t in new)
        and all(_known_word_or_parts(morph, t) for t in new)
    ):
        return OpDecision(
            action="accept",
            repl=new,
            type="spell",
            source="sage",
            conf=1.0,
            reason="merge/split",
        )
    # 8. known/known lexeme swap -> arbitration
    if len(old) == 1 and len(new) == 1:
        orig, repl = old[0], new[0]
        if (
            _known(morph, orig)
            and _known(morph, repl)
            and _lemmas(morph, orig) != _lemmas(morph, repl)
            and _dl(orig, repl) <= 2
        ):
            return OpDecision(
                action="arbitrate",
                repl=[repl],
                type="spell.lexeme",
                source="sage",
                conf=1.0,
                reason="lexeme swap",
                alts=[new],
            )
    # 9. otherwise reject
    return OpDecision(action="reject", repl=new, reason="no rule accepted")


@dataclass
class SpellingResult:
    sentence_idx: int
    w_tokens: list[str]
    segs: list[Seg]
    alignment: Alignment
    ops: list[tuple[str, int, int, int, int]]
    decisions: list[OpDecision]
    edits_o: list[Edit] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)


def process_corrected_sentence(
    sentence: Sentence,
    corrected_text: str,
    morph: Any | None = None,
) -> SpellingResult:
    """Diff original vs corrected text and build W/alignment for one sentence."""

    morph = morph or get_morph()
    T0 = sentence.o_tokens
    T1 = [tok.text for tok in razdel_tokenize(corrected_text) if tok.text]
    matcher = difflib.SequenceMatcher(None, T0, T1, autojunk=False)
    ops = [tuple(op) for op in matcher.get_opcodes()]
    decisions = [
        decide_op(T0, T1, op, sentence.protected_o, morph) for op in ops
    ]
    W, segs = build_W(T0, ops, decisions)
    alignment = Alignment(W=W, segs=segs)
    edits_o = alignment.final_edits([])
    spans: list[Span] = []
    for idx, (op, decision) in enumerate(zip(ops, decisions)):
        if decision.action == "arbitrate":
            seg = segs[idx]
            spans.append(
                Span(
                    start=seg.w0,
                    end=seg.w1,
                    alts=decision.alts or [list(decision.repl)],
                    source=decision.source,
                    type=decision.type,
                    sentence_idx=sentence.idx,
                    conf=decision.conf,
                )
            )
    return SpellingResult(
        sentence_idx=sentence.idx,
        w_tokens=W,
        segs=segs,
        alignment=alignment,
        ops=ops,  # type: ignore[arg-type]
        decisions=decisions,
        edits_o=edits_o,
        spans=spans,
    )


def correct_sentences(
    sentences: Sequence[Sentence],
    config: Config | None = None,
    corrector: Callable[[list[str]], list[str]] | None = None,
    morph: Any | None = None,
) -> list[SpellingResult]:
    """Batch-correct sentences (sorted by length), restore order, then filter."""

    if not sentences:
        return []
    if corrector is None:
        corrector = sage_correct
    batch_size = max(1, config.batch_size if config else 32)
    ordered = sorted(sentences, key=lambda s: len(s.o_tokens))
    corrected_by_idx: dict[int, str] = {}
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start:start + batch_size]
        texts = [s.text for s in batch]
        try:
            corrected = corrector(texts)
        except Exception as exc:  # noqa: BLE001 - fail soft
            logger.warning("spelling backend failed on batch: %s", exc)
            corrected = texts
        if not isinstance(corrected, list) or len(corrected) != len(batch):
            logger.warning("spelling backend returned wrong batch size; skipping")
            corrected = texts
        for sent, text in zip(batch, corrected):
            corrected_by_idx[sent.idx] = str(text)
    morph = morph or get_morph()
    return [
        process_corrected_sentence(sent, corrected_by_idx.get(sent.idx, sent.text), morph)
        for sent in sentences
    ]
