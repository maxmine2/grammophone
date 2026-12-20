"""Text reading, tokenization, protection and normalization helpers."""

from __future__ import annotations

import re
from pathlib import Path

from razdel import sentenize, tokenize

from grammophone.types import FRAME_O, Edit, Sentence

PUNCT_SET = {",", ".", "!", "?", ";", ":", "—", "–", "-", "…"}
BRACKETS = {"(", ")", "«", "»", '"', "„", "“", "”"}

_URL_RE = re.compile(r"^(?:https?://|www\.)\S+$", re.IGNORECASE)
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_LATIN_RE = re.compile(r"[A-Za-z]")
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_DIGIT_RE = re.compile(r"\d")
_ORDINAL_RE = re.compile(
    r"^\d+-(?:й|я|е|го|му|м|х|ми|ий|ый|ой|ая|ое|ые|ых|ым|ими)$"
)
_LATIN_HOMOGLYPHS = set("aceopxykmthbACEOPXYKMTHB")


def norm(text: str) -> str:
    """Comparison normalization: lowercase and ё -> е."""

    return text.lower().replace("ё", "е")


def is_word_token(token: str) -> bool:
    """A word token has at least one letter."""

    return any(ch.isalpha() for ch in token)


def is_protected_token(token: str) -> bool:
    """Tokens that must never be edited."""

    if not token:
        return False
    if _URL_RE.match(token) or _EMAIL_RE.match(token):
        return True
    if token.startswith(("@", "#")):
        return True
    if _ORDINAL_RE.match(token):
        return False
    if _LATIN_RE.search(token) and not _CYRILLIC_RE.search(token):
        return True
    return bool(_DIGIT_RE.search(token))


def read_text(path: str | Path) -> str:
    """Read a UTF-8 input file, replacing undecodable bytes."""

    return Path(path).read_text(encoding="utf-8", errors="replace")


def split_sentences(text: str) -> list[tuple[str, list[str]]]:
    """Split text into sentences and razdel tokens."""

    result: list[tuple[str, list[str]]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for sent in sentenize(line):
            sent_text = sent.text.strip()
            if not sent_text:
                continue
            tokens = [tok.text for tok in tokenize(sent_text) if tok.text]
            if not tokens:
                continue
            result.append((sent_text, tokens))
    return result


def preprocess(text: str) -> list[Sentence]:
    """Build Sentence objects with protected token indices."""

    sentences: list[Sentence] = []
    for idx, (sent_text, tokens) in enumerate(split_sentences(text)):
        protected: set[int] = set()
        for i, tok in enumerate(tokens):
            is_protected = is_protected_token(tok)
            if (
                is_protected
                and len(tok) == 1
                and tok in _LATIN_HOMOGLYPHS
                and i > 0
                and i + 1 < len(tokens)
                and _CYRILLIC_RE.search(tokens[i - 1])
                and _CYRILLIC_RE.search(tokens[i + 1])
            ):
                is_protected = False
            if is_protected:
                protected.add(i)
        sentences.append(
            Sentence(
                idx=idx,
                text=sent_text,
                o_tokens=tokens,
                protected_o=protected,
            )
        )
    return sentences


def edit_touches_protected(edit: Edit, protected: set[int], n_tokens: int) -> bool:
    """Return True if an edit's token range touches a protected token."""

    if not protected:
        return False
    if edit.start < edit.end:
        return any(i in protected for i in range(edit.start, edit.end))
    if edit.start < n_tokens and edit.start in protected:
        return True
    if edit.start > 0 and edit.start - 1 in protected:
        return True
    return False


def is_noise_edit(
    old_tokens: list[str], start: int, end: int, repl: list[str]
) -> bool:
    """True if an edit only changes е/ё (or case not at sentence start).

    CASE-only edits are allowed only when they touch token 0 (sentence start).
    """

    old = old_tokens[start:end]
    if old == repl:
        return False
    if [norm(x) for x in old] != [norm(x) for x in repl]:
        return False
    is_pure_case = len(old) == len(repl) and all(
        a.lower() == b.lower() for a, b in zip(old, repl)
    )
    if start == 0 and is_pure_case:
        return False
    return True


def drop_noise_edits(sentences: list[Sentence], edits_by_sentence: dict[int, list[Edit]]
                     ) -> dict[int, list[Edit]]:
    """Filter norm-equal noise edits and protected-token edits."""

    clean: dict[int, list[Edit]] = {}
    by_idx = {s.idx: s for s in sentences}
    for idx, edits in edits_by_sentence.items():
        sent = by_idx.get(idx)
        if sent is None:
            continue
        kept: list[Edit] = []
        for edit in edits:
            if edit.frame != FRAME_O:
                continue
            if edit_touches_protected(edit, sent.protected_o, len(sent.o_tokens)):
                continue
            old = sent.o_tokens[edit.start:edit.end]
            allow_case = (
                edit.type.startswith("caps.") or edit.type == "upper_lower"
            ) and len(old) == len(edit.repl)
            if allow_case and all(
                a.lower() == b.lower() for a, b in zip(old, edit.repl)
            ):
                kept.append(edit)
                continue
            if edit.type.startswith("yo."):
                kept.append(edit)
                continue
            if is_noise_edit(sent.o_tokens, edit.start, edit.end, edit.repl):
                continue
            kept.append(edit)
        clean[idx] = kept
    return clean
