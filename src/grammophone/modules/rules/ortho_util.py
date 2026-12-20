"""Shared helpers for dictionary-validated orthographic variant rules."""

from __future__ import annotations

import gzip
import os
from collections.abc import Iterator
from pathlib import Path

from grammophone.modules.context import SentenceCtx
from grammophone.textproc import is_word_token
from grammophone.types import FRAME_W, Edit

_EXTRA_DICT_PATH: str | None = None
_EXTRA_DICT_WORDS: frozenset[str] = frozenset()


def extra_words() -> frozenset[str]:
    """Load an optional UTF-8 word list from GRAMMOPHONE_EXTRA_DICT."""

    global _EXTRA_DICT_PATH, _EXTRA_DICT_WORDS
    path = os.environ.get("GRAMMOPHONE_EXTRA_DICT")
    if path == _EXTRA_DICT_PATH:
        return _EXTRA_DICT_WORDS
    words: set[str] = set()
    if path:
        try:
            target = Path(path)
            if target.suffix.lower() == ".gz":
                with gzip.open(target, "rt", encoding="utf-8", errors="ignore") as handle:
                    lines = handle.read().splitlines()
            else:
                lines = target.read_text(
                    encoding="utf-8", errors="ignore"
                ).splitlines()
            for line in lines:
                word = line.strip().lower()
                if word and not word.startswith("#"):
                    words.add(word)
                    words.add(word.replace("ё", "е"))
        except OSError:
            pass
    _EXTRA_DICT_PATH = path
    _EXTRA_DICT_WORDS = frozenset(words)
    return _EXTRA_DICT_WORDS


def match_case(source: str, target: str) -> str:
    if not target:
        return target
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    if len(source) > 1 and source.isupper():
        return target.upper()
    return target


def is_known(ctx: SentenceCtx, token: str) -> bool:
    low = token.lower()
    if ctx.morph_analyzer.word_is_known(low):
        return True
    words = extra_words()
    return low in words or low.replace("ё", "е") in words


def is_known_candidate(ctx: SentenceCtx, token: str) -> bool:
    if is_known(ctx, token):
        return True
    words = extra_words()
    if not words:
        return False
    low = token.lower()
    return any(
        parse.normal_form in words
        or parse.normal_form.replace("ё", "е") in words
        for parse in ctx.morph_analyzer.parse(low)
    )


def parse_word(ctx: SentenceCtx, token: str) -> list:
    return ctx.morph_analyzer.parse(token.lower())


def has_grammeme(ctx: SentenceCtx, token: str, *grammemes: str) -> bool:
    wanted = set(grammemes)
    for parse in parse_word(ctx, token):
        bag = set(getattr(getattr(parse, "tag", None), "grammemes", set()))
        if bag & wanted:
            return True
    return False


def has_all_grammemes(ctx: SentenceCtx, token: str, *grammemes: str) -> bool:
    wanted = set(grammemes)
    for parse in parse_word(ctx, token):
        bag = set(getattr(getattr(parse, "tag", None), "grammemes", set()))
        if wanted <= bag:
            return True
    return False


def is_proper_only(ctx: SentenceCtx, token: str) -> bool:
    parses = parse_word(ctx, token)
    if not parses:
        return False
    return all(
        "Name" in getattr(getattr(p, "tag", None), "grammemes", set())
        for p in parses
    )


def is_known_only_proper(ctx: SentenceCtx, token: str) -> bool:
    """True if all parses are proper-name-only (Geox/Surn/Name/Orgn/Trad)."""

    parses = parse_word(ctx, token)
    if not parses:
        return False
    proper = {"Name", "Surn", "Geox", "Orgn", "Trad"}
    return all(
        set(getattr(getattr(p, "tag", None), "grammemes", set())) & proper
        for p in parses
    )


def case_allowed(parses: list, *cases: str) -> bool:
    wanted = set(cases)
    return any(
        set(getattr(getattr(p, "tag", None), "grammemes", set())) & wanted
        for p in parses
    )


def iter_words(ctx: SentenceCtx) -> Iterator[tuple[int, str]]:
    for i, token in enumerate(ctx.tokens):
        if i in ctx.protected or not is_word_token(token):
            continue
        yield i, token


def variant_edit(
    ctx: SentenceCtx,
    i: int,
    token: str,
    candidate: str,
    slug: str,
    *,
    conf: float = 0.8,
    require_unknown: bool = True,
    require_known: bool = True,
    ambiguous: bool = False,
    triggers: list[str] | None = None,
) -> Edit | None:
    if candidate.lower() == token.lower():
        return None
    if require_unknown and is_known(ctx, token):
        return None
    if require_known and not is_known_candidate(ctx, candidate):
        return None
    repl = match_case(token, candidate)
    if repl.lower() == token.lower():
        return None
    alts = [[repl]] if ambiguous else []
    return Edit(
        start=i,
        end=i + 1,
        repl=[repl],
        type=slug,
        source="rules:" + slug,
        conf=conf,
        frame=FRAME_W,
        ambiguous=ambiguous,
        alts=alts,
        triggers=list(triggers or []),
    )


def toggle_substrings(low: str, pairs: list[tuple[str, str]]) -> list[str]:
    """Return candidate words with one occurrence of a pattern toggled."""

    out: list[str] = []
    for source, target in pairs:
        if source not in low:
            continue
        candidate = low.replace(source, target, 1)
        if candidate != low and candidate not in out:
            out.append(candidate)
    return out


def first_variant_edit(
    ctx: SentenceCtx,
    i: int,
    token: str,
    candidates: list[str],
    slug: str,
    *,
    conf: float = 0.75,
    ambiguous: bool = False,
    triggers: list[str] | None = None,
    require_grammemes: tuple[str, ...] = (),
    require_unknown: bool = True,
) -> Edit | None:
    """Build a variant edit for the first dictionary-valid candidate."""

    for candidate in candidates:
        edit = variant_edit(
            ctx,
            i,
            token,
            candidate,
            slug,
            conf=conf,
            ambiguous=ambiguous,
            triggers=triggers,
            require_unknown=require_unknown,
        )
        if edit is None:
            continue
        if require_grammemes and not has_grammeme(
            ctx, edit.repl[0], *require_grammemes
        ):
            continue
        return edit
    return None
