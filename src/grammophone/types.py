"""Shared data types for grammophone."""

from __future__ import annotations

from dataclasses import dataclass, field

FRAME_O = "O"
FRAME_W = "W"


@dataclass
class Edit:
    """A single token-level edit.

    Token indices are 0-based, ``end`` is exclusive. ``start == end`` means an
    insertion. An empty ``repl`` means deletion.
    """

    start: int
    end: int
    repl: list[str]
    type: str
    source: str
    conf: float
    frame: str = FRAME_W
    ambiguous: bool = False
    alts: list[list[str]] = field(default_factory=list)
    triggers: list[str] = field(default_factory=list)


@dataclass
class Sentence:
    """A tokenized sentence in the original frame."""

    idx: int
    text: str
    o_tokens: list[str]
    protected_o: set[int] = field(default_factory=set)


@dataclass
class Span:
    """An ambiguous token range awaiting LLM arbitration."""

    start: int
    end: int
    alts: list[list[str]]
    source: str
    type: str
    sentence_idx: int = -1
    conf: float = 1.0
    triggers: list[str] = field(default_factory=list)
