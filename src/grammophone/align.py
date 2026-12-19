"""Alignment between original (O) and spelling-normalized (W) frames."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from grammophone.logging_utils import get_logger
from grammophone.types import FRAME_O, Edit

logger = get_logger(__name__)

KIND_EQ = "EQ"
KIND_SAGE = "SAGE"
Opcode = tuple[str, int, int, int, int]


@dataclass
class Seg:
    """A contiguous segment present in both original and working frames."""

    o0: int
    o1: int
    w0: int
    w1: int
    kind: str
    type: str = "spell"
    source: str = "sage"
    conf: float = 1.0


@dataclass
class OpDecision:
    """Decision attached to one difflib opcode."""

    action: Literal["accept", "reject", "arbitrate", "equal"] = "reject"
    repl: list[str] = field(default_factory=list)
    type: str = "spell"
    source: str = "sage"
    conf: float = 1.0
    reason: str = ""
    alts: list[list[str]] = field(default_factory=list)


def _coerce_decision(decision: Any, op: Sequence[Any]) -> OpDecision:
    if isinstance(decision, OpDecision):
        return decision
    if isinstance(decision, dict):
        return OpDecision(
            action=decision.get("action", "reject"),
            repl=list(decision.get("repl", [])),
            type=decision.get("type", "spell"),
            source=decision.get("source", "sage"),
            conf=float(decision.get("conf", 1.0)),
            reason=decision.get("reason", ""),
            alts=list(decision.get("alts", [])),
        )
    if isinstance(decision, str):
        repl: list[str] = []
        if decision == "accept" and len(op) > 5 and isinstance(op[5], (list, tuple)):
            repl = [str(x) for x in op[5]]
        return OpDecision(action=decision, repl=repl)  # type: ignore[arg-type]
    return OpDecision(action="reject")


def build_W(
    T0: Sequence[str],
    ops: Sequence[Opcode],
    decisions: Sequence[Any],
) -> tuple[list[str], list[Seg]]:
    """Build the W token list and contiguous O/W segments from op decisions."""

    if len(ops) != len(decisions):
        raise ValueError(
            f"ops/decisions length mismatch: {len(ops)} != {len(decisions)}"
        )
    W: list[str] = []
    segs: list[Seg] = []
    for op, raw_decision in zip(ops, decisions):
        decision = _coerce_decision(raw_decision, op)
        tag, i1, i2, j1, j2 = op[:5]
        w0 = len(W)
        if tag == "equal" or decision.action != "accept":
            W.extend(T0[i1:i2])
            w1 = len(W)
            segs.append(Seg(i1, i2, w0, w1, KIND_EQ))
        else:
            repl = list(decision.repl)
            W.extend(repl)
            w1 = len(W)
            segs.append(
                Seg(
                    i1,
                    i2,
                    w0,
                    w1,
                    KIND_SAGE,
                    type=decision.type,
                    source=decision.source,
                    conf=decision.conf,
                )
            )
    return W, segs


def build_bmap(W: Sequence[str], segs: Sequence[Seg]) -> list[int | None]:
    """Map every W boundary to an original boundary, or None if ambiguous."""

    bmap: list[int | None] = [None] * (len(W) + 1)
    for seg in segs:
        for t in range(seg.w0, seg.w1 + 1):
            if seg.kind == KIND_EQ:
                bmap[t] = seg.o0 + (t - seg.w0)
            elif t == seg.w0:
                bmap[t] = seg.o0
            elif t == seg.w1:
                bmap[t] = seg.o1
    for seg in segs:
        if seg.kind == KIND_SAGE and (seg.o0 == seg.o1 or seg.w0 == seg.w1):
            bmap[seg.w0] = None
            bmap[seg.w1] = None
    return bmap


def _copy_to_o(edit: Edit, o0: int, o1: int) -> Edit:
    return Edit(
        start=o0,
        end=o1,
        repl=list(edit.repl),
        type=edit.type,
        source=edit.source,
        conf=edit.conf,
        frame=FRAME_O,
        ambiguous=edit.ambiguous,
        alts=[list(a) for a in edit.alts],
        triggers=list(edit.triggers),
    )


@dataclass
class Alignment:
    """Per-sentence W/O alignment with edit conversion helpers."""

    W: list[str]
    segs: list[Seg]
    bmap: list[int | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.bmap:
            self.bmap = build_bmap(self.W, self.segs)

    @classmethod
    def from_ops(
        cls,
        T0: Sequence[str],
        ops: Sequence[Opcode],
        decisions: Sequence[Any],
    ) -> "Alignment":
        W, segs = build_W(T0, ops, decisions)
        return cls(W=W, segs=segs, bmap=build_bmap(W, segs))

    def _seg_index_for_token(self, token_idx: int) -> int | None:
        for idx, seg in enumerate(self.segs):
            if seg.w0 <= token_idx < seg.w1:
                return idx
        return None

    def superseded_indices(self, edit_w: Edit) -> list[int]:
        if edit_w.start == edit_w.end:
            return []
        return [
            idx
            for idx, seg in enumerate(self.segs)
            if seg.kind == KIND_SAGE
            and edit_w.start <= seg.w0
            and seg.w1 <= edit_w.end
        ]

    def w_edit_to_o(self, edit_w: Edit) -> Edit | None:
        """Convert one W-frame edit to O frame, or return None if unsafe."""

        if edit_w.start < 0 or edit_w.end > len(self.W) or edit_w.start > edit_w.end:
            return None
        if edit_w.start == edit_w.end:
            o = self.bmap[edit_w.start]
            if o is None:
                return None
            return _copy_to_o(edit_w, o, o)
        for t in range(edit_w.start, edit_w.end):
            seg_idx = self._seg_index_for_token(t)
            if seg_idx is None:
                return None
            seg = self.segs[seg_idx]
            if seg.kind == KIND_SAGE:
                if not (edit_w.start <= seg.w0 and seg.w1 <= edit_w.end):
                    return None
        o0 = self.bmap[edit_w.start]
        o1 = self.bmap[edit_w.end]
        if o0 is None or o1 is None:
            return None
        return _copy_to_o(edit_w, o0, o1)

    def sage_edit(self, seg_idx: int) -> Edit:
        seg = self.segs[seg_idx]
        return Edit(
            start=seg.o0,
            end=seg.o1,
            repl=list(self.W[seg.w0:seg.w1]),
            type=seg.type,
            source=seg.source,
            conf=seg.conf,
            frame=FRAME_O,
        )

    def final_edits(self, w_edits: Sequence[Edit]) -> list[Edit]:
        """Convert W edits, supersede covered SAGE segs, add remaining SAGE edits."""

        converted: list[Edit] = []
        superseded: set[int] = set()
        for edit_w in w_edits:
            edit_o = self.w_edit_to_o(edit_w)
            if edit_o is None:
                logger.debug("W edit dropped by alignment: %s", edit_w)
                continue
            converted.append(edit_o)
            if edit_w.start != edit_w.end:
                superseded.update(self.superseded_indices(edit_w))
        sage_edits = [
            self.sage_edit(idx)
            for idx, seg in enumerate(self.segs)
            if seg.kind == KIND_SAGE and idx not in superseded
        ]
        return validate_edits(converted + sage_edits)


def w_edit_to_o(edit_w: Edit, alignment: Alignment) -> Edit | None:
    """Module-level convenience wrapper for ``Alignment.w_edit_to_o``."""

    return alignment.w_edit_to_o(edit_w)


def final_edits(alignment: Alignment, w_edits: Sequence[Edit]) -> list[Edit]:
    """Module-level convenience wrapper for ``Alignment.final_edits``."""

    return alignment.final_edits(w_edits)


def _ranges_conflict(a: Edit, b: Edit) -> bool:
    if a.start == a.end and b.start == b.end:
        return a.start == b.start
    if a.start == a.end:
        return b.start < a.start < b.end
    if b.start == b.end:
        return a.start < b.start < a.end
    return a.start < b.end and b.start < a.end


def validate_edits(edits: Sequence[Edit]) -> list[Edit]:
    """Sort edits and drop any overlapping violator, logging both edits."""

    ordered = sorted(edits, key=lambda e: (e.start, e.end))
    kept: list[Edit] = []
    for candidate in ordered:
        conflict = next((k for k in kept if _ranges_conflict(k, candidate)), None)
        if conflict is not None:
            logger.warning(
                "dropping overlapping edit %s (conflicts with %s)",
                candidate,
                conflict,
            )
            continue
        kept.append(candidate)
    return kept
