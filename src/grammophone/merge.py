"""Merge W-frame candidate edits by priority and greedy conflict resolution."""

from __future__ import annotations

from collections.abc import Sequence

from grammophone.config import Config
from grammophone.logging_utils import get_logger
from grammophone.types import Edit

logger = get_logger(__name__)


def edit_priority(edit: Edit, config: Config) -> int:
    """Map an edit source to its configured priority."""

    priorities = config.source_priorities
    if edit.source == "punct":
        return int(priorities.get("punct", 30))
    if edit.source.startswith("rules:"):
        key = "rules_arbitrated" if edit.ambiguous else "rules_det"
        default = 20 if edit.ambiguous else 40
        return int(priorities.get(key, default))
    if (
        edit.type == "spell.lexeme"
        or edit.source in {"sage", "sage:lexeme"}
        or "spell.lexeme" in edit.source
    ):
        return int(priorities.get("sage_lexeme", 10))
    if edit.source in priorities:
        return int(priorities[edit.source])
    return 0


def edits_conflict(a: Edit, b: Edit) -> bool:
    """Conflict = overlapping ranges or two insertions at the same boundary."""

    if a.start == a.end and b.start == b.end:
        return a.start == b.start
    if a.start == a.end:
        return b.start < a.start < b.end
    if b.start == b.end:
        return a.start < b.start < a.end
    return a.start < b.end and b.start < a.end


def merge_sentence(edits: Sequence[Edit], config: Config) -> list[Edit]:
    """Greedily accept candidates sorted by (priority, -conf)."""

    ordered = sorted(
        edits,
        key=lambda edit: (-edit_priority(edit, config), -edit.conf),
    )
    kept: list[Edit] = []
    for candidate in ordered:
        conflict = next(
            (item for item in kept if edits_conflict(item, candidate)), None
        )
        if conflict is not None:
            logger.debug(
                "merge dropped %s in favor of %s", candidate, conflict
            )
            continue
        kept.append(candidate)
    return sorted(kept, key=lambda edit: (edit.start, edit.end))


def merge_edits(
    edits_by_sentence: dict[int, list[Edit]], config: Config
) -> dict[int, list[Edit]]:
    """Merge candidates independently for every sentence."""

    return {
        idx: merge_sentence(edits, config)
        for idx, edits in edits_by_sentence.items()
    }
