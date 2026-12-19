"""Execute context building and registered rules over W sentences."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from grammophone.config import Config
from grammophone.logging_utils import get_logger
from grammophone.textproc import edit_touches_protected
from grammophone.types import Edit, Sentence, Span

logger = get_logger(__name__)


@dataclass
class RuleStageResult:
    edits_by_sentence: dict[int, list[Edit]] = field(default_factory=dict)
    spans: list[Span] = field(default_factory=list)
    candidates: list[dict[str, object]] = field(default_factory=list)


def run_rules_stage(
    sentences: Sequence[Sentence],
    w_by_sentence: dict[int, list[str]],
    config: Config,
) -> RuleStageResult:
    """Build contexts and run enabled rules; fail soft on any stage error."""

    result = RuleStageResult(
        edits_by_sentence={sent.idx: [] for sent in sentences}
    )
    if not config.module_enabled("rules") or not sentences:
        return result
    try:
        from grammophone.modules import context as context_mod

        contexts = context_mod.build_contexts(sentences, w_by_sentence, config)
    except Exception as exc:  # noqa: BLE001 - fail soft
        logger.warning("context build failed, rules skipped: %s", exc)
        return result
    if not contexts:
        return result
    try:
        from grammophone.modules import rules as _rules  # noqa: F401
        from grammophone.modules.rules_registry import get_registry

        registry = get_registry()
    except Exception as exc:  # noqa: BLE001 - fail soft
        logger.warning("rule registry failed to load, rules skipped: %s", exc)
        return result

    disabled = set(config.disabled)
    for sent in sentences:
        ctx = contexts.get(sent.idx)
        if ctx is None:
            continue
        for slug, spec in registry.items():
            if slug in disabled or not spec.default_on:
                continue
            if "stanza" in spec.needs and ctx.stanza is None:
                continue
            try:
                produced = spec.func(ctx) or []
            except Exception as exc:  # noqa: BLE001 - fail soft per rule
                logger.warning("rule %s failed, skipped: %s", slug, exc)
                continue
            for edit in produced:
                if (
                    edit.start < 0
                    or edit.end > len(ctx.tokens)
                    or edit.start > edit.end
                ):
                    continue
                if edit_touches_protected(edit, ctx.protected, len(ctx.tokens)):
                    logger.debug(
                        "rule %s edit dropped, touches protected: %s",
                        slug,
                        edit,
                    )
                    continue
                if edit.type in disabled or edit.source in disabled:
                    continue
                if edit.ambiguous or spec.kind == "ambiguous":
                    edit.ambiguous = True
                    alts = (
                        [list(a) for a in edit.alts]
                        if edit.alts
                        else [list(edit.repl)]
                    )
                    result.spans.append(
                        Span(
                            start=edit.start,
                            end=edit.end,
                            alts=alts,
                            source=edit.source,
                            type=edit.type,
                            sentence_idx=sent.idx,
                            conf=edit.conf,
                            triggers=list(edit.triggers),
                        )
                    )
                    result.candidates.append(
                        {
                            "sent_idx": sent.idx,
                            "start": edit.start,
                            "end": edit.end,
                            "repl": list(edit.repl),
                            "source": edit.source,
                            "slug": edit.type,
                            "type": edit.type,
                            "conf": edit.conf,
                            "status": "arbitrated-no",
                            "reason": "no-llm",
                            "frame": "W",
                        }
                    )
                else:
                    result.edits_by_sentence[sent.idx].append(edit)
    return result
