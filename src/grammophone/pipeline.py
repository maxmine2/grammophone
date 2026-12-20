"""Document pipeline: preprocess, spelling, punct, merge, alignment, output."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from grammophone import __version__
from grammophone.align import Alignment, KIND_EQ, Seg
from grammophone.config import Config
from grammophone.logging_utils import get_logger
from grammophone.m2 import write_debug_json, write_outputs
from grammophone.merge import merge_sentence
from grammophone.session import PipelineSession
from grammophone.textproc import (
    edit_touches_protected,
    is_noise_edit,
    preprocess,
    read_text,
)
from grammophone.types import Edit, Sentence, Span

logger = get_logger(__name__)


@dataclass
class PipelineResult:
    sentences: list[Sentence] = field(default_factory=list)
    edits_by_sentence: dict[int, list[Edit]] = field(default_factory=dict)
    w_by_sentence: dict[int, list[str]] = field(default_factory=dict)
    segs_by_sentence: dict[int, list[Seg]] = field(default_factory=dict)
    spans: list[Span] = field(default_factory=list)
    output_paths: list[str] = field(default_factory=list)
    llm_cost_usd: float = 0.0

    @property
    def n_edits(self) -> int:
        return sum(len(v) for v in self.edits_by_sentence.values())


def _identity_alignment(sent: Sentence) -> tuple[list[str], list[Seg], Alignment]:
    w_tokens = list(sent.o_tokens)
    segs = [Seg(0, len(w_tokens), 0, len(w_tokens), KIND_EQ)]
    return w_tokens, segs, Alignment(W=w_tokens, segs=segs)


def _spelling_candidates(result: Any) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    for op, decision in zip(result.ops, result.decisions):
        tag, i1, i2, _j1, _j2 = op[:5]
        if tag == "equal":
            continue
        if decision.action == "accept":
            status = "accepted"
        elif decision.action == "arbitrate":
            status = "arbitrated-no"
        else:
            status = "rejected"
        candidates.append(
            {
                "sent_idx": result.sentence_idx,
                "start": i1,
                "end": i2,
                "repl": list(decision.repl),
                "source": decision.source,
                "slug": decision.type,
                "type": decision.type,
                "conf": decision.conf,
                "status": status,
                "reason": decision.reason,
            }
        )
    return candidates


def _run_spelling_stage(
    sentences: list[Sentence],
    config: Config,
    release_models: bool = True,
) -> tuple[
    dict[int, Alignment],
    dict[int, list[str]],
    dict[int, list[Seg]],
    list[Span],
    list[dict[str, object]],
]:
    alignments: dict[int, Alignment] = {}
    w_by_sentence: dict[int, list[str]] = {}
    segs_by_sentence: dict[int, list[Seg]] = {}
    for sent in sentences:
        w_tokens, segs, alignment = _identity_alignment(sent)
        w_by_sentence[sent.idx] = w_tokens
        segs_by_sentence[sent.idx] = segs
        alignments[sent.idx] = alignment
    spans: list[Span] = []
    candidates: list[dict[str, object]] = []
    if not config.module_enabled("spelling") or not sentences:
        return alignments, w_by_sentence, segs_by_sentence, spans, candidates
    try:
        from grammophone.modules import spelling as spelling_mod
    except Exception as exc:  # noqa: BLE001 - fail soft
        logger.warning("spelling module import failed, skipped: %s", exc)
        return alignments, w_by_sentence, segs_by_sentence, spans, candidates
    results = None
    try:
        results = spelling_mod.correct_sentences(sentences, config)
    except Exception as exc:  # noqa: BLE001 - fail soft
        logger.warning("spelling module skipped: %s", exc)
    finally:
        if release_models:
            try:
                spelling_mod.release_model()
            except Exception:  # noqa: BLE001
                pass
    if not results:
        return alignments, w_by_sentence, segs_by_sentence, spans, candidates
    for result in results:
        idx = result.sentence_idx
        w_by_sentence[idx] = list(result.w_tokens)
        segs_by_sentence[idx] = list(result.segs)
        alignments[idx] = result.alignment
        spans.extend(result.spans)
        candidates.extend(_spelling_candidates(result))
    return alignments, w_by_sentence, segs_by_sentence, spans, candidates


def _is_disabled(edit: Edit, config: Config) -> bool:
    disabled = set(config.disabled)
    return edit.type in disabled or edit.source in disabled


def _edit_key(idx: int, start: int, end: int, repl: object, slug: str) -> tuple:
    return (idx, int(start), int(end), tuple(str(x) for x in (repl or [])), slug)


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path,
    config: Config,
    session: PipelineSession | None = None,
) -> PipelineResult:
    """Run preprocessing, spelling, punct, merge, W->O conversion and output."""

    release_models = session is None
    text = read_text(input_path)
    sentences = preprocess(text)
    (
        alignments,
        w_by_sentence,
        segs_by_sentence,
        spans,
        spelling_candidates,
    ) = _run_spelling_stage(
        sentences, config, release_models=release_models
    )

    rule_edits: dict[int, list[Edit]] = {s.idx: [] for s in sentences}
    rule_spans: list[Span] = []
    try:
        from grammophone.modules import rules_stage

        rule_result = rules_stage.run_rules_stage(
            sentences, w_by_sentence, config
        )
        rule_edits = rule_result.edits_by_sentence
        rule_spans = rule_result.spans
    except Exception as exc:  # noqa: BLE001 - fail soft
        logger.warning("rules stage skipped: %s", exc)

    punct_candidates: list[dict[str, object]] = []
    punct_edits: dict[int, list[Edit]] = {s.idx: [] for s in sentences}
    if config.module_enabled("punct") and sentences:
        try:
            from grammophone.modules import punct as punct_mod

            if session is None:
                punct_result = punct_mod.run_punct_stage(
                    sentences, w_by_sentence, config
                )
            else:
                punct_result = punct_mod.run_punct_stage(
                    sentences,
                    w_by_sentence,
                    config,
                    model=session.get_punct_model(config),
                    release=False,
                )
            punct_candidates = list(punct_result.candidates)
            for sent in sentences:
                punct_edits[sent.idx] = [
                    edit
                    for edit in punct_result.edits_by_sentence.get(sent.idx, [])
                    if not _is_disabled(edit, config)
                ]
        except Exception as exc:  # noqa: BLE001 - fail soft
            logger.warning("punct module skipped: %s", exc)

    arb_edits: dict[int, list[Edit]] = {s.idx: [] for s in sentences}
    arb_candidates: list[dict[str, object]] = []
    llm_cost = 0.0
    ambiguous_spans = spans + rule_spans
    if ambiguous_spans:
        try:
            from grammophone.llm import arbiter

            manager = None
            budget = None
            if session is not None:
                manager, budget = session.get_llm(config)
            arb = arbiter.arbitrate_spans(
                sentences,
                w_by_sentence,
                ambiguous_spans,
                config,
                manager=manager,
                budget=budget,
            )
            arb_edits = arb.edits_by_sentence
            arb_candidates = arb.candidates
            llm_cost = arb.cost_usd
        except Exception as exc:  # noqa: BLE001 - fail soft
            logger.warning("LLM arbitration skipped: %s", exc)

    edits_by_sentence: dict[int, list[Edit]] = {s.idx: [] for s in sentences}
    kept_keys: set[tuple] = set()
    for sent in sentences:
        idx = sent.idx
        w_candidates = (
            punct_edits.get(idx, [])
            + rule_edits.get(idx, [])
            + arb_edits.get(idx, [])
        )
        merged_w = merge_sentence(w_candidates, config)
        for edit in merged_w:
            kept_keys.add(_edit_key(idx, edit.start, edit.end, edit.repl, edit.type))
        final_raw = alignments[idx].final_edits(merged_w)
        clean: list[Edit] = []
        for edit in final_raw:
            if _is_disabled(edit, config):
                continue
            if edit_touches_protected(edit, sent.protected_o, len(sent.o_tokens)):
                logger.debug("edit dropped, touches protected token: %s", edit)
                continue
            if is_noise_edit(sent.o_tokens, edit.start, edit.end, edit.repl):
                old = sent.o_tokens[edit.start:edit.end]
                allow_case = (
                    edit.type.startswith("caps.")
                    or edit.type == "upper_lower"
                ) and len(old) == len(edit.repl) and all(
                    a.lower() == b.lower()
                    for a, b in zip(old, edit.repl)
                )
                if not allow_case:
                    logger.debug("edit dropped as norm noise: %s", edit)
                    continue
            clean.append(edit)
        edits_by_sentence[idx] = clean

    debug_candidates: list[dict[str, object]] = [
        c
        for c in spelling_candidates
        if c.get("status") not in {"accepted", "arbitrated-no"}
    ]
    debug_candidates.extend(arb_candidates)
    for candidate in punct_candidates:
        item = dict(candidate)
        if item.get("status") == "accepted":
            key = _edit_key(
                int(item["sent_idx"]), int(item["start"]), int(item["end"]),
                item.get("repl", []), str(item.get("slug", item.get("type", ""))),
            )
            if key in kept_keys:
                continue
            item["status"], item["reason"] = "rejected", "merge-conflict-or-disabled"
        debug_candidates.append(item)
    for sent in sentences:
        idx = sent.idx
        for edit in edits_by_sentence[idx]:
            is_arbitrated = bool(edit.ambiguous)
            debug_candidates.append({
                "sent_idx": idx, "start": edit.start, "end": edit.end,
                "repl": list(edit.repl), "source": edit.source,
                "slug": edit.type, "type": edit.type, "conf": edit.conf,
                "status": "arbitrated-yes" if is_arbitrated else "accepted",
                "reason": "llm" if is_arbitrated else "",
            })

    written = write_outputs(
        output_path,
        sentences,
        edits_by_sentence,
        config.output_format,
        config.noop_style,
    )
    if config.debug_json:
        write_debug_json(
            config.debug_json,
            sentences,
            edits_by_sentence,
            debug_candidates,
            version=__version__,
            llm_cost_usd=llm_cost,
        )

    return PipelineResult(
        sentences=sentences,
        edits_by_sentence=edits_by_sentence,
        w_by_sentence=w_by_sentence,
        segs_by_sentence=segs_by_sentence,
        spans=spans + rule_spans,
        output_paths=written,
        llm_cost_usd=llm_cost,
    )
