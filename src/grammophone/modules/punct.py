"""Punctuation edit generation in the W frame."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from grammophone.config import Config
from grammophone.logging_utils import get_logger
from grammophone.modules.punct_model import PunctModel
from grammophone.textproc import BRACKETS, is_word_token
from grammophone.types import FRAME_W, Edit, Sentence
from grammophone.weights import ensure_weights

logger = get_logger(__name__)

PUNCT_SLUGS: dict[str, str] = {
    ",": "punct.comma",
    ".": "punct.terminal",
    "!": "punct.terminal",
    "?": "punct.terminal",
    "…": "punct.terminal",
    "—": "punct.dash",
    "–": "punct.dash",
    "-": "punct.dash",
    ":": "punct.colon",
    ";": "punct.semicolon",
}
DEFAULT_SLUG = "punct.comma"
_MODEL_UNSET = object()


def slug_for_label(label: str) -> str:
    return PUNCT_SLUGS.get(label, "punct.other")


def is_none_label(label: str) -> bool:
    return label in {"", "O", "o", "NONE", "None"}


@dataclass
class PunctResult:
    edits_by_sentence: dict[int, list[Edit]] = field(default_factory=dict)
    candidates: list[dict[str, object]] = field(default_factory=list)


def _candidate(
    sent_idx: int,
    start: int,
    end: int,
    repl: list[str],
    slug: str,
    conf: float,
    status: str,
    reason: str,
) -> dict[str, object]:
    return {
        "sent_idx": sent_idx,
        "start": start,
        "end": end,
        "repl": list(repl),
        "source": "punct",
        "slug": slug,
        "type": slug,
        "conf": conf,
        "status": status,
        "reason": reason,
    }


def generate_punct_edits(
    sentence_idx: int,
    w_tokens: Sequence[str],
    predictions: Sequence[tuple[str, float]],
    config: Config,
) -> tuple[list[Edit], list[dict[str, object]]]:
    """Generate W-frame punctuation edits for one sentence."""

    enabled = set(config.punct_labels)
    edits: list[Edit] = []
    candidates: list[dict[str, object]] = []
    if not enabled:
        return edits, candidates
    token_list = list(w_tokens)
    word_positions = [i for i, tok in enumerate(token_list) if is_word_token(tok)]
    if not word_positions:
        return edits, candidates
    if len(predictions) != len(word_positions):
        logger.warning(
            "punct predictions length mismatch for sentence %s: %s != %s",
            sentence_idx,
            len(predictions),
            len(word_positions),
        )
        return edits, candidates

    for k, (word_idx, (raw_label, prob)) in enumerate(
        zip(word_positions, predictions)
    ):
        label = str(raw_label).split("@", 1)[0]
        confidence = float(prob)
        gap_start = word_idx + 1
        next_word_idx = (
            word_positions[k + 1] if k + 1 < len(word_positions) else len(token_list)
        )
        gap = token_list[gap_start:next_word_idx]
        if any(tok in BRACKETS for tok in gap):
            continue
        is_last = k == len(word_positions) - 1
        if is_last and "." not in enabled:
            continue
        if len(gap) > 1:
            continue
        pred_none = is_none_label(label)
        if not pred_none and label not in enabled:
            continue

        if pred_none:
            if len(gap) == 1 and gap[0] in enabled:
                slug = slug_for_label(gap[0])
                if confidence >= config.t_del:
                    edits.append(
                        Edit(
                            gap_start, gap_start + 1, [], slug, "punct",
                            confidence, frame=FRAME_W,
                        )
                    )
                    candidates.append(
                        _candidate(
                            sentence_idx, gap_start, gap_start + 1, [], slug,
                            confidence, "accepted", "delete-punct",
                        )
                    )
                else:
                    candidates.append(
                        _candidate(
                            sentence_idx, gap_start, gap_start + 1, [], slug,
                            confidence, "rejected", "below-t-del",
                        )
                    )
            continue

        slug = slug_for_label(label)
        if not gap:
            if confidence >= config.t_ins:
                edits.append(
                    Edit(
                        gap_start, gap_start, [label], slug, "punct",
                        confidence, frame=FRAME_W,
                    )
                )
                candidates.append(
                    _candidate(
                        sentence_idx, gap_start, gap_start, [label], slug,
                        confidence, "accepted", "insert-punct",
                    )
                )
            else:
                candidates.append(
                    _candidate(
                        sentence_idx, gap_start, gap_start, [label], slug,
                        confidence, "rejected", "below-t-ins",
                    )
                )
        elif len(gap) == 1 and gap[0] in enabled and label != gap[0]:
            if confidence >= config.t_rep:
                edits.append(
                    Edit(
                        gap_start, gap_start + 1, [label], slug, "punct",
                        confidence, frame=FRAME_W,
                    )
                )
                candidates.append(
                    _candidate(
                        sentence_idx, gap_start, gap_start + 1, [label], slug,
                        confidence, "accepted", "replace-punct",
                    )
                )
            else:
                candidates.append(
                    _candidate(
                        sentence_idx, gap_start, gap_start + 1, [label], slug,
                        confidence, "rejected", "below-t-rep",
                    )
                )
    return edits, candidates


def get_model(config: Config) -> PunctModel | None:
    """Resolve weights and create the punct model; fail soft to None."""

    weights_dir = ensure_weights(
        weights_dir=config.weights_dir,
        weights_url=config.weights_url,
    )
    if weights_dir is None:
        return None
    try:
        return PunctModel(
            weights_dir,
            device=config.device,
            batch_size=config.batch_size,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("punct model unavailable: %s", exc)
        return None


def run_punct_stage(
    sentences: Sequence[Sentence],
    w_by_sentence: dict[int, list[str]],
    config: Config,
    model: Any = _MODEL_UNSET,
    release: bool = True,
) -> PunctResult:
    """Run punctuation prediction on W sentences and generate W-frame edits."""

    result = PunctResult(edits_by_sentence={s.idx: [] for s in sentences})
    if not config.module_enabled("punct") or not sentences:
        return result
    active: list[tuple[int, list[str], list[str]]] = []
    for sent in sentences:
        w_tokens = w_by_sentence.get(sent.idx, sent.o_tokens)
        words = [tok for tok in w_tokens if is_word_token(tok)]
        if words:
            active.append((sent.idx, list(w_tokens), words))
    if not active:
        return result
    if model is _MODEL_UNSET:
        model = get_model(config)
    if model is None:
        return result
    try:
        if hasattr(model, "predict_tokens"):
            predictions = model.predict_tokens(
                [w_tokens for _, w_tokens, _ in active]
            )
        else:
            predictions = model.predict([words for _, _, words in active])
    except Exception as exc:  # noqa: BLE001 - fail soft
        logger.warning("punct module skipped: %s", exc)
        return result
    finally:
        if release:
            try:
                if hasattr(model, "release"):
                    model.release()
            except Exception:  # noqa: BLE001
                pass
    if len(predictions) != len(active):
        logger.warning("punct model returned wrong number of sentences; skipping")
        return result
    for (sent_idx, w_tokens, _words), preds in zip(active, predictions):
        edits, candidates = generate_punct_edits(
            sent_idx, w_tokens, preds, config
        )
        result.edits_by_sentence[sent_idx] = edits
        result.candidates.extend(candidates)
    return result
