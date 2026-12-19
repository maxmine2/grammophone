"""Sentence contexts: W tokens, protected indices, pymorphy cache, Stanza parse."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from grammophone.config import Config
from grammophone.logging_utils import get_logger
from grammophone.textproc import is_protected_token
from grammophone.types import Sentence

logger = get_logger(__name__)

STANZA_PROCESSORS = "tokenize,pos,lemma,depparse"

_STANZA_PIPELINE: Any = None
_STANZA_LOAD_FAILED = False
_MORPH_SINGLETON: Any = None


def get_morph() -> Any:
    """Lazily create the shared pymorphy3 analyzer."""

    global _MORPH_SINGLETON
    if _MORPH_SINGLETON is None:
        from pymorphy3 import MorphAnalyzer

        _MORPH_SINGLETON = MorphAnalyzer()
    return _MORPH_SINGLETON


def parse_feats(raw: Any) -> dict[str, str]:
    """Normalize Stanza feats (string or dict) into a dict."""

    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    result: dict[str, str] = {}
    if not raw:
        return result
    for part in str(raw).split("|"):
        if "=" in part:
            key, value = part.split("=", 1)
            result[key] = value
    return result


@dataclass
class StanzaData:
    """Dependency parse arrays in spec form (head -1 = root, else 0-based)."""

    upos: list[str]
    lemma: list[str]
    feats: list[dict[str, str]]
    head: list[int]
    deprel: list[str]

    def children(self, i: int, deprel: str | None = None) -> list[int]:
        return [
            j
            for j, parent in enumerate(self.head)
            if parent == i and (deprel is None or self.deprel[j] == deprel)
        ]


@dataclass
class SentenceCtx:
    """Per-sentence context in the W frame."""

    sentence_idx: int
    tokens: list[str]
    protected: set[int]
    morph_analyzer: Any
    stanza: StanzaData | None = None
    _morph_cache: dict[int, list[Any]] = field(default_factory=dict)

    def morph(self, i: int) -> list[Any]:
        if i not in self._morph_cache:
            self._morph_cache[i] = self.morph_analyzer.parse(
                self.tokens[i].lower()
            )
        return self._morph_cache[i]

    def reparse(self, tokens: Sequence[str]) -> StanzaData | None:
        parsed = parse_token_lists([list(tokens)])
        return parsed[0] if parsed else None


def _stanza_to_data(sent: Any, n_tokens: int) -> StanzaData | None:
    words = list(getattr(sent, "words", []) or [])
    if len(words) != n_tokens:
        return None
    upos: list[str] = []
    lemma: list[str] = []
    feats: list[dict[str, str]] = []
    head: list[int] = []
    deprel: list[str] = []
    for word in words:
        upos.append(str(getattr(word, "upos", "") or ""))
        lemma.append(str(getattr(word, "lemma", "") or ""))
        feats.append(parse_feats(getattr(word, "feats", None)))
        raw_head = getattr(word, "head", 0)
        try:
            h = int(raw_head)
        except (TypeError, ValueError):
            h = 0
        head.append(-1 if h == 0 else h - 1)
        deprel.append(str(getattr(word, "deprel", "") or ""))
    return StanzaData(
        upos=upos, lemma=lemma, feats=feats, head=head, deprel=deprel
    )


def _verify_doc(doc: Any, token_lists: list[list[str]]) -> list[StanzaData | None]:
    sentences = list(getattr(doc, "sentences", []) or [])
    if len(sentences) != len(token_lists):
        logger.warning(
            "STANZA verify: sentence count mismatch: doc=%s input=%s",
            len(sentences),
            len(token_lists),
        )
        return [None] * len(token_lists)
    result: list[StanzaData | None] = []
    feature_keys: set[str] = set()
    for sent, tokens in zip(sentences, token_lists):
        data = _stanza_to_data(sent, len(tokens))
        if data is None:
            words = len(list(getattr(sent, "words", []) or []))
            logger.warning(
                "STANZA verify: word count mismatch: words=%s tokens=%s",
                words,
                len(tokens),
            )
        else:
            for feats in data.feats:
                feature_keys.update(feats.keys())
        result.append(data)
    logger.info(
        "STANZA verify: sentences=%s feature_keys=%s",
        len(sentences),
        sorted(feature_keys),
    )
    return result


def get_stanza_pipeline(device: str = "auto") -> Any | None:
    """Load Stanza once (downloading ru models on first use); fail soft."""

    global _STANZA_PIPELINE, _STANZA_LOAD_FAILED
    if _STANZA_PIPELINE is not None:
        return _STANZA_PIPELINE
    if _STANZA_LOAD_FAILED:
        return None
    try:
        import stanza

        use_gpu = False
        if device in {"auto", "cuda"}:
            try:
                import torch

                use_gpu = torch.cuda.is_available()
            except Exception:  # noqa: BLE001
                use_gpu = False
        try:
            stanza.download("ru", processors=STANZA_PROCESSORS, verbose=False)
        except Exception as exc:  # noqa: BLE001 - pipeline may use cached model
            logger.debug("stanza.download failed or skipped: %s", exc)
        _STANZA_PIPELINE = stanza.Pipeline(
            lang="ru",
            processors=STANZA_PROCESSORS,
            tokenize_pretokenized=True,
            use_gpu=use_gpu,
            verbose=False,
        )
        return _STANZA_PIPELINE
    except Exception as exc:  # noqa: BLE001 - fail soft
        _STANZA_LOAD_FAILED = True
        logger.warning("Stanza unavailable, stanza context disabled: %s", exc)
        return None


def parse_token_lists(
    token_lists: Sequence[Sequence[str]], device: str = "auto"
) -> list[StanzaData | None]:
    """Parse pretokenized sentences with Stanza and verify alignment."""

    inputs = [list(tokens) for tokens in token_lists]
    if not inputs:
        return []
    pipeline = get_stanza_pipeline(device)
    if pipeline is None:
        return [None] * len(inputs)
    try:
        doc = pipeline(inputs)
    except Exception as exc:  # noqa: BLE001 - fail soft
        logger.warning("Stanza parse failed, stanza context disabled: %s", exc)
        return [None] * len(inputs)
    return _verify_doc(doc, inputs)


def build_contexts(
    sentences: Sequence[Sentence],
    w_by_sentence: dict[int, list[str]],
    config: Config,
    morph: Any | None = None,
) -> dict[int, SentenceCtx]:
    """Build SentenceCtx for every sentence; Stanza batched sorted by length."""

    if not sentences:
        return {}
    morph = morph or get_morph()
    token_lists = [
        list(w_by_sentence.get(s.idx, s.o_tokens)) for s in sentences
    ]
    stanza_by_idx: dict[int, StanzaData | None] = {
        s.idx: None for s in sentences
    }
    order = sorted(range(len(sentences)), key=lambda i: len(token_lists[i]))
    batch_size = max(1, config.batch_size)
    for start in range(0, len(order), batch_size):
        batch_indices = order[start:start + batch_size]
        batch_tokens = [token_lists[i] for i in batch_indices]
        parsed = parse_token_lists(batch_tokens, config.device)
        for pos, data in zip(batch_indices, parsed):
            stanza_by_idx[sentences[pos].idx] = data
    contexts: dict[int, SentenceCtx] = {}
    for sent, tokens in zip(sentences, token_lists):
        protected = {
            i for i, tok in enumerate(tokens) if is_protected_token(tok)
        }
        contexts[sent.idx] = SentenceCtx(
            sentence_idx=sent.idx,
            tokens=tokens,
            protected=protected,
            morph_analyzer=morph,
            stanza=stanza_by_idx.get(sent.idx),
        )
    return contexts
