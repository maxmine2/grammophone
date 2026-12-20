"""XLM-RoBERTa punctuation model wrapper (predict interface)."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from grammophone.logging_utils import get_logger
from grammophone.textproc import is_word_token

logger = get_logger(__name__)


def _first_subtoken_positions(
    tokenizer: Any, tokens: list[str], max_subwords: int
) -> tuple[list[int], list[int], list[int | None]]:
    """Tokenize one token list; map each input token to its first subtoken.

    Matches the training protocol: ``is_split_into_words=True`` with the
    XLM-RoBERTa fast tokenizer, special tokens included, and labels read from
    the first subtoken of each word token. Sentences longer than the limit
    abstain (all ``None`` positions), as training excluded overlength inputs.
    """

    if not tokens:
        return [], [], []
    encoding = tokenizer(
        [list(tokens)],
        is_split_into_words=True,
        truncation=False,
        padding=False,
        return_attention_mask=True,
        add_special_tokens=True,
    )
    input_ids = [int(token_id) for token_id in encoding["input_ids"][0]]
    attention_mask = [
        int(flag) for flag in encoding["attention_mask"][0]
    ]
    positions: list[int | None] = [None] * len(tokens)
    if len(input_ids) > max_subwords:
        return input_ids, attention_mask, positions
    word_ids = encoding.word_ids(0)
    for subtoken_pos, token_index in enumerate(word_ids):
        if token_index is None or not 0 <= token_index < len(tokens):
            continue
        if positions[token_index] is None:
            positions[token_index] = subtoken_pos
    return input_ids, attention_mask, positions


def _build_model_inputs(
    tokenizer: Any, words: list[str], max_subwords: int
) -> dict[str, Any]:
    """Build one tokenized model input and first-subtoken positions per word."""

    input_ids, attention_mask, positions = _first_subtoken_positions(
        tokenizer, list(words), max_subwords
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "word_positions": positions,
    }


class PunctModel:
    """Punctuation-after-word classifier with the required predict() interface."""

    def __init__(
        self,
        weights_dir: str | Path,
        device: str = "auto",
        batch_size: int = 32,
        max_subwords: int = 384,
    ) -> None:
        self.weights_dir = Path(weights_dir)
        self.device = device
        self.batch_size = max(1, batch_size)
        self.max_subwords = max(8, max_subwords)
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._labels: list[str] = []

    def _load_labels(self) -> list[str]:
        labels_path = self.weights_dir / "labels.json"
        if labels_path.is_file():
            raw_labels = json.loads(labels_path.read_text(encoding="utf-8"))
        else:
            config = json.loads(
                (self.weights_dir / "config.json").read_text(encoding="utf-8")
            )
            raw_labels = config.get("id2label") or config.get("label2id") or {}
            if isinstance(raw_labels, dict) and raw_labels:
                if "id2label" in config:
                    raw_labels = config["id2label"]
                else:
                    raw_labels = {
                        str(index): label
                        for label, index in raw_labels.items()
                    }
        if isinstance(raw_labels, dict):
            return [
                str(raw_labels[k])
                for k in sorted(raw_labels, key=lambda x: int(x))
            ]
        return [str(x) for x in raw_labels]

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self._labels = self._load_labels()
        self._device = (
            "cuda"
            if self.device in {"auto", "cuda"} and torch.cuda.is_available()
            else "cpu"
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(self.weights_dir), local_files_only=True
        )
        model = AutoModelForTokenClassification.from_pretrained(
            str(self.weights_dir), local_files_only=True
        )
        if self._device == "cuda":
            model = model.half()
        model.to(self._device)
        model.eval()
        self._tokenizer = tokenizer
        self._model = model
        logger.info(
            "Punct model loaded: labels=%s device=%s fp16=%s",
            self._labels,
            self._device,
            self._device == "cuda",
        )

    def _label_at(
        self, probabilities: Any, position: int | None
    ) -> tuple[str, float]:
        if position is None:
            return ("O", 0.0)
        row = probabilities[position]
        best = int(row.argmax().item())
        label = self._labels[best] if best < len(self._labels) else "O"
        return (label, float(row[best].item()))

    def _predict_sequence(
        self, tokens: list[str], target_indices: list[int]
    ) -> list[tuple[str, float]]:
        import torch

        if not target_indices:
            return []
        encoded = _build_model_inputs(self._tokenizer, tokens, self.max_subwords)
        positions = encoded["word_positions"]
        if any(positions[index] is None for index in target_indices):
            return [("O", 0.0)] * len(target_indices)
        input_ids = torch.tensor(
            [encoded["input_ids"]], device=self._device
        )
        attention_mask = torch.tensor(
            [encoded["attention_mask"]], device=self._device
        )
        with torch.no_grad():
            logits = self._model(
                input_ids=input_ids, attention_mask=attention_mask
            ).logits[0]
            probabilities = torch.softmax(logits.float(), dim=-1)
        return [
            self._label_at(probabilities, positions[index])
            for index in target_indices
        ]

    def predict(self, words: list[list[str]]) -> list[list[tuple[str, float]]]:
        if not words:
            return []
        self._load()
        predictions: list[list[tuple[str, float]]] = []
        for start in range(0, len(words), self.batch_size):
            batch = words[start:start + self.batch_size]
            for sentence_words in batch:
                predictions.append(
                    self._predict_sequence(
                        list(sentence_words), list(range(len(sentence_words)))
                    )
                )
        return predictions

    def predict_tokens(
        self, token_lists: list[list[str]]
    ) -> list[list[tuple[str, float]]]:
        """Predict per word token using full token context (punctuation included)."""

        if not token_lists:
            return []
        self._load()
        predictions: list[list[tuple[str, float]]] = []
        for start in range(0, len(token_lists), self.batch_size):
            batch = token_lists[start:start + self.batch_size]
            for sentence_tokens in batch:
                target_indices = [
                    index
                    for index, token in enumerate(sentence_tokens)
                    if is_word_token(token)
                ]
                predictions.append(
                    self._predict_sequence(
                        list(sentence_tokens), target_indices
                    )
                )
        return predictions

    def release(self) -> None:
        self._tokenizer = None
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
