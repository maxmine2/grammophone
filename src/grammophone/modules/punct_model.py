"""XLM-RoBERTa punctuation model wrapper (predict interface)."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from grammophone.logging_utils import get_logger

logger = get_logger(__name__)


# VERIFY: replace this function with the training-time inference snippet.
# The snippet was not supplied, so word splitting/first-subtoken preprocessing
# is intentionally not guessed; paste the exact preprocessing here.
def _build_model_inputs(
    tokenizer: Any, words: list[str], max_subwords: int
) -> dict[str, Any]:
    raise RuntimeError(
        "PunctModel preprocessing is not verified: training-time inference "
        "snippet not provided; implement _build_model_inputs (word splitting, "
        "first-subtoken rule, label order)."
    )


class PunctModel:
    """Punctuation-after-word classifier with the required predict() interface."""

    def __init__(
        self,
        weights_dir: str | Path,
        device: str = "auto",
        batch_size: int = 32,
        max_subwords: int = 128,
    ) -> None:
        self.weights_dir = Path(weights_dir)
        self.device = device
        self.batch_size = max(1, batch_size)
        self.max_subwords = max(8, max_subwords)
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._labels: list[str] = []

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        labels_path = self.weights_dir / "labels.json"
        raw_labels = json.loads(labels_path.read_text(encoding="utf-8"))
        if isinstance(raw_labels, dict):
            self._labels = [
                str(raw_labels[k]) for k in sorted(raw_labels, key=lambda x: int(x))
            ]
        else:
            self._labels = [str(x) for x in raw_labels]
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

    def _predict_sentence(self, words: list[str]) -> list[tuple[str, float]]:
        import torch

        encoded = _build_model_inputs(self._tokenizer, words, self.max_subwords)
        input_ids = torch.tensor([encoded["input_ids"]], device=self._device)
        attention_mask = torch.tensor(
            [encoded["attention_mask"]], device=self._device
        )
        with torch.no_grad():
            logits = self._model(
                input_ids=input_ids, attention_mask=attention_mask
            ).logits[0]
            probs = torch.softmax(logits.float(), dim=-1)
        positions = encoded["word_positions"]
        result: list[tuple[str, float]] = []
        for pos in positions:
            row = probs[pos]
            best = int(row.argmax().item())
            label = self._labels[best] if best < len(self._labels) else "O"
            result.append((label, float(row[best].item())))
        return result

    def predict(self, words: list[list[str]]) -> list[list[tuple[str, float]]]:
        if not words:
            return []
        self._load()
        predictions: list[list[tuple[str, float]]] = []
        for start in range(0, len(words), self.batch_size):
            batch = words[start:start + self.batch_size]
            for sentence_words in batch:
                predictions.append(self._predict_sentence(sentence_words))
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
