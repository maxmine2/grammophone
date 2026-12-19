"""SAGE model loading, automatic download and batched correction backend."""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Any

from grammophone.logging_utils import get_logger

logger = get_logger(__name__)

SAGE_V110_MODEL = "ai-forever/sage-v1.1.0"
SAGE_V110_TOKENIZER = "ai-forever/FRED-T5-1.7B"
DEFAULT_SAGE_MODEL = os.environ.get("GRAMMOPHONE_SAGE_MODEL", SAGE_V110_MODEL)

_MODEL_FILES = ["config.json", "generation_config.json", "model.safetensors"]
_TOKENIZER_FILES = [
    "added_tokens.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]
_MODEL_STATE: dict[str, Any] = {}


def tokenizer_repo_for(model_name: str) -> str:
    """Return the tokenizer repository matching a SAGE model."""

    env = os.environ.get("GRAMMOPHONE_SAGE_TOKENIZER")
    if env:
        return env
    if model_name == SAGE_V110_MODEL:
        return SAGE_V110_TOKENIZER
    return model_name


def cache_dir_arg() -> str | None:
    """Resolve an optional explicit HF cache directory.

    Prefers GRAMMOPHONE_HF_CACHE; otherwise uses a repo-local
    ``.cache/huggingface`` when present (useful when the system drive is
    small). Otherwise returns None so Hugging Face uses its normal cache.
    """

    env = os.environ.get("GRAMMOPHONE_HF_CACHE")
    if env:
        return env
    repo_cache = Path(__file__).resolve().parents[3] / ".cache" / "huggingface"
    if repo_cache.exists():
        return str(repo_cache)
    return None


def download_sage(
    model_name: str | None = None,
    cache_dir: str | None = None,
) -> dict[str, Any]:
    """Download the SAGE model and tokenizer files into the HF cache.

    Only the safetensors weights and tokenizer files are fetched (not the
    duplicate pytorch_model.bin). Returns paths and basic timing info.
    """

    from huggingface_hub import snapshot_download

    model_name = model_name or DEFAULT_SAGE_MODEL
    tokenizer_name = tokenizer_repo_for(model_name)
    cache_dir = cache_dir or cache_dir_arg()
    started = time.time()
    model_path = snapshot_download(
        model_name,
        allow_patterns=_MODEL_FILES,
        cache_dir=cache_dir,
    )
    tokenizer_path = snapshot_download(
        tokenizer_name,
        allow_patterns=_TOKENIZER_FILES,
        cache_dir=cache_dir,
    )
    return {
        "model": model_name,
        "tokenizer": tokenizer_name,
        "model_path": model_path,
        "tokenizer_path": tokenizer_path,
        "cache_dir": cache_dir,
        "seconds": round(time.time() - started, 2),
    }


# VERIFIED against the Hugging Face model cards:
# - ai-forever/sage-v1.1.0: T5ForConditionalGeneration, tokenizer from
#   ai-forever/FRED-T5-1.7B, input prefixed with "<LM>", generate(...,
#   use_cache=True, max_length=input_ids_len * 1.5), inference_mode.
# - sage-fredt5-*: AutoModelForSeq2SeqLM, raw sentence with no prefix.
def _get_model() -> tuple[Any, Any, str]:
    if "model" not in _MODEL_STATE:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, T5ForConditionalGeneration

        model_name = DEFAULT_SAGE_MODEL
        tokenizer_name = tokenizer_repo_for(model_name)
        is_v110 = model_name == SAGE_V110_MODEL
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cache_dir = cache_dir_arg()
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, cache_dir=cache_dir)
        if is_v110:
            model = T5ForConditionalGeneration.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                use_safetensors=True,
            )
        else:
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                cache_dir=cache_dir,
            )
        model.to(device)
        model.eval()
        _MODEL_STATE.update(
            model=model,
            tokenizer=tokenizer,
            device=device,
            model_name=model_name,
            tokenizer_name=tokenizer_name,
            lm_prefix="<LM>" if is_v110 else "",
        )
        logger.info(
            "SAGE format: model=%s tokenizer=%s prefix=%r padding=longest, "
            "truncation=False, max_length=1.5*input_len, device=%s",
            model_name,
            tokenizer_name,
            _MODEL_STATE["lm_prefix"],
            device,
        )
    return (
        _MODEL_STATE["tokenizer"],
        _MODEL_STATE["model"],
        _MODEL_STATE["device"],
    )


def sage_correct(texts: list[str]) -> list[str]:
    """Correct a batch of sentences with SAGE; fail soft to the input."""

    if not texts:
        return []
    try:
        tokenizer, model, device = _get_model()
        import torch

        prefix = _MODEL_STATE.get("lm_prefix", "")
        inputs_text = [prefix + text for text in texts]
        inputs = tokenizer(
            inputs_text,
            max_length=None,
            padding="longest",
            truncation=False,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        max_length = max(1, int(inputs["input_ids"].size(1) * 1.5))
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                use_cache=True,
                max_length=max_length,
            )
        return list(tokenizer.batch_decode(outputs, skip_special_tokens=True))
    except Exception as exc:  # noqa: BLE001 - fail soft by contract
        logger.error("SAGE unavailable or failed, skipping correction: %s", exc)
        return list(texts)


def release_model() -> None:
    """Drop the loaded SAGE model and free GPU cache."""

    if "model" not in _MODEL_STATE:
        return
    _MODEL_STATE.pop("model", None)
    _MODEL_STATE.pop("tokenizer", None)
    _MODEL_STATE.pop("device", None)
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
