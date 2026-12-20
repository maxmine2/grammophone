"""Reusable model and LLM resources shared across pipeline runs."""

from __future__ import annotations

from typing import Any

from grammophone.config import Config
from grammophone.logging_utils import get_logger

logger = get_logger(__name__)


class PipelineSession:
    """Keep SAGE, punct and LLM state loaded across a batch of files."""

    def __init__(self) -> None:
        self.punct_model: Any = None
        self._punct_resolved = False
        self.llm_manager: Any = None
        self.budget: Any = None
        self._llm_resolved = False
        self._closed = False

    def get_punct_model(self, config: Config) -> Any:
        if not self._punct_resolved:
            try:
                from grammophone.modules import punct as punct_mod

                self.punct_model = punct_mod.get_model(config)
            except Exception as exc:  # noqa: BLE001 - fail soft
                logger.warning("punct model unavailable: %s", exc)
                self.punct_model = None
            self._punct_resolved = True
        return self.punct_model

    def get_llm(self, config: Config) -> tuple[Any, Any]:
        if not self._llm_resolved:
            from grammophone.budget import Budget
            from grammophone.llm import arbiter

            self.llm_manager = arbiter.build_manager(config.llm_backend)
            self.budget = Budget(config.budget_usd)
            self._llm_resolved = True
        return self.llm_manager, self.budget

    def close(self) -> None:
        """Release models loaded during the session."""

        if self._closed:
            return
        self._closed = True
        if self.punct_model is not None:
            try:
                if hasattr(self.punct_model, "release"):
                    self.punct_model.release()
            except Exception as exc:  # noqa: BLE001
                logger.debug("punct model release failed: %s", exc)
        self.punct_model = None
        try:
            from grammophone.modules import spelling as spelling_mod

            spelling_mod.release_model()
        except Exception as exc:  # noqa: BLE001
            logger.debug("SAGE release failed: %s", exc)

    def __enter__(self) -> "PipelineSession":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
