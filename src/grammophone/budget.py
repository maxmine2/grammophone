"""LLM price estimation and USD budget tracking."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable

DEFAULT_PRICE_IN_PER_M = 0.10
DEFAULT_PRICE_OUT_PER_M = 0.0


def price_for(backend_name: str) -> tuple[float, float]:
    """Per-million token prices in USD, overridable via env."""

    key = backend_name.upper()
    in_env = os.environ.get(f"GRAMMOPHONE_PRICE_IN_{key}")
    out_env = os.environ.get(f"GRAMMOPHONE_PRICE_OUT_{key}")
    price_in = DEFAULT_PRICE_IN_PER_M
    price_out = DEFAULT_PRICE_OUT_PER_M
    if in_env:
        try:
            price_in = float(in_env)
        except ValueError:
            pass
    if out_env:
        try:
            price_out = float(out_env)
        except ValueError:
            pass
    return price_in, price_out


class Budget:
    """Tracks estimated LLM spend against a hard USD cap."""

    def __init__(
        self,
        cap_usd: float = 0.05,
        prices: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self.cap_usd = max(0.0, float(cap_usd))
        self.spent_usd = 0.0
        self.prices = dict(prices or {})

    def price(self, backend_name: str) -> tuple[float, float]:
        if backend_name in self.prices:
            return self.prices[backend_name]
        return price_for(backend_name)

    def estimate_tokens(self, texts: Iterable[str]) -> int:
        """Conservative input-token estimate (~2 chars per token)."""

        chars = sum(len(str(text)) for text in texts)
        return max(1, math.ceil(chars / 2))

    def estimate_cost(self, backend_name: str, input_tokens: int) -> float:
        price_in, _ = self.price(backend_name)
        return input_tokens / 1_000_000.0 * price_in

    @property
    def remaining(self) -> float:
        return max(0.0, self.cap_usd - self.spent_usd)

    def can_afford(self, backend_name: str, input_tokens: int) -> bool:
        return self.estimate_cost(backend_name, input_tokens) <= (
            self.remaining + 1e-12
        )

    def charge(
        self, backend_name: str, input_tokens: int, output_tokens: int = 0
    ) -> float:
        price_in, price_out = self.price(backend_name)
        cost = (
            input_tokens / 1_000_000.0 * price_in
            + output_tokens / 1_000_000.0 * price_out
        )
        if self.spent_usd + cost > self.cap_usd:
            cost = max(0.0, self.cap_usd - self.spent_usd)
        self.spent_usd += cost
        return cost
