"""Rule registry and @register decorator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from grammophone.modules.context import SentenceCtx
from grammophone.types import Edit


@dataclass
class RuleSpec:
    slug: str
    func: Callable[[SentenceCtx], list[Edit]]
    needs: tuple[str, ...] = ()
    kind: str = "det"
    default_on: bool = True


_REGISTRY: dict[str, RuleSpec] = {}


def register(
    slug: str,
    needs: tuple[str, ...] = (),
    kind: str = "det",
    default_on: bool = True,
) -> Callable[[Callable[[SentenceCtx], list[Edit]]], Callable[[SentenceCtx], list[Edit]]]:
    """Register a rule under its M2 type slug."""

    def decorator(
        func: Callable[[SentenceCtx], list[Edit]]
    ) -> Callable[[SentenceCtx], list[Edit]]:
        _REGISTRY[slug] = RuleSpec(
            slug=slug,
            func=func,
            needs=tuple(needs),
            kind=kind,
            default_on=default_on,
        )
        return func

    return decorator


def get_registry() -> dict[str, RuleSpec]:
    return dict(_REGISTRY)


def get_rule(slug: str) -> RuleSpec | None:
    return _REGISTRY.get(slug)
