"""Built-in rule modules; importing this package registers all rules."""

from grammophone.modules.rules import agreement, caps, government, nn, pairs, tsya

__all__ = ["agreement", "caps", "government", "nn", "pairs", "tsya"]
