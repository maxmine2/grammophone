"""Runtime configuration for grammophone."""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_MODULES = ("spelling", "punct", "rules")
DEFAULT_PUNCT_LABELS = (",", ".", "!", "?", "…", "—", ":", ";")
DEFAULT_SOURCE_PRIORITIES = {
    "rules_det": 40,
    "punct": 30,
    "rules_arbitrated": 20,
    "sage_lexeme": 10,
}


@dataclass
class Config:
    """Pipeline configuration derived from CLI flags and environment."""

    device: str = "auto"
    llm_backend: str = "auto"
    budget_usd: float = 0.05
    modules: tuple[str, ...] = field(default=DEFAULT_MODULES)
    disabled: tuple[str, ...] = ()
    punct_labels: tuple[str, ...] = field(default=DEFAULT_PUNCT_LABELS)
    t_ins: float = 0.60
    t_del: float = 0.85
    t_rep: float = 0.85
    weights_dir: str | None = None
    weights_url: str | None = None
    debug_json: str | None = None
    verbose: bool = False
    output_format: str = "m2"
    noop_style: str = "line"
    batch_size: int = 32
    max_window_words: int = 60
    window_overlap: int = 10
    group_sentences: int = 1
    weights_sha256: str | None = None
    source_priorities: dict[str, int] = field(
        default_factory=lambda: dict(DEFAULT_SOURCE_PRIORITIES)
    )

    def module_enabled(self, name: str) -> bool:
        return name in self.modules


def parse_csv(value: str | None) -> tuple[str, ...]:
    """Parse a comma-separated CLI value into a tuple of non-empty items."""

    if not value:
        return ()
    return tuple(part.strip() for part in value.split(",") if part.strip())


def parse_punct_labels(value: str | None) -> tuple[str, ...]:
    """Parse --punct-labels, where a bare comma means the comma label."""

    if value is None:
        return DEFAULT_PUNCT_LABELS
    text = value.strip()
    if not text:
        return ()
    if text == ",":
        return (",",)
    if "," not in text:
        return (text,)
    parts = text.split(",")
    labels: list[str] = []
    for i, part in enumerate(parts):
        if part.strip():
            labels.append(part.strip())
        if i < len(parts) - 1:
            labels.append(",")
    return tuple(dict.fromkeys(labels))
