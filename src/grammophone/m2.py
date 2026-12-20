"""M2 format reading/writing and plain-text rendering."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from grammophone.types import FRAME_O, Edit, Sentence

NO_SPACE_BEFORE = {",", ".", "!", "?", ";", ":", "…"}
OPEN_BRACKETS = {"(", "«", "„", "“", '"'}
CLOSE_BRACKETS = {")", "»", "”"}

REQUIRED = "REQUIRED"
NONE_COMMENT = "-NONE-"
NOOP_LINE = "A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0"


@dataclass
class M2Sentence:
    """One sentence parsed from an M2 file."""

    idx: int
    tokens: list[str]
    edits: list[Edit] = field(default_factory=list)


def format_edit_line(edit: Edit) -> str:
    """Format one non-noop M2 edit line."""

    repl = " ".join(edit.repl)
    return (
        f"A {edit.start} {edit.end}|||{edit.type}|||{repl}"
        f"|||{REQUIRED}|||{NONE_COMMENT}|||0"
    )


def format_sentence_m2(
    sentence: Sentence,
    edits: list[Edit],
    noop_style: str = "line",
) -> str:
    """Render one sentence and its edits as an M2 block without trailing blank."""

    if noop_style not in {"line", "none"}:
        raise ValueError(f"unknown noop_style: {noop_style!r}")
    lines = ["S " + " ".join(sentence.o_tokens)]
    ordered = sorted(edits, key=lambda e: (e.start, e.end))
    if ordered:
        lines.extend(format_edit_line(edit) for edit in ordered)
    elif noop_style == "line":
        lines.append(NOOP_LINE)
    return "\n".join(lines)


def format_m2(
    sentences: list[Sentence],
    edits_by_sentence: dict[int, list[Edit]],
    noop_style: str = "line",
) -> str:
    """Render the whole document as M2 with a blank line after each sentence."""

    blocks = [
        format_sentence_m2(sent, edits_by_sentence.get(sent.idx, []), noop_style)
        for sent in sentences
    ]
    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n\n"


def write_m2(
    path: str | Path,
    sentences: list[Sentence],
    edits_by_sentence: dict[int, list[Edit]],
    noop_style: str = "line",
) -> None:
    Path(path).write_text(
        format_m2(sentences, edits_by_sentence, noop_style),
        encoding="utf-8",
    )


def _parse_edit_line(line: str) -> Edit | None:
    parts = line.split("|||")
    if len(parts) < 3:
        raise ValueError(f"malformed M2 edit line: {line!r}")
    head = parts[0].split()
    if len(head) != 3 or head[0] != "A":
        raise ValueError(f"malformed M2 edit head: {parts[0]!r}")
    start, end = int(head[1]), int(head[2])
    edit_type = parts[1]
    if start == -1 and end == -1:
        return None
    repl_raw = parts[2].strip()
    if repl_raw in {"", NONE_COMMENT}:
        repl: list[str] = []
    else:
        repl = repl_raw.split()
    return Edit(
        start=start,
        end=end,
        repl=repl,
        type=edit_type,
        source="m2",
        conf=1.0,
        frame=FRAME_O,
    )


def parse_m2(text: str) -> list[M2Sentence]:
    """Parse M2 text into sentences; noop edits are ignored."""

    result: list[M2Sentence] = []
    current: M2Sentence | None = None
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip("\r\n")
        if not line.strip():
            continue
        if line.startswith("S "):
            tokens = line[2:].split()
            current = M2Sentence(idx=len(result), tokens=tokens, edits=[])
            result.append(current)
            continue
        if line.startswith("A "):
            if current is None:
                raise ValueError(f"M2 edit before sentence on line {line_no}")
            try:
                edit = _parse_edit_line(line)
            except ValueError as exc:
                raise ValueError(f"line {line_no}: {exc}") from exc
            if edit is not None:
                current.edits.append(edit)
            continue
        raise ValueError(f"unexpected M2 line {line_no}: {line!r}")
    return result


def read_m2(path: str | Path) -> list[M2Sentence]:
    """Read and parse an M2 file."""

    return parse_m2(Path(path).read_text(encoding="utf-8", errors="replace"))


def apply_edits(tokens: list[str], edits: list[Edit]) -> list[str]:
    """Apply non-overlapping token edits to a token list."""

    out: list[str] = []
    pos = 0
    for edit in sorted(edits, key=lambda e: (e.start, e.end)):
        if edit.start < pos:
            continue
        out.extend(tokens[pos:edit.start])
        out.extend(edit.repl)
        pos = edit.end
    out.extend(tokens[pos:])
    return out


def detokenize(tokens: list[str]) -> str:
    """Join tokens into text without spaces before punctuation/open brackets."""

    out: list[str] = []
    prev = ""
    for token in tokens:
        if not out:
            out.append(token)
        elif (
            token in NO_SPACE_BEFORE
            or token in CLOSE_BRACKETS
            or prev in OPEN_BRACKETS
        ):
            out.append(token)
        else:
            out.append(" " + token)
        prev = token
    return "".join(out)


def format_text(
    sentences: list[Sentence],
    edits_by_sentence: dict[int, list[Edit]],
) -> str:
    """Apply edits per sentence and render detokenized plain text."""

    lines = []
    for sent in sentences:
        tokens = apply_edits(sent.o_tokens, edits_by_sentence.get(sent.idx, []))
        lines.append(detokenize(tokens))
    return "\n".join(lines) + ("\n" if lines else "")


def text_output_path(m2_path: str | Path) -> Path:
    path = Path(m2_path)
    return path.with_suffix(".txt") if path.suffix else path.with_name(path.name + ".txt")


def write_debug_json(
    path: str | Path,
    sentences: list[Sentence],
    edits_by_sentence: dict[int, list[Edit]],
    candidates: list[dict[str, object]] | None = None,
    version: str = "",
    llm_cost_usd: float = 0.0,
) -> None:
    """Write debug JSON; failures are logged and skipped."""

    from grammophone.logging_utils import get_logger

    payload = {
        "version": version,
        "llm_cost_usd": llm_cost_usd,
        "sentences": [
            {
                "idx": s.idx,
                "text": s.text,
                "o_tokens": s.o_tokens,
                "protected_o": sorted(s.protected_o),
            }
            for s in sentences
        ],
        "edits": {
            str(idx): [
                {
                    "start": e.start,
                    "end": e.end,
                    "repl": e.repl,
                    "type": e.type,
                    "source": e.source,
                    "conf": e.conf,
                    "frame": e.frame,
                    "ambiguous": e.ambiguous,
                }
                for e in edits
            ]
            for idx, edits in edits_by_sentence.items()
        },
        "candidates": candidates or [],
    }
    try:
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        get_logger(__name__).warning(
            "debug-json not written (%s): %s", path, exc
        )


def write_outputs(
    output_path: str | Path,
    sentences: list[Sentence],
    edits_by_sentence: dict[int, list[Edit]],
    output_format: str,
    noop_style: str = "line",
) -> list[str]:
    """Write M2 and/or plain-text outputs and return written paths."""

    output = Path(output_path)
    written: list[str] = []
    if output_format in {"m2", "both"}:
        output.write_text(
            format_m2(sentences, edits_by_sentence, noop_style),
            encoding="utf-8",
        )
        written.append(str(output))
    if output_format in {"text", "both"}:
        text_path = (
            output if output_format == "text" else text_output_path(output)
        )
        text_path.write_text(
            format_text(sentences, edits_by_sentence),
            encoding="utf-8",
        )
        written.append(str(text_path))
    return written
