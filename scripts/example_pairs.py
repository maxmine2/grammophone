#!/usr/bin/env python3
"""Connect example texts with matching gold M2 files.

Reads the mixed datasets in ``examples/``:

- JSON entries (clean ``original`` + corrupted ``corrected``) paired with the
  matching ``.txt`` lines -> generates ``<name>.txt`` and ``<name>.gold.m2``.
- M2 files whose ``S`` lines already contain the corrupted text -> extracts
  ``<name>.txt`` so the M2 can be used as the gold reference.
- Existing ``.txt`` + ``.gold.m2`` pairs are kept as-is.

The resulting pairs and a manifest are written under ``examples/pairs/``.
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (str(ROOT), str(ROOT / "src")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from razdel import tokenize  # noqa: E402

from grammophone.m2 import detokenize, format_m2, read_m2  # noqa: E402
from grammophone.textproc import preprocess, read_text  # noqa: E402
from grammophone.types import FRAME_O, Edit, Sentence  # noqa: E402

EXAMPLES_DIR = ROOT / "examples"
PAIRS_DIR = EXAMPLES_DIR / "pairs"
BENCHMARK_NAME = "benchmark"

JSON_PAIRS = (
    ("all_errors_1-100.json", "texts(1-100).txt", "all_errors_1-100"),
    ("error_sentences.json", "error_sentences.txt", "error_sentences"),
    ("error_sentences105.json", "error_sentences105.txt", "error_sentences105"),
)
M2_PAIRS = (
    ("text_with_errors.m2", "text_with_errors"),
    ("text_with_errors2.m2", "text_with_errors2"),
    ("text_with_errors3.m2", "text_with_errors3"),
)
EXISTING_PAIRS = (
    ("sample.txt", "sample.gold.m2", "sample"),
    ("synthetic.txt", "synthetic.gold.m2", "synthetic"),
)


@dataclass
class ExamplePair:
    name: str
    input_path: Path
    gold_path: Path
    source: str
    note: str = ""


def _norm(text: str) -> str:
    return " ".join(str(text).lower().replace("ё", "е").split())


def _load_json_entries(path: Path) -> list[dict[str, Any]]:
    """Load a JSON list, salvaging complete objects from truncated files."""

    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        return []
    except json.JSONDecodeError:
        pass
    entries: list[dict[str, Any]] = []
    i, n = 0, len(raw)
    while i < n:
        if raw[i] != "{":
            i += 1
            continue
        depth, instr, esc, start = 0, False, False, i
        j = i
        while j < n:
            ch = raw[j]
            if instr:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    instr = False
            elif ch == '"':
                instr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        item = json.loads(raw[start:j + 1])
                    except json.JSONDecodeError:
                        item = None
                    if isinstance(item, dict):
                        entries.append(item)
                    i = j + 1
                    break
            j += 1
        else:
            break
    return entries


def _match_type(
    old_tokens: list[str],
    new_tokens: list[str],
    errors: Any,
    used: set[int],
) -> tuple[str, int | None]:
    if not isinstance(errors, list):
        return "gold", None
    old_join = _norm(" ".join(old_tokens))
    new_join = _norm(" ".join(new_tokens))
    old_flat = old_join.replace(" ", "")
    new_flat = new_join.replace(" ", "")
    best_idx: int | None = None
    best_score = 0
    for idx, err in enumerate(errors):
        if idx in used or not isinstance(err, dict):
            continue
        err_text = _norm(str(err.get("error", "")))
        orig_text = _norm(str(err.get("original", "")))
        score = 0
        if err_text and (
            err_text == old_join or err_text.replace(" ", "") == old_flat
        ):
            score += 4
        if orig_text and (
            orig_text == new_join or orig_text.replace(" ", "") == new_flat
        ):
            score += 4
        if score > best_score:
            best_score, best_idx = score, idx
    if best_idx is not None:
        slug = str(errors[best_idx].get("type", "gold"))
        return slug, best_idx
    return "gold", None


def _diff_edits(
    old_tokens: list[str],
    new_tokens: list[str],
    errors: Any = None,
) -> list[Edit]:
    matcher = difflib.SequenceMatcher(
        None, old_tokens, new_tokens, autojunk=False
    )
    edits: list[Edit] = []
    used: set[int] = set()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        slug, err_idx = _match_type(
            old_tokens[i1:i2], new_tokens[j1:j2], errors, used
        )
        if err_idx is not None:
            used.add(err_idx)
        edits.append(
            Edit(
                start=i1,
                end=i2,
                repl=list(new_tokens[j1:j2]),
                type=slug,
                source="gold",
                conf=1.0,
                frame=FRAME_O,
            )
        )
    return edits


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def build_json_pair(
    json_path: Path,
    txt_path: Path,
    pairs_dir: Path,
    name: str,
) -> tuple[ExamplePair, str]:
    """Generate an input text + gold M2 pair from JSON entries and a text file."""

    entries = _load_json_entries(json_path)
    lines = read_text(txt_path).splitlines()
    usable: list[tuple[str, dict[str, Any]]] = []
    for entry in entries:
        try:
            idx = int(entry.get("sentence_id")) - 1
        except (TypeError, ValueError):
            idx = len(usable)
        if 0 <= idx < len(lines):
            usable.append((lines[idx], entry))
    if not usable:
        raise ValueError(f"{json_path.name}: no usable entries")
    input_text = "\n".join(line for line, _ in usable) + "\n"
    input_sents = preprocess(input_text)
    gold_sents: list[Sentence] = []
    edits_by_sentence: dict[int, list[Edit]] = {}
    cursor = 0
    for line, entry in usable:
        line_sents = preprocess(line)
        clean_sents = preprocess(str(entry.get("original", "")))
        if len(line_sents) != len(clean_sents):
            raise ValueError(
                f"{name}: sentence split mismatch for id {entry.get('sentence_id')}"
            )
        for line_sent, clean_sent in zip(line_sents, clean_sents):
            if (
                cursor >= len(input_sents)
                or input_sents[cursor].o_tokens != line_sent.o_tokens
            ):
                raise ValueError(f"{name}: token alignment failed")
            gold_sents.append(
                Sentence(
                    idx=cursor,
                    text=line_sent.text,
                    o_tokens=list(line_sent.o_tokens),
                    protected_o=set(line_sent.protected_o),
                )
            )
            edits_by_sentence[cursor] = _diff_edits(
                line_sent.o_tokens,
                clean_sent.o_tokens,
                entry.get("errors"),
            )
            cursor += 1
    if cursor != len(input_sents):
        raise ValueError(f"{name}: unlabelled input sentences")
    pairs_dir.mkdir(parents=True, exist_ok=True)
    txt_out = pairs_dir / f"{name}.txt"
    m2_out = pairs_dir / f"{name}.gold.m2"
    txt_out.write_text(input_text, encoding="utf-8")
    m2_out.write_text(
        format_m2(gold_sents, edits_by_sentence, noop_style="line"),
        encoding="utf-8",
    )
    skipped = len(lines) - len(usable)
    note = ""
    if skipped:
        note = (
            f"truncated JSON: paired {len(usable)}/{len(lines)} lines, "
            f"skipped {skipped}"
        )
    return ExamplePair(name, txt_out, m2_out, "json+txt", note), note


def build_m2_pair(m2_path: Path, pairs_dir: Path, name: str) -> ExamplePair:
    """Extract the corrupted S lines of an M2 file into a companion input text."""

    sentences = read_m2(m2_path)
    text = "\n".join(detokenize(sent.tokens) for sent in sentences) + "\n"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    txt_out = pairs_dir / f"{name}.txt"
    txt_out.write_text(text, encoding="utf-8")
    return ExamplePair(name, txt_out, m2_path, "m2")


def build_benchmark_pair(
    pairs: list[ExamplePair],
    pairs_dir: str | Path = PAIRS_DIR,
    name: str = BENCHMARK_NAME,
) -> ExamplePair:
    """Combine every example pair into one benchmark input and gold M2."""

    out_dir = Path(pairs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_parts: list[str] = []
    sentences: list[Sentence] = []
    edits_by_sentence: dict[int, list[Edit]] = {}
    cursor = 0
    for pair in pairs:
        text = read_text(pair.input_path)
        if text and not text.endswith("\n"):
            text += "\n"
        input_parts.append(text)
        for sent in read_m2(pair.gold_path):
            sentences.append(
                Sentence(
                    idx=cursor,
                    text=detokenize(sent.tokens),
                    o_tokens=list(sent.tokens),
                    protected_o=set(),
                )
            )
            edits_by_sentence[cursor] = [
                Edit(
                    start=edit.start,
                    end=edit.end,
                    repl=list(edit.repl),
                    type=edit.type,
                    source=edit.source,
                    conf=edit.conf,
                    frame=edit.frame,
                    ambiguous=edit.ambiguous,
                    alts=[list(alt) for alt in edit.alts],
                    triggers=list(edit.triggers),
                )
                for edit in sent.edits
            ]
            cursor += 1
    txt_out = out_dir / f"{name}.txt"
    m2_out = out_dir / f"{name}.gold.m2"
    input_text = "".join(input_parts)
    input_sents = preprocess(input_text)
    if len(input_sents) != len(sentences):
        raise ValueError(
            f"{name}: combined input has {len(input_sents)} sentences, "
            f"gold has {len(sentences)}"
        )
    txt_out.write_text(input_text, encoding="utf-8")
    m2_out.write_text(
        format_m2(sentences, edits_by_sentence, noop_style="line"),
        encoding="utf-8",
    )
    return ExamplePair(
        name,
        txt_out,
        m2_out,
        "combined",
        f"{len(pairs)} pairs: " + ", ".join(pair.name for pair in pairs),
    )


def _manifest_entry(pair: ExamplePair) -> dict[str, Any]:
    gold = read_m2(pair.gold_path)
    return {
        "name": pair.name,
        "input": _rel(pair.input_path),
        "gold_m2": _rel(pair.gold_path),
        "source": pair.source,
        "sentences": len(gold),
        "gold_edits": sum(len(sent.edits) for sent in gold),
        "note": pair.note,
    }


def build_pairs(pairs_dir: str | Path = PAIRS_DIR) -> list[ExamplePair]:
    """Build all available example pairs and write a manifest."""

    out_dir = Path(pairs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs: list[ExamplePair] = []
    for json_name, txt_name, pair_name in JSON_PAIRS:
        json_path = EXAMPLES_DIR / json_name
        txt_path = EXAMPLES_DIR / txt_name
        if not (json_path.is_file() and txt_path.is_file()):
            continue
        try:
            pair, _note = build_json_pair(
                json_path, txt_path, out_dir, pair_name
            )
        except ValueError as exc:
            print(f"warning: skipped {pair_name}: {exc}", file=sys.stderr)
            continue
        pairs.append(pair)
    for m2_name, pair_name in M2_PAIRS:
        m2_path = EXAMPLES_DIR / m2_name
        if m2_path.is_file():
            pairs.append(build_m2_pair(m2_path, out_dir, pair_name))
    for txt_name, gold_name, pair_name in EXISTING_PAIRS:
        txt_path = EXAMPLES_DIR / txt_name
        gold_path = EXAMPLES_DIR / gold_name
        if txt_path.is_file() and gold_path.is_file():
            pairs.append(
                ExamplePair(pair_name, txt_path, gold_path, "existing")
            )
    benchmark = None
    if pairs:
        try:
            benchmark = build_benchmark_pair(pairs, out_dir)
        except ValueError as exc:
            print(f"warning: skipped benchmark: {exc}", file=sys.stderr)
    manifest: dict[str, Any] = {
        "pairs": [_manifest_entry(pair) for pair in pairs]
    }
    if benchmark is not None:
        manifest["benchmark"] = _manifest_entry(benchmark)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return pairs


def _pair_from_manifest(item: dict[str, Any]) -> ExamplePair:
    input_path = Path(item["input"])
    gold_path = Path(item["gold_m2"])
    if not input_path.is_absolute():
        input_path = ROOT / input_path
    if not gold_path.is_absolute():
        gold_path = ROOT / gold_path
    return ExamplePair(
        str(item["name"]),
        input_path,
        gold_path,
        str(item.get("source", "")),
        str(item.get("note", "")),
    )


def load_pairs(pairs_dir: str | Path = PAIRS_DIR) -> list[ExamplePair]:
    """Load pairs from an existing manifest."""

    manifest_path = Path(pairs_dir) / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [_pair_from_manifest(item) for item in data.get("pairs", [])]


def load_benchmark(pairs_dir: str | Path = PAIRS_DIR) -> ExamplePair | None:
    """Load the combined benchmark pair from an existing manifest."""

    manifest_path = Path(pairs_dir) / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    item = data.get("benchmark")
    if not isinstance(item, dict):
        return None
    return _pair_from_manifest(item)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs-dir", default=str(PAIRS_DIR))
    parser.add_argument("--list", action="store_true", help="print manifest")
    args = parser.parse_args(argv)
    pairs = build_pairs(args.pairs_dir)
    if not pairs:
        print("no example pairs found", file=sys.stderr)
        return 1
    listed = list(pairs)
    benchmark = load_benchmark(args.pairs_dir)
    if benchmark is not None:
        listed.append(benchmark)
    for pair in listed:
        gold = read_m2(pair.gold_path)
        edits = sum(len(sent.edits) for sent in gold)
        note = f" ({pair.note})" if pair.note else ""
        print(
            f"{pair.name}: {len(gold)} sentences, {edits} gold edits, "
            f"input={_rel(pair.input_path)} gold={_rel(pair.gold_path)}{note}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
