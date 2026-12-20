#!/usr/bin/env python3
"""Download a Russian extra word list for grammophone rule validation.

The file can be passed to ``scripts/check_examples.py --extra-dict FILE`` or
exported as ``GRAMMOPHONE_EXTRA_DICT``. Sources:

- goudron: Goudron/ru-spelling-dictionary CSpell forms (MPL-2.0), ~2.37M forms.
- wiktionary: EgorTatarnikov/rus_dict_wiktionary (CC BY-SA 4.0), ~444k lemmas.
- danakt: danakt/russian-words (MIT), ~1.53M inflected forms (converted to UTF-8).
"""

from __future__ import annotations

import argparse
import gzip
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / ".cache" / "dicts"

SOURCES = {
    "goudron": (
        "https://github.com/Goudron/ru-spelling-dictionary/releases/download/"
        "v1.0.9/ru_RU.txt.gz",
        "ru_RU_goudron.txt.gz",
        "utf-8",
    ),
    "wiktionary": (
        "https://raw.githubusercontent.com/EgorTatarnikov/"
        "rus_dict_wiktionary/main/russian_dictionary.txt",
        "ru_wiktionary.txt",
        "utf-8",
    ),
    "danakt": (
        "https://raw.githubusercontent.com/danakt/russian-words/"
        "master/russian.txt",
        "ru_danakt.txt",
        "cp1251",
    ),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=sorted(SOURCES), default="goudron")
    parser.add_argument("--out-dir", default=str(DEFAULT_DIR))
    parser.add_argument("--name", default=None)
    args = parser.parse_args(argv)
    url, default_name, encoding = SOURCES[args.source]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (args.name or default_name)
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
    except OSError as exc:
        print(f"download failed: {exc}", file=sys.stderr)
        return 1
    if args.source == "goudron" and out_path.suffix.lower() == ".gz":
        out_path.write_bytes(data)
    else:
        text = data.decode(encoding, errors="replace")
        lines = text.splitlines()
        if args.source == "danakt":
            lines = [line.strip().lower() for line in lines if line.strip()]
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if out_path.suffix.lower() == ".gz":
        with gzip.open(out_path, "rt", encoding="utf-8", errors="ignore") as handle:
            count = sum(1 for line in handle if line.strip())
    else:
        count = sum(
            1
            for line in out_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    print(f"wrote {out_path} ({count} entries)")
    print(
        "use: .\\.venv\\Scripts\\python.exe scripts\\check_examples.py "
        f"--extra-dict \"{out_path}\" ..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
