"""Pack punctuation weights directory into a .tar.gz archive and print sha256."""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
from pathlib import Path

REQUIRED = ("config.json", "model.safetensors", "labels.json")


def pack_weights(source_dir: str | Path, output_path: str | Path) -> str:
    source = Path(source_dir)
    output = Path(output_path)
    missing = [name for name in REQUIRED if not (source / name).is_file()]
    if missing:
        raise ValueError(f"missing required weights files: {', '.join(missing)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in source.rglob("*") if p.is_file())
    with tarfile.open(output, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=path.relative_to(source).as_posix())
    digest = hashlib.sha256()
    with open(output, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pack punct weights archive")
    parser.add_argument("source_dir", help="directory with config.json, model.safetensors, labels.json, tokenizer files")
    parser.add_argument("-o", "--output", required=True, help="output .tar.gz path")
    args = parser.parse_args(argv)
    try:
        digest = pack_weights(args.source_dir, args.output)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
