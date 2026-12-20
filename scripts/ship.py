#!/usr/bin/env python3
"""Commit local changes, push to GitHub, and print Colab notebook links."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    "notebooks/gemini_decisions2_colab.ipynb",
    "notebooks/grammophone_colab.ipynb",
)


def _run(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=check)


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return _run(["git", *args], check=check)


def repo_slug(remote_url: str) -> str | None:
    text = remote_url.strip()
    if text.endswith(".git"):
        text = text[:-4]
    if "://" in text:
        parts = [p for p in urlparse(text).path.split("/") if p]
    elif ":" in text:
        parts = [p for p in text.split(":", 1)[1].split("/") if p]
    else:
        return None
    return "/".join(parts[-2:]) if len(parts) >= 2 else None


def colab_urls(slug: str, ref: str) -> list[str]:
    base = f"https://colab.research.google.com/github/{slug}/blob/{ref}/"
    return [base + name for name in NOTEBOOKS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-m", "--message", help="commit message (default: timestamped update)"
    )
    parser.add_argument(
        "--no-regen", action="store_true", help="skip regenerating notebooks"
    )
    parser.add_argument(
        "--no-push", action="store_true", help="commit locally without pushing"
    )
    parser.add_argument(
        "--no-tag",
        action="store_true",
        help="do not move and push the rolling 'latest' tag",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="show planned actions only"
    )
    args = parser.parse_args(argv)

    if not args.no_regen:
        print("regenerating notebooks...")
        if not args.dry_run:
            result = _run(
                [sys.executable, str(ROOT / "scripts" / "make_notebook.py")],
                check=False,
            )
            if result.returncode != 0:
                print(result.stdout, result.stderr, sep="")
                return result.returncode
        print("  scripts/make_notebook.py")

    branch = _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if branch in ("", "HEAD"):
        print("error: HEAD is detached; check out a branch first", file=sys.stderr)
        return 1

    status = _git("status", "--porcelain").stdout
    message = args.message or f"Update code {datetime.now():%Y-%m-%d %H:%M}"
    if status.strip():
        print("changes to ship:")
        for line in status.rstrip().splitlines():
            print("  " + line)
        if args.dry_run:
            print(f"would commit with message: {message}")
        else:
            _git("add", "-A")
            commit = _git("commit", "-m", message, check=False)
            if commit.returncode != 0:
                print(commit.stdout, commit.stderr, sep="")
                return commit.returncode
            print(f"committed: {message}")
    else:
        print("no local changes to commit")

    ref = branch
    if not args.no_push:
        if args.dry_run:
            print(f"would push branch {branch} to origin")
            if not args.no_tag:
                print("would update and push rolling tag 'latest'")
        else:
            push = _git("push", "-u", "origin", branch, check=False)
            if push.returncode != 0:
                print(push.stdout, push.stderr, sep="")
                return push.returncode
            print(f"pushed {branch} to origin")
            if not args.no_tag:
                _git("tag", "-f", "latest")
                tag_push = _git("push", "-f", "origin", "latest", check=False)
                if tag_push.returncode != 0:
                    print(tag_push.stdout, tag_push.stderr, sep="")
                    return tag_push.returncode
                print("moved and pushed tag 'latest'")
        if not args.no_tag:
            ref = "latest"

    remote = _git("remote", "get-url", "origin", check=False)
    slug = repo_slug(remote.stdout) if remote.returncode == 0 else None
    if slug:
        print("\nopen in Colab (re-run the first cell after each push):")
        for url in colab_urls(slug, ref):
            print("  " + url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
