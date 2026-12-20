# Agent instructions

- After every user request that changes repository files, run the ship protocol automatically:
  `python scripts/ship.py -m "<short summary>"`.
  This regenerates notebooks, commits all changes, pushes the current branch to `origin`,
  and moves/pushes the rolling `latest` tag (Colab installs `REPO_REF = "latest"` by default).
- Run `pytest -q` before shipping when code changed; fix failures before pushing.
- Never commit secrets or weights. Local-only paths are in `.gitignore`.
