from __future__ import annotations

import json
import os
from pathlib import Path

import nbformat

from grammophone.budget import Budget
from grammophone.cli import main
from grammophone.colab_helpers import (
    build_run_command,
    parse_kaggle_ref,
    resolve_punct_weights,
)
from grammophone.llm.base import Question
from grammophone.llm.manager import build_backends, build_manager
from grammophone.m2 import read_m2

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "gemini_decisions2_colab.ipynb"
MODEL = "google/gemini-decision-2"


def test_gemini_decisions2_punct_colab(
    monkeypatch, tmp_path: Path
) -> None:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    text = "\n".join(cell.source for cell in notebook.cells)
    for needle in (
        "T4",
        "OPENROUTER_API_KEY",
        "ROUTERAI_API_KEY",
        "GRAMMOPHONE_WEIGHTS_TOKEN",
        "KAGGLE_API_TOKEN",
        "KAGGLE_REF",
        "kagglehub",
        "configure_secrets",
        "PUNCT_WEIGHTS_DIR",
        "resolve_punct_weights",
        MODEL,
        "grammophone",
        "doctor",
        "probe",
        "report",
        "evaluate_markdown",
        "render_check_examples_markdown",
        "analysis.py",
        "check_examples.py",
        "tests/test_gemini_decisions2.py",
    ):
        assert needle in text, needle
    assert "sk-" not in text

    command = build_run_command(
        "input.txt",
        llm_backend="openrouter",
        budget_usd=0.02,
        modules="punct,rules",
        weights_dir="/content/punct_weights",
        punct_labels=",",
        device="cuda",
    )
    assert command[0] == "grammophone"
    for flag in ("--weights-dir", "--llm-backend", "--punct-labels", "--device"):
        assert flag in command
    assert "--weights-url" not in command
    assert "--weights-url" in build_run_command(
        "input.txt", weights_url="https://example.test/punct.tar.gz"
    )
    assert parse_kaggle_ref(
        "https://www.kaggle.com/models/owner/model/pytorch/default/1"
    ) == ("model", "owner/model/pytorch/default/1")
    assert parse_kaggle_ref(
        "https://www.kaggle.com/datasets/owner/dataset/versions/1"
    ) == ("dataset", "owner/dataset")

    weights_dir = tmp_path / "deployed_punct"
    weights_dir.mkdir()
    (weights_dir / "config.json").write_text(
        json.dumps({"id2label": {"0": "O", "1": ","}}), encoding="utf-8"
    )
    (weights_dir / "model.safetensors").write_bytes(b"weights")
    assert resolve_punct_weights(str(weights_dir)) == str(weights_dir)
    assert json.loads((weights_dir / "labels.json").read_text(encoding="utf-8")) == [
        "O",
        ",",
    ]

    keys = ("OPENROUTER_API_KEY", "ROUTERAI_API_KEY")
    saved = {key: os.environ.get(key) for key in keys}
    live_backend = next(
        (
            name
            for name, key in (("openrouter", keys[0]), ("routerai", keys[1]))
            if os.environ.get(key)
        ),
        "",
    )
    try:
        for key in keys:
            os.environ.pop(key, None)
        os.environ["OPENROUTER_API_KEY"] = "test-key"
        backends = build_backends("openrouter")
        assert backends and backends[0].model == MODEL
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    if not live_backend:
        return

    live_weights = resolve_punct_weights()
    if live_weights is None:
        raise AssertionError(
            "punct weights not configured: set GRAMMOPHONE_WEIGHTS_DIR or "
            "run the notebook weights cell"
        )

    from grammophone.modules.punct_model import PunctModel

    model = PunctModel(live_weights, device="auto", batch_size=4)
    try:
        predictions = model.predict([["Он", "тоже", "пришёл", "домой"]])
        assert len(predictions) == 1 and len(predictions[0]) == 4
    finally:
        model.release()

    manager = build_manager(live_backend)
    assert manager.backends and manager.backends[0].model == MODEL
    question = Question(
        qid="q0",
        instructions="Should 'тоже' stay as one word or be split as 'то же'?",
        criteria={"keep": "keep 'тоже'", "alt0": "split into 'то же'"},
    )
    ask = manager.ask("Он тоже пришёл домой.", [question], Budget(0.05))
    assert ask.ok, ask.error
    assert ask.answers.get("q0", (None, 0.0))[0] in {"keep", "alt0"}

    monkeypatch.setattr(
        "grammophone.modules.context.get_stanza_pipeline",
        lambda device="auto": None,
    )
    sample = tmp_path / "input.txt"
    sample.write_text(
        "Он тоже пришёл домой.\nОн сказал что придёт завтра.\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.m2"
    debug = tmp_path / "debug.json"
    code = main(
        [
            str(sample),
            "-o",
            str(out),
            "--format",
            "both",
            "--modules",
            "punct,rules",
            "--llm-backend",
            live_backend,
            "--weights-dir",
            live_weights,
            "--debug-json",
            str(debug),
            "--budget-usd",
            "0.05",
        ]
    )
    assert code == 0
    assert out.exists() and (tmp_path / "out.txt").exists()
    assert len(read_m2(out)) == 2
    payload = json.loads(debug.read_text(encoding="utf-8"))
    assert float(payload.get("llm_cost_usd", 0.0)) > 0.0
    reasons = {str(c.get("reason")) for c in payload.get("candidates", [])}
    assert reasons & {"llm", "llm-keep"}, payload
