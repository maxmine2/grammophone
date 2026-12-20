"""Small helpers used by notebooks/grammophone_colab.ipynb."""

from __future__ import annotations

import getpass
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SAMPLE_TEXT = (
    "Он сказал что придёт завтра.\n"
    "Мы пошли в лес и увидели там много грибов.\n"
    "Сайт https://example.com работает, почта test@example.com тоже.\n"
    "Сабачий дом, где собака прививается, сегодня закрыт.\n"
)


def configure_secrets(names: list[str] | tuple[str, ...]) -> dict[str, str]:
    """Load named env vars from Colab userdata or getpass; never log values."""

    try:
        from google.colab import userdata  # type: ignore
    except Exception:  # noqa: BLE001
        userdata = None
    status: dict[str, str] = {}
    for name in names:
        value = os.environ.get(name, "")
        if not value and userdata is not None:
            try:
                value = userdata.get(name) or ""
            except Exception:  # noqa: BLE001
                value = ""
        if not value:
            try:
                value = getpass.getpass(f"{name} (press Enter to skip): ")
            except Exception:  # noqa: BLE001
                value = ""
        if value:
            os.environ[name] = value
            status[name] = "set"
        else:
            status[name] = "missing"
    return status


def _command(args: list[str]) -> list[str]:
    if args and args[0] == "grammophone":
        exe = shutil.which("grammophone")
        if exe:
            return [exe] + args[1:]
        return [sys.executable, "-m", "grammophone.cli"] + args[1:]
    return list(args)


def run_cli(
    args: list[str], timeout: int | None = None
) -> tuple[int, str]:
    """Run a CLI command streaming output; return (exit_code, output)."""

    command = _command(args)
    started = time.time()
    try:
        proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except OSError as exc:
        print(f"error: {exc}")
        return 1, str(exc)
    lines: list[str] = []
    timed_out = False
    assert proc.stdout is not None
    while True:
        if timeout is not None and time.time() - started > timeout:
            timed_out = True
            proc.kill()
            break
        line = proc.stdout.readline()
        if line:
            print(line, end="", flush=True)
            lines.append(line)
            continue
        if proc.poll() is not None:
            break
    code = proc.wait()
    if timed_out:
        print(f"\nCommand timed out after {timeout}s")
        return 124, "".join(lines)
    return code, "".join(lines)


def doctor_table(output: str) -> str:
    """Parse doctor [PASS]/[FAIL] lines into a markdown table."""

    rows: list[tuple[str, str, str]] = []
    for raw in output.splitlines():
        line = raw.strip()
        if line.startswith("[PASS]"):
            status = "PASS"
            rest = line[len("[PASS]"):].strip()
        elif line.startswith("[FAIL]"):
            status = "FAIL"
            rest = line[len("[FAIL]"):].strip()
        else:
            continue
        if ":" in rest:
            item, detail = rest.split(":", 1)
        else:
            item, detail = rest, ""
        rows.append((item.strip(), status, detail.strip()))
    lines = ["| Item | Status | Details |", "| --- | --- | --- |"]
    for item, status, detail in rows:
        detail = detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {item} | {status} | {detail} |")
    if len(lines) == 2:
        lines.append("| (none) | - | - |")
    return "\n".join(lines)


def build_run_command(
    input_path: str | list[str] | tuple[str, ...],
    out_m2: str = "out.m2",
    debug_json: str = "debug.json",
    llm_backend: str = "auto",
    budget_usd: float = 0.05,
    modules: str = "spelling,punct,rules",
    disable: str = "",
    t_ins: float = 0.60,
    t_del: float = 0.85,
    t_rep: float = 0.85,
    weights_dir: str = "",
    weights_url: str = "",
    punct_labels: str = "",
    device: str = "",
    group_sentences: int | None = None,
) -> list[str]:
    """Build the grammophone CLI command from notebook form values."""

    inputs = (
        list(input_path)
        if isinstance(input_path, (list, tuple))
        else [str(input_path)]
    )
    command = [
        "grammophone",
        *inputs,
        "-o",
        out_m2,
        "--format",
        "both",
        "--llm-backend",
        str(llm_backend),
        "--budget-usd",
        str(budget_usd),
        "--modules",
        str(modules),
        "--t-ins",
        str(t_ins),
        "--t-del",
        str(t_del),
        "--t-rep",
        str(t_rep),
        "--debug-json",
        debug_json,
    ]
    if disable and str(disable).strip():
        command.extend(["--disable", str(disable).strip()])
    if weights_dir and str(weights_dir).strip():
        command.extend(["--weights-dir", str(weights_dir).strip()])
    if weights_url and str(weights_url).strip():
        command.extend(["--weights-url", str(weights_url).strip()])
    if punct_labels and str(punct_labels).strip():
        command.extend(["--punct-labels", str(punct_labels).strip()])
    if device and str(device).strip():
        command.extend(["--device", str(device).strip()])
    if group_sentences is not None:
        command.extend(["--group-sentences", str(int(group_sentences))])
    return command


def _ensure_labels_json(weights_dir: Path) -> None:
    labels_path = weights_dir / "labels.json"
    config_path = weights_dir / "config.json"
    if labels_path.is_file() or not config_path.is_file():
        return
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    id2label = config.get("id2label") if isinstance(config, dict) else None
    if not isinstance(id2label, dict) or not id2label:
        return
    try:
        labels = [
            str(id2label[key])
            for key in sorted(id2label, key=lambda item: int(item))
        ]
    except (TypeError, ValueError):
        return
    labels_path.write_text(
        json.dumps(labels, ensure_ascii=False), encoding="utf-8"
    )


def resolve_punct_weights(
    weights_dir: str = "", weights_url: str = ""
) -> str | None:
    """Resolve already-deployed punct weights; return path or None."""

    from grammophone.weights import ensure_weights

    explicit = str(weights_dir).strip()
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_dir():
            _ensure_labels_json(path)
    found = ensure_weights(
        weights_dir=explicit or None,
        weights_url=str(weights_url).strip() or None,
    )
    return str(found) if found is not None else None


def eval_markdown(
    pred_path: str, gold_path: str, debug_json: str | None = None
) -> str:
    """Return markdown tables for overall + per-slug evaluation."""

    from grammophone.evaluate import evaluate_files

    report = evaluate_files(pred_path, gold_path, debug_json)
    overall = report["overall"]

    def row(name: str, metrics: dict) -> str:
        return (
            f"| {name} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | "
            f"{metrics['f1']:.4f} | {metrics['f05']:.4f} | "
            f"{metrics['tp']} | {metrics['fp']} | {metrics['fn']} |"
        )

    head = (
        "| Name | P | R | F1 | F0.5 | TP | FP | FN |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    lines = ["### Overall", head, row("overall", overall), "", "### Per slug", head]
    per_type = report.get("per_type", {})
    if isinstance(per_type, dict) and per_type:
        for slug in sorted(per_type):
            lines.append(row(slug, per_type[slug]))
    else:
        lines.append("| (none) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |")
    return "\n".join(lines)


def ensure_file(path: str | Path, content: str) -> str:
    Path(path).write_text(content, encoding="utf-8")
    return str(path)
