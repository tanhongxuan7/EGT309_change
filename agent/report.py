"""Format the pipeline's saved outputs as plain-text tables.

Reads only files the pipeline already writes:
  reports/<feature_set>/metrics.json            test-set metrics and confusion counts
  reports/<feature_set>/feature_importance.csv  permutation importance per model
  saved_model/<feature_set>/training_summary.json  tuned hyperparameters and CV scores
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from src.config import REPORTED_METRICS, PipelineConfig
from src.tables import format_table

TOP_FEATURES = 3


def build_results_report(config: PipelineConfig) -> str:
    """Return every results section for the config's feature set as one string.

    Raises ``FileNotFoundError`` if the evaluation step has not produced metrics yet.
    """
    metrics_path = config.report_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"No evaluation results at {metrics_path}. Run the pipeline first "
            "(python -m agent run, ./run.sh or docker compose up)."
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    results = metrics["results"]  # Already sorted by the primary metric, best first

    sections = [
        f"RESULTS  feature_set={metrics['feature_set']}  threshold={metrics['threshold']}  "
        f"ranked by {metrics['primary_metric']}",
        f"Best model: {results[0]['model']} ({metrics['primary_metric']} = "
        f"{results[0][metrics['primary_metric']]:.4f})",
        "Test-set metrics:\n" + _metrics_table(results),
        "Confusion counts (positive = maintenance required):\n" + _confusion_table(results),
    ]

    training = _read_training_summary(config.model_dir / "training_summary.json")
    if training:
        sections.append("Training (cross-validation on the training split):\n" + _training_table(training))

    importance = _read_top_features(config.report_dir / "feature_importance.csv")
    if importance:
        sections.append(
            f"Top {TOP_FEATURES} features (permutation importance):\n" + _importance_table(importance)
        )

    plots = sorted(path.name for path in config.report_dir.glob("*.png"))
    if plots:
        sections.append(f"Plots in {_display_path(config.report_dir)}: " + ", ".join(plots))
    return "\n\n".join(sections)


def _metrics_table(results: list[dict]) -> str:
    rows = [[row["model"], *(f"{row[name]:.4f}" for name in REPORTED_METRICS)] for row in results]
    return format_table(["model", *REPORTED_METRICS], rows)


def _confusion_table(results: list[dict]) -> str:
    rows = [[row["model"], row["tp"], row["fp"], row["fn"], row["tn"]] for row in results]
    return format_table(["model", "TP", "FP", "FN (missed)", "TN"], rows)


def _read_training_summary(path: Path) -> list[dict]:
    """Return the training summary entries, or an empty list if the file is missing."""
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _training_table(training: list[dict]) -> str:
    rows = []
    for entry in training:
        score = entry.get("cv_score")
        params = ", ".join(f"{key}={value}" for key, value in entry.get("best_params", {}).items())
        rows.append([
            entry["name"],
            entry.get("cv_scoring") or "-",
            f"{score:.4f}" if score is not None else "-",
            f"{entry.get('training_seconds', 0):.1f}",
            params or "(fixed params)",
        ])
    return format_table(["model", "cv scoring", "cv score", "seconds", "best params"], rows)


def _read_top_features(path: Path) -> dict[str, list[tuple[str, float]]]:
    """Return the ``TOP_FEATURES`` most important features per model."""
    if not path.is_file():
        return {}
    by_model: dict[str, list[tuple[str, float]]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            by_model[row["model"]].append((row["feature"], float(row["importance_mean"])))
    return {
        model: sorted(features, key=lambda item: item[1], reverse=True)[:TOP_FEATURES]
        for model, features in by_model.items()
    }


def _importance_table(importance: dict[str, list[tuple[str, float]]]) -> str:
    rows = [
        [model, *(f"{feature} ({value:.3f})" for feature, value in features)]
        + [""] * (TOP_FEATURES - len(features))
        for model, features in importance.items()
    ]
    return format_table(["model", *(f"#{rank}" for rank in range(1, TOP_FEATURES + 1))], rows)


def _display_path(path: Path) -> str:
    """Show ``path`` relative to the working directory when possible."""
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)
