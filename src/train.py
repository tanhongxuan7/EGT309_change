"""Train, tune and save every model configured in src/config.yaml.

Reads the cleaned training split produced by ``src.prepare_data``, optionally tunes each model's
hyperparameters with stratified cross-validation, refits the best version on the full training set
and saves it to ``saved_model/<feature_set>/<model_name>.joblib``.

Examples:
    python -m src.train
    python -m src.train --models random_forest --set tuning.method=grid
    python -m src.train --set tuning.enabled=false
    python -m src.train --set models.random_forest.params.n_estimators=500
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone

import pandas as pd
import yaml

from .artifacts import TrainedModel, load_split, save_model, write_json
from .config import ModelConfig, PipelineConfig, run_from_command_line
from .model_factory import (
    best_cv_scores,
    build_cv_scorers,
    build_pipeline,
    build_search,
    strip_step_prefix,
)
from .tables import format_table

logger = logging.getLogger(__name__)


def train_model(
    name: str, model_config: ModelConfig, config: PipelineConfig, X: pd.DataFrame, y: pd.Series
) -> TrainedModel:
    """Fit one model, tuning it first when tuning is enabled and it has a search space."""
    pipeline = build_pipeline(model_config, config.seed)
    tune = config.tuning.enabled and bool(model_config.search_space)
    best_params: dict = {}
    cv_score = None
    cv_metrics: dict = {}

    start = time.perf_counter()
    if tune:
        search = build_search(pipeline, model_config.search_space, config.tuning, config.seed)
        logger.info(
            "Tuning %s with %s search (%d-fold CV, scoring=%s)",
            name, config.tuning.method, config.tuning.cv_folds, config.tuning.scoring,
        )
        search.fit(X, y)
        pipeline = search.best_estimator_
        best_params = strip_step_prefix(search.best_params_)
        cv_score = float(search.best_score_)
        cv_metrics = best_cv_scores(search)
    else:
        logger.info("Training %s with fixed hyperparameters (no tuning)", name)
        pipeline.fit(X, y)
    elapsed = time.perf_counter() - start

    return TrainedModel(
        name=name,
        pipeline=pipeline,
        feature_columns=list(X.columns),
        feature_set=config.data.feature_set,
        estimator=model_config.estimator,
        best_params=best_params,
        cv_scoring=config.tuning.scoring if tune else None,
        cv_score=cv_score,
        cv_metrics=cv_metrics,
        training_seconds=elapsed,
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def log_result(model: TrainedModel) -> None:
    """Log a one-line progress message when a model has finished training."""
    if model.cv_score is not None:
        score = f"CV {model.cv_scoring}={model.cv_score:.4f}"
    else:
        score = "not tuned"
    logger.info("Finished %s in %.1fs (%s)", model.name, model.training_seconds, score)


def format_score(score: dict[str, float] | None) -> str:
    """Show a cross-validated score as ``mean (std)``, or ``-`` when it was not computed."""
    return "-" if score is None else f"{score['mean']:.4f} ({score['std']:.4f})"


def format_cv_table(models: list[TrainedModel], config: PipelineConfig) -> str:
    """Return a metric-by-model matrix of cross-validated scores, best model first.

    Models are ordered by the tuning metric, which is marked with ``*``. Untuned models show
    ``-`` because no cross-validation was run for them.
    """
    metrics, tuning_metric = build_cv_scorers(config.tuning.scoring)
    ranked = sorted(
        models,
        key=lambda model: model.cv_score if model.cv_score is not None else float("-inf"),
        reverse=True,
    )
    headers = ["metric", *(model.name for model in ranked)]
    rows = [
        [
            f"{metric} *" if metric == tuning_metric else metric,
            *(format_score(model.cv_metrics.get(metric)) for model in ranked),
        ]
        for metric in metrics
    ]
    rows.append(["training time (s)", *(f"{model.training_seconds:.1f}" for model in ranked)])
    return format_table(headers, rows, breaks_before=[len(metrics)])


def log_summary(models: list[TrainedModel], config: PipelineConfig) -> None:
    """Log the cross-validation score matrix and the chosen hyperparameters of every model."""
    lines = [
        f"Cross-validated scores on the training split (feature_set={config.data.feature_set}): "
        f"mean (std) over {config.tuning.cv_folds} folds",
        format_cv_table(models, config),
        "* Metric used to pick the best hyperparameters. Accuracy, precision, recall and f1 use "
        "the default 0.5 threshold.",
    ]
    if any(model.cv_score is None for model in models):
        lines.append("- Not tuned, so no cross-validation scores were computed.")

    tuned = [model for model in models if model.best_params]
    if tuned:
        lines.append("Best hyperparameters:")
        width = max(len(model.name) for model in tuned)
        for model in tuned:
            params = ", ".join(f"{name}={value}" for name, value in model.best_params.items())
            lines.append(f"  {model.name:<{width}}  {params}")
    logger.info("\n".join(lines))


def save_run_metadata(config: PipelineConfig, models: list[TrainedModel]) -> None:
    """Save the training summary and the exact configuration used, for reproducibility.

    Entries for models that were not retrained in this run are kept in the summary.
    """
    summary_path = config.model_dir / "training_summary.json"
    summaries = {}
    if summary_path.is_file():
        summaries = {entry["name"]: entry for entry in json.loads(summary_path.read_text("utf-8"))}
    summaries.update({model.name: model.summary() for model in models})
    write_json(list(summaries.values()), summary_path)

    with (config.model_dir / "config_used.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config.to_dict(), file, sort_keys=False)


def run(config: PipelineConfig, model_names: list[str] | None = None) -> list[TrainedModel]:
    """Train and save the selected models (all enabled models by default)."""
    selected = config.select_models(model_names)
    X, y = load_split(config.train_csv, config.data.target)
    logger.info(
        "Loaded %s: %d rows, %d features, %.1f%% positive",
        config.train_csv, len(X), X.shape[1], 100 * y.mean(),
    )

    trained = []
    for name, model_config in selected.items():
        model = train_model(name, model_config, config, X, y)
        path = save_model(model, config.model_dir)
        log_result(model)
        logger.info("  Saved to %s", path)
        trained.append(model)

    save_run_metadata(config, trained)
    log_summary(trained, config)
    return trained


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: ``python -m src.train [options]``."""
    run_from_command_line(__doc__, run, argv)


if __name__ == "__main__":
    main()
