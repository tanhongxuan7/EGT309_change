"""Prepare the cleaned training and test splits used by src.train and src.evaluate.

Steps:
    1. Ingest and validate the raw CSV (src.ingest)
    2. Stratified train/test split, so both keep the ~20% maintenance rate
    3. Fit the feature transformer on the training split only, then transform both (src.features)
    4. Write train.csv and test.csv to <data.prepared_dir>/<feature_set>/

All settings come from src/config.yaml (sections "data", "preparation" and "seed").

Examples:
    python -m src.prepare_data
    python -m src.prepare_data --feature-set all
    python -m src.prepare_data --set preparation.test_size=0.25 --set seed=7
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import PipelineConfig, run_from_command_line
from .features import ReadingFeatures
from .ingest import load_readings

logger = logging.getLogger(__name__)


def split_readings(
    readings: pd.DataFrame, target: str, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``readings`` into training and test sets, stratified on ``target``."""
    return train_test_split(
        readings, test_size=test_size, random_state=seed, stratify=readings[target]
    )


def build_feature_tables(
    train: pd.DataFrame, test: pd.DataFrame, config: PipelineConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit the feature transformer on ``train`` and return both splits as model-ready tables.

    The target is appended as the last column of each table.
    """
    target = config.data.target
    transformer = ReadingFeatures(
        feature_set=config.data.feature_set,
        temperature_threshold=config.preparation.temperature_threshold,
        vibration_threshold=config.preparation.vibration_threshold,
    ).fit(train)
    return tuple(
        transformer.transform(split).assign(**{target: split[target]}) for split in (train, test)
    )


def save_tables(tables: dict[Path, pd.DataFrame], raw_csv: Path) -> None:
    """Write each table to its path, refusing to overwrite the raw input file."""
    for path in tables:
        if path.resolve() == raw_csv.resolve():
            raise ValueError(f"Output path {path} would overwrite the raw input CSV.")
    for path, table in tables.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
        logger.info("Wrote %s rows x %d columns to %s", f"{len(table):,}", table.shape[1], path)


def run(config: PipelineConfig) -> tuple[Path, Path]:
    """Prepare and save the train/test splits; return the paths of the two CSVs."""
    readings = load_readings(config.raw_csv, config.data.target)
    logger.info("Loaded %s: %s rows", config.raw_csv, f"{len(readings):,}")

    train, test = split_readings(
        readings, config.data.target, config.preparation.test_size, config.seed
    )
    train_table, test_table = build_feature_tables(train, test, config)
    save_tables({config.train_csv: train_table, config.test_csv: test_table}, config.raw_csv)
    return config.train_csv, config.test_csv


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: ``python -m src.prepare_data [options]``."""
    run_from_command_line(__doc__, run, argv, select_models=False)


if __name__ == "__main__":
    main()
