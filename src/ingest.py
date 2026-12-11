"""Import the raw machine readings into SQLite and validate the queried data.

The raw file is only read and validated here; cleaning and feature engineering happen in
``src.features`` so that they can be fitted on the training split alone.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data" / "proj_machine_readings.csv"

# Schema of the raw dataset
TARGET = "maintenance_required"
TIMESTAMP = "timestamp"
TIMESTAMP_FORMAT = "%d/%m/%Y %H:%M"  # Day-first, e.g. "13/1/2025 14:05"
MACHINE_ID = "machine_id"
SENSORS = ("temperature", "vibration", "humidity", "pressure", "energy_consumption")

# Columns derived from the target or recorded after a failure. They leak the label, so they are
# only used by the "all" feature set for comparison.
NUMERIC_DERIVED = ("machine_status", "anomaly_flag", "predicted_remaining_life", "downtime_risk")
CATEGORICAL_DERIVED = ("failure_type",)
DERIVED = (*NUMERIC_DERIVED, *CATEGORICAL_DERIVED)

# The only column allowed to have missing values (about 14%, imputed in src.features)
NULLABLE = ("temperature",)


def load_readings(path: Path = DEFAULT_INPUT, target: str = TARGET) -> pd.DataFrame:
    """Fetch the raw readings from an in-memory SQLite table and validate them.

    Raises ``FileNotFoundError`` if the file does not exist and ``ValueError`` if columns are
    missing, values cannot be converted, unexpected values are missing or the target is not binary.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw data not found: {path}")

    readings = pd.read_csv(path)
    required = (TIMESTAMP, MACHINE_ID, target, *SENSORS, *DERIVED)
    _check_columns(readings, required)

    # Keep the CSV order so the fixed-seed split produces the same rows on every run.
    with closing(sqlite3.connect(":memory:")) as connection:
        readings.to_sql("machine_readings", connection, index=False)
        readings = pd.read_sql_query("SELECT * FROM machine_readings ORDER BY rowid", connection)

    readings = _convert_types(readings, numeric=(MACHINE_ID, target, *SENSORS, *NUMERIC_DERIVED))
    _check_missing_values(readings, required)
    _check_binary_target(readings, target)
    return readings


def _check_columns(readings: pd.DataFrame, required: tuple[str, ...]) -> None:
    """Raise if any ``required`` column is absent."""
    missing = sorted(set(required) - set(readings.columns))
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(missing)}")


def _convert_types(readings: pd.DataFrame, numeric: tuple[str, ...]) -> pd.DataFrame:
    """Parse timestamps and make sure the ``numeric`` columns hold numbers."""
    readings = readings.copy()
    readings[TIMESTAMP] = pd.to_datetime(readings[TIMESTAMP], format=TIMESTAMP_FORMAT)
    for column in numeric:
        readings[column] = pd.to_numeric(readings[column])
    return readings


def _check_missing_values(readings: pd.DataFrame, required: tuple[str, ...]) -> None:
    """Raise if a column other than those in ``NULLABLE`` has missing values."""
    must_be_complete = [column for column in required if column not in NULLABLE]
    incomplete = [column for column in must_be_complete if readings[column].isna().any()]
    if incomplete:
        raise ValueError(
            f"Only {', '.join(NULLABLE)} may contain missing values; "
            f"also missing in: {', '.join(incomplete)}"
        )


def _check_binary_target(readings: pd.DataFrame, target: str) -> None:
    """Raise unless ``target`` contains exactly the labels 0 and 1."""
    labels = set(readings[target].unique())
    if labels != {0, 1}:
        raise ValueError(f"{target} must contain both labels 0 and 1; found {sorted(labels)}.")
