"""Utilities for loading and preparing CMAPSS-like engine telemetry data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd


DEFAULT_COLUMNS: List[str] = [
    "engine_id",
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
    *[f"sensor_{idx}" for idx in range(1, 22)],
]


@dataclass
class DataLoaderConfig:
    """Configuration for telemetry dataset loading."""

    dataset_path: Path
    normalize: bool = True


def load_cmapss_csv(config: DataLoaderConfig) -> pd.DataFrame:
    """Load a CMAPSS-like CSV dataset into a DataFrame."""
    df = pd.read_csv(config.dataset_path)

    if "engine_id" not in df.columns or "cycle" not in df.columns:
        if df.shape[1] == len(DEFAULT_COLUMNS):
            df.columns = DEFAULT_COLUMNS
        else:
            raise ValueError(
                "Dataset is missing required columns `engine_id` and `cycle`, "
                "and automatic CMAPSS column assignment was not possible."
            )

    df = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    return normalize_sensor_columns(df) if config.normalize else df


def normalize_sensor_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Apply min-max normalization to operational settings and sensor columns."""
    normalized = df.copy()
    feature_cols = [
        col
        for col in normalized.columns
        if col not in {"engine_id", "cycle"} and pd.api.types.is_numeric_dtype(normalized[col])
    ]

    for col in feature_cols:
        col_min = normalized[col].min()
        col_max = normalized[col].max()
        if col_max == col_min:
            normalized[col] = 0.0
        else:
            normalized[col] = (normalized[col] - col_min) / (col_max - col_min)

    return normalized


def select_engine_trajectory(df: pd.DataFrame, engine_id: int) -> pd.DataFrame:
    """Return telemetry rows for one engine trajectory."""
    subset = df[df["engine_id"] == engine_id].copy()
    if subset.empty:
        raise ValueError(f"Engine ID {engine_id} was not found in the dataset.")
    return subset.sort_values("cycle").reset_index(drop=True)


def to_time_series_steps(engine_df: pd.DataFrame, max_steps: int | None = None) -> List[Dict]:
    """Convert an engine trajectory into incremental mission steps."""
    if engine_df.empty:
        return []

    total_steps = len(engine_df) if max_steps is None else min(max_steps, len(engine_df))
    sensor_cols = [c for c in engine_df.columns if c not in {"engine_id", "cycle"}]
    engine_id = int(engine_df.iloc[0]["engine_id"])

    steps: List[Dict] = []
    for step_idx in range(total_steps):
        partial_df = engine_df.iloc[: step_idx + 1]
        telemetry = partial_df[["cycle", *sensor_cols]].to_dict(orient="records")
        steps.append(
            {
                "engine_id": engine_id,
                "cycle": int(partial_df.iloc[-1]["cycle"]),
                "sensor_data": telemetry,
            }
        )

    return steps
