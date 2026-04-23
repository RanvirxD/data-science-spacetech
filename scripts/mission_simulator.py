"""Mission simulation over incremental telemetry steps."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List


def _apply_noise(value: Any, noise_level: float) -> Any:
    """Inject bounded random noise into numeric values."""
    if not isinstance(value, (int, float)):
        return value
    amplitude = max(abs(value), 1.0)
    return float(value) + random.uniform(-noise_level, noise_level) * amplitude


def _apply_missing(value: Any, missing_rate: float) -> Any:
    """Randomly drop values to simulate missing telemetry."""
    return None if random.random() < missing_rate else value


def _corrupt_telemetry(
    telemetry_rows: List[Dict[str, Any]],
    noise_level: float,
    missing_rate: float,
) -> List[Dict[str, Any]]:
    """Apply data corruption transforms to telemetry records."""
    corrupted: List[Dict[str, Any]] = []
    for row in telemetry_rows:
        updated: Dict[str, Any] = {}
        for key, value in row.items():
            if key == "cycle":
                updated[key] = value
                continue
            noisy = _apply_noise(value, noise_level) if noise_level > 0 else value
            updated[key] = _apply_missing(noisy, missing_rate) if missing_rate > 0 else noisy
        corrupted.append(updated)
    return corrupted


def generate_mission_steps(
    base_steps: List[Dict[str, Any]],
    noise_level: float = 0.0,
    missing_rate: float = 0.0,
) -> List[Dict[str, Any]]:
    """Generate mission steps with optional noise and missing sensor effects."""
    simulated_steps: List[Dict[str, Any]] = []
    for step in base_steps:
        new_step = {
            "engine_id": step["engine_id"],
            "cycle": step["cycle"],
            "sensor_data": _corrupt_telemetry(step["sensor_data"], noise_level, missing_rate),
        }
        simulated_steps.append(new_step)
    return simulated_steps


def save_steps_json(steps: List[Dict[str, Any]], output_dir: Path) -> None:
    """Persist each mission step as a JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx, step in enumerate(steps, start=1):
        file_path = output_dir / f"step_{idx:04d}.json"
        file_path.write_text(json.dumps(step, indent=2), encoding="utf-8")
