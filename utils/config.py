"""Configuration parsing helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class AppConfig:
    """Strongly-typed app configuration."""

    dataset_path: Path
    engine_id: int
    number_of_steps: int
    agent_type: str
    model_name: str
    noise_level: float
    missing_rate: float
    prompt_template_path: Path
    outputs_dir: Path
    steps_dir: Path
    responses_dir: Path
    report_path: Path
    enable_plot: bool = True


def load_config(path: Path) -> AppConfig:
    """Load configuration from YAML."""
    raw: Dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))

    return AppConfig(
        dataset_path=Path(raw["dataset_path"]),
        engine_id=int(raw["engine_id"]),
        number_of_steps=int(raw["number_of_steps"]),
        agent_type=str(raw["agent_type"]),
        model_name=str(raw.get("model_name", "gpt-4o-mini")),
        noise_level=float(raw.get("noise_level", 0.0)),
        missing_rate=float(raw.get("missing_rate", 0.0)),
        prompt_template_path=Path(raw.get("prompt_template_path", "prompts/base_prompt.txt")),
        outputs_dir=Path(raw.get("outputs_dir", "outputs")),
        steps_dir=Path(raw.get("steps_dir", "mission/steps")),
        responses_dir=Path(raw.get("responses_dir", "outputs/responses")),
        report_path=Path(raw.get("report_path", "outputs/final_report.json")),
        enable_plot=bool(raw.get("enable_plot", True)),
    )
