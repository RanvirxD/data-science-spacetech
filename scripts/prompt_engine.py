"""Prompt templating helpers for mission telemetry analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def load_base_prompt(template_path: Path) -> str:
    """Load the base prompt template from disk."""
    if not template_path.exists():
        raise FileNotFoundError(f"Prompt template not found: {template_path}")
    return template_path.read_text(encoding="utf-8")


def format_telemetry_for_prompt(step_data: Dict[str, Any]) -> str:
    """Render telemetry payload as readable JSON for LLM consumption."""
    return json.dumps(step_data, indent=2)


def build_prompt(template: str, step_data: Dict[str, Any]) -> str:
    """Inject telemetry content into the base prompt template."""
    telemetry_json = format_telemetry_for_prompt(step_data)
    return template.replace("{DATA}", telemetry_json)
