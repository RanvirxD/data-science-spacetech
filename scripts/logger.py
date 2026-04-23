"""Response logging utilities for mission simulation runs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_step_response(
    output_dir: Path,
    step_index: int,
    agent_name: str,
    step_payload: Dict[str, Any],
    response_text: str,
) -> Dict[str, Any]:
    """Save per-step response in both JSON and plain text formats."""
    output_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "step_index": step_index,
        "engine_id": step_payload.get("engine_id"),
        "cycle": step_payload.get("cycle"),
        "agent_name": agent_name,
        "timestamp": _utc_timestamp(),
        "response": response_text,
    }

    json_path = output_dir / f"response_{step_index:04d}.json"
    txt_path = output_dir / f"response_{step_index:04d}.txt"

    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    txt_path.write_text(
        f"Agent: {agent_name}\n"
        f"Timestamp: {record['timestamp']}\n"
        f"Step: {step_index}\n"
        f"Engine: {record['engine_id']}\n"
        f"Cycle: {record['cycle']}\n\n"
        f"Response:\n{response_text}\n",
        encoding="utf-8",
    )
    return record
