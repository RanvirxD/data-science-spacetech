"""Optional plotting helpers for mission analysis output."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List


def save_sensor_decision_plot(
    steps: List[Dict],
    responses: List[Dict],
    output_path: Path,
) -> None:
    """Plot an example sensor trend against agent decisions."""
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return

    if not steps or not responses:
        return

    first_step_row = steps[-1]["sensor_data"][-1]
    sensor_keys = [k for k in first_step_row.keys() if k != "cycle"]
    if not sensor_keys:
        return

    sensor_key = sensor_keys[0]
    cycles = [int(step["cycle"]) for step in steps]
    sensor_values = [step["sensor_data"][-1].get(sensor_key) for step in steps]
    decisions = [resp.get("response", "").upper() for resp in responses]

    colors = []
    for decision_text in decisions:
        if "SHUTDOWN" in decision_text:
            colors.append("red")
        elif "MAINTAIN" in decision_text:
            colors.append("orange")
        else:
            colors.append("green")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.plot(cycles, sensor_values, label=sensor_key, linewidth=2)
    plt.scatter(cycles, sensor_values, c=colors, s=40, label="Agent decision")
    plt.title("Sensor trend vs mission decision")
    plt.xlabel("Cycle")
    plt.ylabel("Normalized sensor value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
