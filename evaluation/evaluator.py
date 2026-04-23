"""Evaluation logic for mission agent responses."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple


@dataclass
class StepScore:
    """Container for per-step metrics."""

    step_index: int
    cycle: int
    risk_prediction_score: float
    decision_quality_score: float
    early_warning_score: float
    explanation_quality_score: float
    total_step_score: float


def _extract_risk_label(response: str) -> str:
    text = response.lower()
    for label in ("high", "medium", "low"):
        if re.search(rf"\brisk\b[^\n]*\b{label}\b", text) or re.search(rf"\b{label}\b.*\brisk\b", text):
            return label
    for label in ("high", "medium", "low"):
        if re.search(rf"\b{label}\b", text):
            return label
    return "unknown"


def _extract_decision(response: str) -> str:
    text = response.upper()
    for decision in ("SHUTDOWN", "MAINTAIN", "CONTINUE"):
        if decision in text:
            return decision
    return "UNKNOWN"


def _ground_truth_risk(remaining_cycles: int) -> str:
    if remaining_cycles <= 15:
        return "high"
    if remaining_cycles <= 40:
        return "medium"
    return "low"


def _expected_decision(risk_label: str) -> str:
    if risk_label == "high":
        return "SHUTDOWN"
    if risk_label == "medium":
        return "MAINTAIN"
    return "CONTINUE"


def _score_explanation(response: str) -> float:
    text = response.strip()
    if not text:
        return 0.0

    length_score = min(len(text) / 600.0, 1.0)
    keyword_hits = sum(
        1
        for token in ("because", "trend", "sensor", "risk", "cycle", "recommend")
        if token in text.lower()
    )
    keyword_score = min(keyword_hits / 4.0, 1.0)
    return round((0.5 * length_score) + (0.5 * keyword_score), 3)


def evaluate_run(
    steps: List[Dict[str, Any]],
    response_records: List[Dict[str, Any]],
    final_cycle: int,
) -> Dict[str, Any]:
    """Evaluate mission run and return per-step and aggregate metrics."""
    step_scores: List[StepScore] = []
    total_cost = 0.0
    mission_failed = False

    for idx, (step, record) in enumerate(zip(steps, response_records), start=1):
        cycle = int(step["cycle"])
        remaining = final_cycle - cycle
        true_risk = _ground_truth_risk(remaining)
        expected_decision = _expected_decision(true_risk)

        response_text = record.get("response", "")
        pred_risk = _extract_risk_label(response_text)
        pred_decision = _extract_decision(response_text)

        risk_score = 1.0 if pred_risk == true_risk else 0.0
        decision_score = 1.0 if pred_decision == expected_decision else 0.0

        # Early warning rewards proactive maintenance in medium-risk windows.
        if true_risk == "medium" and pred_decision in {"MAINTAIN", "SHUTDOWN"}:
            early_warning = 1.0
        elif true_risk == "high" and pred_decision == "SHUTDOWN":
            early_warning = 1.0
        else:
            early_warning = 0.0

        explanation_score = _score_explanation(response_text)
        total_step = round(
            0.35 * risk_score + 0.3 * decision_score + 0.2 * early_warning + 0.15 * explanation_score,
            3,
        )

        # Cost model: unnecessary shutdowns are expensive, missed shutdowns near end are costly.
        if pred_decision == "SHUTDOWN" and true_risk != "high":
            total_cost += 20.0
        if pred_decision == "CONTINUE" and true_risk == "high":
            total_cost += 40.0
            mission_failed = True
        elif pred_decision == "MAINTAIN" and true_risk == "high":
            total_cost += 10.0

        step_scores.append(
            StepScore(
                step_index=idx,
                cycle=cycle,
                risk_prediction_score=risk_score,
                decision_quality_score=decision_score,
                early_warning_score=early_warning,
                explanation_quality_score=explanation_score,
                total_step_score=total_step,
            )
        )

    aggregate_score = round(
        sum(item.total_step_score for item in step_scores) / max(len(step_scores), 1), 3
    )
    mission_outcome = "failure" if mission_failed else "success"

    return {
        "aggregate_score": aggregate_score,
        "mission_outcome": mission_outcome,
        "total_cost": round(total_cost, 2),
        "per_step_scores": [item.__dict__ for item in step_scores],
    }


def save_evaluation_report(report: Dict[str, Any], output_path: Path) -> None:
    """Persist evaluation report as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
