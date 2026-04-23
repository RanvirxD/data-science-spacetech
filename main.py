"""Main pipeline for spacecraft mission AI agent evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from evaluation.evaluator import evaluate_run, save_evaluation_report
from scripts.data_loader import (
    DataLoaderConfig,
    load_cmapss_csv,
    select_engine_trajectory,
    to_time_series_steps,
)
from scripts.llm_runner import AgentConfig, build_agent
from scripts.logger import log_step_response
from scripts.mission_simulator import generate_mission_steps, save_steps_json
from scripts.prompt_engine import build_prompt, load_base_prompt
from utils.config import AppConfig, load_config
from utils.visualization import save_sensor_decision_plot


def run_pipeline(config: AppConfig) -> Path:
    """Run end-to-end mission simulation, inference, and evaluation."""
    dataset = load_cmapss_csv(DataLoaderConfig(dataset_path=config.dataset_path, normalize=True))
    trajectory = select_engine_trajectory(dataset, config.engine_id)

    base_steps = to_time_series_steps(trajectory, max_steps=config.number_of_steps)
    mission_steps = generate_mission_steps(
        base_steps=base_steps,
        noise_level=config.noise_level,
        missing_rate=config.missing_rate,
    )
    save_steps_json(mission_steps, config.steps_dir)

    prompt_template = load_base_prompt(config.prompt_template_path)
    agent = build_agent(
        AgentConfig(
            agent_type=config.agent_type,
            model_name=config.model_name,
        )
    )

    response_records: List[dict] = []
    for step_index, step in enumerate(mission_steps, start=1):
        prompt = build_prompt(prompt_template, step)
        response = agent.generate(prompt)
        record = log_step_response(
            output_dir=config.responses_dir,
            step_index=step_index,
            agent_name=agent.name,
            step_payload=step,
            response_text=response,
        )
        response_records.append(record)

    final_cycle = int(trajectory["cycle"].max())
    report = evaluate_run(
        steps=mission_steps,
        response_records=response_records,
        final_cycle=final_cycle,
    )
    save_evaluation_report(report, config.report_path)

    if config.enable_plot:
        save_sensor_decision_plot(
            mission_steps,
            response_records,
            config.outputs_dir / "sensor_vs_decision.png",
        )

    return config.report_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Mission AI agent evaluation pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    report_path = run_pipeline(config)
    print(f"Evaluation completed. Report saved at: {report_path}")


if __name__ == "__main__":
    main()
