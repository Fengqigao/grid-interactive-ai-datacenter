#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run seasonal and workload-mixture experiments and export research tables."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

import energy_optimizer as upper
import closed_loop_controller as runner


SEASON_PROFILES = [
    "Spring_Typical",
    "Summer_Typical",
    "Autumn_Typical",
    "Winter_Typical",
]

WORKLOAD_SCENARIOS = [
    "training_heavy",
    "mixed",
    "memory_and_low_power_heavy",
]

REQUIRED_WORKLOAD_FILES = {
    "task": "daily_task_instances.csv",
    "phase": "daily_phase_instances.csv",
    "upper": "upper_arrival_profile.csv",
}


def set_upper_pv_profile(profile_col: str) -> Dict[str, float]:
    """Jointly reload matching seasonal PV, DAM price, and curtailment inputs."""
    setter = getattr(upper, "set_season_profile", None)
    if setter is None:
        setter = getattr(upper, "set_pv_profile", None)
    if setter is None:
        raise RuntimeError("upper_layer module does not expose set_season_profile().")

    info = setter(profile_col, verbose=False)
    if hasattr(upper, "summarize_curtailment_profile"):
        info["curtailment_summary"] = upper.summarize_curtailment_profile()
    return {
        "season_profile": info.get("season_profile", profile_col),
        "pv_profile": info.get("pv_profile", profile_col),
        "price_profile": info.get("price_profile", profile_col),
        "pv_energy_MWh": float(info.get("pv_energy_MWh", np.sum(upper.P_pv_base) * upper.dt)),
        "pv_peak_MW": float(info.get("pv_peak_MW", np.max(upper.P_pv_base))),
        "price_mean_per_MWh": float(info.get("price_mean_per_MWh", np.mean(upper.price_base))),
        "price_min_per_MWh": float(info.get("price_min_per_MWh", np.min(upper.price_base))),
        "price_max_per_MWh": float(info.get("price_max_per_MWh", np.max(upper.price_base))),
        "price_market_region": info.get("price_market_region", "ERCOT LZ_NORTH"),
        "curtailment_summary": info.get("curtailment_summary", info.get("curtailment", {})),
    }


def resolve_workload_dir(root: Path, scenario: str) -> Path:
    """Resolve the latest V10 workload folder only.

    Required layout:
      <root>/<scenario>/daily_task_instances.csv
      <root>/<scenario>/daily_phase_instances.csv
      <root>/<scenario>/upper_arrival_profile.csv

    Legacy file names and root-level fallbacks are intentionally unsupported.
    """
    scenario_dir = (root / scenario).resolve()
    missing = [
        scenario_dir / name
        for name in REQUIRED_WORKLOAD_FILES.values()
        if not (scenario_dir / name).is_file()
    ]
    if missing:
        expected = "\n".join(
            f"  - {scenario_dir / name}"
            for name in REQUIRED_WORKLOAD_FILES.values()
        )
        found = (
            "\n".join(f"  - {x.name}" for x in scenario_dir.glob("*.csv"))
            if scenario_dir.exists()
            else "  (folder does not exist)"
        )
        raise FileNotFoundError(
            f"Latest V10 workload files are incomplete for scenario '{scenario}'.\n"
            f"Expected exactly:\n{expected}\n"
            f"CSV files currently found:\n{found}"
        )
    return scenario_dir

def validate_latest_workload_files(workload_dir: Path) -> Dict[str, int]:
    """Fail fast on schema errors before an expensive formal run."""
    task_path = workload_dir / REQUIRED_WORKLOAD_FILES["task"]
    phase_path = workload_dir / REQUIRED_WORKLOAD_FILES["phase"]
    upper_path = workload_dir / REQUIRED_WORKLOAD_FILES["upper"]
    task_df = pd.read_csv(task_path)
    phase_df = pd.read_csv(phase_path)
    upper_df = pd.read_csv(upper_path)
    task_required = {
        "task_id", "arrival_step", "initial_remaining_work", "major_category",
        "deadline_step_absolute", "required_completion_ratio", "max_wait_steps",
        "priority_weight", "sla_class", "max_pause_count",
    }
    phase_required = {"task_id", "phase_step", "theta_power_factor"}
    missing_task = sorted(task_required.difference(task_df.columns))
    missing_phase = sorted(phase_required.difference(phase_df.columns))
    if missing_task or missing_phase:
        raise ValueError(
            f"Latest workload schema check failed in {workload_dir}. "
            f"Missing task columns={missing_task}; missing phase columns={missing_phase}."
        )
    if len(upper_df) != 48:
        raise ValueError(f"{upper_path} must contain 48 half-hour rows; got {len(upper_df)}.")
    if task_df["task_id"].duplicated().any():
        raise ValueError(f"Duplicate task_id values found in {task_path}.")
    unknown_phase_tasks = set(phase_df["task_id"]) - set(task_df["task_id"])
    if unknown_phase_tasks:
        raise ValueError(f"Phase table contains task IDs absent from task table: {sorted(unknown_phase_tasks)[:10]}")
    return {
        "tasks": int(len(task_df)),
        "phase_rows": int(len(phase_df)),
        "upper_rows": int(len(upper_df)),
    }


def configure_workload_paths(workload_dir: Path, output_dir: Path) -> None:
    """Redirect the two-layer runner to a selected controlled workload folder."""
    runner.CONTROLLED_TASK_TABLE = str(workload_dir / REQUIRED_WORKLOAD_FILES["task"])
    runner.CONTROLLED_PHASE_TABLE = str(workload_dir / REQUIRED_WORKLOAD_FILES["phase"])
    runner.CONTROLLED_UPPER_ARRIVAL = str(workload_dir / REQUIRED_WORKLOAD_FILES["upper"])
    runner.OUTPUT_DIR = str(output_dir)
    os.makedirs(runner.OUTPUT_DIR, exist_ok=True)


def pct_reduction(with_feedback_value: float, no_feedback_value: float) -> float:
    """Return percent reduction from no-feedback to with-feedback.

    Positive values mean the with-feedback case is lower/better.
    A zero denominator returns 0.0 to avoid unstable percentages.
    """
    with_feedback_value = float(with_feedback_value)
    no_feedback_value = float(no_feedback_value)
    if abs(no_feedback_value) < 1e-9:
        return 0.0
    return 100.0 * (no_feedback_value - with_feedback_value) / abs(no_feedback_value)


def pct_change_from_no_feedback(with_feedback_value: float, no_feedback_value: float) -> float:
    """Return percent change from no-feedback to with-feedback.

    Positive values mean the with-feedback case is higher. This is useful for
    progress, where larger values are usually better.
    """
    with_feedback_value = float(with_feedback_value)
    no_feedback_value = float(no_feedback_value)
    if abs(no_feedback_value) < 1e-9:
        return 0.0
    return 100.0 * (with_feedback_value - no_feedback_value) / abs(no_feedback_value)


def get_summary_metric(summary: Dict[str, float], df: pd.DataFrame, key: str, column: str) -> float:
    """Read a metric from a summary dictionary, falling back to a dataframe column."""
    if key in summary:
        return float(summary[key])
    if column in df.columns:
        return float(df[column].mean())
    raise KeyError(f"Metric {key!r} and fallback column {column!r} are both unavailable.")


def summarize_case(df: pd.DataFrame, summary: Dict[str, float], season_info: Dict[str, float],
                   season: str, workload: str, output_dir: Path) -> Dict[str, float]:
    """Create one compact row for the 4x3 result matrix."""
    energy = runner.summarize_energy_side(df, method_name="With feedback")
    error_stats = runner.summarize_error_distribution(df)
    feasible_range = float(
        (
            df["max_feasible_power_avg"]
            - df["min_feasible_power_avg"]
        ).mean()
    )
    row = {
        "season": season,
        "workload_mixture": workload,
        "output_dir": str(output_dir),
        "pv_energy_MWh": season_info["pv_energy_MWh"],
        "pv_peak_MW": season_info["pv_peak_MW"],
        "price_profile": season_info.get("price_profile", season),
        "price_mean_per_MWh": season_info.get("price_mean_per_MWh", np.nan),
        "price_min_per_MWh": season_info.get("price_min_per_MWh", np.nan),
        "price_max_per_MWh": season_info.get("price_max_per_MWh", np.nan),
        "curtailment_active_hours": float(df["curtailment_active"].sum() * runner.upper.dt) if "curtailment_active" in df.columns else 0.0,
        "min_grid_import_cap_MW": float(df["curtailment_cap"].min()) if "curtailment_cap" in df.columns else float(getattr(upper, "P_grid_max", np.nan)),
        "hard_grid_cap_satisfied": bool(
            np.all(
                pd.to_numeric(df["P_grid"], errors="coerce").to_numpy()
                <= pd.to_numeric(df["curtailment_cap"], errors="coerce").to_numpy() + 1e-6
            )
        ) if "P_grid" in df.columns and "curtailment_cap" in df.columns else True,
        "max_grid_cap_margin_MW": float(
            (pd.to_numeric(df["curtailment_cap"], errors="coerce")
             - pd.to_numeric(df["P_grid"], errors="coerce")).min()
        ) if "P_grid" in df.columns and "curtailment_cap" in df.columns else np.nan,
        "mean_feasible_range_MW": feasible_range,
        "error_sample_count": int(error_stats["error_sample_count"]),
        "error_sample_resolution_min": int(error_stats["error_sample_resolution_min"]),
        "mean_tracking_error_MW": float(error_stats["mean_tracking_error"]),
        "p95_tracking_error_MW": float(error_stats["p95_tracking_error"]),
        "max_tracking_error_MW": float(error_stats["max_tracking_error"]),
        "tracking_error_rate_gt_0p25MW": float(error_stats["tracking_error_rate_gt_0p25MW"]),
        "tracking_error_rate_gt_0p5MW": float(error_stats["tracking_error_rate_gt_0p5MW"]),
        "tracking_error_rate_gt_1p0MW": float(error_stats["tracking_error_rate_gt_1p0MW"]),
        "mean_execution_tracking_error_MW": float(error_stats["mean_execution_tracking_error"]),
        "p95_execution_tracking_error_MW": float(error_stats["p95_execution_tracking_error"]),
        "max_execution_tracking_error_MW": float(error_stats["max_execution_tracking_error"]),
        "execution_tracking_error_rate_gt_0p25MW": float(error_stats["execution_tracking_error_rate_gt_0p25MW"]),
        "execution_tracking_error_rate_gt_0p5MW": float(error_stats["execution_tracking_error_rate_gt_0p5MW"]),
        "execution_tracking_error_rate_gt_1p0MW": float(error_stats["execution_tracking_error_rate_gt_1p0MW"]),
        "mean_feasibility_gap_MW": float(error_stats["mean_feasibility_gap"]),
        "p95_feasibility_gap_MW": float(error_stats["p95_feasibility_gap"]),
        "max_feasibility_gap_MW": float(error_stats["max_feasibility_gap"]),
        "feasibility_gap_rate_gt_0p25MW": float(error_stats["feasibility_gap_rate_gt_0p25MW"]),
        "feasibility_gap_rate_gt_0p5MW": float(error_stats["feasibility_gap_rate_gt_0p5MW"]),
        "feasibility_gap_rate_gt_1p0MW": float(error_stats["feasibility_gap_rate_gt_1p0MW"]),
        "mean_worker_group_scaling_per_30min": float(
            df["worker_group_scaling_sum"].mean()
            if "worker_group_scaling_sum" in df.columns else 0.0
        ),
        "mean_pause_count_per_30min": float(
            df["pause_count_sum"].mean()
            if "pause_count_sum" in df.columns else 0.0
        ),
        "mean_resume_count_per_30min": float(
            df["resume_count_sum"].mean()
            if "resume_count_sum" in df.columns else 0.0
        ),
        "cumulative_priority_weighted_deadline_violation": float(df["deadline_violations_sum"].sum()) if "deadline_violations_sum" in df.columns else 0.0,
        "wait_limit_violation_job_steps": float(df["wait_violations_sum"].sum()) if "wait_violations_sum" in df.columns else 0.0,
        "mean_deadline_aware_completion_pressure": float(df["completion_deficit_avg"].mean()) if "completion_deficit_avg" in df.columns else 0.0,
        # Backward-compatible aliases.
        "deadline_violations": float(df["deadline_violations_sum"].sum()) if "deadline_violations_sum" in df.columns else 0.0,
        "wait_violations": float(df["wait_violations_sum"].sum()) if "wait_violations_sum" in df.columns else 0.0,
        "mean_completion_deficit": float(df["completion_deficit_avg"].mean()) if "completion_deficit_avg" in df.columns else 0.0,
        "pause_budget_violations": float(df["pause_budget_violations_sum"].sum()) if "pause_budget_violations_sum" in df.columns else 0.0,
        "mean_sla_urgency": float(df["sla_urgency_avg"].mean()) if "sla_urgency_avg" in df.columns else 0.0,
        "mean_score_weight_deadline": float(df["score_weight_deadline"].mean()) if "score_weight_deadline" in df.columns else np.nan,
        "mean_score_weight_priority": float(df["score_weight_priority"].mean()) if "score_weight_priority" in df.columns else np.nan,
        "mean_score_weight_completion": float(df["score_weight_completion"].mean()) if "score_weight_completion" in df.columns else np.nan,
        "mean_score_weight_efficiency": float(df["score_weight_efficiency"].mean()) if "score_weight_efficiency" in df.columns else np.nan,
        "mean_score_weight_flexibility": float(df["score_weight_flexibility"].mean()) if "score_weight_flexibility" in df.columns else np.nan,
        "mean_score_weight_stability": float(df["score_weight_stability"].mean()) if "score_weight_stability" in df.columns else np.nan,
        "mean_progress_per_30min": float(summary.get("mean_progress_per_30min", df["progress_lower_sum"].mean())),
        "mean_backlog": float(summary.get("mean_backlog", df["backlog_lower"].mean())),
        "final_backlog": float(summary.get("final_backlog", df["backlog_lower"].iloc[-1])),
        "mean_reconfiguration_per_30min": float(summary.get("mean_reconfiguration_per_30min", df["reconf_lower_sum"].mean())),
        "upper_target_IT_energy_MWh": float(energy.get("upper_target_IT_energy_MWh", np.nan)),
        "projected_target_IT_energy_MWh": float(energy.get("projected_target_IT_energy_MWh", np.nan)),
        "realized_IT_energy_MWh": float(energy.get("realized_IT_energy_MWh", np.nan)),
        "target_realized_IT_energy_gap_MWh": float(energy.get("target_realized_IT_energy_gap_MWh", np.nan)),
        "grid_energy_MWh": float(energy["total_grid_energy_MWh"]),
        "peak_grid_import_MW": float(energy["peak_grid_import_MW"]),
        "battery_discharge_MWh": float(energy["battery_discharge_MWh"]),
        "battery_throughput_MWh": float(energy["battery_throughput_MWh"]),
        "pv_curtailment_MWh": float(energy["curtailment_MWh"]),
        "min_SOC_MWh": float(energy["min_SOC_MWh"]),
        "final_SOC_MWh": float(energy["final_SOC_MWh"]),
        "terminal_soc_target_MWh": float(summary.get("terminal_soc_target_MWh", upper.E_terminal_target)),
        "terminal_soc_error_MWh": float(summary.get(
            "terminal_soc_error_MWh",
            abs(float(energy["final_SOC_MWh"]) - float(upper.E_terminal_target)),
        )),
        "terminal_soc_within_tolerance": bool(summary.get(
            "terminal_soc_within_tolerance",
            abs(float(energy["final_SOC_MWh"]) - float(upper.E_terminal_target))
            <= float(upper.E_terminal_tolerance) + 1e-6,
        )),
                "grid_energy_cost_$": float(energy["total_grid_cost_$"]),
        "task_timeline_rows": int(summary.get("task_timeline_rows", 0)),
        "tasks_with_execution_records": int(
            summary.get("tasks_with_execution_records", 0)
        ),
        "tasks_completed": int(summary.get("tasks_completed", 0)),
        "tasks_not_admitted": int(summary.get("tasks_not_admitted", 0)),
        "sla_evaluable_tasks": int(summary.get("sla_evaluable_tasks", 0)),
        "sla_satisfied_tasks": int(summary.get("sla_satisfied_tasks", 0)),
        "sla_violated_tasks": int(summary.get("sla_violated_tasks", 0)),
        "sla_satisfaction_rate": (
            float(summary.get("sla_satisfied_tasks", 0))
            / max(float(summary.get("sla_evaluable_tasks", 0)), 1.0)
        ),
        "on_time_completion_tasks": int(summary.get("on_time_completion_tasks", 0)),
        "on_time_completion_rate": float(summary.get("on_time_completion_rate", 0.0)),
        "max_work_balance_error": float(summary.get("max_work_balance_error", 0.0)),
        "simultaneous_charge_discharge_steps": int(summary.get("simultaneous_charge_discharge_steps", 0)),
        "max_simultaneous_charge_discharge_MW": float(summary.get("max_simultaneous_charge_discharge_MW", 0.0)),
    }
    return row


def run_one_case(season: str, workload: str, workload_dir: Path, case_out: Path,
                 train_iters: int, run_no_feedback: bool, run_scoring_ablation: bool = False,
                 comparison_episodes: int = 1,
                 training_profile: str = "stable", seed: int = 2026, shared_agent=None):
    """Run one season-workload case and return compact metrics.

    When ``run_no_feedback`` is True, this function also runs the no-feedback
    ablation using the same trained lower-layer agent and writes both the raw
    ablation files and merged with-vs-no-feedback metrics into the case summary.
    """
    print("\n" + "=" * 80)
    print(f"CASE: seed={seed}, season={season}, workload={workload}")
    print("=" * 80)

    season_info = set_upper_pv_profile(season)
    configure_workload_paths(workload_dir, case_out)
    print(
        f"[DATA] season={season_info.get('season_profile', season)} | "
        f"PV={season_info['pv_profile']} | "
        f"energy={season_info['pv_energy_MWh']:.3f} MWh | "
        f"peak={season_info['pv_peak_MW']:.3f} MW | "
        f"price_profile={season_info.get('price_profile', season)} | "
        f"price={season_info.get('price_min_per_MWh', float('nan')):.3f}/"
        f"{season_info.get('price_mean_per_MWh', float('nan')):.3f}/"
        f"{season_info.get('price_max_per_MWh', float('nan')):.3f} $/MWh | "
        f"market={season_info.get('price_market_region', 'ERCOT LZ_NORTH')}"
    )

    # Override runner options for this batch run.
    runner.set_training_profile(training_profile)
    runner.set_run_options(seed=int(seed))
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    runner.TRAIN_ITERS = int(train_iters)
    runner.TRAIN_LOWER_AGENT = shared_agent is None
    runner.LOAD_CHECKPOINT = False
    runner.CHECKPOINT_PATH = str(case_out / "ppo_lower_layer_mit.pt")

    if shared_agent is not None:
        env_cfg, trace_templates, _ = runner.prepare_experiment_context()
        day_ahead_res = upper.solve_initial_day_ahead(seed=42)
        df_with, summary, final_agent, _ = runner.run_two_layer_closed_loop(
            use_feedback=True,
            agent=shared_agent,
            env_cfg=env_cfg,
            trace_templates=trace_templates,
            day_ahead_res=day_ahead_res,
            output_suffix="shared_agent",
        )
    else:
        # Exactly one offline RL training stage, followed by one closed-loop run.
        df_with, summary, final_agent, _ = runner.run_two_layer_closed_loop(
            use_feedback=True, agent=None
        )
    runner.plot_closed_loop_results(
        df_with,
        str(case_out),
        prefix="final_",
        include_execution_diagnostics=not run_no_feedback,
    )

    # Build the with-feedback summary immediately after the closed-loop run.
    # This row is required both by the optional no-feedback merge below and by
    # the final case_summary.csv export.  Keeping it here avoids an undefined
    # local variable when --skip-no-feedback is used with scheduler comparison.
    row = summarize_case(
        df_with, summary, season_info, season, workload, case_out
    )
    row["seed"] = int(seed)

    summary_no_feedback = None
    df_no_feedback = None

    # Save energy-side table for the with-feedback case; optionally add no-feedback ablation.
    if run_no_feedback:
        env_cfg, trace_templates, _ = runner.prepare_experiment_context()
        p_pv_real, price_real, _, gamma_grid_real = upper.generate_real_trajectory(seed=runner.SEED)
        day_ahead_res = upper.solve_initial_day_ahead(seed=42)

        summary_no_feedback, df_no_feedback = runner.run_ablation_no_feedback(
            env_cfg, final_agent, p_pv_real, price_real, gamma_grid_real, day_ahead_res,
            device=runner.DEVICE, trace_templates=trace_templates,
        )

        runner.plot_feedback_ablation(df_with, df_no_feedback, str(case_out))


    # Optional scoring-policy ablation on the same fixed upper-layer trajectory.
    if run_scoring_ablation:
        env_cfg_cmp, trace_templates_cmp, _ = runner.prepare_experiment_context()
        day_ahead_cmp = upper.solve_initial_day_ahead(seed=42)
        comparison = runner.run_baseline_comparison(
            env_cfg_cmp,
            day_ahead_cmp["P_plan"],
            trace_templates=trace_templates_cmp,
            agent=final_agent,
            device=runner.DEVICE,
            episodes=int(comparison_episodes),
        )
        summary_rows = []
        for policy_name, results in comparison.items():
            avg = runner.summarize_results(results, policy_name)
            summary_rows.append(avg)
        comparison_df = pd.DataFrame(summary_rows)
        comparison_df.insert(0, "seed", int(seed))
        comparison_df.insert(1, "season", season)
        comparison_df.insert(2, "workload_mixture", workload)
        comparison_df.to_csv(case_out / "scoring_policy_ablation_summary.csv", index=False)

        if "scoring_ppo" in comparison and "equal_weight" in comparison:
            ppo = runner.summarize_results(comparison["scoring_ppo"], "scoring_ppo")
            eq = runner.summarize_results(comparison["equal_weight"], "equal_weight")
            direct = {
                "seed": int(seed),
                "season": season,
                "workload_mixture": workload,
                "comparison_episodes": int(comparison_episodes),
                "ppo_total_processed_work": ppo["total_processed_work"],
                "equal_weight_total_processed_work": eq["total_processed_work"],
                "ppo_final_backlog": ppo["final_backlog"],
                "equal_weight_final_backlog": eq["final_backlog"],
                "ppo_weighted_deadline_violation_score": ppo["weighted_deadline_violation_score"],
                "equal_weight_weighted_deadline_violation_score": eq["weighted_deadline_violation_score"],
                "ppo_wait_limit_violating_job_intervals": ppo["wait_limit_violating_job_intervals"],
                "equal_weight_wait_limit_violating_job_intervals": eq["wait_limit_violating_job_intervals"],
                "ppo_total_worker_group_allocation_changes": ppo["total_worker_group_allocation_changes"],
                "equal_weight_total_worker_group_allocation_changes": eq["total_worker_group_allocation_changes"],
                "ppo_mean_post_projection_execution_error_MW": ppo["mean_post_projection_execution_error_MW"],
                "equal_weight_mean_post_projection_execution_error_MW": eq["mean_post_projection_execution_error_MW"],
                "ppo_vs_equal_weight_final_backlog_reduction_pct": pct_reduction(ppo["final_backlog"], eq["final_backlog"]),
                "ppo_vs_equal_weight_deadline_score_reduction_pct": pct_reduction(ppo["weighted_deadline_violation_score"], eq["weighted_deadline_violation_score"]),
                "ppo_vs_equal_weight_reconfiguration_reduction_pct": pct_reduction(ppo["total_worker_group_allocation_changes"], eq["total_worker_group_allocation_changes"]),
                "ppo_vs_equal_weight_processed_work_change_pct": pct_change_from_no_feedback(ppo["total_processed_work"], eq["total_processed_work"]),
            }
            pd.DataFrame([direct]).to_csv(
                case_out / "ppo_vs_equal_weight_summary.csv", index=False
            )

    # Merge no-feedback ablation metrics into the same case summary row.
    if run_no_feedback and summary_no_feedback is not None and df_no_feedback is not None:
        energy_no = runner.summarize_energy_side(df_no_feedback, method_name="No feedback")

        with_track = float(row["mean_tracking_error_MW"])
        with_track_p95 = float(row["p95_tracking_error_MW"])
        with_track_max = float(row["max_tracking_error_MW"])
        with_gap = float(row["mean_feasibility_gap_MW"])
        with_gap_p95 = float(row["p95_feasibility_gap_MW"])
        with_gap_max = float(row["max_feasibility_gap_MW"])
        with_exec = float(row["mean_execution_tracking_error_MW"])
        with_exec_p95 = float(row["p95_execution_tracking_error_MW"])
        with_exec_max = float(row["max_execution_tracking_error_MW"])
        with_progress = float(row["mean_progress_per_30min"])
        with_backlog = float(row["mean_backlog"])
        with_final_backlog = float(row["final_backlog"])
        with_reconf = float(row["mean_reconfiguration_per_30min"])

        no_error_stats = runner.summarize_error_distribution(df_no_feedback)
        no_track = float(no_error_stats["mean_tracking_error"])
        no_track_p95 = float(no_error_stats["p95_tracking_error"])
        no_track_max = float(no_error_stats["max_tracking_error"])
        no_gap = float(no_error_stats["mean_feasibility_gap"])
        no_gap_p95 = float(no_error_stats["p95_feasibility_gap"])
        no_gap_max = float(no_error_stats["max_feasibility_gap"])
        no_exec = float(no_error_stats["mean_execution_tracking_error"])
        no_exec_p95 = float(no_error_stats["p95_execution_tracking_error"])
        no_exec_max = float(no_error_stats["max_execution_tracking_error"])
        no_progress = get_summary_metric(summary_no_feedback, df_no_feedback, "mean_progress_per_30min", "progress_lower_sum")
        no_backlog = get_summary_metric(summary_no_feedback, df_no_feedback, "mean_backlog", "backlog_lower")
        no_final_backlog = float(summary_no_feedback.get("final_backlog", df_no_feedback["backlog_lower"].iloc[-1]))
        no_reconf = get_summary_metric(summary_no_feedback, df_no_feedback, "mean_reconfiguration_per_30min", "reconf_lower_sum")

        row.update({
            "no_feedback_baseline_mode": str(summary_no_feedback.get("feedback_baseline_mode", "no_execution_feedback")),
            "no_feedback_upper_receives_execution_bounds": bool(summary_no_feedback.get("upper_receives_execution_bounds", False)),
            "no_feedback_error_sample_count": int(no_error_stats["error_sample_count"]),
            "no_feedback_error_sample_resolution_min": int(no_error_stats["error_sample_resolution_min"]),
            "no_feedback_mean_tracking_error_MW": no_track,
            "no_feedback_p95_tracking_error_MW": no_track_p95,
            "no_feedback_max_tracking_error_MW": no_track_max,
            "no_feedback_tracking_error_rate_gt_0p25MW": float(no_error_stats["tracking_error_rate_gt_0p25MW"]),
            "no_feedback_tracking_error_rate_gt_0p5MW": float(no_error_stats["tracking_error_rate_gt_0p5MW"]),
            "no_feedback_tracking_error_rate_gt_1p0MW": float(no_error_stats["tracking_error_rate_gt_1p0MW"]),
            "no_feedback_mean_execution_tracking_error_MW": no_exec,
            "no_feedback_p95_execution_tracking_error_MW": no_exec_p95,
            "no_feedback_max_execution_tracking_error_MW": no_exec_max,
            "no_feedback_execution_tracking_error_rate_gt_0p25MW": float(no_error_stats["execution_tracking_error_rate_gt_0p25MW"]),
            "no_feedback_execution_tracking_error_rate_gt_0p5MW": float(no_error_stats["execution_tracking_error_rate_gt_0p5MW"]),
            "no_feedback_execution_tracking_error_rate_gt_1p0MW": float(no_error_stats["execution_tracking_error_rate_gt_1p0MW"]),
            "no_feedback_mean_feasibility_gap_MW": no_gap,
            "no_feedback_p95_feasibility_gap_MW": no_gap_p95,
            "no_feedback_max_feasibility_gap_MW": no_gap_max,
            "no_feedback_feasibility_gap_rate_gt_0p25MW": float(no_error_stats["feasibility_gap_rate_gt_0p25MW"]),
            "no_feedback_feasibility_gap_rate_gt_0p5MW": float(no_error_stats["feasibility_gap_rate_gt_0p5MW"]),
            "no_feedback_feasibility_gap_rate_gt_1p0MW": float(no_error_stats["feasibility_gap_rate_gt_1p0MW"]),
            "no_feedback_mean_progress_per_30min": no_progress,
            "no_feedback_mean_backlog": no_backlog,
            "no_feedback_final_backlog": no_final_backlog,
            "no_feedback_mean_reconfiguration_per_30min": no_reconf,
            "no_feedback_grid_energy_MWh": float(energy_no["total_grid_energy_MWh"]),
            "no_feedback_peak_grid_import_MW": float(energy_no["peak_grid_import_MW"]),
            "no_feedback_battery_discharge_MWh": float(energy_no["battery_discharge_MWh"]),
            "no_feedback_battery_throughput_MWh": float(energy_no["battery_throughput_MWh"]),
            "no_feedback_final_SOC_MWh": float(energy_no["final_SOC_MWh"]),
            "no_feedback_terminal_soc_error_MWh": float(summary_no_feedback.get(
                "terminal_soc_error_MWh",
                abs(float(energy_no["final_SOC_MWh"]) - float(upper.E_terminal_target)),
            )),
            "no_feedback_terminal_soc_within_tolerance": bool(summary_no_feedback.get(
                "terminal_soc_within_tolerance",
                abs(float(energy_no["final_SOC_MWh"]) - float(upper.E_terminal_target))
                <= float(upper.E_terminal_tolerance) + 1e-6,
            )),
            "no_feedback_grid_energy_cost_$": float(energy_no["total_grid_cost_$"]),
            "tracking_error_reduction_pct": pct_reduction(with_track, no_track),
            "p95_tracking_error_reduction_pct": pct_reduction(with_track_p95, no_track_p95),
            "max_tracking_error_reduction_pct": pct_reduction(with_track_max, no_track_max),
            "execution_tracking_error_reduction_pct": pct_reduction(with_exec, no_exec),
            "p95_execution_tracking_error_reduction_pct": pct_reduction(with_exec_p95, no_exec_p95),
            "max_execution_tracking_error_reduction_pct": pct_reduction(with_exec_max, no_exec_max),
            "feasibility_gap_reduction_pct": pct_reduction(with_gap, no_gap),
            "p95_feasibility_gap_reduction_pct": pct_reduction(with_gap_p95, no_gap_p95),
            "max_feasibility_gap_reduction_pct": pct_reduction(with_gap_max, no_gap_max),
            "progress_change_pct": pct_change_from_no_feedback(with_progress, no_progress),
            "mean_backlog_reduction_pct": pct_reduction(with_backlog, no_backlog),
            "final_backlog_reduction_pct": pct_reduction(with_final_backlog, no_final_backlog),
            "reconfiguration_reduction_pct": pct_reduction(with_reconf, no_reconf),
        })

    case_rows = [{**row, "method": "with_feedback"}]
    if run_no_feedback and summary_no_feedback is not None and df_no_feedback is not None:
        no_row = summarize_case(
            df_no_feedback, summary_no_feedback, season_info, season, workload, case_out
        )
        no_row["method"] = "no_feedback"
        case_rows.append(no_row)
    pd.DataFrame(case_rows).to_csv(case_out / "case_summary.csv", index=False)
    return row, final_agent

def export_paper_tables(matrix_df: pd.DataFrame, out_dir: Path) -> None:
    """Export one full table and three compact reporting tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix_df.to_csv(out_dir / "all_cases_full_summary.csv", index=False)

    execution_cols = [
        "season", "workload_mixture", "mean_feasible_range_MW",
        "error_sample_count", "error_sample_resolution_min",
        "mean_tracking_error_MW", "p95_tracking_error_MW", "max_tracking_error_MW",
        "tracking_error_rate_gt_0p25MW", "tracking_error_rate_gt_0p5MW", "tracking_error_rate_gt_1p0MW",
        "mean_execution_tracking_error_MW", "p95_execution_tracking_error_MW", "max_execution_tracking_error_MW",
        "execution_tracking_error_rate_gt_0p25MW", "execution_tracking_error_rate_gt_0p5MW", "execution_tracking_error_rate_gt_1p0MW",
        "mean_feasibility_gap_MW", "p95_feasibility_gap_MW", "max_feasibility_gap_MW",
        "feasibility_gap_rate_gt_0p25MW", "feasibility_gap_rate_gt_0p5MW", "feasibility_gap_rate_gt_1p0MW",
        "mean_progress_per_30min",
        "mean_backlog", "final_backlog", "mean_reconfiguration_per_30min",
        "cumulative_priority_weighted_deadline_violation",
        "wait_limit_violation_job_steps",
        "mean_deadline_aware_completion_pressure",
        "mean_pause_count_per_30min", "mean_resume_count_per_30min",
        "tasks_completed", "tasks_not_admitted",
        "sla_evaluable_tasks", "sla_satisfaction_rate",
        "on_time_completion_tasks", "on_time_completion_rate",
    ]
    matrix_df[[c for c in execution_cols if c in matrix_df.columns]].to_csv(
        out_dir / "paper_table_execution_summary.csv", index=False
    )

    energy_cols = [
        "season", "workload_mixture", "pv_energy_MWh",
        "upper_target_IT_energy_MWh", "projected_target_IT_energy_MWh",
        "realized_IT_energy_MWh", "target_realized_IT_energy_gap_MWh",
        "grid_energy_MWh",
        "peak_grid_import_MW", "hard_grid_cap_satisfied",
        "max_grid_cap_margin_MW", "battery_throughput_MWh",
        "pv_curtailment_MWh", "min_SOC_MWh", "final_SOC_MWh",
        "simultaneous_charge_discharge_steps",
        "max_simultaneous_charge_discharge_MW",
        "grid_energy_cost_$",
    ]
    matrix_df[[c for c in energy_cols if c in matrix_df.columns]].to_csv(
        out_dir / "paper_table_energy_summary.csv", index=False
    )

    ablation_cols = [
        "season", "workload_mixture",
        "mean_tracking_error_MW", "no_feedback_mean_tracking_error_MW", "tracking_error_reduction_pct",
        "p95_tracking_error_MW", "no_feedback_p95_tracking_error_MW", "p95_tracking_error_reduction_pct",
        "max_tracking_error_MW", "no_feedback_max_tracking_error_MW", "max_tracking_error_reduction_pct",
        "tracking_error_rate_gt_0p25MW", "no_feedback_tracking_error_rate_gt_0p25MW",
        "tracking_error_rate_gt_0p5MW", "no_feedback_tracking_error_rate_gt_0p5MW",
        "tracking_error_rate_gt_1p0MW", "no_feedback_tracking_error_rate_gt_1p0MW",
        "mean_execution_tracking_error_MW", "no_feedback_mean_execution_tracking_error_MW", "execution_tracking_error_reduction_pct",
        "p95_execution_tracking_error_MW", "no_feedback_p95_execution_tracking_error_MW", "p95_execution_tracking_error_reduction_pct",
        "max_execution_tracking_error_MW", "no_feedback_max_execution_tracking_error_MW", "max_execution_tracking_error_reduction_pct",
        "mean_feasibility_gap_MW", "no_feedback_mean_feasibility_gap_MW", "feasibility_gap_reduction_pct",
        "p95_feasibility_gap_MW", "no_feedback_p95_feasibility_gap_MW", "p95_feasibility_gap_reduction_pct",
        "max_feasibility_gap_MW", "no_feedback_max_feasibility_gap_MW", "max_feasibility_gap_reduction_pct",
        "feasibility_gap_rate_gt_0p25MW", "no_feedback_feasibility_gap_rate_gt_0p25MW",
        "feasibility_gap_rate_gt_0p5MW", "no_feedback_feasibility_gap_rate_gt_0p5MW",
        "feasibility_gap_rate_gt_1p0MW", "no_feedback_feasibility_gap_rate_gt_1p0MW",
        "mean_progress_per_30min", "no_feedback_mean_progress_per_30min",
        "progress_change_pct",
        "mean_backlog", "no_feedback_mean_backlog",
        "mean_backlog_reduction_pct",
        "final_backlog", "no_feedback_final_backlog",
        "final_backlog_reduction_pct",
        "mean_reconfiguration_per_30min",
        "no_feedback_mean_reconfiguration_per_30min",
        "reconfiguration_reduction_pct",
        "grid_energy_MWh", "no_feedback_grid_energy_MWh",
        "grid_energy_cost_$", "no_feedback_grid_energy_cost_$",
    ]
    available = [c for c in ablation_cols if c in matrix_df.columns]
    if len(available) > 2:
        matrix_df[available].to_csv(out_dir / "feedback_ablation_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPU scheduling and energy management experiments (one example scenario included).")
    parser.add_argument("--workload-root", type=str, default="data/workloads",
                        help="Root folder containing workload scenario subfolders; mixed is included.")
    parser.add_argument("--out-dir", type=str, default="results/matrix",
                        help="Batch output folder.")
    parser.add_argument("--training-profile", choices=["fast", "stable", "final"], default="fast",
                        help="fast/stable/final differ only in the one-stage PPO training effort.")
    parser.add_argument("--train-iters", type=int, default=None,
                        help="PPO training iterations per trained workload policy. Defaults to the selected profile (300 for final).")
    parser.add_argument("--seasons", type=str, default="Spring_Typical",
                        help="Comma-separated seasonal profile columns; Spring_Typical is included.")
    parser.add_argument("--workloads", type=str, default="mixed",
                        help="Comma-separated workload scenario folder names.")
    parser.add_argument("--run-no-feedback", dest="run_no_feedback", action="store_true", default=False,
                        help="Run no-feedback ablation. Disabled by default during upper-layer validation.")
    parser.add_argument("--skip-no-feedback", dest="run_no_feedback", action="store_false",
                        help="Explicitly skip no-feedback ablation.")
    parser.add_argument("--run-scoring-ablation", action="store_true", default=False,
                        help="Run scoring PPO, equal-weight, SLA-priority, and FIFO on the same fixed upper trajectory.")
    parser.add_argument("--comparison-episodes", type=int, default=1,
                        help="Repeated scheduler-comparison episodes. Use 1 for a deterministic controlled trace; use >1 only when evaluation randomness is intentionally enabled.")
    parser.add_argument("--seeds", type=str, default="2026",
                        help="Comma-separated independent training seeds, e.g. 2026,2027,2028.")
    parser.add_argument("--reuse-agent-across-seasons", action="store_true", default=True,
                        help="Train once per workload and reuse the frozen agent across seasons (default).")
    parser.add_argument("--retrain-each-season", dest="reuse_agent_across_seasons", action="store_false",
                        help="Train a separate agent for every season.")
    args = parser.parse_args()

    profile_defaults = runner.set_training_profile(args.training_profile)
    train_iters = int(args.train_iters if args.train_iters is not None else profile_defaults['train_iters'])

    base_dir = Path(runner.BASE_DIR).resolve()
    workload_root = Path(args.workload_root)
    if not workload_root.is_absolute():
        workload_root = base_dir / workload_root
    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = base_dir / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    run_manifest = {
        "training_profile": args.training_profile,
        "train_iters": train_iters,
        "reuse_agent_across_seasons": bool(args.reuse_agent_across_seasons),
        "run_no_feedback": bool(args.run_no_feedback),
        "no_feedback_baseline": "no_execution_feedback",
        "run_scoring_ablation": bool(args.run_scoring_ablation),
        "comparison_episodes": int(args.comparison_episodes),
        "workload_root": str(workload_root.resolve()),
        "output_root": str(out_root.resolve()),
        "seeds": [int(x.strip()) for x in args.seeds.split(",") if x.strip()],
        "workload_schema": REQUIRED_WORKLOAD_FILES,
    }
    with open(out_root / "formal_run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(run_manifest, f, indent=2)

    seasons = [x.strip() for x in args.seasons.split(",") if x.strip()]
    workloads = [x.strip() for x in args.workloads.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer seed.")

    rows: List[Dict[str, float]] = []
    scoring_seed_tables: List[pd.DataFrame] = []
    for seed in seeds:
        for workload in workloads:
          workload_dir = resolve_workload_dir(workload_root, workload)
          workload_info = validate_latest_workload_files(workload_dir)
          print(f"[WORKLOAD] {workload}: {workload_info['tasks']} tasks, "
                f"{workload_info['phase_rows']} phase rows, 48 upper-layer rows")
          shared_agent = None
          for season_index, season in enumerate(seasons):
              case_out = out_root / f"seed_{seed}" / workload / season
              case_out.mkdir(parents=True, exist_ok=True)
              try:
                  row, trained_agent = run_one_case(
                      season=season,
                      workload=workload,
                      workload_dir=workload_dir,
                      case_out=case_out,
                      train_iters=train_iters,
                      run_no_feedback=args.run_no_feedback,
                      run_scoring_ablation=args.run_scoring_ablation,
                      comparison_episodes=args.comparison_episodes,
                      training_profile=args.training_profile,
                      seed=seed,
                      shared_agent=shared_agent if args.reuse_agent_across_seasons else None,
                  )
                  if args.reuse_agent_across_seasons and shared_agent is None:
                      shared_agent = trained_agent
                  rows.append(row)
                  scoring_path = case_out / "scoring_policy_ablation_summary.csv"
                  if scoring_path.exists():
                      scoring_seed_tables.append(pd.read_csv(scoring_path))
                  pd.DataFrame(rows).to_csv(out_root / "all_cases_running_summary.csv", index=False)
              except Exception as exc:
                  error_row = {
                      "seed": int(seed),
                      "season": season,
                      "workload_mixture": workload,
                      "output_dir": str(case_out),
                      "error": repr(exc),
                  }
                  rows.append(error_row)
                  pd.DataFrame(rows).to_csv(out_root / "all_cases_running_summary.csv", index=False)
                  print(f"ERROR in case seed={seed}, season={season}, workload={workload}: {exc}")
                  raise
    if scoring_seed_tables:
        scoring_all = pd.concat(scoring_seed_tables, ignore_index=True)
        scoring_all.to_csv(out_root / "scoring_policy_multiseed_raw.csv", index=False)
        id_cols = [c for c in ["season", "workload_mixture", "policy"] if c in scoring_all.columns]
        numeric_cols = [c for c in scoring_all.select_dtypes(include=[np.number]).columns if c != "seed"]
        grouped = scoring_all.groupby(id_cols, dropna=False)[numeric_cols].agg(["mean", "std"]).reset_index()
        grouped.columns = [
            "_".join([str(x) for x in col if str(x)]) if isinstance(col, tuple) else str(col)
            for col in grouped.columns
        ]
        grouped.to_csv(out_root / "scoring_policy_multiseed_mean_std.csv", index=False)

    matrix_df = pd.DataFrame(rows)
    export_paper_tables(matrix_df, out_root)
    print("\n" + "=" * 80)
    print("4-season x 3-workload batch completed.")
    print(f"Results saved to: {out_root}")
    print("Key files:")
    print(f"  {out_root / 'all_cases_full_summary.csv'}")
    print(f"  {out_root / 'paper_table_execution_summary.csv'}")
    print(f"  {out_root / 'paper_table_energy_summary.csv'}")
    if args.run_no_feedback:
        print(f"  {out_root / 'feedback_ablation_summary.csv'}")
        print(f"  {out_root / 'feedback_ablation_summary.csv'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
