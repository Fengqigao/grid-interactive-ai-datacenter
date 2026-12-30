from __future__ import annotations

"""
Alibaba-Cloud-inspired execution-layer abstraction.

The numerical scale of the original model is preserved:
- one scheduling unit is an aggregate elastic worker group;
- one worker group represents 100 homogeneous GPU-enabled worker replicas;
- each physical worker is calibrated at approximately 1.2 kW;
- therefore one worker group is 0.12 MW and 64 groups represent about
  6,400 workers and 7.68 MW of dynamic IT power.

The execution model adds:
- queue labels inherited from the existing task metadata,
- minimum positive allocations derived only from each task's existing flex_level,
- elastic min/max worker-group bounds derived only from existing nominal size
  and flex_level,
- scale cooldown and scale-in/scale-out overhead.

The existing controlled task tables remain the single source of truth for:
arrival times, workload mixture, task category, alpha, beta, remaining work,
nominal GPU blocks, phase power factors, and flex_level.
"""

# 4-season x 3-workload batch compatibility note (single-training V8):
# This lower-layer module is intentionally unchanged. It already loads different
# controlled MIT workload task/phase tables through paths provided by the
# two-layer runner, so no season/workload-specific logic is needed here.

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import random
from dataclasses import dataclass, replace
from typing import Dict, List, Tuple, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Dirichlet


# =========================================================
# 1. Configurations
# =========================================================
@dataclass
class EnvConfig:
    """
    GPU-level lower-layer constrained scheduling environment.

    Unit convention:
    - Power: MW
    - Time: hour
    - Work: abstract AI training units

    Main idea:
    The upper layer provides a power budget trajectory.
    The lower layer dynamically allocates GPUs to elastic AI training jobs.

    Note:
    Battery dispatch and scheduled grid-event support are handled in the upper-layer
    energy-management model.  This lower layer only returns realized power, backlog,
    and feasible power ranges for closed-loop feedback.
    """
    dt: float = 0.25
    episode_len: int = 96          # 24 hours at 15-min steps

    gpu_total: int = 64
    idle_power: float = 1.5
    # Backward-compatible internal name. Semantically this is now the
    # aggregate power of one elastic worker group, not one physical GPU.
    power_per_gpu: float = 0.12    # MW per worker group
    workers_per_group: int = 100
    physical_worker_power_kw: float = 1.2
    worker_group_overhead_fraction: float = 0.0

    # ACK/PAI-inspired execution controls.
    default_queue_name: str = "default"
    scale_cooldown_steps: int = 2  # one full 15-min hold step after a scaling action
    enforce_gang_minimum: bool = False
    allow_running_job_pause: bool = True
    pause_resume_enabled: bool = True
    checkpoint_power_factor: float = 0.55
    use_waiting_pool: bool = True
    pause_event_weight: float = 4.0
    resume_event_weight: float = 3.0
    lambda_pause: float = 0.20
    lambda_resume: float = 0.15
    use_feasibility_aware_tracking: bool = True

    gpu_levels: Tuple[int, ...] = (0, 1, 2, 4, 6, 8, 12, 16)

    # Tracking tolerances and diagnostic excess metrics (reward-only PPO)
    track_tol_soft: float = 0.40
    track_tol_hard: float = 1.00
    d_track: float = 0.0           # deprecated; retained only for checkpoint/config compatibility

    # Reconfiguration limit per step per job
    delta_gpu_max: int = 4
    # Diagnostic threshold for excessive per-step execution change.
    # Hard legality is enforced by the deterministic allocator; this threshold
    # is used only in reward shaping and reporting.
    reconf_step_limit: float = 6.0
    d_reconf: float = 0.0           # deprecated; retained for compatibility
    use_reconf_dual: bool = False

    # Job arrivals
    max_new_jobs_per_step: int = 1
    work_mean: float = 8.0
    work_std: float = 2.0
    flex_levels: Tuple[int, ...] = (0, 1, 2, 3)

    # Progress model parameters
    alpha_min: float = 0.8
    alpha_max: float = 1.2
    beta_min: float = 0.55
    beta_max: float = 0.85

    # Reward weights
    lambda_track_sq: float = 12.0
    lambda_backlog_abs: float = 0.03
    lambda_progress: float = 1.5
    lambda_reconf: float = 0.08
    lambda_reconf_excess: float = 0.25
    lambda_terminal_backlog: float = 2.0
    lambda_hard_track: float = 35.0   # additional penalty beyond hard tracking tolerance

    # SLA-aware service-quality penalties.
    lambda_sla_urgency: float = 0.08
    lambda_deadline_violation: float = 25.0
    lambda_wait_violation: float = 12.0
    lambda_completion_deficit: float = 6.0
    lambda_pause_budget_violation: float = 10.0

    # Force power tracking by post-processing GPU allocation.
    # Keep True for engineering feasibility; set False for pure-RL ablation.
    force_power_tracking: bool = True
    power_tracking_tolerance: float = 0.25  # MW

    seed: int = 2026

    # MIT trace-driven workload construction.
    # When trace templates are provided to GPUDataCenterScoringEnv, these synthetic
    # parameters are only used as a fallback.
    mit_scale_factor: int = 4           # 1 MIT V100 job -> 4 simulated GPU blocks
    mit_workload_scale: float = 1.0     # scale W_j^0 = scale * g_nom * runtime_h
    mit_interarrival_steps: int = 4     # default spacing between repeated trace templates
    mit_repetitions: int = 24           # repeat the two templates across one day


    @property
    def worker_group_total(self) -> int:
        return int(self.gpu_total)

    @property
    def power_per_worker_group(self) -> float:
        return float(self.power_per_gpu)

    @property
    def represented_physical_workers(self) -> int:
        return int(self.gpu_total * self.workers_per_group)


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2

    # Lower entropy than the original version for more stable convergence.
    ent_coef: float = 0.03
    ent_coef_decay: float = 0.99

    lr_policy: float = 1e-4
    lr_value: float = 2e-4
    lr_dual: float = 0.0  # reward-only PPO; no Lagrange-multiplier update
    epochs: int = 4
    batch_size: int = 256
    rollout_steps: int = 4096
    max_grad_norm: float = 1.0

    mu_track_init: float = 0.0
    mu_reconf_init: float = 0.0
    mu_min: float = 0.0
    mu_max: float = 2.0


def make_ppo_preset(profile: str = "stable") -> PPOConfig:
    """Return debug, stabilized, or final PPO settings."""
    profile = str(profile).strip().lower()

    if profile == "fast":
        return PPOConfig(
            lr_policy=1e-4, lr_value=2e-4, lr_dual=0.0,
            epochs=3, batch_size=256, rollout_steps=2048,
            ent_coef=0.02, ent_coef_decay=0.995,
            mu_track_init=0.0, mu_reconf_init=0.0,
            mu_min=0.0, mu_max=2.0,
        )

    if profile == "stable":
        return PPOConfig(
            lr_policy=7e-5, lr_value=1.5e-4, lr_dual=0.0,
            epochs=6, batch_size=256, rollout_steps=4096,
            ent_coef=0.012, ent_coef_decay=0.997,
            mu_track_init=0.0, mu_reconf_init=0.0,
            mu_min=0.0, mu_max=2.0,
        )

    if profile == "final":
        return PPOConfig(
            lr_policy=5e-5, lr_value=1e-4, lr_dual=0.0,
            epochs=8, batch_size=256, rollout_steps=8192,
            ent_coef=0.008, ent_coef_decay=0.998,
            mu_track_init=0.0, mu_reconf_init=0.0,
            mu_min=0.0, mu_max=2.0,
        )

    raise ValueError("profile must be 'fast', 'stable', or 'final'")


@dataclass
class TraceJobTemplate:
    """One concrete daily task instance loaded from daily_task_instances.csv."""
    arrival_step: int
    remaining_work: float
    flex_level: int
    alpha: float
    beta: float
    nominal_gpus: int
    runtime_min: float
    mean_gpu_util: float
    mean_power_w: float
    mean_mem_used_mib: float
    job_type: str = "mit_trace"
    source_path: str = ""
    source_task_id: int = -1
    major_category: str = "mixed"
    bound_type: str = "mixed"
    mean_theta: float = 1.0
    mean_memory_factor: float = 0.0
    phase_theta: Tuple[float, ...] = ()
    phase_util: Tuple[float, ...] = ()
    phase_memory: Tuple[float, ...] = ()
    phase_labels: Tuple[str, ...] = ()

    # Execution capability from the rebalanced template library.
    min_worker_groups: int = 1
    max_worker_groups: int = 16
    preferred_worker_groups: int = 4
    allowed_worker_levels: Tuple[int, ...] = ()
    max_scale_step: int = 4
    scaling_capability: str = "elastic"
    pause_capability: str = "none"
    base_preemptible: bool = False
    preemptible: bool = False
    checkpoint_class: str = "none"
    checkpoint_overhead_steps: int = 0

    # Daily-instance / SLA metadata.
    carry_in_flag: bool = False
    initial_progress_ratio: float = 0.0
    priority_class: str = "normal"
    priority_weight: float = 1.0
    sla_class: str = "standard"
    deadline_step_absolute: int = 10**9
    max_wait_steps: int = 96
    required_completion_ratio: float = 1.0
    max_pause_count: int = 0


def _project_to_gpu_level(value: float, levels: Sequence[int]) -> int:
    """Project a continuous/scaled GPU demand onto the discrete GPU-block set."""
    levels = list(levels)
    return int(min(levels, key=lambda x: abs(x - value)))


def _classify_mit_job(runtime_min: float, mean_util: float, p90_util: float) -> Tuple[str, int, float]:
    """Return (job_type, flex_level, beta) from trace statistics."""
    if mean_util < 10.0 and p90_util < 20.0:
        return "debug_or_idle", 0, 0.55
    if runtime_min < 15.0:
        return "short_bursty_training", 1, 0.65
    if mean_util >= 70.0:
        return "long_stable_training", 2, 0.80
    return "medium_training", 2, 0.72


def load_mit_gpu_trace_template(
    csv_path: str,
    arrival_step: int,
    cfg: Optional[EnvConfig] = None,
    scale_factor: Optional[int] = None,
    workload_scale: Optional[float] = None,
    original_gpu_count: int = 1,
) -> TraceJobTemplate:
    """Convert one MIT single-GPU CSV trace into one GPU-block job template.

    The workload size is constructed in block-hours:
        W_j^0 = workload_scale * g_nom * runtime_h
    and alpha is chosen so that phi_j(g_nom) ~= g_nom at nominal allocation:
        alpha_j = g_nom^(1 - beta_j).
    """
    cfg = cfg or EnvConfig()
    scale_factor = cfg.mit_scale_factor if scale_factor is None else scale_factor
    workload_scale = cfg.mit_workload_scale if workload_scale is None else workload_scale

    df = pd.read_csv(csv_path)
    if "timestamp" not in df.columns:
        raise ValueError(f"MIT trace {csv_path!r} must contain a timestamp column.")
    if "utilization_gpu_pct" not in df.columns or "power_draw_W" not in df.columns:
        raise ValueError(f"MIT trace {csv_path!r} must contain utilization_gpu_pct and power_draw_W.")

    runtime_min = float((df["timestamp"].max() - df["timestamp"].min()) / 60.0)
    # Fallback for rounded timestamps or degenerate small files.
    if runtime_min <= 0:
        runtime_min = float(len(df) * 0.1 / 60.0)
    runtime_h = max(runtime_min / 60.0, cfg.dt)  # avoid zero-step jobs in 15-min control.

    mean_util = float(df["utilization_gpu_pct"].mean())
    p90_util = float(df["utilization_gpu_pct"].quantile(0.90))
    mean_power = float(df["power_draw_W"].mean())
    mean_mem = float(df.get("memory_used_MiB", pd.Series([0.0])).mean())

    g_nom = _project_to_gpu_level(scale_factor * original_gpu_count, cfg.gpu_levels)
    g_nom = max(1, g_nom)
    job_type, flex_level, beta = _classify_mit_job(runtime_min, mean_util, p90_util)
    remaining_work = float(workload_scale * g_nom * runtime_h)
    alpha = float(g_nom ** (1.0 - beta))

    return TraceJobTemplate(
        arrival_step=int(arrival_step),
        remaining_work=remaining_work,
        flex_level=int(flex_level),
        alpha=alpha,
        beta=float(beta),
        nominal_gpus=int(g_nom),
        runtime_min=runtime_min,
        mean_gpu_util=mean_util,
        mean_power_w=mean_power,
        mean_mem_used_mib=mean_mem,
        job_type=job_type,
        source_path=str(csv_path),
    )


def build_mit_trace_templates(
    trace_csv_paths: Sequence[str],
    cfg: Optional[EnvConfig] = None,
    episode_len: Optional[int] = None,
    repetitions: Optional[int] = None,
    interarrival_steps: Optional[int] = None,
    scale_factor: Optional[int] = None,
    workload_scale: Optional[float] = None,
    seed: int = 2026,
    jitter_steps: int = 0,
) -> List[TraceJobTemplate]:
    """Build a one-day trace-driven arrival schedule from a few MIT traces.

    With only two single-GPU traces, this function repeatedly samples them as
    workload templates and places arrivals across the 96 lower-layer steps.
    This preserves trace-calibrated runtime/utilization/job-size information
    while scaling to the simulated 64-block AI data center.
    """
    cfg = cfg or EnvConfig()
    episode_len = cfg.episode_len if episode_len is None else episode_len
    repetitions = cfg.mit_repetitions if repetitions is None else repetitions
    interarrival_steps = cfg.mit_interarrival_steps if interarrival_steps is None else interarrival_steps
    rng = np.random.default_rng(seed)

    paths = [str(x) for x in trace_csv_paths]
    if not paths:
        return []

    templates: List[TraceJobTemplate] = []
    for i in range(repetitions):
        path = paths[i % len(paths)]
        base_step = min(episode_len - 1, i * interarrival_steps)
        if jitter_steps > 0:
            base_step = int(np.clip(base_step + rng.integers(-jitter_steps, jitter_steps + 1), 0, episode_len - 1))
        tpl = load_mit_gpu_trace_template(
            csv_path=path,
            arrival_step=base_step,
            cfg=cfg,
            scale_factor=scale_factor,
            workload_scale=workload_scale,
            original_gpu_count=1,
        )
        templates.append(tpl)

    templates.sort(key=lambda x: x.arrival_step)
    return templates


def _parse_profile_string(value, default: float = 1.0) -> Tuple[float, ...]:
    """Parse profile strings such as '0.5|0.7|1.0' into a tuple."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ()
    text = str(value).strip()
    if not text:
        return ()
    out = []
    for item in text.split("|"):
        try:
            out.append(float(item))
        except Exception:
            out.append(float(default))
    return tuple(out)


def _parse_label_profile(value) -> Tuple[str, ...]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ()
    text = str(value).strip()
    if not text:
        return ()
    return tuple(x.strip() for x in text.split("|"))



def _parse_bool(value, default: bool = False) -> bool:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return bool(default)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "t"}:
        return True
    if text in {"0", "false", "no", "n", "f", ""}:
        return False
    return bool(default)


def _parse_int_profile(value) -> Tuple[int, ...]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ()
    text = str(value).strip()
    if not text:
        return ()
    values = []
    for item in text.replace(",", "|").split("|"):
        item = item.strip()
        if item:
            values.append(int(float(item)))
    return tuple(sorted(set(values)))


def load_controlled_mit_job_templates(
    task_table_path: str,
    phase_table_path: str,
    cfg: Optional[EnvConfig] = None,
) -> List[TraceJobTemplate]:
    """Load clean V10 final daily task and phase instance tables."""
    cfg = cfg or EnvConfig()
    task_df = pd.read_csv(task_table_path)
    phase_df = pd.read_csv(phase_table_path)

    if "task_id" not in task_df.columns or "task_id" not in phase_df.columns:
        raise ValueError("Both daily task and phase tables must contain task_id.")
    if "arrival_step" not in task_df.columns:
        raise ValueError("Daily task table must contain arrival_step.")

    phase_by_task = {
        int(k): v.sort_values("phase_step").copy()
        for k, v in phase_df.groupby("task_id")
    }
    templates: List[TraceJobTemplate] = []

    for _, row in task_df.sort_values(["arrival_step", "task_id"]).iterrows():
        tid = int(row["task_id"])
        ph = phase_by_task.get(tid)

        if ph is not None and len(ph) > 0:
            phase_theta = tuple(np.clip(
                ph.get("theta_power_factor", pd.Series([1.0])).to_numpy(dtype=float),
                0.10, 1.0
            ))
            phase_util = tuple(np.clip(
                ph.get("util_factor", pd.Series([1.0])).to_numpy(dtype=float),
                0.0, 1.0
            ))
            phase_memory = tuple(np.clip(
                ph.get("memory_factor", pd.Series([0.0])).to_numpy(dtype=float),
                0.0, 1.0
            ))
            phase_labels = tuple(str(x) for x in
                                 ph.get("phase_label", pd.Series(["unknown"])).to_list())
        else:
            phase_theta = _parse_profile_string(
                row.get("power_factor_profile", ""),
                default=float(row.get("mean_theta", 1.0)),
            )
            phase_util = _parse_profile_string(
                row.get("util_factor_profile", ""),
                default=max(0.1, float(row.get("mean_gpu_util_pct", 50.0)) / 100.0),
            )
            phase_memory = _parse_profile_string(
                row.get("memory_factor_profile", ""),
                default=float(row.get("mean_memory_util_pct", 0.0)) / 100.0,
            )
            phase_labels = _parse_label_profile(row.get("phase_label_profile", ""))

        nominal = int(row.get("nominal_gpu_blocks", row.get("nominal_gpus", 4)))
        allowed = _parse_int_profile(row.get("allowed_worker_levels", ""))
        min_groups = int(row.get(
            "effective_min_worker_groups",
            row.get("min_worker_groups", max(1, nominal))
        ))
        max_groups = int(row.get(
            "effective_max_worker_groups",
            row.get("max_worker_groups", nominal)
        ))
        if not allowed:
            allowed = tuple(
                x for x in cfg.gpu_levels
                if x > 0 and min_groups <= x <= max_groups
            )

        runtime_h = float(row.get("runtime_h_raw", 0.25))
        remaining_work = float(row.get(
            "initial_remaining_work",
            row.get("raw_work_block_h", 1.0)
        ))

        templates.append(TraceJobTemplate(
            arrival_step=int(row.get("arrival_step", 0)),
            remaining_work=max(0.01, remaining_work),
            flex_level=int(row.get("flex_level", row.get("base_flex_level", 1))),
            alpha=float(row.get("alpha", 1.0)),
            beta=float(row.get("beta", 0.70)),
            nominal_gpus=nominal,
            runtime_min=runtime_h * 60.0,
            mean_gpu_util=float(row.get("mean_gpu_util_pct", 0.0)),
            mean_power_w=float(row.get("mean_power_w_total",
                                       row.get("mean_power_w_per_gpu", 0.0))),
            mean_mem_used_mib=float(row.get("mean_mem_used_mib_total",
                                            row.get("mean_mem_used_mib_per_gpu", 0.0))),
            job_type=str(row.get("job_type", "mit_daily")),
            source_path=str(row.get("source_path", row.get("source_file", ""))),
            source_task_id=int(row.get("source_task_id", tid)),
            major_category=str(row.get("major_category",
                                       row.get("bound_type", "mixed"))),
            bound_type=str(row.get("bound_type", "mixed")),
            mean_theta=float(row.get(
                "mean_theta",
                np.mean(phase_theta) if phase_theta else 1.0
            )),
            mean_memory_factor=float(row.get("mean_memory_util_pct", 0.0)) / 100.0,
            phase_theta=phase_theta,
            phase_util=phase_util,
            phase_memory=phase_memory,
            phase_labels=phase_labels,
            min_worker_groups=min_groups,
            max_worker_groups=max_groups,
            preferred_worker_groups=int(row.get("preferred_worker_groups", nominal)),
            allowed_worker_levels=allowed,
            max_scale_step=int(row.get("max_scale_step", cfg.delta_gpu_max)),
            scaling_capability=str(row.get("scaling_capability", "elastic")),
            pause_capability=str(row.get("pause_capability", "none")),
            base_preemptible=_parse_bool(row.get("base_preemptible", False)),
            preemptible=_parse_bool(row.get(
                "preemptible",
                row.get("base_preemptible", False)
            )),
            checkpoint_class=str(row.get("checkpoint_class", "none")),
            checkpoint_overhead_steps=int(row.get("checkpoint_overhead_steps", 0)),
            carry_in_flag=_parse_bool(row.get("carry_in_flag", False)),
            initial_progress_ratio=float(row.get("initial_progress_ratio", 0.0)),
            priority_class=str(row.get("priority_class", "normal")),
            priority_weight=float(row.get("priority_weight", 1.0)),
            sla_class=str(row.get("sla_class", "standard")),
            deadline_step_absolute=int(row.get("deadline_step_absolute", 10**9)),
            max_wait_steps=int(row.get("max_wait_steps", cfg.episode_len)),
            required_completion_ratio=float(row.get("required_completion_ratio", 1.0)),
            max_pause_count=int(row.get("max_pause_count", 0)),
        ))

    templates.sort(key=lambda x: (x.arrival_step, -x.priority_weight))
    return templates


def save_trace_template_summary(templates: Sequence[TraceJobTemplate], csv_path: str) -> None:
    """Save trace-template construction details for paper tables/debugging."""
    rows = [t.__dict__.copy() for t in templates]
    pd.DataFrame(rows).to_csv(csv_path, index=False)

@dataclass
class GPUTrainingJob:
    job_id: int
    remaining_work: float
    flex_level: int
    alpha: float
    beta: float
    source_task_id: int = -1
    arrival_step: int = 0
    initial_work: float = 0.0
    g_prev: int = 0
    nominal_gpus: int = 8
    job_type: str = "unknown"
    bound_type: str = "unknown"
    major_category: str = "mixed"
    mean_theta: float = 1.0
    mean_memory_factor: float = 0.0
    phase_theta: Tuple[float, ...] = ()
    phase_util: Tuple[float, ...] = ()
    phase_memory: Tuple[float, ...] = ()
    phase_labels: Tuple[str, ...] = ()
    age_steps: int = 0

    queue_name: str = "default"
    priority: int = 5
    priority_class: str = "normal"
    priority_weight: float = 1.0
    sla_class: str = "standard"
    deadline_step_absolute: int = 10**9
    max_wait_steps: int = 96
    required_completion_ratio: float = 1.0

    min_worker_groups: int = 1
    max_worker_groups: int = 16
    preferred_worker_groups: int = 8
    allowed_worker_levels: Tuple[int, ...] = ()
    max_scale_step: int = 4
    scale_cooldown_steps: int = 1
    last_scale_step: int = -999
    elastic: bool = True

    pause_capability: str = "none"
    base_preemptible: bool = False
    preemptible: bool = False
    checkpoint_class: str = "none"
    checkpoint_overhead_steps: int = 0
    max_pause_count: int = 0
    pause_count_used: int = 0
    carry_in_flag: bool = False
    initial_progress_ratio: float = 0.0
    has_started: bool = False
    is_paused: bool = False
    first_start_step: int = -1

    @property
    def current_worker_groups(self) -> int:
        return int(self.g_prev)

    @current_worker_groups.setter
    def current_worker_groups(self, value: int) -> None:
        self.g_prev = int(value)

    @property
    def nominal_worker_groups(self) -> int:
        return int(self.nominal_gpus)

    def completion_fraction(self) -> float:
        return float(np.clip(
            1.0 - self.remaining_work / max(self.initial_work, 1e-9),
            0.0, 1.0
        ))

    def current_phase_index(self) -> int:
        n = max(
            len(self.phase_theta), len(self.phase_util),
            len(self.phase_memory), len(self.phase_labels), 1
        )
        return min(int(np.floor(self.completion_fraction() * n)), n - 1)

    def _phase_value(self, values: Tuple[float, ...], default: float) -> float:
        if not values:
            return float(default)
        return float(values[min(self.current_phase_index(), len(values) - 1)])

    def current_theta(self) -> float:
        return float(np.clip(self._phase_value(
            self.phase_theta, self.mean_theta
        ), 0.10, 1.0))

    def current_power_factor(self) -> float:
        return float(0.70 + 0.30 * self.current_theta())

    def current_util(self) -> float:
        return float(np.clip(self._phase_value(
            self.phase_util, 1.0
        ), 0.0, 1.0))

    def current_memory(self) -> float:
        return float(np.clip(self._phase_value(
            self.phase_memory, self.mean_memory_factor
        ), 0.0, 1.0))

    def current_phase_label(self) -> str:
        if not self.phase_labels:
            return "unknown"
        return str(self.phase_labels[
            min(self.current_phase_index(), len(self.phase_labels) - 1)
        ])

    def progress(self, assigned_worker_groups: int, dt: float) -> float:
        if assigned_worker_groups <= 0:
            return 0.0
        phase_util = max(0.10, self.current_util())
        return self.alpha * (assigned_worker_groups ** self.beta) * phase_util * dt

    def power(self, assigned_worker_groups: int, cfg: EnvConfig) -> float:
        if assigned_worker_groups <= 0:
            return 0.0
        return (
            cfg.power_per_worker_group
            * assigned_worker_groups
            * self.current_power_factor()
            * (1.0 + float(cfg.worker_group_overhead_fraction))
        )


def derive_worker_group_policy(
    nominal_groups: int,
    flex_level: int,
    queue_label: str = "default",
) -> Tuple[int, int, int, int, bool]:
    """Map the existing flex_level to positive elastic allocation bounds.

    Zero is handled separately as an explicit pause state. Therefore,
    ``min_groups`` is not a gang-admission requirement; it is only the minimum
    positive allocation when a job is running.
    """
    nominal = max(1, int(nominal_groups))
    flex = int(flex_level)

    if flex <= 0:
        # Rigid when running, but may be paused.
        min_groups = nominal
        max_groups = nominal
        elastic = False
    elif flex == 1:
        # Weakly elastic.
        min_groups = max(1, nominal // 2)
        max_groups = nominal
        elastic = True
    elif flex == 2:
        # Moderately elastic.
        min_groups = 1
        max_groups = min(16, max(nominal, 2 * nominal))
        elastic = True
    else:
        # Highly elastic.
        min_groups = 1
        max_groups = min(16, max(nominal, 2 * nominal))
        elastic = True

    preferred = nominal
    priority = 5
    return min_groups, max_groups, preferred, priority, elastic


# =========================================================
# 3. Upper-layer trajectory wrapper
# =========================================================
class PowerTrajectoryProvider:
    def __init__(self, upper_target: Optional[Sequence[float]] = None, upper_horizon: int = 48):
        if upper_target is not None:
            target = np.asarray(upper_target, dtype=float)
            if target.ndim != 1:
                raise ValueError("upper_target must be a 1-D array-like trajectory.")
            if len(target) != upper_horizon:
                raise ValueError(f"Expected {upper_horizon} upper-layer target points, got {len(target)}.")
            self.target = target.copy()
            self.upper_horizon = upper_horizon
        else:
            self.upper_horizon = upper_horizon
            h = np.arange(upper_horizon) * 0.5
            target = (
                5.5
                + 2.2 * np.sin((h - 7.0) / 24 * 2 * np.pi)
                + 1.2 * np.sin((h - 14.0) / 24 * 4 * np.pi)
            )
            self.target = np.clip(target, 2.5, 9.5)

    def get(self, t_lower: int) -> float:
        t_upper = min(t_lower // 2, self.upper_horizon - 1)
        return float(self.target[t_upper])


# =========================================================
# 4. Queue-aware elastic worker-group scheduling environment
# =========================================================
class GPUDataCenterScoringEnv:
    def __init__(self, env_cfg: EnvConfig, traj_provider: PowerTrajectoryProvider, max_jobs: int = 8,
                 trace_templates: Optional[Sequence[TraceJobTemplate]] = None):
        self.cfg = env_cfg
        self.traj_provider = traj_provider
        # Scheduler-comparison mode. ``scoring`` uses the PPO/fixed score
        # weights; ``fifo`` replaces only the job ranking rule while retaining
        # the same legal allocator, executable envelope, and safety projection.
        self.scheduler_comparison_mode = "scoring"
        self.max_jobs = max_jobs
        self.rng = np.random.default_rng(env_cfg.seed)
        self.random = random.Random(env_cfg.seed)

        self.jobs: List[GPUTrainingJob] = []
        self.waiting_jobs: List[GPUTrainingJob] = []
        self.t = 0
        self.prev_power = 0.0
        self.prev_backlog = 0.0
        self.next_job_id = 0
        self.external_target_power: Optional[float] = None

        self.trace_templates: List[TraceJobTemplate] = sorted(list(trace_templates or []), key=lambda x: x.arrival_step)
        self.trace_ptr = 0
        self.use_trace_workload = len(self.trace_templates) > 0

        self.gpu_levels = list(env_cfg.gpu_levels)
        # PPO outputs six non-negative scoring weights on the probability simplex:
        # deadline urgency, priority, completion deficit, efficiency, flexibility, stability.
        self.score_feature_names = (
            "deadline_urgency", "priority", "completion_deficit",
            "efficiency", "flexibility", "stability",
        )
        self.act_dim = len(self.score_feature_names)
        # Fourteen per-job features plus nine global features.
        self.job_obs_dim = 14
        self.obs_dim = self.job_obs_dim * self.max_jobs + 9

    def reset(self) -> np.ndarray:
        self.t = 0
        self.prev_power = 0.0
        self.prev_backlog = 0.0
        self.jobs = []
        self.waiting_jobs = []
        self.next_job_id = 0
        self.trace_ptr = 0
        self._spawn_initial_jobs()
        self.prev_backlog = sum(w.remaining_work for w in self.jobs)
        return self._get_obs()

    def _spawn_initial_jobs(self) -> None:
        if self.use_trace_workload:
            self._arrival_process()
        else:
            for _ in range(min(4, self.max_jobs)):
                self._spawn_job()

    def _spawn_job(self) -> None:
        if len(self.jobs) >= self.max_jobs:
            return
        work = max(2.0, float(self.rng.normal(self.cfg.work_mean, self.cfg.work_std)))
        flex = int(self.random.choice(self.cfg.flex_levels))
        alpha = float(self.rng.uniform(self.cfg.alpha_min, self.cfg.alpha_max))
        beta = float(self.rng.uniform(self.cfg.beta_min, self.cfg.beta_max))
        nominal_gpus = int(self.random.choice([4, 8, 16]))
        min_groups, max_groups, preferred_groups, priority, elastic = (
            derive_worker_group_policy(nominal_gpus, flex, "default")
        )
        job = GPUTrainingJob(
            job_id=self.next_job_id,
            remaining_work=work,
            source_task_id=-1,
            arrival_step=int(self.t),
            initial_work=float(work),
            flex_level=flex,
            alpha=alpha,
            beta=beta,
            g_prev=0,
            nominal_gpus=nominal_gpus,
            queue_name=self.cfg.default_queue_name,
            priority=priority,
            min_worker_groups=min_groups,
            max_worker_groups=max_groups,
            preferred_worker_groups=preferred_groups,
            scale_cooldown_steps=self.cfg.scale_cooldown_steps,
            elastic=elastic,
        )
        self.next_job_id += 1
        self.jobs.append(job)

    def _instantiate_trace_job(self, tpl: TraceJobTemplate) -> GPUTrainingJob:
        queue_label = str(
            tpl.major_category or tpl.bound_type or self.cfg.default_queue_name
        )
        elastic = str(tpl.scaling_capability).strip().lower() != "rigid"
        return GPUTrainingJob(
            job_id=self.next_job_id,
            remaining_work=float(tpl.remaining_work),
            source_task_id=int(tpl.source_task_id),
            arrival_step=int(tpl.arrival_step),
            initial_work=float(tpl.remaining_work) / max(
                1.0 - float(tpl.initial_progress_ratio), 1e-6
            ) if tpl.carry_in_flag else float(tpl.remaining_work),
            flex_level=int(tpl.flex_level),
            alpha=float(tpl.alpha),
            beta=float(tpl.beta),
            g_prev=0,
            nominal_gpus=int(tpl.nominal_gpus),
            job_type=str(tpl.job_type),
            bound_type=str(tpl.bound_type),
            major_category=str(tpl.major_category),
            mean_theta=float(tpl.mean_theta),
            mean_memory_factor=float(tpl.mean_memory_factor),
            phase_theta=tuple(tpl.phase_theta),
            phase_util=tuple(tpl.phase_util),
            phase_memory=tuple(tpl.phase_memory),
            phase_labels=tuple(tpl.phase_labels),
            age_steps=0,
            queue_name=queue_label,
            priority=max(1, int(round(5.0 * tpl.priority_weight))),
            priority_class=str(tpl.priority_class),
            priority_weight=float(tpl.priority_weight),
            sla_class=str(tpl.sla_class),
            deadline_step_absolute=int(tpl.deadline_step_absolute),
            max_wait_steps=int(tpl.max_wait_steps),
            required_completion_ratio=float(tpl.required_completion_ratio),
            min_worker_groups=int(tpl.min_worker_groups),
            max_worker_groups=int(tpl.max_worker_groups),
            preferred_worker_groups=int(tpl.preferred_worker_groups),
            allowed_worker_levels=tuple(tpl.allowed_worker_levels),
            max_scale_step=int(tpl.max_scale_step),
            scale_cooldown_steps=self.cfg.scale_cooldown_steps,
            elastic=elastic,
            pause_capability=str(tpl.pause_capability),
            base_preemptible=bool(tpl.base_preemptible),
            preemptible=bool(tpl.preemptible),
            checkpoint_class=str(tpl.checkpoint_class),
            checkpoint_overhead_steps=int(tpl.checkpoint_overhead_steps),
            max_pause_count=int(tpl.max_pause_count),
            carry_in_flag=bool(tpl.carry_in_flag),
            initial_progress_ratio=float(tpl.initial_progress_ratio),
        )

    def _admit_waiting_jobs(self) -> None:
        if not self.waiting_jobs:
            return
        self.waiting_jobs.sort(key=lambda w: (
            -float(w.priority_weight),
            int(w.deadline_step_absolute),
            int(w.arrival_step),
            int(w.job_id),
        ))
        while self.waiting_jobs and len(self.jobs) < self.max_jobs:
            self.jobs.append(self.waiting_jobs.pop(0))

    def _arrival_process(self) -> None:
        if self.use_trace_workload:
            while self.trace_ptr < len(self.trace_templates):
                tpl = self.trace_templates[self.trace_ptr]
                if tpl.arrival_step > self.t:
                    break
                job = self._instantiate_trace_job(tpl)
                self.next_job_id += 1
                self.waiting_jobs.append(job)
                self.trace_ptr += 1
            self._admit_waiting_jobs()
        else:
            n_new = self.rng.integers(0, self.cfg.max_new_jobs_per_step + 1)
            for _ in range(int(n_new)):
                self._spawn_job()

    def set_external_target(self, target_power: Optional[float]) -> None:
        """Set a one-step external target from the upper layer.

        If None, the environment falls back to traj_provider.
        """
        self.external_target_power = None if target_power is None else float(target_power)

    def _target_power(self, t_lower: int) -> float:
        if self.external_target_power is not None:
            return float(self.external_target_power)
        return self.traj_provider.get(t_lower)

    def observe_with_target(self, target_power: float) -> np.ndarray:
        """Return current observation after injecting an external upper-layer target."""
        self.set_external_target(target_power)
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        obs = []
        for i in range(self.max_jobs):
            if i < len(self.jobs):
                w = self.jobs[i]
                completion = w.completion_fraction()
                horizon = max(1.0, float(w.deadline_step_absolute - w.arrival_step))
                slack_norm = float(np.clip((w.deadline_step_absolute - self.t) / horizon, -1.0, 1.0))
                wait_ratio = float(np.clip((self.t - w.arrival_step) / max(1.0, w.max_wait_steps), 0.0, 2.0))
                pause_ratio = float(w.pause_count_used / max(1, w.max_pause_count)) if w.max_pause_count > 0 else 0.0
                obs.extend([
                    w.remaining_work / max(w.initial_work, 1e-9),
                    float(w.g_prev) / max(1.0, w.max_worker_groups),
                    float(w.min_worker_groups) / max(1.0, self.cfg.gpu_total),
                    float(w.max_worker_groups) / max(1.0, self.cfg.gpu_total),
                    float(w.flex_level) / 3.0,
                    float(w.current_theta()),
                    float(w.current_util()),
                    float(w.current_memory()),
                    slack_norm, completion, float(w.required_completion_ratio),
                    wait_ratio, pause_ratio, float(w.priority_weight),
                ])
            else:
                obs.extend([0.0] * self.job_obs_dim)

        used = sum(w.g_prev for w in self.jobs)
        target_now = self._target_power(self.t)
        target_next = self._target_power(min(self.t + 1, self.cfg.episode_len - 1))
        backlog = float(sum(w.remaining_work for w in self.jobs) + sum(w.remaining_work for w in self.waiting_jobs))
        pmin, pmax = self._feasible_power_interval() if self.jobs else (self.cfg.idle_power, self.cfg.idle_power)
        obs.extend([
            target_now, target_next, self.prev_power,
            float(self.cfg.gpu_total - used) / max(1.0, self.cfg.gpu_total),
            backlog, float(len(self.jobs)), float(len(self.waiting_jobs)),
            pmin, pmax,
        ])
        return np.asarray(obs, dtype=np.float32)

    def _sla_components(self, job: GPUTrainingJob) -> Dict[str, float]:
        completion = job.completion_fraction()
        slack = float(job.deadline_step_absolute - self.t)
        remaining_horizon = max(slack, 1.0)
        deadline_urgency = float(np.clip(job.remaining_work / remaining_horizon, 0.0, 10.0))
        completion_deficit = float(max(0.0, job.required_completion_ratio - completion))
        wait_ratio = float(max(0.0, self.t - job.arrival_step) / max(1.0, job.max_wait_steps))
        return {
            "deadline_urgency": deadline_urgency,
            "priority": float(max(0.0, job.priority_weight)),
            "completion_deficit": completion_deficit,
            "wait_ratio": wait_ratio,
        }

    def _score_features(self, job: GPUTrainingJob, candidate: int) -> np.ndarray:
        sla = self._sla_components(job)
        current = int(job.g_prev)
        delta_power = max(0.0, job.power(candidate, self.cfg) - job.power(current, self.cfg))
        delta_progress = max(0.0, job.progress(candidate, self.cfg.dt) - job.progress(current, self.cfg.dt))
        efficiency = delta_progress / max(delta_power, 1e-3) if candidate > current else job.progress(max(candidate,1), self.cfg.dt) / max(job.power(max(candidate,1), self.cfg), 1e-3)
        flexibility = float(job.flex_level) / 3.0
        stability = 1.0 / (1.0 + abs(candidate - current) + (2.0 if candidate == 0 and current > 0 else 0.0))
        return np.asarray([
            sla["deadline_urgency"], sla["priority"], sla["completion_deficit"],
            efficiency, flexibility, stability,
        ], dtype=float)

    def _job_score(self, job: GPUTrainingJob, candidate: int, weights: np.ndarray) -> float:
        # FIFO is implemented as an alternative deterministic ranking rule,
        # not as a different allocator. Earlier arrivals receive larger scores;
        # the tiny candidate term only breaks ties without overriding FIFO age.
        if getattr(self, "scheduler_comparison_mode", "scoring") == "fifo":
            fifo_age = float(max(0, self.t - int(job.arrival_step)))
            tie_break = 1e-4 * float(candidate) - 1e-7 * float(job.job_id)
            return fifo_age + tie_break

        f = self._score_features(job, candidate)
        # Normalize heterogeneous features before the weighted sum.
        scale = np.asarray([2.0, 2.0, 1.0, 5.0, 1.0, 1.0], dtype=float)
        return float(np.dot(weights, np.clip(f / scale, 0.0, 2.0)))

    def _job_priority_score(self, job: GPUTrainingJob, mode: str = "sla") -> float:
        # Used only for deterministic capacity repair.
        return self._job_score(job, int(job.g_prev), np.asarray([0.30,0.20,0.20,0.10,0.05,0.15]))

    def _job_allowed_levels(
        self,
        job: GPUTrainingJob,
        lower: int = 0,
        upper: Optional[int] = None,
    ) -> List[int]:
        upper = self.cfg.worker_group_total if upper is None else int(upper)
        upper = min(upper, self.cfg.worker_group_total, job.max_worker_groups)

        if self.t - job.last_scale_step < job.scale_cooldown_steps:
            return [int(job.g_prev)]

        base_levels = list(job.allowed_worker_levels) if job.allowed_worker_levels else [
            lvl for lvl in self.gpu_levels
            if lvl > 0 and job.min_worker_groups <= lvl <= job.max_worker_groups
        ]
        positive = sorted(set(
            int(x) for x in base_levels
            if job.min_worker_groups <= int(x) <= upper and int(x) > 0
        ))

        if not job.elastic:
            positive = [job.nominal_gpus] if job.nominal_gpus <= upper else []

        step_limit = max(1, min(int(self.cfg.delta_gpu_max), int(job.max_scale_step)))
        candidates: List[int] = []

        can_pause = (
            self.cfg.pause_resume_enabled
            and self.cfg.allow_running_job_pause
            and job.preemptible
            and job.pause_capability in {"checkpointable", "pause_resume"}
            and job.pause_count_used < job.max_pause_count
        )

        if job.g_prev <= 0:
            candidates.append(0)
            # Resume is allowed directly to the smallest legal positive level.
            if positive:
                candidates.append(min(positive))
                if job.preferred_worker_groups in positive:
                    candidates.append(job.preferred_worker_groups)
        else:
            low = max(job.min_worker_groups, job.g_prev - step_limit)
            high = min(job.max_worker_groups, job.g_prev + step_limit)
            candidates.extend([x for x in positive if low <= x <= high])
            if can_pause:
                candidates.append(0)

        if int(job.g_prev) not in candidates:
            candidates.append(int(job.g_prev))
        return sorted(set(candidates))

    def _project_job_level(self, job: GPUTrainingJob, value: int, lower: int, upper: int) -> int:
        candidates = self._job_allowed_levels(job, lower, upper)
        if not candidates:
            # Preserve the current allocation if no legal scale action exists.
            return int(job.g_prev)
        return int(min(candidates, key=lambda x: abs(x - value)))

    def _enforce_worker_group_constraints(self, alloc: Dict[int, int]) -> Dict[int, int]:
        """Project a candidate allocation onto pause/resume/flex constraints."""
        alloc = dict(alloc)
        jobs_by_id = {w.job_id: w for w in self.jobs}

        for jid, value in list(alloc.items()):
            job = jobs_by_id[jid]
            legal = self._job_allowed_levels(job, 0, job.max_worker_groups)
            alloc[jid] = (
                int(job.g_prev)
                if not legal
                else int(min(legal, key=lambda x: abs(x - int(value))))
            )

        # Capacity repair: first scale down low-priority jobs through legal
        # positive levels; if necessary, pause them explicitly.
        while sum(alloc.values()) > self.cfg.worker_group_total:
            changed = False
            order = sorted(
                self.jobs,
                key=lambda x: self._job_priority_score(x, "urgent_first"),
            )
            for job in order:
                current = int(alloc[job.job_id])
                if current <= 0:
                    continue

                legal = [
                    x for x in self._job_allowed_levels(job, 0, current - 1)
                    if 0 <= x < current
                ]
                if legal:
                    positive_lower = [x for x in legal if x > 0]
                    if positive_lower:
                        alloc[job.job_id] = max(positive_lower)
                    elif 0 in legal:
                        alloc[job.job_id] = 0
                    changed = True

                if sum(alloc.values()) <= self.cfg.worker_group_total:
                    break

            if not changed:
                break

        return alloc

    def _nearest_level(self, gpus: int) -> int:
        return min(self.gpu_levels, key=lambda x: abs(x - gpus))

    def _nearest_feasible_level(self, gpus: int, lower: int, upper: int) -> int:
        """
        Return nearest discrete GPU level while strictly respecting
        both per-job reconfiguration bounds and global feasibility bounds.
        """
        lower = int(max(0, lower))
        upper = int(min(self.cfg.gpu_total, upper))
        candidates = [lvl for lvl in self.gpu_levels if lower <= lvl <= upper]
        if not candidates:
            # Fallback: choose the clipped integer, then nearest available level.
            clipped = int(np.clip(gpus, lower, upper))
            return self._nearest_level(clipped)
        return min(candidates, key=lambda x: abs(x - gpus))

    def _next_up_level(self, gpus: int, upper: int) -> Optional[int]:
        candidates = [lvl for lvl in self.gpu_levels if lvl > gpus and lvl <= upper]
        return min(candidates) if candidates else None

    def _next_down_level(self, gpus: int, lower: int) -> Optional[int]:
        candidates = [lvl for lvl in self.gpu_levels if lvl < gpus and lvl >= lower]
        return max(candidates) if candidates else None

    def _legal_levels_for_envelope(self, job: GPUTrainingJob) -> List[int]:
        return sorted(set(
            int(x) for x in self._job_allowed_levels(
                job, 0, job.max_worker_groups
            )
        ))

    def _extreme_feasible_allocation(self, maximize: bool) -> Dict[int, int]:
        """Construct a phase-aware one-step executable allocation."""
        if not self.jobs:
            return {}

        legal_map = {
            job.job_id: self._legal_levels_for_envelope(job)
            for job in self.jobs
        }

        alloc = {
            job.job_id: min(legal_map[job.job_id])
            for job in self.jobs
        }

        if not maximize:
            if sum(alloc.values()) > self.cfg.worker_group_total:
                return {job.job_id: int(job.g_prev) for job in self.jobs}
            return alloc

        # Add legal increments by actual phase-dependent marginal MW gain.
        while True:
            current_total = sum(alloc.values())
            best_move = None
            best_score = -np.inf

            for job in self.jobs:
                jid = job.job_id
                current = alloc[jid]
                higher = [x for x in legal_map[jid] if x > current]
                if not higher:
                    continue
                nxt = min(higher)
                delta = nxt - current
                if current_total + delta > self.cfg.worker_group_total:
                    continue
                gain = (
                    job.power(nxt, self.cfg)
                    - job.power(current, self.cfg)
                )
                score = gain / max(1, delta)
                if score > best_score:
                    best_score = score
                    best_move = (jid, nxt)

            if best_move is None:
                break
            alloc[best_move[0]] = best_move[1]

        return alloc

    def _max_feasible_gpu_total(self) -> int:
        return int(sum(
            self._extreme_feasible_allocation(maximize=True).values()
        ))

    def _min_feasible_gpu_total(self) -> int:
        return int(sum(
            self._extreme_feasible_allocation(maximize=False).values()
        ))

    def _feasible_power_interval(self) -> Tuple[float, float]:
        min_alloc = self._extreme_feasible_allocation(maximize=False)
        max_alloc = self._extreme_feasible_allocation(maximize=True)
        p_min = self._allocation_power(min_alloc)
        p_max = self._allocation_power(max_alloc)
        return float(min(p_min, p_max)), float(max(p_min, p_max))

    def _allocation_power(self, alloc: Dict[int, int]) -> float:
        """Compute realized power for a candidate allocation using phase factors."""
        p = self.cfg.idle_power
        job_by_id = {w.job_id: w for w in self.jobs}
        for jid, g in alloc.items():
            w = job_by_id.get(jid)
            if w is not None:
                p += w.power(int(g), self.cfg)
        return float(p)

    def _postprocess_allocation_for_tracking(
        self,
        target_power: float,
        alloc: Dict[int, int],
        score_weights: np.ndarray,
    ) -> Dict[int, int]:
        """Minimize actual MW error over legal pause/resume/scale moves."""
        if not self.cfg.force_power_tracking or not self.jobs:
            return self._enforce_worker_group_constraints(alloc)

        alloc = self._enforce_worker_group_constraints(dict(alloc))
        realized = self._allocation_power(alloc)
        max_moves = max(16, 4 * len(self.jobs))

        for _ in range(max_moves):
            current_error = abs(realized - target_power)
            if current_error <= self.cfg.power_tracking_tolerance:
                break

            current_total = sum(alloc.values())
            best_trial = None
            best_error = current_error
            best_priority = -np.inf

            for job in self.jobs:
                jid = job.job_id
                current = int(alloc[jid])
                legal = self._job_allowed_levels(
                    job, 0, job.max_worker_groups
                )

                for candidate in legal:
                    candidate = int(candidate)
                    if candidate == current:
                        continue
                    new_total = current_total + candidate - current
                    if not (0 <= new_total <= self.cfg.worker_group_total):
                        continue

                    trial = dict(alloc)
                    trial[jid] = candidate
                    trial = self._enforce_worker_group_constraints(trial)
                    p_trial = self._allocation_power(trial)
                    err = abs(p_trial - target_power)
                    priority = self._job_score(job, candidate, score_weights)

                    if (
                        err < best_error - 1e-9
                        or (
                            abs(err - best_error) <= 1e-9
                            and priority > best_priority
                        )
                    ):
                        best_trial = trial
                        best_error = err
                        best_priority = priority

            if best_trial is None or best_error >= current_error - 1e-9:
                break

            alloc = best_trial
            realized = self._allocation_power(alloc)

        return self._enforce_worker_group_constraints(alloc)

    def _allocate_jobs(self, target_power: float, score_weights: Sequence[float]) -> Dict[int, int]:
        weights = np.asarray(score_weights, dtype=float).reshape(-1)
        if len(weights) != self.act_dim:
            raise ValueError(f"Expected {self.act_dim} scoring weights, got {len(weights)}")
        weights = np.clip(weights, 1e-6, None)
        weights = weights / weights.sum()
        if not self.jobs:
            return {}

        # Start from the current legal allocation.
        alloc = {w.job_id: self._project_job_level(w, int(w.g_prev), 0, w.max_worker_groups) for w in self.jobs}
        alloc = self._enforce_worker_group_constraints(alloc)
        max_moves = max(24, 6 * len(self.jobs))

        for _ in range(max_moves):
            p_now = self._allocation_power(alloc)
            err_now = abs(p_now - target_power)
            need_up = p_now < target_power
            total = sum(alloc.values())
            candidates = []
            for job in self.jobs:
                jid = job.job_id
                current = int(alloc[jid])
                legal = self._job_allowed_levels(job, 0, job.max_worker_groups)
                moves = [x for x in legal if (x > current if need_up else x < current)]
                for cand in moves:
                    if total + cand - current > self.cfg.worker_group_total:
                        continue
                    trial = dict(alloc); trial[jid] = int(cand)
                    p_trial = self._allocation_power(trial)
                    err = abs(p_trial - target_power)
                    if err >= err_now - 1e-9:
                        continue
                    score = self._job_score(job, int(cand), weights)
                    # For scale-in, preserve high-score jobs and reduce low-score jobs.
                    decision_value = score if need_up else -score
                    decision_value += 2.0 * (err_now - err)
                    candidates.append((decision_value, -err, jid, int(cand)))
            if not candidates:
                break
            _, _, jid, cand = max(candidates)
            alloc[jid] = cand

        alloc = self._enforce_worker_group_constraints(alloc)
        alloc = self._postprocess_allocation_for_tracking(target_power, alloc, weights)
        return self._enforce_worker_group_constraints(alloc)

    def step_with_target(self, score_weights: Sequence[float], target_power: float):
        """Execute one lower-layer step using an externally supplied target power.

        This is the main interface used by the upper-layer rolling optimizer.
        The external target is also used in the next observation unless reset by
        another call to set_external_target/observe_with_target.
        """
        self.set_external_target(target_power)
        return self.step(score_weights)


    def step(self, score_weights: Sequence[float]):

        target_power = self._target_power(self.t)

        # Compute the executable power interval before taking the action.
        min_feasible_power, max_feasible_power = self._feasible_power_interval()
        projected_target_power = float(np.clip(
            target_power,
            min_feasible_power,
            max_feasible_power,
        ))
        target_feasibility_gap = abs(target_power - projected_target_power)

        # The policy and deterministic projection track the nearest executable
        # reference instead of chasing an impossible raw target.
        control_target = (
            projected_target_power
            if self.cfg.use_feasibility_aware_tracking
            else target_power
        )
        feasible = self._allocate_jobs(control_target, score_weights)

        realized_power = self.cfg.idle_power
        total_backlog = float(sum(w.remaining_work for w in self.waiting_jobs))
        total_progress = 0.0
        worker_group_scaling = 0.0
        pause_count = 0
        resume_count = 0

        next_jobs: List[GPUTrainingJob] = []
        task_records: List[Dict[str, object]] = []

        for w in self.jobs:
            g_new = feasible[w.job_id]
            old_groups = int(w.g_prev)
            new_groups = int(g_new)

            remaining_before = float(w.remaining_work)
            age_before = int(w.age_steps)
            phase_index = int(w.current_phase_index())
            phase_label = str(w.current_phase_label())
            theta_now = float(w.current_theta())
            util_now = float(w.current_util())
            memory_now = float(w.current_memory())

            start_count = 0
            if old_groups > 0 and new_groups == 0:
                pause_count += 1
                w.pause_count_used += 1
                w.is_paused = True
            elif old_groups == 0 and new_groups > 0:
                if not w.has_started:
                    start_count = 1
                    w.has_started = True
                    w.first_start_step = self.t
                elif w.is_paused:
                    resume_count += 1
                w.is_paused = False
            elif old_groups > 0 and new_groups > 0:
                worker_group_scaling += abs(new_groups - old_groups)

            if new_groups != old_groups:
                w.last_scale_step = self.t
            prog = min(float(w.progress(g_new, self.cfg.dt)), remaining_before)
            task_power = float(w.power(g_new, self.cfg))
            realized_power += task_power
            total_progress += prog
            rem = max(0.0, remaining_before - prog)
            total_backlog += rem

            if old_groups > 0 and new_groups == 0:
                event = "pause"
            elif old_groups == 0 and new_groups > 0 and start_count:
                event = "start"
            elif old_groups == 0 and new_groups > 0:
                event = "resume"
            elif new_groups > old_groups:
                event = "scale_up"
            elif new_groups < old_groups:
                event = "scale_down"
            elif new_groups > 0:
                event = "hold_running"
            else:
                event = "hold_paused"

            completed = bool(rem <= 1e-6)
            if completed:
                event = "complete"

            task_records.append({
                "lower_step": int(self.t),
                "lower_hour": float(self.t * self.cfg.dt),
                "job_id": int(w.job_id),
                "source_task_id": int(w.source_task_id),
                "scheduled_arrival_step": int(w.arrival_step),
                "scheduled_arrival_hour": float(w.arrival_step * self.cfg.dt),
                "age_steps_before": age_before,
                "phase_index": phase_index,
                "phase_label": phase_label,
                "job_type": str(w.job_type),
                "major_category": str(w.major_category),
                "bound_type": str(w.bound_type),
                "queue_name": str(w.queue_name),
                "priority": int(w.priority),
                "priority_class": str(w.priority_class),
                "priority_weight": float(w.priority_weight),
                "sla_class": str(w.sla_class),
                "deadline_step_absolute": int(w.deadline_step_absolute),
                "deadline_slack_steps": int(w.deadline_step_absolute - self.t),
                "required_completion_ratio": float(w.required_completion_ratio),
                "flex_level": int(w.flex_level),
                "elastic": bool(w.elastic),
                "pause_capability": str(w.pause_capability),
                "base_preemptible": bool(w.base_preemptible),
                "preemptible": bool(w.preemptible),
                "checkpoint_class": str(w.checkpoint_class),
                "checkpoint_overhead_steps": int(w.checkpoint_overhead_steps),
                "pause_count_used": int(w.pause_count_used),
                "max_pause_count": int(w.max_pause_count),
                "allowed_worker_levels": "|".join(map(str, w.allowed_worker_levels)),
                "nominal_worker_groups": int(w.nominal_gpus),
                "min_positive_worker_groups": int(w.min_worker_groups),
                "max_worker_groups": int(w.max_worker_groups),
                "worker_groups_before": old_groups,
                "worker_groups_after": new_groups,
                "represented_workers_after": int(
                    new_groups * self.cfg.workers_per_group
                ),
                "event": event,
                "is_running": bool(new_groups > 0 and not completed),
                "is_paused": bool(new_groups == 0 and not completed),
                "is_completed": completed,
                "initial_work": float(w.initial_work),
                "remaining_work_before": remaining_before,
                "progress_this_step": prog,
                "remaining_work_after": float(rem),
                "completion_fraction": float(
                    1.0 - rem / max(float(w.initial_work), 1e-9)
                ),
                "alpha": float(w.alpha),
                "beta": float(w.beta),
                "theta": theta_now,
                "effective_power_factor": float(w.current_power_factor()),
                "util_factor": util_now,
                "memory_factor": memory_now,
                "task_power_MW": task_power,
                "target_power_MW": float(target_power),
                "projected_target_MW": float(projected_target_power),
                "min_feasible_power_MW": float(min_feasible_power),
                "max_feasible_power_MW": float(max_feasible_power),
            })

            if not completed:
                w.remaining_work = rem
                w.g_prev = g_new
                w.age_steps += 1
                next_jobs.append(w)

        # Power-tracking projection is applied inside _allocate_jobs before workload progress is computed.

        self.jobs = next_jobs
        self._admit_waiting_jobs()

        execution_change = (
            worker_group_scaling
            + self.cfg.pause_event_weight * pause_count
            + self.cfg.resume_event_weight * resume_count
        )

        raw_track_err = abs(realized_power - target_power)
        execution_track_err = abs(realized_power - projected_target_power)

        # Constraint-RL tracking cost is feasibility-aware: the policy is only
        # charged for error relative to the nearest executable target.
        track_violation = max(
            0.0,
            execution_track_err - self.cfg.track_tol_soft,
        )
        hard_track_violation = max(
            0.0,
            execution_track_err - self.cfg.track_tol_hard,
        )
        reconf_violation = max(
            0.0,
            execution_change - self.cfg.reconf_step_limit,
        )

        evaluable = [w for w in self.jobs if w.deadline_step_absolute <= self.t]
        deadline_violations = float(sum(
            w.priority_weight for w in evaluable
            if w.completion_fraction() + 1e-9 < w.required_completion_ratio
        ))
        wait_violations = float(sum(
            1.0 for w in self.jobs + self.waiting_jobs
            if (not w.has_started) and (self.t - w.arrival_step > w.max_wait_steps)
        ))
        completion_deficit = float(sum(
            w.priority_weight * max(0.0, w.required_completion_ratio - w.completion_fraction())
            / max(1.0, w.deadline_step_absolute - self.t)
            for w in self.jobs
        ))
        pause_budget_violations = float(sum(
            max(0, w.pause_count_used - w.max_pause_count) for w in self.jobs
        ))
        sla_urgency = float(sum(
            w.priority_weight * self._sla_components(w)["deadline_urgency"]
            for w in self.jobs
        ))

        reward = (
            - self.cfg.lambda_track_sq * (execution_track_err ** 2)
            - self.cfg.lambda_hard_track * (hard_track_violation ** 2)
            - self.cfg.lambda_backlog_abs * total_backlog
            + self.cfg.lambda_progress * total_progress
            - self.cfg.lambda_reconf * worker_group_scaling
            - self.cfg.lambda_reconf_excess * (reconf_violation ** 2)
            - self.cfg.lambda_pause * pause_count
            - self.cfg.lambda_resume * resume_count
            - self.cfg.lambda_sla_urgency * sla_urgency
            - self.cfg.lambda_deadline_violation * deadline_violations
            - self.cfg.lambda_wait_violation * wait_violations
            - self.cfg.lambda_completion_deficit * completion_deficit
            - self.cfg.lambda_pause_budget_violation * pause_budget_violations
        )

        self.prev_backlog = total_backlog
        self.prev_power = realized_power
        self.t += 1
        done = self.t >= self.cfg.episode_len

        if done:
            reward -= self.cfg.lambda_terminal_backlog * total_backlog

        if not done:
            self._arrival_process()
            obs = self._get_obs()
        else:
            obs = np.zeros(self.obs_dim, dtype=np.float32)

        info = {
            "target_power": target_power,
            "projected_feasible_target": projected_target_power,
            "realized_power": realized_power,
            "backlog": total_backlog,
            "progress": total_progress,
            "track_violation": track_violation,
            "hard_track_violation": hard_track_violation,
            "reconf_violation": reconf_violation,
            "abs_track_error": raw_track_err,
            "execution_tracking_error": execution_track_err,
            "total_reconf": execution_change,
            "execution_change_cost": execution_change,
            "worker_group_scaling": worker_group_scaling,
            "pause_count": pause_count,
            "resume_count": resume_count,
            "deadline_violations": deadline_violations,
            "wait_violations": wait_violations,
            "completion_deficit": completion_deficit,
            "pause_budget_violations": pause_budget_violations,
            "sla_urgency": sla_urgency,
            "score_weights": np.asarray(score_weights, dtype=float).tolist(),
            "represented_worker_scaling": worker_group_scaling * self.cfg.workers_per_group,
            "active_jobs": len(self.jobs),
            "max_feasible_power": max_feasible_power,
            "min_feasible_power": min_feasible_power,
            "target_feasibility_gap": target_feasibility_gap,
            "task_records": task_records,
        }
        return obs, reward, done, info


# =========================================================
# 5. Networks
# =========================================================
class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PolicyNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.backbone = MLP(obs_dim, act_dim)

    def forward(self, obs: torch.Tensor) -> Dirichlet:
        concentration = torch.nn.functional.softplus(self.backbone(obs)) + 0.20
        return Dirichlet(concentration)

    def mean_action(self, obs: torch.Tensor) -> torch.Tensor:
        dist = self.forward(obs)
        return dist.concentration / dist.concentration.sum(dim=-1, keepdim=True)


class ValueNet(nn.Module):
    def __init__(self, obs_dim: int):
        super().__init__()
        self.v = MLP(obs_dim, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v(obs).squeeze(-1)


# =========================================================
# 6. Rollout buffer
# =========================================================
@dataclass
class Transition:
    obs: np.ndarray
    act: np.ndarray
    rew: float
    done: bool
    logp: float
    val_r: float
    val_track: float
    val_reconf: float
    c_track: float
    c_reconf: float


class RolloutBuffer:
    def __init__(self):
        self.data: List[Transition] = []

    def add(self, tr: Transition) -> None:
        self.data.append(tr)

    def clear(self) -> None:
        self.data.clear()


# =========================================================
# 7. Reward-only SLA-aware scoring PPO agent
# =========================================================
class ScoringPPOAgent:
    def __init__(self, obs_dim: int, act_dim: int, cfg: PPOConfig, env_cfg: EnvConfig, device: str = "cpu"):
        self.cfg = cfg
        self.env_cfg = env_cfg
        self.device = device
        self.current_ent_coef = cfg.ent_coef

        self.policy = PolicyNet(obs_dim, act_dim).to(device)
        self.value_r = ValueNet(obs_dim).to(device)
        self.value_track = ValueNet(obs_dim).to(device)
        self.value_reconf = ValueNet(obs_dim).to(device)

        self.opt_policy = optim.Adam(self.policy.parameters(), lr=cfg.lr_policy)
        self.opt_vr = optim.Adam(self.value_r.parameters(), lr=cfg.lr_value)
        self.opt_vtrack = optim.Adam(self.value_track.parameters(), lr=cfg.lr_value)
        self.opt_vreconf = optim.Adam(self.value_reconf.parameters(), lr=cfg.lr_value)

        self.mu_track = torch.tensor(cfg.mu_track_init, dtype=torch.float32, device=device, requires_grad=False)
        self.mu_reconf = torch.tensor(cfg.mu_reconf_init, dtype=torch.float32, device=device, requires_grad=False)

    def act(self, obs: np.ndarray):
        x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        dist = self.policy(x)
        act = dist.sample()
        logp = dist.log_prob(act)
        with torch.no_grad():
            vr = self.value_r(x)
            vt = self.value_track(x)
            vre = self.value_reconf(x)
        return act.squeeze(0).detach().cpu().numpy(), float(logp.item()), float(vr.item()), float(vt.item()), float(vre.item())

    def _gae(self, rewards, values, dones, last_value=0.0):
        adv = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            mask = 1.0 - float(dones[t])
            next_value = last_value if t == len(rewards) - 1 else values[t + 1]
            delta = rewards[t] + self.cfg.gamma * next_value * mask - values[t]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * mask * gae
            adv[t] = gae
        ret = adv + values
        return adv, ret

    def update(self, buffer: RolloutBuffer,
               last_val_r: float = 0.0, last_val_track: float = 0.0, last_val_reconf: float = 0.0) -> Dict[str, float]:
        obs = np.asarray([tr.obs for tr in buffer.data], dtype=np.float32)
        acts = np.asarray([tr.act for tr in buffer.data], dtype=np.float32)
        rews = np.asarray([tr.rew for tr in buffer.data], dtype=np.float32)
        dones = np.asarray([tr.done for tr in buffer.data], dtype=np.float32)
        old_logp = np.asarray([tr.logp for tr in buffer.data], dtype=np.float32)
        c_track = np.asarray([tr.c_track for tr in buffer.data], dtype=np.float32)
        c_reconf = np.asarray([tr.c_reconf for tr in buffer.data], dtype=np.float32)

        vr = np.asarray([tr.val_r for tr in buffer.data], dtype=np.float32)
        vt = np.asarray([tr.val_track for tr in buffer.data], dtype=np.float32)
        vre = np.asarray([tr.val_reconf for tr in buffer.data], dtype=np.float32)

        adv_r, ret_r = self._gae(rews, vr, dones, last_value=last_val_r)
        adv_track, ret_track = self._gae(c_track, vt, dones, last_value=last_val_track)
        adv_reconf, ret_reconf = self._gae(c_reconf, vre, dones, last_value=last_val_reconf)

        # Reward-only PPO: hard execution constraints are enforced by the allocator.
        lag_adv = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8)

        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
        acts_t = torch.tensor(acts, dtype=torch.float32, device=self.device)
        old_logp_t = torch.tensor(old_logp, dtype=torch.float32, device=self.device)
        lag_adv_t = torch.tensor(lag_adv, dtype=torch.float32, device=self.device)
        ret_r_t = torch.tensor(ret_r, dtype=torch.float32, device=self.device)
        ret_track_t = torch.tensor(ret_track, dtype=torch.float32, device=self.device)
        ret_reconf_t = torch.tensor(ret_reconf, dtype=torch.float32, device=self.device)

        idx = np.arange(len(obs))
        diagnostics = {
            "policy_loss": [], "entropy": [], "value_loss_reward": [],
            "value_loss_track": [], "value_loss_reconf": [],
            "approx_kl": [], "clip_fraction": [],
            "policy_grad_norm": [], "value_grad_norm_reward": [],
            "value_grad_norm_track": [], "value_grad_norm_reconf": [],
        }

        for _ in range(self.cfg.epochs):
            np.random.shuffle(idx)
            for start in range(0, len(idx), self.cfg.batch_size):
                mb = idx[start:start + self.cfg.batch_size]
                mb_obs = obs_t[mb]
                mb_acts = acts_t[mb]
                mb_old_logp = old_logp_t[mb]
                mb_adv = lag_adv_t[mb]

                dist = self.policy(mb_obs)
                new_logp = dist.log_prob(mb_acts)
                log_ratio = new_logp - mb_old_logp
                ratio = log_ratio.exp()

                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - self.cfg.clip_ratio, 1 + self.cfg.clip_ratio) * mb_adv
                entropy = dist.entropy().mean()
                policy_loss = -torch.min(surr1, surr2).mean() - self.current_ent_coef * entropy

                self.opt_policy.zero_grad()
                policy_loss.backward()
                policy_grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.cfg.max_grad_norm
                )
                self.opt_policy.step()

                v_loss_r = ((self.value_r(mb_obs) - ret_r_t[mb]) ** 2).mean()
                self.opt_vr.zero_grad()
                v_loss_r.backward()
                value_grad_norm_r = torch.nn.utils.clip_grad_norm_(
                    self.value_r.parameters(), self.cfg.max_grad_norm
                )
                self.opt_vr.step()

                v_loss_track = ((self.value_track(mb_obs) - ret_track_t[mb]) ** 2).mean()
                self.opt_vtrack.zero_grad()
                v_loss_track.backward()
                value_grad_norm_track = torch.nn.utils.clip_grad_norm_(
                    self.value_track.parameters(), self.cfg.max_grad_norm
                )
                self.opt_vtrack.step()

                v_loss_reconf = ((self.value_reconf(mb_obs) - ret_reconf_t[mb]) ** 2).mean()
                self.opt_vreconf.zero_grad()
                v_loss_reconf.backward()
                value_grad_norm_reconf = torch.nn.utils.clip_grad_norm_(
                    self.value_reconf.parameters(), self.cfg.max_grad_norm
                )
                self.opt_vreconf.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = ((ratio - 1.0).abs() > self.cfg.clip_ratio).float().mean()

                diagnostics["policy_loss"].append(float(policy_loss.item()))
                diagnostics["entropy"].append(float(entropy.item()))
                diagnostics["value_loss_reward"].append(float(v_loss_r.item()))
                diagnostics["value_loss_track"].append(float(v_loss_track.item()))
                diagnostics["value_loss_reconf"].append(float(v_loss_reconf.item()))
                diagnostics["approx_kl"].append(float(approx_kl.item()))
                diagnostics["clip_fraction"].append(float(clip_fraction.item()))
                diagnostics["policy_grad_norm"].append(float(policy_grad_norm))
                diagnostics["value_grad_norm_reward"].append(float(value_grad_norm_r))
                diagnostics["value_grad_norm_track"].append(float(value_grad_norm_track))
                diagnostics["value_grad_norm_reconf"].append(float(value_grad_norm_reconf))

        def _mean_diag(name: str) -> float:
            vals = diagnostics[name]
            return float(np.mean(vals)) if vals else 0.0

        with torch.no_grad():
            pred_r = self.value_r(obs_t).detach().cpu().numpy()
            pred_track = self.value_track(obs_t).detach().cpu().numpy()
            pred_reconf = self.value_reconf(obs_t).detach().cpu().numpy()

        def _explained_variance(pred: np.ndarray, target: np.ndarray) -> float:
            var_y = float(np.var(target))
            if var_y < 1e-12:
                return 0.0
            return float(1.0 - np.var(target - pred) / var_y)

        entropy_coef_used = float(self.current_ent_coef)
        self.current_ent_coef *= self.cfg.ent_coef_decay

        num_episodes = float(dones.sum() + (1.0 - dones[-1])) if len(dones) > 0 else 1.0
        J_track_per_ep = float(c_track.sum()) / num_episodes
        J_reconf_per_ep = float(c_reconf.sum()) / num_episodes

        self.mu_track = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        self.mu_reconf = torch.tensor(0.0, dtype=torch.float32, device=self.device)

        value_loss_reward = _mean_diag("value_loss_reward")
        value_loss_track = _mean_diag("value_loss_track")
        value_loss_reconf = _mean_diag("value_loss_reconf")

        return {
            "policy_loss": _mean_diag("policy_loss"),
            "entropy": _mean_diag("entropy"),
            "entropy_coef": entropy_coef_used,
            "value_loss_reward": value_loss_reward,
            "value_loss_track": value_loss_track,
            "value_loss_reconf": value_loss_reconf,
            "value_loss_total": value_loss_reward + value_loss_track + value_loss_reconf,
            "explained_variance_reward": _explained_variance(pred_r, ret_r),
            "explained_variance_track": _explained_variance(pred_track, ret_track),
            "explained_variance_reconf": _explained_variance(pred_reconf, ret_reconf),
            "approx_kl": _mean_diag("approx_kl"),
            "clip_fraction": _mean_diag("clip_fraction"),
            "policy_grad_norm": _mean_diag("policy_grad_norm"),
            "value_grad_norm_reward": _mean_diag("value_grad_norm_reward"),
            "value_grad_norm_track": _mean_diag("value_grad_norm_track"),
            "value_grad_norm_reconf": _mean_diag("value_grad_norm_reconf"),
            "J_reward": float(rews.sum()),
            "Jc_track": float(c_track.sum()),
            "Jc_track_per_ep": J_track_per_ep,
            "Jc_reconf": float(c_reconf.sum()),
            "Jc_reconf_per_ep": J_reconf_per_ep,
            "mu_track": float(self.mu_track.item()),
            "mu_reconf": float(self.mu_reconf.item()),
            "num_episodes": int(num_episodes),
        }


# =========================================================
# 8. Training loop
# =========================================================
def train_scoring_ppo(
    num_iterations: int = 300,
    device: str = "cpu",
    env_cfg: Optional[EnvConfig] = None,
    ppo_cfg: Optional[PPOConfig] = None,
    upper_target: Optional[Sequence[float]] = None,
    trace_templates: Optional[Sequence[TraceJobTemplate]] = None,
):
    if env_cfg is None:
        env_cfg = EnvConfig()
    if ppo_cfg is None:
        ppo_cfg = PPOConfig()

    traj = PowerTrajectoryProvider(upper_target=upper_target, upper_horizon=48)
    env = GPUDataCenterScoringEnv(env_cfg, traj_provider=traj, max_jobs=32, trace_templates=trace_templates)
    agent = ScoringPPOAgent(env.obs_dim, env.act_dim, ppo_cfg, env_cfg, device=device)

    buffer = RolloutBuffer()
    history = []
    obs = env.reset()
    done = False

    for it in range(num_iterations):
        buffer.clear()
        steps_collected = 0
        metrics = {
            "reward_sum": 0.0,
            "track_cost_sum": 0.0,
            "hard_track_cost_sum": 0.0,
            "reconf_cost_sum": 0.0,
            "backlog_sum": 0.0,
            "progress_sum": 0.0,
            "abs_track_error_sum": 0.0,
            "execution_tracking_error_sum": 0.0,
            "total_reconf_sum": 0.0,
            "feasibility_gap_sum": 0.0,
        }

        while steps_collected < ppo_cfg.rollout_steps:
            act, logp, vr, vt, vre = agent.act(obs)
            next_obs, reward, done, info = env.step(act)

            buffer.add(Transition(
                obs=obs,
                act=act,
                rew=reward,
                done=done,
                logp=logp,
                val_r=vr,
                val_track=vt,
                val_reconf=vre,
                c_track=info["track_violation"],
                c_reconf=info["reconf_violation"],
            ))

            metrics["reward_sum"] += reward
            metrics["track_cost_sum"] += info["track_violation"]
            metrics["hard_track_cost_sum"] += info["hard_track_violation"]
            metrics["reconf_cost_sum"] += info["reconf_violation"]
            metrics["backlog_sum"] += info["backlog"]
            metrics["progress_sum"] += info["progress"]
            metrics["abs_track_error_sum"] += info["abs_track_error"]
            metrics["execution_tracking_error_sum"] += info.get("execution_tracking_error", info["abs_track_error"])
            metrics["total_reconf_sum"] += info["total_reconf"]
            metrics["feasibility_gap_sum"] += info["target_feasibility_gap"]

            obs = next_obs
            steps_collected += 1

            if done:
                obs = env.reset()

        if not done:
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                last_vr = agent.value_r(obs_tensor).item()
                last_vt = agent.value_track(obs_tensor).item()
                last_vre = agent.value_reconf(obs_tensor).item()
        else:
            last_vr = last_vt = last_vre = 0.0

        log = agent.update(buffer, last_vr, last_vt, last_vre)
        log.update(metrics)
        history.append(log)

        print(
            f"[Iter {it+1:03d}] "
            f"Jr={log['J_reward']:,.2f}, "
            f"track_excess/ep={log['Jc_track_per_ep']:.2f}, "
            f"reconf_excess/ep={log['Jc_reconf_per_ep']:.2f}, "
            f"ep={log['num_episodes']}, "
            f"backlog={log['backlog_sum']:,.1f}, "
            f"prog={log['progress_sum']:,.1f}, "
            f"reconf={log['total_reconf_sum']:,.1f}, "
            f"gap={log['feasibility_gap_sum']:,.1f}, "
            f"v_loss={log['value_loss_total']:.3e}, "
            f"KL={log['approx_kl']:.3e}, "
            f"clip={log['clip_fraction']:.3f}, "
            f"ent_coef={log['entropy_coef']:.4f}"
        )

    return agent, history


# =========================================================
# 9. Evaluation helpers
# =========================================================
def run_policy_episode(
    env_cfg: EnvConfig,
    policy_type: str,
    agent: Optional[ScoringPPOAgent] = None,
    device: str = "cpu",
    seed_offset: int = 0,
    upper_target: Optional[Sequence[float]] = None,
    trace_templates: Optional[Sequence[TraceJobTemplate]] = None,
    max_jobs: int = 32,
):
    """Run one scheduler evaluation episode under an identical fixed target.

    ``scoring_ppo``, ``equal_weight``, ``sla_priority``, and ``fifo`` share the
    same workload, environment seed, legal allocator, executable envelope, and
    feasibility projection. Only the job-ranking policy changes.
    """
    traj = PowerTrajectoryProvider(upper_target=upper_target, upper_horizon=48)
    eval_cfg = replace(env_cfg, seed=env_cfg.seed + seed_offset)
    env = GPUDataCenterScoringEnv(
        eval_cfg, traj_provider=traj, max_jobs=max_jobs,
        trace_templates=trace_templates,
    )
    env.scheduler_comparison_mode = "fifo" if policy_type == "fifo" else "scoring"

    obs = env.reset()
    done = False
    reward_sum = 0.0
    series = {k: [] for k in [
        "target", "realized", "backlog", "progress", "track_err",
        "execution_err", "reconf", "worker_group_scaling", "pause_count",
        "resume_count", "deadline_violations", "wait_violations",
        "completion_deficit", "active_jobs", "feasibility_gap",
        "max_feasible_power", "min_feasible_power",
    ]}

    while not done:
        if policy_type in {"safe_rl", "scoring_ppo"}:
            if agent is None:
                raise ValueError("A trained PPO agent is required for scoring_ppo.")
            with torch.no_grad():
                x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                act = agent.policy.mean_action(x).squeeze(0).cpu().numpy()
        elif policy_type == "equal_weight":
            act = np.full(6, 1.0 / 6.0, dtype=float)
        elif policy_type == "sla_priority":
            # deadline urgency, priority class, and completion deficit dominate.
            act = np.asarray([0.42, 0.23, 0.23, 0.04, 0.03, 0.05], dtype=float)
        elif policy_type == "fifo":
            # The action is ignored by the FIFO ranking override, but remains a
            # valid simplex vector for the common allocator interface.
            act = np.full(6, 1.0 / 6.0, dtype=float)
        else:
            raise ValueError(f"Unknown policy_type: {policy_type}")

        obs, reward, done, info = env.step(act)
        reward_sum += float(reward)
        series["target"].append(float(info["target_power"]))
        series["realized"].append(float(info["realized_power"]))
        series["backlog"].append(float(info["backlog"]))
        series["progress"].append(float(info["progress"]))
        series["track_err"].append(float(info["abs_track_error"]))
        series["execution_err"].append(float(info.get("execution_tracking_error", info["abs_track_error"])))
        series["reconf"].append(float(info["total_reconf"]))
        series["worker_group_scaling"].append(float(info.get("worker_group_scaling", 0.0)))
        series["pause_count"].append(float(info.get("pause_count", 0.0)))
        series["resume_count"].append(float(info.get("resume_count", 0.0)))
        series["deadline_violations"].append(float(info.get("deadline_violations", 0.0)))
        series["wait_violations"].append(float(info.get("wait_violations", 0.0)))
        series["completion_deficit"].append(float(info.get("completion_deficit", 0.0)))
        series["active_jobs"].append(float(info["active_jobs"]))
        series["feasibility_gap"].append(float(info["target_feasibility_gap"]))
        series["max_feasible_power"].append(float(info["max_feasible_power"]))
        series["min_feasible_power"].append(float(info["min_feasible_power"]))

    steps_per_upper = max(1, int(round(0.5 / max(env_cfg.dt, 1e-9))))
    arr = {k: np.asarray(v, dtype=float) for k, v in series.items()}
    q95 = lambda x: float(np.quantile(x, 0.95)) if x.size else 0.0
    vmax = lambda x: float(np.max(x)) if x.size else 0.0
    vmean = lambda x: float(np.mean(x)) if x.size else 0.0
    vsum = lambda x: float(np.sum(x)) if x.size else 0.0

    summary = {
        "policy": "scoring_ppo" if policy_type in {"safe_rl", "scoring_ppo"} else policy_type,
        "reward": float(reward_sum),
        "mean_raw_tracking_error_MW": vmean(arr["track_err"]),
        "p95_raw_tracking_error_MW": q95(arr["track_err"]),
        "max_raw_tracking_error_MW": vmax(arr["track_err"]),
        "mean_post_projection_execution_error_MW": vmean(arr["execution_err"]),
        "p95_post_projection_execution_error_MW": q95(arr["execution_err"]),
        "max_post_projection_execution_error_MW": vmax(arr["execution_err"]),
        "mean_feasibility_gap_MW": vmean(arr["feasibility_gap"]),
        "p95_feasibility_gap_MW": q95(arr["feasibility_gap"]),
        "max_feasibility_gap_MW": vmax(arr["feasibility_gap"]),
        "total_processed_work": vsum(arr["progress"]),
        "mean_processed_work_per_30min": vmean(arr["progress"]) * steps_per_upper,
        "mean_backlog": vmean(arr["backlog"]),
        "final_backlog": float(arr["backlog"][-1]) if arr["backlog"].size else 0.0,
        "max_backlog": vmax(arr["backlog"]),
        "total_worker_group_allocation_changes": vsum(arr["worker_group_scaling"]),
        "total_execution_change_cost": vsum(arr["reconf"]),
        "pause_events": vsum(arr["pause_count"]),
        "resume_events": vsum(arr["resume_count"]),
        "weighted_deadline_violation_score": vsum(arr["deadline_violations"]),
        "wait_limit_violating_job_intervals": vsum(arr["wait_violations"]),
        "mean_completion_deficit": vmean(arr["completion_deficit"]),
        "max_completion_deficit": vmax(arr["completion_deficit"]),
        "mean_realized_IT_power_MW": vmean(arr["realized"]),
        "mean_upper_target_MW": vmean(arr["target"]),
        "mean_active_jobs": vmean(arr["active_jobs"]),
        "uses_trace_workload": bool(trace_templates),
        "num_trace_templates": int(len(trace_templates) if trace_templates is not None else 0),
        "sample_count_15min": int(arr["track_err"].size),
        "reporting_unit": "15min_samples_and_daily_totals",
        # Backward-compatible aliases used by older plotting/table code.
        "mean_track_error": vmean(arr["track_err"]),
        "max_track_error": vmax(arr["track_err"]),
        "mean_progress": vmean(arr["progress"]) * steps_per_upper,
        "mean_progress_per_30min": vmean(arr["progress"]) * steps_per_upper,
        "mean_reconfiguration": vmean(arr["reconf"]) * steps_per_upper,
        "mean_reconfiguration_per_30min": vmean(arr["reconf"]) * steps_per_upper,
        "mean_feasibility_gap": vmean(arr["feasibility_gap"]),
    }
    return summary, series


def evaluate_policy(agent: ScoringPPOAgent, env_cfg: EnvConfig, episodes: int = 1,
                    device: str = "cpu", upper_target: Optional[Sequence[float]] = None,
                    trace_templates: Optional[Sequence[TraceJobTemplate]] = None,
                    max_jobs: int = 32):
    summaries = []
    for ep in range(int(episodes)):
        summary, _ = run_policy_episode(
            env_cfg=env_cfg, policy_type="scoring_ppo", agent=agent,
            device=device, seed_offset=ep, upper_target=upper_target,
            trace_templates=trace_templates, max_jobs=max_jobs,
        )
        summary["episode"] = ep
        summaries.append(summary)
    return summaries


def evaluate_baselines(env_cfg: EnvConfig, episodes: int = 1,
                       upper_target: Optional[Sequence[float]] = None,
                       trace_templates: Optional[Sequence[TraceJobTemplate]] = None,
                       max_jobs: int = 32):
    baseline_types = ["equal_weight", "sla_priority", "fifo"]
    all_results = {k: [] for k in baseline_types}
    for policy_type in baseline_types:
        for ep in range(int(episodes)):
            summary, _ = run_policy_episode(
                env_cfg=env_cfg, policy_type=policy_type, agent=None,
                device="cpu", seed_offset=ep, upper_target=upper_target,
                trace_templates=trace_templates, max_jobs=max_jobs,
            )
            summary["episode"] = ep
            all_results[policy_type].append(summary)
    return all_results


def summarize_results(results: List[Dict[str, float]], name: str) -> Dict[str, float]:
    """Aggregate scheduler-comparison episodes without dropping SLA metrics."""
    if not results:
        raise ValueError(f"No results supplied for policy {name!r}.")
    out = {"policy": "scoring_ppo" if name in {"safe_rl", "scoring_ppo"} else name}
    numeric_keys = sorted({
        key for row in results for key, value in row.items()
        if key not in {"episode", "policy"} and isinstance(value, (int, float, np.integer, np.floating, bool))
    })
    for key in numeric_keys:
        out[key] = float(np.mean([float(row.get(key, np.nan)) for row in results]))
    out["episodes"] = int(len(results))
    out["reporting_unit"] = results[0].get("reporting_unit", "15min_samples_and_daily_totals")
    return out


def print_safe_rl_average(rl_results: List[Dict[str, float]]):
    avg = summarize_results(rl_results, "safe_rl")
    print("\n========== PPO Policy Average ==========")
    print(
        f"safe_rl      | "
        f"reward={avg['reward']:8.2f}, "
        f"track_error={avg['mean_track_error']:6.3f}, "
        f"mean_backlog={avg['mean_backlog']:6.3f}, "
        f"mean_progress={avg['mean_progress']:6.3f}, "
        f"mean_reconf={avg['mean_reconfiguration']:6.3f}, "
        f"feas_gap={avg['mean_feasibility_gap']:6.3f}"
    )


def print_baseline_results(baseline_results: Dict[str, List[Dict[str, float]]]):
    print("\n========== Baseline Comparison ==========")
    for policy_type, results in baseline_results.items():
        avg = summarize_results(results, policy_type)
        print(
            f"{policy_type:>12s} | "
            f"reward={avg['reward']:8.2f}, "
            f"track_error={avg['mean_track_error']:6.3f}, "
            f"mean_backlog={avg['mean_backlog']:6.3f}, "
            f"mean_progress={avg['mean_progress']:6.3f}, "
            f"mean_reconf={avg['mean_reconfiguration']:6.3f}, "
            f"feas_gap={avg['mean_feasibility_gap']:6.3f}"
        )


# =========================================================
# 10. Plotting
# =========================================================
def plot_training_history(history: List[Dict[str, float]]):
    import matplotlib.pyplot as plt

    iters = np.arange(1, len(history) + 1)

    reward = np.array([h["J_reward"] for h in history])
    track_cost = np.array([h["Jc_track"] for h in history])
    abs_err = np.array([h["abs_track_error_sum"] for h in history])
    backlog = np.array([h["backlog_sum"] for h in history])
    progress = np.array([h["progress_sum"] for h in history])
    feasibility_gap = np.array([h["feasibility_gap_sum"] for h in history])

    plt.figure(figsize=(10, 4))
    plt.plot(iters, reward, "-", linewidth=2, marker="o", markersize=3, label="Rollout Reward")
    plt.xlabel("Iteration")
    plt.ylabel("Reward")
    plt.title("Training Curve: Rollout Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(iters, track_cost, "--", linewidth=2, marker="s", markersize=3, label="Tracking Cost")
    plt.axhline(30.0 * 43, linestyle=":", linewidth=1.5, label="Approx. Tracking Budget per Rollout")
    plt.xlabel("Iteration")
    plt.ylabel("Tracking Cost")
    plt.title("Training Curve: Tracking Constraint Cost")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(iters, abs_err, "-", linewidth=2, marker="o", markersize=3, label="Abs. Tracking Error Sum")
    plt.plot(iters, feasibility_gap, "--", linewidth=2, marker="s", markersize=3, label="Feasibility Gap Sum")
    plt.xlabel("Iteration")
    plt.ylabel("MW Sum")
    plt.title("Tracking Error and Target Feasibility Gap")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(iters, backlog, "-", linewidth=2, marker="o", markersize=3, label="Backlog Sum")
    plt.plot(iters, progress, "--", linewidth=2, marker="s", markersize=3, label="Progress Sum")
    plt.xlabel("Iteration")
    plt.ylabel("Work Units")
    plt.title("Training Curve: Backlog and Progress")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def evaluate_policy_with_traces(
    agent: ScoringPPOAgent,
    env_cfg: EnvConfig,
    episodes: int = 2,
    device: str = "cpu",
    show_full_for_first_episode: bool = True,
    upper_target: Optional[Sequence[float]] = None,
    trace_templates: Optional[Sequence[TraceJobTemplate]] = None,
):
    import matplotlib.pyplot as plt

    for ep in range(episodes):
        summary, traces = run_policy_episode(
            env_cfg=env_cfg,
            policy_type="safe_rl",
            agent=agent,
            device=device,
            seed_offset=3000 + ep,
            upper_target=upper_target,
            trace_templates=trace_templates,
        )

        target = np.array(traces["target"])
        realized = np.array(traces["realized"])
        backlog = np.array(traces["backlog"])
        track_err = np.array(traces["track_err"])
        progress = np.array(traces["progress"])
        reconf = np.array(traces["reconf"])
        feasibility_gap = np.array(traces["feasibility_gap"])
        max_feasible_power = np.array(traces["max_feasible_power"])
        min_feasible_power = np.array(traces["min_feasible_power"])

        time_axis = np.arange(len(target)) * env_cfg.dt

        plt.figure(figsize=(10, 4))
        plt.plot(time_axis, target, "--", linewidth=2, label="Target Power")
        plt.plot(time_axis, realized, "-", linewidth=2, label="Realized Power")
        plt.plot(time_axis, max_feasible_power, ":", linewidth=1.5, label="Max Feasible Power")
        plt.plot(time_axis, min_feasible_power, ":", linewidth=1.5, label="Min Feasible Power")
        plt.xlabel("Time (hour)")
        plt.ylabel("Power (MW)")
        plt.title(f"Evaluation Episode {ep}: Target vs. Realized Power")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        if ep == 0 and show_full_for_first_episode:
            plt.figure(figsize=(10, 4))
            plt.plot(time_axis, backlog, "-", linewidth=2, marker="o", markersize=4)
            plt.xlabel("Time (hour)")
            plt.ylabel("Backlog")
            plt.title(f"Evaluation Episode {ep}: Backlog Evolution")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

            plt.figure(figsize=(10, 4))
            plt.plot(time_axis, progress, "-", linewidth=2, marker="s", markersize=4)
            plt.xlabel("Time (hour)")
            plt.ylabel("Progress")
            plt.title(f"Evaluation Episode {ep}: Progress Evolution")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

            plt.figure(figsize=(10, 4))
            plt.plot(time_axis, track_err, "-", linewidth=2, marker="o", markersize=4, label="Tracking Error")
            plt.axhline(np.mean(track_err), linestyle="--", linewidth=1.5, label=f"Mean Error = {np.mean(track_err):.3f}")
            plt.xlabel("Time (hour)")
            plt.ylabel("Absolute Error (MW)")
            plt.title(f"Evaluation Episode {ep}: Tracking Error")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

            plt.figure(figsize=(10, 4))
            plt.plot(time_axis, reconf, "-", linewidth=2, marker="d", markersize=4)
            plt.xlabel("Time (hour)")
            plt.ylabel("GPU Reconfiguration Magnitude")
            plt.title(f"Evaluation Episode {ep}: GPU Reconfiguration")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

            plt.figure(figsize=(10, 4))
            plt.plot(time_axis, feasibility_gap, "-", linewidth=2, marker="o", markersize=4)
            plt.xlabel("Time (hour)")
            plt.ylabel("Feasibility Gap (MW)")
            plt.title(f"Evaluation Episode {ep}: Target Feasibility Gap")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

        print({"episode": ep, **summary})


def plot_baseline_comparison(agent: ScoringPPOAgent, env_cfg: EnvConfig, device: str = "cpu", upper_target: Optional[Sequence[float]] = None):
    import matplotlib.pyplot as plt

    rl_results = evaluate_policy(agent, env_cfg=env_cfg, episodes=10, device=device, upper_target=upper_target)
    baseline_results = evaluate_baselines(env_cfg=env_cfg, episodes=10, upper_target=upper_target)

    methods = ["safe_rl", "track_first", "urgent_first", "flex_first"]

    safe_avg = summarize_results(rl_results, "safe_rl")
    baseline_avg = {m: summarize_results(baseline_results[m], m) for m in baseline_results}

    mean_track = [safe_avg["mean_track_error"]]
    mean_backlog = [safe_avg["mean_backlog"]]
    mean_progress = [safe_avg["mean_progress"]]
    mean_reconf = [safe_avg["mean_reconfiguration"]]
    mean_gap = [safe_avg["mean_feasibility_gap"]]

    for m in ["track_first", "urgent_first", "flex_first"]:
        mean_track.append(baseline_avg[m]["mean_track_error"])
        mean_backlog.append(baseline_avg[m]["mean_backlog"])
        mean_progress.append(baseline_avg[m]["mean_progress"])
        mean_reconf.append(baseline_avg[m]["mean_reconfiguration"])
        mean_gap.append(baseline_avg[m]["mean_feasibility_gap"])

    plt.figure(figsize=(8, 4))
    plt.bar(methods, mean_track)
    plt.title("Mean Tracking Error")
    plt.ylabel("Error (MW)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 4))
    plt.bar(methods, mean_backlog)
    plt.title("Mean Backlog")
    plt.ylabel("Backlog")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 4))
    plt.bar(methods, mean_progress)
    plt.title("Mean Progress")
    plt.ylabel("Progress")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 4))
    plt.bar(methods, mean_reconf)
    plt.title("Mean Reconfiguration")
    plt.ylabel("GPU Changes")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 4))
    plt.bar(methods, mean_gap)
    plt.title("Mean Target Feasibility Gap")
    plt.ylabel("Gap (MW)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()



def save_agent_checkpoint(agent: ScoringPPOAgent, path: str) -> None:
    ckpt = {
        "policy": agent.policy.state_dict(),
        "value_r": agent.value_r.state_dict(),
        "value_track": agent.value_track.state_dict(),
        "value_reconf": agent.value_reconf.state_dict(),
        "mu_track": float(agent.mu_track.item()),
        "mu_reconf": float(agent.mu_reconf.item()),
        "ent_coef": float(agent.current_ent_coef),
    }
    torch.save(ckpt, path)


def load_agent_checkpoint(agent: ScoringPPOAgent, path: str, device: str = "cpu") -> ScoringPPOAgent:
    ckpt = torch.load(path, map_location=device)
    agent.policy.load_state_dict(ckpt["policy"])
    agent.value_r.load_state_dict(ckpt["value_r"])
    agent.value_track.load_state_dict(ckpt["value_track"])
    agent.value_reconf.load_state_dict(ckpt["value_reconf"])
    agent.mu_track = torch.tensor(float(ckpt.get("mu_track", 0.0)), dtype=torch.float32, device=device)
    agent.mu_reconf = torch.tensor(float(ckpt.get("mu_reconf", 0.0)), dtype=torch.float32, device=device)
    agent.current_ent_coef = float(ckpt.get("ent_coef", agent.current_ent_coef))
    return agent

def load_upper_target_from_csv(csv_path: str, column: str = "P_exec") -> np.ndarray:
    import pandas as pd
    df = pd.read_csv(csv_path)
    if column not in df.columns:
        raise ValueError(f"Column {column!r} not found in {csv_path}")
    arr = df[column].to_numpy(dtype=float)
    if len(arr) != 48:
        raise ValueError(f"Expected 48 points, got {len(arr)}")
    return arr


# =========================================================
# 11. Main
# =========================================================

# Backward-compatible aliases for the two-layer runner.
GPUDataCenterSafeRLEnv = GPUDataCenterScoringEnv
SafePPOAgent = ScoringPPOAgent
train_safe_rl = train_scoring_ppo

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    env_cfg = EnvConfig(
        gpu_total=64,
        idle_power=1.5,
        power_per_gpu=0.12,
        gpu_levels=(0, 1, 2, 4, 6, 8, 12, 16),
        delta_gpu_max=4,
        track_tol_soft=0.40,
        track_tol_hard=1.00,
        d_track=0.0,
        reconf_step_limit=6.0,
        d_reconf=0.0,
        use_reconf_dual=False,
        max_new_jobs_per_step=1,
        lambda_track_sq=8.0,
        lambda_backlog_abs=0.03,
        lambda_progress=1.5,
        lambda_reconf=0.08,
        lambda_reconf_excess=0.25,
        lambda_terminal_backlog=2.0,
        lambda_hard_track=30.0,
        force_power_tracking=True,
        power_tracking_tolerance=0.5,
        seed=2026,
    )

    ppo_cfg = PPOConfig(
        lr_policy=1e-4,
        lr_value=2e-4,
        lr_dual=0.0,
        epochs=4,
        batch_size=256,
        rollout_steps=4096,
        ent_coef=0.03,
        ent_coef_decay=0.99,
        mu_track_init=0.0,
        mu_reconf_init=0.0,
        mu_min=0.0,
        mu_max=2.0,
    )

    # Set this to a 48-point upper-layer trajectory if available.
    # Example:
    # upper_target = load_upper_target_from_csv("upper_layer_output.csv", column="P_exec")
    upper_target = None

    agent, history = train_safe_rl(
        num_iterations=300,
        device=device,
        env_cfg=env_cfg,
        ppo_cfg=ppo_cfg,
        upper_target=upper_target,
    )

    plot_training_history(history)

    print("\nEvaluation summaries:")
    rl_summaries = evaluate_policy(agent, env_cfg=env_cfg, episodes=10, device=device, upper_target=upper_target)
    for s in rl_summaries:
        print(s)
    print_safe_rl_average(rl_summaries)

    baseline_results = evaluate_baselines(env_cfg=env_cfg, episodes=10, upper_target=upper_target)
    print_baseline_results(baseline_results)

    evaluate_policy_with_traces(
        agent,
        env_cfg=env_cfg,
        episodes=2,
        device=device,
        show_full_for_first_episode=True,
        upper_target=upper_target,
    )

    plot_baseline_comparison(agent, env_cfg=env_cfg, device=device, upper_target=upper_target)
