# Grid-Interactive Operation of AI Data Centers

**Feasibility-aware GPU workload scheduling with coordinated energy optimization**

This research project investigates how AI data centers can participate in grid flexibility services while accounting for the execution constraints of GPU workloads and service-level agreements (SLAs). The framework integrates scenario-based rolling mixed-integer linear programming (MILP) in Gurobi with a scoring-based proximal policy optimization (PPO) scheduler in PyTorch.

The central mechanism is feedback from the workload scheduler to the energy optimizer, allowing energy decisions to account for the changing executable power range of active workloads.

**Research status:** Working paper. This repository provides the core implementation, one representative dataset, and selected results from a completed research experiment.

## System architecture

```mermaid
flowchart TD
    A[Electricity prices, PV forecasts, grid-import limits] --> B[Energy optimizer - 30-minute rolling MILP]
    B -->|IT power target| C[GPU scheduler - 15-minute PPO scoring and allocation]
    D[Job arrivals, execution phases, SLA metadata] --> C
    C -->|Estimated executable power bounds and backlog| B
    C -->|Realized IT power| E[Grid and battery dispatch]
    E -->|Battery energy state| B
```

The 24-hour simulation consists of 48 energy-management intervals and 96 workload-scheduling intervals.

### Energy optimization

[`energy_optimizer.py`](energy_optimizer.py) solves a day-ahead plan and periodically reoptimizes the remaining daily horizon. The objective includes expected electricity purchase cost, workload backlog, battery throughput, terminal backlog and a penalty on violations of feedback-based power bounds. The model incorporates:

- Scenario-based electricity-price, PV-generation and workload-arrival forecasts.
- Power balance, scheduled grid-import limits and IT power ramp constraints.
- Battery charging/discharging exclusivity, event-oriented energy preparation and recovery, and a hard terminal energy target.
- A piecewise-linear approximation of aggregate workload processing rate.

### GPU workload scheduling

[`gpu_scheduler.py`](gpu_scheduler.py) models heterogeneous GPU jobs with arrival times, remaining work, execution phases, elastic resource bounds, scaling cooldowns and SLA metadata. The simulator represents 64 aggregate worker groups, each corresponding to 100 GPU-enabled worker replicas and 0.12 MW of calibrated dynamic IT power per group.

The PPO policy learns six job-scoring weights through a Dirichlet distribution. A deterministic allocator uses these weights to rank candidate worker-group assignments and enforce execution restrictions. The scheduler estimates an executable power interval, projects the requested power onto this interval and performs discrete allocation to track the projected target. Its reward combines power tracking, workload progress, backlog, reconfiguration, pause/resume and SLA-related penalties.

### Closed-loop coordination

[`closed_loop_controller.py`](closed_loop_controller.py) trains the scheduler offline on a day-ahead trajectory and uses the frozen policy during closed-loop operation. Every half-hour, the energy optimizer sends a power target; the scheduler executes two quarter-hour decisions and returns feasibility information for the next optimization. Actual energy dispatch uses average realized IT power.

This coordination distinguishes two components of power tracking: the feasibility gap (requested-to-projected power difference) and the execution tracking error (projected-to-realized power difference).

## Representative research results

The following figures and selected metrics come from the archived **Spring / Mixed** case of the completed scheduler comparison experiment. The experiment used the stable PPO training profile (200 iterations), seed 2026, independent training for each season and one evaluation episode per policy. The full study framework covers four seasons and three workload mixtures.

### Power flexibility and workload execution

![Upper target, projected target and realized IT power](figures/power_tracking.png)

The shaded region represents the estimated executable power envelope. Projecting the requested target onto this envelope allows discrete GPU execution to track a feasible reference as workload flexibility changes.

### Grid interaction and battery dispatch

![Grid imports, PV generation, battery dispatch and battery energy](figures/energy_dispatch.png)

The energy system coordinates PV generation and battery operation around the scheduled grid-import event. The battery returns to its 6 MWh terminal energy target.

### Workload service

![Workload arrivals, backlog, progress and resource reconfiguration](figures/workload_execution.png)

| Closed-loop metric | Spring / Mixed |
| --- | ---: |
| Mean requested-to-realized power tracking error | 0.352 MW |
| Mean feasibility gap | 0.259 MW |
| Mean projected-to-realized execution error | 0.093 MW |
| Scheduled grid-import caps satisfied | Yes |
| Terminal battery energy | 6.00 MWh |

### Scheduling policy comparison

The four scheduling policies are evaluated using the same fixed upper-layer reference trajectory and workload. These metrics arise from the fixed-reference evaluation; the preceding table describes online closed-loop operation.

| Policy | Execution error (MW) ↓ | Mean backlog (work units) ↓ | Weighted deadline violation score ↓ |
| --- | ---: | ---: | ---: |
| Scoring PPO | 0.0938 | 428.93 | 48.45 |
| Equal-weight | 0.0839 | 429.69 | 97.75 |
| SLA-priority | 0.1035 | 430.26 | 61.65 |
| FIFO | 0.1481 | 440.61 | 442.25 |

In this representative case, PPO achieves the lowest mean backlog and weighted deadline violation score. Equal-weight scoring yields the lowest execution tracking error. The comparison illustrates trade-offs between tracking and workload service for one independently trained seed.

[Closed-loop summary (CSV)](selected_results/spring_mixed_summary.csv) · [Policy comparison (CSV)](selected_results/spring_mixed_scheduler_comparison.csv)

## Example dataset

The repository includes five processed CSV files for the representative `Spring_Typical` / `mixed` operating day.

| Input file | Records | Contents |
| --- | ---: | --- |
| `seasonal_price_profiles_48.csv` | 48 | ERCOT LZ_NORTH day-ahead prices (USD/MWh) |
| `seasonal_typical_and_average_pv_curves.csv` | 48 | Half-hour PV power profile (MW) |
| `daily_task_instances.csv` | 49 | Job arrivals, work, resource elasticity and SLAs |
| `daily_phase_instances.csv` | 799 | Execution-phase power, utilization and memory characteristics |
| `upper_arrival_profile.csv` | 48 | Aggregate half-hour workload arrivals |

The workload instances are derived from processed MIT GPU trace research inputs. See [data documentation](data/README.md) for the file layout and input schema. The complete study datasets and remaining paper results are maintained in the research workspace.

## Installation

Python 3.12 is recommended. Dependencies include NumPy, pandas, Matplotlib, PyTorch and Gurobi. A license supporting the 100-scenario Gurobi model is required. CPU execution is supported, with optional PyTorch CUDA acceleration.

```bash
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the research case

From the repository root, run the representative case using the stable 200-iteration PPO profile, seed 2026 and default 100-scenario optimization configuration. The command also evaluates the scoring-policy baselines.

```bash
python run_experiments.py --seasons Spring_Typical --workloads mixed --seeds 2026 --training-profile stable --retrain-each-season --run-scoring-ablation --out-dir results/spring_mixed
```

To enable the additional feedback ablation, add `--run-no-feedback`. This comparison removes the lower-to-upper power-bound feedback while retaining rolling optimization and the scheduler's execution safeguards.

The runner supports `fast`, `stable` and `final` PPO profiles (100, 200 and 300 training iterations), custom iteration counts, multiple seeds, additional seasonal price/PV columns and workload folders. Run `python run_experiments.py --help` for options. Use `--workload-root` when supplying additional datasets.

Experiment outputs include power trajectories, battery dispatch, training metrics, workload execution records, SLA summaries, policy comparison tables, model checkpoints and figures. New outputs are generated under `results/`.

## Repository structure

```text
grid-interactive-ai-datacenter/
├── energy_optimizer.py          # Gurobi energy management
├── gpu_scheduler.py             # Workload simulation and PPO scheduling
├── closed_loop_controller.py    # Multi-timescale control and reporting
├── run_experiments.py           # Experiments and policy ablations
├── requirements.txt
├── data/                        # Representative operating scenario
├── figures/                     # Archived research figures
├── selected_results/            # Representative metrics and comparisons
└── results/                     # Generated locally during experiments
```
