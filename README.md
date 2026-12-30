# Grid-Interactive Operation of AI Data Centers

A research implementation of feasibility-aware GPU workload scheduling and coordinated data-center energy management. The framework couples scenario-based rolling optimization with a scoring-based reinforcement learning scheduler in a multi-timescale simulation.

**Research status:** Working paper / research prototype. This public portfolio edition contains one illustrative day of processed input data (spring, mixed workload).

## Architecture

```mermaid
flowchart TD
    A[Seasonal electricity price, PV and grid limits] --> B[Upper layer: Gurobi rolling optimization]
    B -->|30-minute IT power target| C[Lower layer: scoring PPO]
    D[Trace-derived job arrivals and phases] --> C
    C --> E[15-minute executable worker-group allocation]
    E -->|Realized power, backlog and feasible power bounds| B
    B --> F[Grid import and battery dispatch]
```

- **Energy management:** scenario-based optimization of grid purchases, backlog and battery throughput, subject to grid-import caps, IT ramp limits, mutually exclusive charging/discharging and terminal state-of-charge recovery.
- **Workload scheduling:** a PPO policy learns a distribution over job-scoring weights. Deterministic allocation and tracking logic accounts for worker-group bounds, phase-dependent power, pause/resume, scaling overhead and SLA-related penalties.
- **Closed-loop coordination:** the lower layer projects targets onto an estimated executable power interval and returns feasibility information to the next upper-layer rolling decision. Realized IT power feeds actual energy dispatch.
- **Evaluation:** configurable seasonal profiles and workload mixtures, multiple training seeds, optional feedback and scoring-policy ablations, and automated CSV / figure exports.

## Repository layout

| File / directory | Purpose |
| --- | --- |
| `energy_optimizer.py` | Gurobi energy optimization and battery dispatch |
| `gpu_scheduler.py` | Workload environment, scoring PPO, allocation and evaluation |
| `closed_loop_controller.py` | Two-layer experiment orchestration and reporting |
| `run_experiments.py` | Command-line seasonal/workload experiment matrix |
| `data/` | One spring price/PV profile and one mixed workload scenario |
| `results/` | Generated results and checkpoints (created at runtime) |

## Requirements

Python 3.10–3.12 recommended. Install dependencies in a virtual environment. Gurobi must have an active license that supports the model size; installing `gurobipy` alone may be insufficient. CPU execution is supported; PyTorch CUDA installation is optional.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Quick start

Run these commands from the repository root. A one-iteration run is a pipeline check; it does not produce a converged PPO policy. The day-ahead and rolling Gurobi models still need to solve.

```bash
python run_experiments.py --help
python run_experiments.py --seasons Spring_Typical --workloads mixed --seeds 2026 --training-profile fast --train-iters 1 --out-dir results/smoke
```

Run the included spring/mixed case with optional feedback and scoring ablations:

```bash
python run_experiments.py --training-profile stable --seeds 2026 --run-no-feedback --run-scoring-ablation
```

The default command selects Spring_Typical, mixed, the fast training profile and seed 2026. With additional datasets, the matrix trains a policy per workload and seed and reuses it across seasons. Add `--retrain-each-season` to train a separate policy for each season. Other options include `--workload-root`, `--out-dir`, `--train-iters`, and `--comparison-episodes`. The standalone closed-loop entry point (`python closed_loop_controller.py`) uses Spring_Typical and the mixed scenario by default and its configured training settings.

## Data and reproducibility

The example dataset consists of five CSV files: a 48-point spring electricity-price profile, a 48-point spring PV profile, and a mixed workload with 49 daily task instances, 799 phase records and a 48-point arrival profile. It is derived from the research project's processed seasonal energy profiles and MIT GPU traces. The source profiles and full research datasets are maintained in the research workspace.

To run additional seasons and workload mixtures, provide matching additional columns in both seasonal CSV files and supply workload folders using the same three-file schema through `--workload-root`. The original multi-season, multi-workload experiment logic and ablation options are supported. See [data/README.md](data/README.md) for input specifications. Confirm upstream dataset attribution and redistribution permissions before publishing the example files.

The simulator represents 64 aggregate worker groups, each corresponding to 100 homogeneous GPU-enabled workers, with a calibrated dynamic IT power of 0.12 MW per group. The abstraction is intended for controlled simulation studies.

## Experiment outputs

The runner writes a run manifest, per-case time series, task timelines, SLA summaries, training records, checkpoints, plots, `all_cases_full_summary.csv`, `paper_table_execution_summary.csv` and `paper_table_energy_summary.csv`. When enabled, ablations also export feedback and scheduler-comparison summaries. Evaluate trained policies using tracking error, feasibility gap, task progress/backlog, SLA metrics, grid-import violations, energy cost and battery SOC.

## Research implementation

The portfolio version retains the V11 model and scheduler logic from the original four research scripts. Module names, default input/output paths, default experiment selections and documentation were adjusted for repository use. No experimental performance claims are included until the corresponding runs are verified.
