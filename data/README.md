# Example input data

The public portfolio example uses a spring representative day and the mixed workload scenario.

| File | Contents |
| --- | --- |
| `seasonal_price_profiles_48.csv` | 48 half-hour electricity prices in USD/MWh, Spring_Typical |
| `seasonal_typical_and_average_pv_curves.csv` | 48 half-hour PV power values in MW, Spring_Typical |
| `workloads/mixed/daily_task_instances.csv` | 49 task instances with arrivals, work, elasticity and SLA metadata |
| `workloads/mixed/daily_phase_instances.csv` | 799 phase records with task IDs, power and utilization factors |
| `workloads/mixed/upper_arrival_profile.csv` | 48 half-hour workload arrival records |

The energy profiles are extracted from the supplied research inputs. The task and phase tables are processed MIT GPU trace-derived workload instances from the author's research. These tables are illustrative simulation inputs. Raw traces, other seasonal profiles, other workload mixtures, and paper experiment outputs are held in the research workspace. Upstream dataset attribution and redistribution permissions require confirmation before public upload.

To use additional data, add matching seasonal profile columns to both energy CSVs in a local working copy and point `--workload-root` at a directory containing a subdirectory for each scenario. Each subdirectory needs the three workload CSVs shown above. Preserve task IDs across the task and phase tables and use exactly 48 half-hour rows in the arrival profile.
