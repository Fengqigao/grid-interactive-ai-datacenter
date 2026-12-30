"""Compact upper-layer model coordinated with an execution-aware daily-instance lower layer with elastic pause/resume execution, feasibility-aware tracking, and updated paper figures.

V11 formulation:
- carbon objective removed
- peak-shaving objective and peak-only battery dispatch removed
- scheduled grid-import event is enforced as a hard constraint
- battery is event-oriented: dynamic pre-event preparation, event discharge, hard post-event recovery
- rolling hard-cap constraints determine how much pre-event energy is actually needed
- routine grid charging disabled outside preparation/recovery
- routine battery discharge disabled outside scheduled events
- CVaR and soft ramp objective removed; hard IT ramp constraints retained
- hard terminal-SOC recovery and executable-envelope feedback retained
- mutually exclusive battery charge/discharge enforced
"""

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MODEL_BUILD_ID = "v11-dynamicreserve-hardcap-bidirrecovery-hardterminal-simpleobj-rampaligned-20260812"

# =========================================================
# 0. Global settings
# =========================================================
T = 48
dt = 0.5
hours = np.arange(T) * dt

S = 100
omega = np.ones(S) / S

lambda_backlog = 4.0
lambda_terminal = 200.0          # reduced terminal backlog penalty

# Event-oriented battery logic:
# - No carbon objective and no peak-shaving objective.
# - Battery charging from the grid is allowed only for scheduled event preparation
#   and post-event recovery; discharge is allowed only during the scheduled event.
# - End-of-day SOC is enforced as a hard cyclic target at E_terminal_target.
lambda_event_reserve = 10000.0  # retained only for backward-compatible zero-valued diagnostics
c_curt = 0.0                   # objective penalty removed; curtailment remains a physical decision variable
# Small throughput charge prevents economically insignificant charge/discharge
# cycling while preserving the event-support role of the battery.
c_battery_throughput = 8.0
c_grid_charge_extra = 0.0      # objective penalty removed; grid charging remains restricted by hard gating constraints

W0 = 10.0

P_max = 25.0
P_min = 0.0
P_init = 3.0
P_grid_max = 30.0

E_max = 12.0                    # MWh, compact 3-hour battery at rated power
E_min = 2.0                     # physical minimum SOC
E_init = 6.0                    # 50% initial SOC for a representative day
E_dispatch_reserve_min = 4.0    # normal operational reserve floor
E_terminal_target = E_init      # representative-day cyclic SOC target
E_terminal_tolerance = 0.0      # MWh; V11 hard-terminal version enforces exact cyclic recovery
# Start preserving recharge headroom before the last physically possible slots.
# Four 30-min steps provide a 2-hour recovery buffer without prescribing
# a fixed hourly SOC trajectory.
SOC_RECOVERY_BUFFER_STEPS = 10   # 5 h planning window for gradual recovery

P_ch_max = 4.0
# Single-stage post-event recovery: begin immediately after the final event and
# follow one smooth SOC ramp toward E_terminal_target over the remaining slots.
P_CH_RECOVERY_MAX = 2.5             # MW, max charging rate during post-event SOC restoration
P_DIS_RECOVERY_MAX = 2.5            # MW, max discharge rate when post-event SOC is above the terminal target
lambda_recovery_soc_tracking = 0.0  # soft recovery penalty removed; recovery trajectory is enforced as a hard constraint
lambda_planned_soc_tracking = 50000.0  # keeps realized one-step dispatch aligned with rolling battery plan
PLANNED_SOC_TRACKING_MARGIN = 0.05     # MWh, small tolerance before a tracking slack is used
P_dis_max = 4.0
eta_ch = 0.95
eta_dis = 0.95

MAX_RAMP = 1.0

# CVaR was removed after ablation showed negligible decision impact.

lambda_feas = 1200.0              # stronger feasibility-feedback penalty for ablation/debug runs
FEASIBILITY_MARGIN = 0.20         # tighter execution-feasibility margin
P_MAX_MARGIN = 0.68

# Carbon is intentionally excluded from the V11 operating objective.
# Keep a zero-valued compatibility coefficient so older reporting helpers do not fail.
lambda_carbon = 0.0


# =========================================================
# 0b. Season-dependent curtailment / demand-response settings
# =========================================================
# Reference design from Colangelo et al., Nature Energy 2026:
# - Utility peak events: about 25% power reduction for 3 hours,
#   with graceful ramp down/up instead of a hard snap-back.
# - Emergency event: an initial 15% reduction followed by an additional
#   deeper step, reaching about 25% total reduction.
#
# In this 30-min upper-layer model, the 15-min field-test ramp is approximated
# by a one-slot (0.5 h) ramp window. The lower layer still executes at 15-min
# resolution and can provide finer response through GPU reconfiguration.
ENABLE_SEASONAL_CURTAILMENT = True
CURTAILMENT_KIND = "grid_import_cap"  # constrains grid procurement P_grid, not IT/GPU target P_bar
ACTIVE_CURTAILMENT_SEASON = None
CURTAILMENT_RAMP_HOURS = 0.5
# Independent event baseline used only to convert fractional event requests to MW.
# It is not a peak-shaving threshold. Example: 0.75 x 7 MW = 5.25 MW event cap.
GRID_EVENT_BASELINE_IMPORT_MW = 7.0
CURTAILMENT_BASELINE_GRID_IMPORT = GRID_EVENT_BASELINE_IMPORT_MW

SEASONAL_CURTAILMENT_EVENTS = {
    # Spring: planned maintenance during early evening, when PV declines and
    # grid import starts rising. This is more likely to bind than a mid-day event.
    "Spring_Typical": [
        {
            "name": "spring_maintenance",
            "start_hour": 17.0,
            "end_hour": 19.0,
            "target_fraction": 0.80,
            "description": "Planned maintenance curtailment: 20% grid-import reduction for 2 hours."
        },
    ],

    # Summer: high-peak demand response during the evening peak.
    "Summer_Typical": [
        {
            "name": "summer_peak_dr",
            "start_hour": 16.5,
            "end_hour": 19.5,
            "target_fraction": 0.75,
            "description": "High-peak demand response: 25% grid-import reduction for 3 hours."
        },
    ],

    # Autumn: staged emergency event. Stage 1 applies a moderate reduction as
    # PV output drops; Stage 2 applies a deeper reduction during the evening ramp.
    "Autumn_Typical": [
        {
            "name": "autumn_emergency_stage1",
            "start_hour": 15.0,
            "end_hour": 18.0,
            "target_fraction": 0.85,
            "description": "Emergency curtailment stage 1: 15% grid-import reduction for 3 hours."
        },
        {
            "name": "autumn_emergency_stage2",
            "start_hour": 18.0,
            "end_hour": 20.0,
            "target_fraction": 0.75,
            "description": "Emergency curtailment stage 2: deeper 25% grid-import reduction for 2 hours."
        },
    ],

    # Winter: evening peak demand-response event.
    "Winter_Typical": [
        {
            "name": "winter_peak_dr",
            "start_hour": 17.0,
            "end_hour": 20.0,
            "target_fraction": 0.75,
            "description": "Winter evening peak demand response: 25% grid-import reduction for 3 hours."
        },
    ],
}


def configure_seasonal_curtailment(profile_col: str = None, enabled: bool = True, verbose: bool = False) -> dict:
    """Enable and select a season-specific curtailment profile.

    Summer/Winter use high-peak demand-response events. Spring/Autumn use
    maintenance/emergency-style curtailment, respectively. The cap is applied
    to grid-import power P_grid, not directly to the IT/GPU target P_bar.
    Therefore the data center internally decides how much IT power to reduce
    after using PV generation and battery discharge.
    """
    global ACTIVE_CURTAILMENT_SEASON, ENABLE_SEASONAL_CURTAILMENT
    if profile_col is not None:
        ACTIVE_CURTAILMENT_SEASON = str(profile_col)
    ENABLE_SEASONAL_CURTAILMENT = bool(enabled)
    events = SEASONAL_CURTAILMENT_EVENTS.get(ACTIVE_CURTAILMENT_SEASON, []) if ENABLE_SEASONAL_CURTAILMENT else []
    info = {
        "enabled": ENABLE_SEASONAL_CURTAILMENT,
        "kind": CURTAILMENT_KIND,
        "season": ACTIVE_CURTAILMENT_SEASON,
        "events": events,
    }
    if events and verbose:
        print("---------------------------------------------------------")
        print(f"Curtailment profile : {ACTIVE_CURTAILMENT_SEASON}")
        for ev in events:
            reduction = 100.0 * (1.0 - float(ev["target_fraction"]))
            print(f"  - {ev['name']}: {ev['start_hour']:.1f}-{ev['end_hour']:.1f} h, reduction={reduction:.1f}%")
        print("---------------------------------------------------------")
    return info


def _baseline_grid_import_for_curtailment() -> float:
    """Independent baseline used to convert event fractions into MW caps."""
    return float(min(CURTAILMENT_BASELINE_GRID_IMPORT, P_grid_max))


def _event_grid_cap_at_hour(hour: float, event: dict, baseline: float) -> float:
    """Return grid-import MW cap contribution of one event with a simple ramp envelope."""
    start = float(event["start_hour"])
    end = float(event["end_hour"])
    frac = float(event["target_fraction"])
    target_cap = max(0.0, baseline * frac)
    ramp = max(float(CURTAILMENT_RAMP_HOURS), 1e-9)

    if hour < start - ramp or hour >= end + ramp:
        return P_grid_max
    if start <= hour < end:
        return target_cap
    if start - ramp <= hour < start:
        # ramp from unconstrained grid import limit to target_cap
        alpha_r = (hour - (start - ramp)) / ramp
        return (1.0 - alpha_r) * P_grid_max + alpha_r * target_cap
    # end <= hour < end + ramp: ramp back up
    alpha_r = (hour - end) / ramp
    return (1.0 - alpha_r) * target_cap + alpha_r * P_grid_max


def get_curtailment_cap_profile() -> np.ndarray:
    """Return the 48-point grid-import cap profile used by P_grid.

    Outside event windows the cap is P_grid_max, so it is non-binding.
    During events, the cap is a season-specific fraction of the baseline
    grid-import reference. This models a grid signal: the utility limits how
    much power the data center can import from the grid. The optimizer then
    decides whether to use PV, discharge the battery, or reduce IT/GPU target.
    """
    cap = np.full(T, float(P_grid_max), dtype=float)
    if not ENABLE_SEASONAL_CURTAILMENT:
        return cap
    events = SEASONAL_CURTAILMENT_EVENTS.get(ACTIVE_CURTAILMENT_SEASON, [])
    if not events:
        return cap
    baseline = _baseline_grid_import_for_curtailment()
    for i, hour in enumerate(hours):
        event_caps = [_event_grid_cap_at_hour(float(hour), ev, baseline) for ev in events]
        cap[i] = float(np.clip(min(event_caps), 0.0, P_grid_max))
    return cap


def summarize_curtailment_profile() -> dict:
    cap = get_curtailment_cap_profile()
    active = cap < (P_grid_max - 1e-6)
    return {
        "enabled": bool(ENABLE_SEASONAL_CURTAILMENT),
        "season": ACTIVE_CURTAILMENT_SEASON,
        "kind": CURTAILMENT_KIND,
        "min_grid_import_cap_MW": float(cap.min()),
        "active_steps": int(active.sum()),
        "active_hours": float(active.sum() * dt),
        "baseline_grid_import_MW": float(_baseline_grid_import_for_curtailment()),
    }


def is_curtailment_active_step(step_index: int) -> bool:
    """Return True when the utility grid-import cap is active at a step."""
    k = int(step_index)
    if not (0 <= k < T):
        return False
    return bool(get_curtailment_cap_profile()[k] < (P_grid_max - 1e-6))


def should_enforce_normal_reserve(step_index: int) -> bool:
    """Protect the normal SOC reserve before an event (or all day if none).

    During the curtailment event the emergency SOC band down to E_min is
    intentionally available. After the event, gradual terminal recovery rules
    apply instead of an immediate hard jump back to the normal reserve.
    """
    k = int(step_index)
    events = (SEASONAL_CURTAILMENT_EVENTS.get(ACTIVE_CURTAILMENT_SEASON, [])
              if ENABLE_SEASONAL_CURTAILMENT else [])
    if not events:
        return True
    first_start = min(float(ev["start_hour"]) for ev in events)
    first_start_step = int(round(first_start / dt))
    return k < first_start_step and not is_curtailment_active_step(k)


# Event-aware daily SOC preparation. The battery starts and ends at 50% SOC,
# charges gradually before a scheduled grid-import event, and may use the
# prepared energy during the event. This avoids a myopic high-price recharge
# immediately after curtailment.
EVENT_PRECHARGE_HOURS = 4.0

def is_pre_event_window(step_index: int) -> bool:
    """Return True when grid charging may be used to prepare for the next event.

    V11-dynamicreserve does not prescribe an arbitrary 8 MWh event-start SOC.
    The rolling optimizer sees the future hard grid-import cap and battery dynamics,
    so it chooses the minimum economically/service-feasible precharge needed to keep
    the future event feasible.  This helper only opens the grid-charging window.
    """
    events = (SEASONAL_CURTAILMENT_EVENTS.get(ACTIVE_CURTAILMENT_SEASON, [])
              if ENABLE_SEASONAL_CURTAILMENT else [])
    if not events:
        return False
    event_start = min(float(ev["start_hour"]) for ev in events)
    pre_start = max(0.0, event_start - EVENT_PRECHARGE_HOURS)
    h = int(step_index) * dt
    return bool(pre_start <= h < event_start)

def get_soc_reserve_target_profile() -> np.ndarray:
    """Compatibility diagnostic profile.

    A fixed event SOC trajectory is intentionally not imposed.  The returned curve
    therefore shows only the normal reserve floor before the event and the normal
    terminal target after the event; actual pre-event SOC is determined endogenously
    by the rolling hard-cap optimization.
    """
    target = np.full(T, float(E_dispatch_reserve_min), dtype=float)
    events = (SEASONAL_CURTAILMENT_EVENTS.get(ACTIVE_CURTAILMENT_SEASON, [])
              if ENABLE_SEASONAL_CURTAILMENT else [])
    if not events:
        target[:] = E_terminal_target
        return target
    event_end = max(float(ev["end_hour"]) for ev in events)
    for i, hour in enumerate(hours):
        if float(hour) >= event_end:
            target[i] = E_terminal_target
    return np.clip(target, E_min, E_max)

def get_event_start_reserve_requirement():
    """No fixed event-start reserve is imposed in the dynamic-reserve formulation."""
    return None

def get_pre_event_soc_floor(step_index: int) -> float | None:
    """No fixed pre-event SOC floor; preparation is chosen by the rolling model."""
    return None

def get_soc_recovery_start_step() -> int:
    """Return the first 30-min step where post-event SOC recovery rules apply.

    For seasonal grid-event cases, recovery starts only after the last event
    *and* its grid-cap release ramp have fully ended.  This avoids imposing
    hard SOC recovery while the ramp-out grid-import cap is still binding.
    Without an event, the final recovery buffer is used.
    """
    events = SEASONAL_CURTAILMENT_EVENTS.get(ACTIVE_CURTAILMENT_SEASON, []) if ENABLE_SEASONAL_CURTAILMENT else []
    if events:
        event_end_hour = max(float(ev["end_hour"]) for ev in events)
        recovery_start_hour = event_end_hour + float(CURTAILMENT_RAMP_HOURS)
        return int(np.clip(round(recovery_start_hour / dt), 0, T - 1))
    return max(0, T - int(SOC_RECOVERY_BUFFER_STEPS))


def get_recovery_charge_limit(step_index: int) -> float:
    """Return the post-event charging limit for an absolute step."""
    return float(P_CH_RECOVERY_MAX)

def get_recovery_discharge_limit(step_index: int) -> float:
    """Return the post-event discharge limit used only for SOC restoration."""
    return float(P_DIS_RECOVERY_MAX)


def get_recovery_grid_cap(step_index: int) -> float:
    """Compatibility helper: V11 imposes no dedicated post-event grid-peak cap."""
    return float(P_grid_max)


def get_uniform_recovery_next_soc(current_soc, step_index: int,
                                  total_steps: int = T,
                                  target_soc: float = E_terminal_target):
    """Return the next-step SOC on a one-stage linear recovery trajectory.

    Recomputing the increment from the remaining SOC gap and remaining slots
    yields a constant-energy-per-step recovery when the constraint is binding.
    The expression is affine and can be used with both floats and Gurobi vars.
    """
    remaining_steps_including_current = max(1, int(total_steps) - int(step_index))
    return current_soc + (float(target_soc) - current_soc) / remaining_steps_including_current


gamma_grid_base_hourly = np.array([
    520, 520, 510, 500, 490, 470, 440, 410, 380, 350, 330, 310,
    300, 300, 310, 330, 360, 400, 440, 470, 490, 500, 510, 520
], dtype=float)


# =========================================================
# 1. User-selected actual data files
# =========================================================
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Seasonal public-data inputs stored in the project folder.
# The old single-day ``Electricy Price.csv`` input is no longer supported.
# PV and price files must both expose matching seasonal columns such as
# Spring_Typical, Summer_Typical, Autumn_Typical, and Winter_Typical.
price_csv_path = os.path.join(BASE_DIR, "data", "seasonal_price_profiles_48.csv")
pv_csv_path = os.path.join(BASE_DIR, "data", "seasonal_typical_and_average_pv_curves.csv")

season_profile_col = "Spring_Typical"
pv_profile_col = season_profile_col       # backward-compatible alias
price_profile_col = season_profile_col
price_market_region = "ERCOT LZ_NORTH"


# =========================================================
# 2. Concave aggregate workload-service model
# =========================================================
P_idle_service = 1.5
service_a = 1.8
service_beta = 0.72
service_pw_x = np.array([0, 2, 4, 6, 8, 10, 12, 16, 20, 25], dtype=float)

def service_rate_func(p: float) -> float:
    eff = max(0.0, p - P_idle_service)
    return service_a * (eff ** service_beta)

service_pw_y = np.array([service_rate_func(x) for x in service_pw_x], dtype=float)


# =========================================================
# 3. Aggregate workload-arrival profile
#    Default is synthetic, but it can be overwritten by trace-driven
#    arrivals from MIT GPU-block job templates using
#    configure_arrival_from_trace_templates().
# =========================================================
A_rate_base_hourly = np.array([
    2, 2, 2, 2, 3, 3, 4, 5, 6, 7, 7, 6,
    5, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 2
], dtype=float)


# =========================================================
# 4. Helper functions
# =========================================================
def upsample_hourly_to_halfhour_linear(arr_hourly: np.ndarray) -> np.ndarray:
    x_old = np.arange(len(arr_hourly))
    x_new = np.arange(0, len(arr_hourly), 0.5)
    return np.interp(x_new, x_old, arr_hourly)

def upsample_hourly_to_halfhour_step(arr_hourly: np.ndarray) -> np.ndarray:
    return np.repeat(np.asarray(arr_hourly, dtype=float), 2)

def load_seasonal_price_48(price_csv: str, profile_col: str) -> np.ndarray:
    """Load one 48-point seasonal ERCOT day-ahead price profile.

    The input is the wide-format file generated by
    ``build_ercot_seasonal_prices_final.py``. The old 24-row settlement-point
    file is intentionally unsupported so a formal run cannot silently reuse a
    single April price trajectory for all four seasons.
    """
    if not os.path.exists(price_csv):
        raise FileNotFoundError(f"Seasonal price CSV not found: {price_csv}")
    df = pd.read_csv(price_csv)
    if profile_col not in df.columns:
        available = [c for c in df.columns if c not in {"Step", "Hour"}]
        raise ValueError(
            f"Price column {profile_col!r} not found in {price_csv}. "
            f"Available seasonal columns: {available}"
        )
    values = pd.to_numeric(df[profile_col], errors="coerce").to_numpy(dtype=float)
    if len(values) != T:
        raise ValueError(f"Expected {T} half-hour price points, got {len(values)}.")
    if not np.all(np.isfinite(values)):
        bad = np.flatnonzero(~np.isfinite(values)).tolist()
        raise ValueError(f"Non-finite prices found in {profile_col!r} at rows {bad[:10]}.")
    return values


def load_actual_pv_48(pv_csv: str, pv_col: str) -> np.ndarray:
    df = pd.read_csv(pv_csv)
    if pv_col not in df.columns:
        raise ValueError(f"PV column '{pv_col}' not found in {pv_csv}")
    pv = df[pv_col].to_numpy(dtype=float)
    if len(pv) != 48:
        raise ValueError(f"Expected 48 PV points, got {len(pv)}")
    return np.clip(pv, 0.0, None)


def set_season_profile(profile_col: str, verbose: bool = False) -> dict:
    """Jointly select matching seasonal PV, price, and curtailment inputs.

    Example: ``set_season_profile("Winter_Typical")`` loads the Winter_Typical
    column from both seasonal CSV files and activates the winter grid-import
    curtailment profile. This prevents accidental cross-season data mismatch.
    """
    global season_profile_col, pv_profile_col, price_profile_col
    global P_pv_base, price_base

    profile_col = str(profile_col).strip()
    if not profile_col:
        raise ValueError("profile_col must be a non-empty seasonal column name.")

    pv = load_actual_pv_48(pv_csv_path, profile_col)
    price = load_seasonal_price_48(price_csv_path, profile_col)

    season_profile_col = profile_col
    pv_profile_col = profile_col
    price_profile_col = profile_col
    P_pv_base = pv
    price_base = price

    info = {
        "season_profile": profile_col,
        "pv_profile": profile_col,
        "price_profile": profile_col,
        "pv_energy_MWh": float(np.sum(P_pv_base) * dt),
        "pv_peak_MW": float(np.max(P_pv_base)),
        "price_mean_per_MWh": float(np.mean(price_base)),
        "price_min_per_MWh": float(np.min(price_base)),
        "price_max_per_MWh": float(np.max(price_base)),
        "price_market_region": price_market_region,
    }

    info["curtailment"] = configure_seasonal_curtailment(
        profile_col, enabled=ENABLE_SEASONAL_CURTAILMENT
    )

    if verbose:
        print("---------------------------------------------------------")
        print(f"Selected season profile : {profile_col}")
        print(f"PV daily energy        : {info['pv_energy_MWh']:.3f} MWh")
        print(f"PV peak                : {info['pv_peak_MW']:.3f} MW")
        print(
            f"DAM price min/mean/max : {info['price_min_per_MWh']:.3f} / "
            f"{info['price_mean_per_MWh']:.3f} / {info['price_max_per_MWh']:.3f} $/MWh"
        )
        print(f"Price region           : {price_market_region}")
        print("---------------------------------------------------------")

    return info


def set_pv_profile(profile_col: str, verbose: bool = False) -> dict:
    """Backward-compatible alias that now switches PV and price together."""
    return set_season_profile(profile_col, verbose=verbose)


# =========================================================
# 5. Load actual data
# =========================================================
# Formal runs fail fast when either seasonal input is missing or mismatched.
# A synthetic fallback is deliberately avoided because it can silently corrupt
# a 4-season batch experiment.
P_pv_base = load_actual_pv_48(pv_csv_path, season_profile_col)
price_base = load_seasonal_price_48(price_csv_path, season_profile_col)
configure_seasonal_curtailment(season_profile_col, enabled=ENABLE_SEASONAL_CURTAILMENT)

A_rate_base = upsample_hourly_to_halfhour_linear(A_rate_base_hourly)
gamma_grid_base = upsample_hourly_to_halfhour_step(gamma_grid_base_hourly)


def configure_arrival_from_profile_csv(
    profile_csv: str,
    column: str = "A_rate_work_units_per_h",
    min_rate: float = 0.0,
) -> np.ndarray:
    """Load new-arrival rate and carry-in initial backlog from V10 final daily profile."""
    global A_rate_base, W0
    df = pd.read_csv(profile_csv)
    if column not in df.columns:
        raise ValueError(f"Arrival profile must contain column {column!r}.")
    A = df[column].to_numpy(dtype=float)
    if len(A) != T:
        raise ValueError(f"Expected {T} upper-layer arrival points, got {len(A)}.")
    A_rate_base = np.maximum(A, float(min_rate))

    if "carry_in_initial_work_block_h" in df.columns:
        W0 = float(df["carry_in_initial_work_block_h"].sum())

    print(f"Arrival rate min / max: {A_rate_base.min():.3f} / {A_rate_base.max():.3f} work units/h")
    print(f"Initial carry-in backlog W0: {W0:.3f} work units")
    return A_rate_base


def configure_arrival_from_trace_templates(trace_templates, upper_dt: float = dt, lower_dt: float = 0.25,
                                           smoothing: float = 0.15, min_rate: float = 0.5) -> np.ndarray:
    """Overwrite the upper-layer aggregate arrival profile using lower-layer trace templates.

    The lower layer executes MIT trace-calibrated GPU-block jobs.  The upper layer
    still uses an aggregate service surrogate, so this helper converts the same
    lower-layer job-arrival schedule into a 48-point half-hour arrival-rate
    profile.  It does not make the upper layer simulate individual jobs; it only
    keeps the stochastic rolling optimizer statistically aligned with the
    trace-driven lower layer.
    """
    global A_rate_base
    if not trace_templates:
        return A_rate_base
    arrivals = np.zeros(T, dtype=float)
    for tpl in trace_templates:
        lower_step = int(getattr(tpl, "arrival_step", 0))
        upper_step = min(T - 1, max(0, lower_step // int(round(upper_dt / lower_dt))))
        work = float(getattr(tpl, "remaining_work", 0.0))
        arrivals[upper_step] += work / max(upper_dt, 1e-9)
    # Light smoothing avoids a too-spiky aggregate surrogate while preserving
    # the bursty trace-driven arrival pattern.
    if smoothing > 0:
        smoothed = arrivals.copy()
        for i in range(T):
            left = arrivals[i - 1] if i > 0 else arrivals[i]
            right = arrivals[i + 1] if i < T - 1 else arrivals[i]
            smoothed[i] = (1 - smoothing) * arrivals[i] + 0.5 * smoothing * (left + right)
        arrivals = smoothed
    A_rate_base = np.maximum(arrivals, min_rate)
    print("Upper-layer aggregate workload profile updated from MIT trace templates.")
    print(f"Arrival rate min / max: {A_rate_base.min():.3f} / {A_rate_base.max():.3f} work units/h")
    return A_rate_base


def get_actual_data_summary() -> dict:
    """Return the currently selected public-data profile without printing at import time."""
    return {
        "season_profile": str(season_profile_col),
        "pv_profile": str(pv_profile_col),
        "price_profile": str(price_profile_col),
        "pv_energy_MWh": float(np.sum(P_pv_base) * dt),
        "pv_peak_MW": float(np.max(P_pv_base)),
        "settlement_point": str(price_market_region),
        "price_mean_per_MWh": float(np.mean(price_base)),
        "price_min_per_MWh": float(np.min(price_base)),
        "price_max_per_MWh": float(np.max(price_base)),
    }


def print_actual_data_summary(prefix: str = "DATA") -> dict:
    """Print one compact data summary when explicitly requested by the main runner."""
    info = get_actual_data_summary()
    print(
        f"[{prefix}] PV={info['pv_profile']} | "
        f"energy={info['pv_energy_MWh']:.3f} MWh | "
        f"peak={info['pv_peak_MW']:.3f} MW | "
        f"price={info['price_min_per_MWh']:.3f}-{info['price_max_per_MWh']:.3f} $/MWh | "
        f"node={info['settlement_point']}"
    )
    return info


# =========================================================
# 6. Scenario / real trajectory generation
# =========================================================
def generate_forecast_scenarios(k: int, S: int, seed: int = 42):
    H = T - k
    rng = np.random.default_rng(seed + 1000 * k)
    pv_base_h = P_pv_base[k:]
    price_base_h = price_base[k:]
    A_rate_base_h = A_rate_base[k:]
    gamma_base_h = gamma_grid_base[k:]
    pv_factor = rng.uniform(0.90, 1.10, size=(S, 1))
    price_factor = rng.uniform(0.97, 1.03, size=(S, 1))
    a_factor = rng.uniform(0.92, 1.08, size=(S, 1))
    gamma_factor = rng.uniform(0.97, 1.03, size=(S, 1))
    pv_noise = rng.normal(0.0, 0.05, size=(S, H))
    price_noise = rng.normal(0.0, 0.02, size=(S, H))
    a_noise = rng.normal(0.0, 0.03, size=(S, H))
    gamma_noise = rng.normal(0.0, 0.015, size=(S, H))
    P_pv = np.clip(pv_base_h[None, :] * pv_factor * (1.0 + pv_noise), 0.0, None)
    price = np.clip(price_base_h[None, :] * price_factor * (1.0 + price_noise), 0.01, None)
    A_rate = np.clip(A_rate_base_h[None, :] * a_factor * (1.0 + a_noise), 0.0, None)
    gamma_grid = np.clip(gamma_base_h[None, :] * gamma_factor * (1.0 + gamma_noise), 0.0, None)
    return P_pv, price, A_rate, gamma_grid

def generate_real_trajectory(seed: int = 2026):
    rng = np.random.default_rng(seed)
    a_factor = rng.uniform(0.95, 1.05)
    gamma_factor = rng.uniform(0.98, 1.02)
    a_noise = rng.normal(0.0, 0.025, T)
    gamma_noise = rng.normal(0.0, 0.01, T)
    P_pv_real = P_pv_base.copy()
    price_real = price_base.copy()
    A_rate_real = np.clip(A_rate_base * a_factor * (1.0 + a_noise), 0.0, None)
    gamma_grid_real = np.clip(gamma_grid_base * gamma_factor * (1.0 + gamma_noise), 0.0, None)
    return P_pv_real, price_real, A_rate_real, gamma_grid_real


# =========================================================
# 7. One-step actual dispatch under realized state
#    Compact version: energy cost, event reserve, and hard grid cap.
# =========================================================
def actual_dispatch(P_target, pv_real, E_now, price_now, gamma_now,
                    grid_peak_base=None, grid_import_cap=None,
                    soc_reserve_target=None, step_index=None,
                    horizon_steps=None, terminal_soc_target=None,
                    terminal_soc_tolerance=None, planned_next_soc_target=None,
                    return_details: bool = False):
    m = gp.Model("actual_dispatch")
    m.Params.OutputFlag = 0

    # grid_peak_base is retained only for backward-compatible calls; V11 does not use peak shaving.

    P_grid = m.addVar(lb=0.0, ub=P_grid_max, vtype=GRB.CONTINUOUS, name="P_grid")
    P_ch = m.addVar(lb=0.0, ub=P_ch_max, vtype=GRB.CONTINUOUS, name="P_ch")
    P_ch_pv = m.addVar(lb=0.0, ub=P_ch_max, vtype=GRB.CONTINUOUS, name="P_ch_pv")
    P_ch_grid = m.addVar(lb=0.0, ub=P_ch_max, vtype=GRB.CONTINUOUS, name="P_ch_grid")
    P_pv_load = m.addVar(lb=0.0, ub=max(0.0, float(pv_real)), vtype=GRB.CONTINUOUS, name="P_pv_load")
    P_dis = m.addVar(lb=0.0, ub=P_dis_max, vtype=GRB.CONTINUOUS, name="P_dis")
    u_bat = m.addVar(vtype=GRB.BINARY, name="u_bat_charge_mode")
    u_grid_charge = m.addVar(vtype=GRB.BINARY, name="u_grid_charge")
    u_event_discharge = m.addVar(vtype=GRB.BINARY, name="u_event_discharge")
    P_curt = m.addVar(lb=0.0, ub=max(0.0, float(pv_real)), vtype=GRB.CONTINUOUS, name="P_curt")
    E_next = m.addVar(lb=E_min, ub=E_max, vtype=GRB.CONTINUOUS, name="E_next")

    # Soft variables are retained only for event-reserve and SOC-recovery goals.
    soc_shortage = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="soc_shortage")
    event_soc_shortage = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="event_soc_shortage")
    terminal_reachability_slack = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="terminal_reachability_slack")
    recovery_soc_tracking_slack = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="recovery_soc_tracking_slack")
    planned_soc_tracking_slack = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="planned_soc_tracking_slack")

    # Explicit source accounting: available PV first serves IT load or charges
    # the battery; grid charging is a separate, tightly gated variable.
    m.addConstr(P_pv_load + P_ch_pv + P_curt == float(pv_real), name="real_pv_allocation")
    m.addConstr(P_target == P_pv_load + P_grid + P_dis - P_ch_grid, name="real_power_balance")
    m.addConstr(P_ch == P_ch_pv + P_ch_grid, name="real_total_charge_split")
    m.addConstr(E_next == E_now + eta_ch * P_ch * dt - (1.0 / eta_dis) * P_dis * dt, name="real_battery_dyn")
    # Strict mutual exclusivity: charge mode (u_bat=1) or discharge mode (u_bat=0).
    m.addConstr(P_ch <= P_ch_max * u_bat, name="charge_mode_limit")
    m.addConstr(P_dis <= P_dis_max * (1.0 - u_bat), name="discharge_mode_limit")
    m.addConstr(P_ch_grid <= P_ch_max * u_grid_charge, name="grid_charge_activation")

    # Preserve the normal operating reserve before a scheduled event. During
    # the event, the emergency band [E_min, E_dispatch_reserve_min] is released.
    if step_index is not None and should_enforce_normal_reserve(int(step_index)):
        m.addConstr(E_next >= E_dispatch_reserve_min, name="normal_soc_reserve_floor")

    # No fixed pre-event SOC target is imposed.  The rolling optimizer chooses
    # the needed reserve from the future hard-cap constraints.  The realized
    # one-step dispatcher tracks the rolling first-step SOC plan softly so it
    # does not greedily deplete battery energy and destroy future feasibility.
    pre_event_window = (is_pre_event_window(int(step_index))
                        if step_index is not None else False)
    m.addConstr(event_soc_shortage == 0.0, name="disable_fixed_event_soc_shortage")
    if planned_next_soc_target is not None:
        planned_floor = max(E_min, float(planned_next_soc_target) - PLANNED_SOC_TRACKING_MARGIN)
        m.addConstr(
            E_next + planned_soc_tracking_slack >= planned_floor,
            name="track_rolling_next_soc",
        )
    else:
        m.addConstr(planned_soc_tracking_slack == 0.0, name="disable_planned_soc_tracking")

    recovery_active = False
    if step_index is not None:
        recovery_active = int(step_index) >= get_soc_recovery_start_step()
    if recovery_active:
        recovery_charge_limit = get_recovery_charge_limit(int(step_index))
        m.addConstr(P_ch <= recovery_charge_limit, name="post_event_charge_limit")
        # One-stage uniform recovery: each step advances by an equal share of
        # the remaining SOC gap. A high-penalty slack preserves feasibility.
        uniform_next_soc = get_uniform_recovery_next_soc(
            float(E_now), int(step_index),
            T if horizon_steps is None else int(horizon_steps),
            E_terminal_target if terminal_soc_target is None else float(terminal_soc_target),
        )
        m.addConstr(
            E_next >= uniform_next_soc,
            name="hard_uniform_post_event_soc_recovery",
        )
        m.addConstr(
            recovery_soc_tracking_slack == 0.0,
            name="disable_recovery_soc_tracking_slack",
        )
    else:
        m.addConstr(recovery_soc_tracking_slack == 0.0, name="disable_recovery_soc_tracking_slack")

    # Grid charging is allowed only for scheduled event preparation or
    # post-event/terminal recovery. PV charging remains available at any time.
    grid_charge_allowed = pre_event_window or recovery_active
    if not grid_charge_allowed:
        m.addConstr(P_ch_grid == 0.0, name="disable_routine_grid_charging")
        m.addConstr(u_grid_charge == 0.0, name="disable_grid_charge_binary")

    # Event-oriented battery with bidirectional post-event SOC restoration.
    # During an event, discharge is allowed only when the hard grid cap binds.
    # After the event, limited discharge is allowed only to remove excess SOC
    # above E_terminal_target; this is restoration, not peak shaving/arbitrage.
    event_active_now = (is_curtailment_active_step(int(step_index))
                        if step_index is not None else False)
    if event_active_now:
        m.addConstr(P_dis <= P_dis_max * u_event_discharge, name="event_discharge_activation")
        m.addConstr(P_dis >= 1e-5 * u_event_discharge, name="event_discharge_positive_if_active")
        if grid_import_cap is not None:
            m.addConstr(
                P_grid >= float(grid_import_cap) - P_grid_max * (1.0 - u_event_discharge),
                name="event_discharge_only_at_binding_cap",
            )
    elif recovery_active:
        m.addConstr(u_event_discharge == 0.0, name="disable_event_discharge_binary_in_recovery")
        # Bidirectional terminal-state restoration:
        # - if the realized SOC is at/below the terminal target, recovery discharge is disabled;
        # - if it is above the target, limited discharge is allowed but cannot undershoot it.
        if float(E_now) <= float(E_terminal_target) + 1e-9:
            m.addConstr(P_dis == 0.0, name="disable_recovery_discharge_below_target")
        else:
            m.addConstr(P_dis <= get_recovery_discharge_limit(int(step_index)),
                        name="post_event_discharge_limit")
            m.addConstr(E_next >= E_terminal_target, name="post_event_no_undershoot")
    else:
        m.addConstr(P_dis == 0.0, name="disable_non_event_discharge")
        m.addConstr(u_event_discharge == 0.0, name="disable_event_discharge_binary")

    # Hard terminal-SOC reachability for sequential realized dispatch.
    # This is not a fixed hourly SOC trajectory: it only preserves enough
    # remaining charging capability to reach the exact end-of-day SOC target.
    if step_index is not None:
        total_steps = T if horizon_steps is None else int(horizon_steps)
        k_now = int(step_index)
        if not (0 <= k_now < total_steps):
            raise ValueError(
                f"step_index must lie in [0, {total_steps - 1}], got {k_now}."
            )
        target_terminal = (
            E_terminal_target
            if terminal_soc_target is None
            else float(terminal_soc_target)
        )
        remaining_steps_after = max(0, total_steps - k_now - 1)
        # Hard terminal recovery: the sequential dispatcher must preserve enough
        # SOC/headroom so that the exact terminal target remains reachable.
        # At the last step, E_next is fixed exactly at E_terminal_target.
        future_charge_limit = (
            get_recovery_charge_limit(k_now)
            if k_now >= get_soc_recovery_start_step()
            else P_ch_max
        )
        future_discharge_limit = (
            get_recovery_discharge_limit(k_now)
            if k_now >= get_soc_recovery_start_step()
            else P_dis_max
        )
        future_max_charge_energy = (
            remaining_steps_after * eta_ch * future_charge_limit * dt
        )
        future_max_discharge_energy = (
            remaining_steps_after * (future_discharge_limit / eta_dis) * dt
        )
        terminal_reachability_floor = max(
            E_min, target_terminal - future_max_charge_energy
        )
        terminal_reachability_ceiling = min(
            E_max, target_terminal + future_max_discharge_energy
        )
        if k_now == total_steps - 1:
            m.addConstr(E_next == target_terminal, name="hard_terminal_soc")
        else:
            m.addConstr(
                E_next >= terminal_reachability_floor,
                name="hard_terminal_soc_reachability_low",
            )
            m.addConstr(
                E_next <= terminal_reachability_ceiling,
                name="hard_terminal_soc_reachability_high",
            )
        m.addConstr(terminal_reachability_slack == 0.0, name="disable_terminal_reachability_slack")

    if step_index is None:
        m.addConstr(terminal_reachability_slack == 0.0, name="disable_terminal_reachability_slack")

    # No fixed hourly SOC target is imposed in realized dispatch.
    # The variable is retained at zero for backward-compatible diagnostics.
    m.addConstr(soc_shortage == 0.0, name="disable_hourly_soc_target")
    if grid_import_cap is not None:
        m.addConstr(P_grid <= float(grid_import_cap), name="hard_realized_grid_import_cap")

    real_grid_cost = price_now * P_grid * dt
    battery_throughput_cost = c_battery_throughput * (P_ch + P_dis) * dt
    reserve_shortage_cost = 0.0 * soc_shortage
    event_reserve_cost = lambda_event_reserve * event_soc_shortage
    planned_soc_tracking_cost = lambda_planned_soc_tracking * planned_soc_tracking_slack
    m.setObjective(
        real_grid_cost + battery_throughput_cost + reserve_shortage_cost
        + event_reserve_cost + planned_soc_tracking_cost,
        GRB.MINIMIZE
    )
    m.optimize()

    if m.status != GRB.OPTIMAL:
        if m.status == GRB.INFEASIBLE:
            try:
                m.computeIIS()
                iis_path = os.path.join(BASE_DIR, "actual_dispatch_infeasible.ilp")
                m.write(iis_path)
                raise RuntimeError(
                    f"Actual dispatch failed. Gurobi status = {m.status}. "
                    f"IIS written to {iis_path}"
                )
            except gp.GurobiError:
                pass
        raise RuntimeError(f"Actual dispatch failed. Gurobi status = {m.status}")

    if return_details:
        # Keep the 8-value return signature for runner compatibility.
        # V11 has no peak-shaving metric and no grid-cap slack by construction.
        return (P_grid.X, P_ch.X, P_dis.X, P_curt.X, E_next.X,
                0.0, soc_shortage.X, 0.0)
    return P_grid.X, P_ch.X, P_dis.X, P_curt.X, E_next.X


# =========================================================
# 8. Compact rolling-horizon optimization at time k
#    Energy + reduced service + hard grid event + execution feedback.
# =========================================================
def solve_rolling_step(k, W_now, E_now, P_prev, P_pv_scen, price_scen, A_rate_scen, gamma_grid_scen,
                       lower_min_feasible_power=None, lower_max_feasible_power=None,
                       feasibility_margin=FEASIBILITY_MARGIN):
    H = T - k
    scenarios = range(S)

    # 动态终端积压惩罚（最后6步线性增加至3倍）
    if H <= 6:
        dynamic_factor = 1 + 2 * (6 - H) / 6.0
    else:
        dynamic_factor = 1.0
    lambda_terminal_effective = lambda_terminal * dynamic_factor

    m = gp.Model(f"rolling_step_{k}")
    m.Params.OutputFlag = 0
    m.Params.Method = 1
    m.Params.Presolve = 2
    m.Params.Threads = 0
    m.Params.NumericFocus = 1
    m.Params.DualReductions = 0
    m.Params.InfUnbdInfo = 1

    P_bar = m.addVars(H, lb=P_min, ub=P_max, vtype=GRB.CONTINUOUS, name="P_bar")
    P_grid = m.addVars(S, H, lb=0.0, ub=P_grid_max, vtype=GRB.CONTINUOUS, name="P_grid")
    P_ch = m.addVars(S, H, lb=0.0, ub=P_ch_max, vtype=GRB.CONTINUOUS, name="P_ch")
    P_ch_pv = m.addVars(S, H, lb=0.0, ub=P_ch_max, vtype=GRB.CONTINUOUS, name="P_ch_pv")
    P_ch_grid = m.addVars(S, H, lb=0.0, ub=P_ch_max, vtype=GRB.CONTINUOUS, name="P_ch_grid")
    P_pv_load = m.addVars(S, H, lb=0.0, vtype=GRB.CONTINUOUS, name="P_pv_load")
    P_dis = m.addVars(S, H, lb=0.0, ub=P_dis_max, vtype=GRB.CONTINUOUS, name="P_dis")
    # One non-anticipative charge/discharge mode per horizon step.
    # Sharing the mode across scenarios keeps the MILP compact while strictly
    # preventing simultaneous charge and discharge in every scenario.
    u_bat = m.addVars(H, vtype=GRB.BINARY, name="u_bat_charge_mode")
    # Scenario-specific activation binary for tightly gated grid charging.
    u_grid_charge = m.addVars(S, H, vtype=GRB.BINARY, name="u_grid_charge")
    u_event_discharge = m.addVars(S, H, vtype=GRB.BINARY, name="u_event_discharge")
    u_recovery_discharge = m.addVars(S, H, vtype=GRB.BINARY, name="u_recovery_discharge")
    P_curt = m.addVars(S, H, lb=0.0, vtype=GRB.CONTINUOUS, name="P_curt")

    E = m.addVars(S, H + 1, lb=E_min, ub=E_max, vtype=GRB.CONTINUOUS, name="E")
    W = m.addVars(S, H + 1, lb=0.0, vtype=GRB.CONTINUOUS, name="W")

    Served = m.addVars(S, H, lb=0.0, vtype=GRB.CONTINUOUS, name="Served")
    ProcRate = m.addVars(H, lb=0.0, vtype=GRB.CONTINUOUS, name="ProcRate")

    # Soft SOC targets remain for event preparation and end-of-day recovery.
    event_reserve_slack = m.addVars(S, lb=0.0, vtype=GRB.CONTINUOUS, name="event_reserve_slack")
    terminal_soc_slack = m.addVars(S, lb=0.0, vtype=GRB.CONTINUOUS, name="terminal_soc_slack")
    recovery_soc_tracking_slack_plan = m.addVars(S, H, lb=0.0, vtype=GRB.CONTINUOUS, name="recovery_soc_tracking_slack_plan")
    precharge_soc_slack_plan = m.addVars(S, H, lb=0.0, vtype=GRB.CONTINUOUS, name="precharge_soc_slack_plan")

    feas_slack_low = None
    feas_slack_high = None
    if lower_min_feasible_power is not None or lower_max_feasible_power is not None:
        feas_slack_low = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="feas_slack_low")
        feas_slack_high = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="feas_slack_high")

    for s in scenarios:
        m.addConstr(W[s, 0] == W_now, name=f"init_backlog_s{s}")
        m.addConstr(E[s, 0] == E_now, name=f"init_energy_s{s}")

    curtailment_cap_profile = get_curtailment_cap_profile()
    rolling_curtailment_cap = curtailment_cap_profile[k:]
    event_reserve = get_event_start_reserve_requirement()

    for t in range(H):
        m.addGenConstrPWL(
            P_bar[t], ProcRate[t],
            service_pw_x.tolist(),
            service_pw_y.tolist(),
            name=f"pwl_service_{t}"
        )
        # Season-dependent grid-import curtailment is imposed below on P_grid[s, t].
        # P_bar is not directly capped; the optimizer decides whether PV/battery
        # support is sufficient or whether IT/GPU power must be reduced.

    if lower_max_feasible_power is not None and feas_slack_high is not None:
        m.addConstr(
            P_bar[0] <= float(lower_max_feasible_power) + feasibility_margin + feas_slack_high,
            name="lower_max_feasible_feedback"
        )
    if lower_min_feasible_power is not None and feas_slack_low is not None:
        m.addConstr(
            P_bar[0] >= max(P_min, float(lower_min_feasible_power) - feasibility_margin) - feas_slack_low,
            name="lower_min_feasible_feedback"
        )

    for t in range(H):
        if t == 0:
            m.addConstr(P_bar[t] - P_prev <= MAX_RAMP, name=f"hard_ramp_up_{t}")
            m.addConstr(P_prev - P_bar[t] <= MAX_RAMP, name=f"hard_ramp_down_{t}")
        else:
            m.addConstr(P_bar[t] - P_bar[t - 1] <= MAX_RAMP, name=f"hard_ramp_up_{t}")
            m.addConstr(P_bar[t - 1] - P_bar[t] <= MAX_RAMP, name=f"hard_ramp_down_{t}")

    for s in scenarios:
        for t in range(H):
            m.addConstr(
                P_pv_load[s, t] + P_ch_pv[s, t] + P_curt[s, t] == P_pv_scen[s, t],
                name=f"pv_allocation_s{s}_t{t}"
            )
            m.addConstr(
                P_bar[t] == P_pv_load[s, t] + P_grid[s, t] + P_dis[s, t] - P_ch_grid[s, t],
                name=f"power_balance_s{s}_t{t}"
            )
            m.addConstr(
                P_ch[s, t] == P_ch_pv[s, t] + P_ch_grid[s, t],
                name=f"total_charge_split_s{s}_t{t}"
            )
            # Grid-import curtailment: the utility limits how much power can be
            # imported from the grid. The data center can respond using PV,
            # battery discharge, and only if necessary IT/GPU power reduction.
            m.addConstr(
                P_grid[s, t] <= float(rolling_curtailment_cap[t]),
                name=f"hard_grid_import_cap_s{s}_t{t}"
            )
            m.addConstr(Served[s, t] <= ProcRate[t] * dt, name=f"service_cap_s{s}_t{t}")
            m.addConstr(Served[s, t] <= W[s, t] + A_rate_scen[s, t] * dt, name=f"service_available_s{s}_t{t}")
            m.addConstr(W[s, t + 1] == W[s, t] - Served[s, t] + A_rate_scen[s, t] * dt, name=f"backlog_dyn_s{s}_t{t}")
            m.addConstr(E[s, t + 1] == E[s, t] + eta_ch * P_ch[s, t] * dt - (1.0 / eta_dis) * P_dis[s, t] * dt, name=f"battery_dyn_s{s}_t{t}")
            m.addConstr(P_ch[s, t] <= P_ch_max * u_bat[t], name=f"charge_mode_limit_s{s}_t{t}")
            m.addConstr(P_dis[s, t] <= P_dis_max * (1.0 - u_bat[t]), name=f"discharge_mode_limit_s{s}_t{t}")
            m.addConstr(P_ch_grid[s, t] <= P_ch_max * u_grid_charge[s, t], name=f"grid_charge_activation_s{s}_t{t}")

            abs_step = k + t
            if should_enforce_normal_reserve(abs_step):
                m.addConstr(
                    E[s, t + 1] >= E_dispatch_reserve_min,
                    name=f"normal_soc_reserve_floor_s{s}_t{t}",
                )

            # Dynamic reserve: no prescribed 8 MWh SOC trajectory.  The future
            # hard grid-cap constraints plus battery dynamics determine how much
            # charging is necessary before the event.
            pre_event_window = is_pre_event_window(abs_step)
            m.addConstr(
                precharge_soc_slack_plan[s, t] == 0.0,
                name=f"disable_fixed_precharge_soc_slack_s{s}_t{t}",
            )

            if abs_step >= get_soc_recovery_start_step():
                recovery_charge_limit = get_recovery_charge_limit(abs_step)
                m.addConstr(
                    P_ch[s, t] <= recovery_charge_limit,
                    name=f"post_event_charge_limit_s{s}_t{t}",
                )
                uniform_next_soc = get_uniform_recovery_next_soc(
                    E[s, t], abs_step, T, E_terminal_target
                )
                m.addConstr(
                    E[s, t + 1] >= uniform_next_soc,
                    name=f"hard_uniform_post_event_soc_recovery_s{s}_t{t}",
                )
                m.addConstr(
                    recovery_soc_tracking_slack_plan[s, t] == 0.0,
                    name=f"disable_recovery_soc_tracking_slack_s{s}_t{t}",
                )
            else:
                m.addConstr(
                    recovery_soc_tracking_slack_plan[s, t] == 0.0,
                    name=f"disable_recovery_soc_tracking_slack_s{s}_t{t}",
                )

            # Grid charging is reserved for event preparation and recovery;
            # routine charging must come from available PV.
            grid_charge_allowed = pre_event_window or (abs_step >= get_soc_recovery_start_step())
            if not grid_charge_allowed:
                m.addConstr(P_ch_grid[s, t] == 0.0, name=f"disable_routine_grid_charging_s{s}_t{t}")
                m.addConstr(u_grid_charge[s, t] == 0.0, name=f"disable_grid_charge_binary_s{s}_t{t}")

            # Event discharge supports the hard cap. After the event, limited
            # discharge is allowed only for restoration of SOC above the terminal
            # target. Routine pre-event/non-event discharge remains disabled.
            if is_curtailment_active_step(abs_step):
                m.addConstr(u_recovery_discharge[s, t] == 0.0,
                            name=f"disable_recovery_discharge_binary_in_event_s{s}_t{t}")
                m.addConstr(P_dis[s, t] <= P_dis_max * u_event_discharge[s, t],
                            name=f"event_discharge_activation_s{s}_t{t}")
                m.addConstr(P_dis[s, t] >= 1e-5 * u_event_discharge[s, t],
                            name=f"event_discharge_positive_if_active_s{s}_t{t}")
                m.addConstr(
                    P_grid[s, t] >= float(rolling_curtailment_cap[t])
                    - P_grid_max * (1.0 - u_event_discharge[s, t]),
                    name=f"event_discharge_only_at_binding_cap_s{s}_t{t}",
                )
            elif abs_step >= get_soc_recovery_start_step():
                m.addConstr(u_event_discharge[s, t] == 0.0,
                            name=f"disable_event_discharge_binary_in_recovery_s{s}_t{t}")
                # Recovery discharge is optional.  If activated, it may remove only
                # SOC above the terminal target; when SOC is below target, the model
                # can charge gradually without being forced to jump to E_terminal_target.
                m.addConstr(
                    P_dis[s, t] <= get_recovery_discharge_limit(abs_step) * u_recovery_discharge[s, t],
                    name=f"post_event_discharge_limit_s{s}_t{t}",
                )
                m.addConstr(
                    E[s, t] >= E_terminal_target
                    - (E_max - E_min) * (1.0 - u_recovery_discharge[s, t]),
                    name=f"recovery_discharge_only_above_target_s{s}_t{t}",
                )
                m.addConstr(
                    E[s, t + 1] >= E_terminal_target
                    - (E_max - E_min) * (1.0 - u_recovery_discharge[s, t]),
                    name=f"post_event_no_undershoot_s{s}_t{t}",
                )
            else:
                m.addConstr(P_dis[s, t] == 0.0, name=f"disable_non_event_discharge_s{s}_t{t}")
                m.addConstr(u_event_discharge[s, t] == 0.0, name=f"disable_event_discharge_binary_s{s}_t{t}")
                m.addConstr(u_recovery_discharge[s, t] == 0.0,
                            name=f"disable_recovery_discharge_binary_s{s}_t{t}")

        # No fixed event-start SOC requirement in the dynamic-reserve model.
        # Future hard-cap feasibility determines the reserve endogenously.
        m.addConstr(event_reserve_slack[s] == 0.0, name=f"disable_fixed_event_reserve_slack_s{s}")

        # Hard end-of-horizon cyclic recovery for the representative day.
        # No terminal SOC slack is used in the V11 hard-terminal formulation.
        m.addConstr(
            E[s, H] == E_terminal_target,
            name=f"hard_terminal_soc_s{s}"
        )
        m.addConstr(terminal_soc_slack[s] == 0.0, name=f"disable_terminal_soc_slack_s{s}")

    expected_operating_cost = gp.quicksum(
        omega[s] * (
            gp.quicksum(
                price_scen[s, t] * P_grid[s, t] * dt
                + lambda_backlog * W[s, t] * dt
                + c_battery_throughput * (P_ch[s, t] + P_dis[s, t]) * dt
                for t in range(H)
            )
            + lambda_terminal_effective * W[s, H]
        )
        for s in scenarios
    )

    obj = expected_operating_cost

    if feas_slack_low is not None and feas_slack_high is not None:
        obj += lambda_feas * (feas_slack_low + feas_slack_high)


    m.setObjective(obj, GRB.MINIMIZE)
    m.optimize()

    if m.status != GRB.OPTIMAL:
        print(f"Rolling step {k} failed. Gurobi status = {m.status}")
        if m.status in [GRB.INFEASIBLE, GRB.INF_OR_UNBD]:
            try:
                m.computeIIS()
                m.write(f"rolling_step_{k}.ilp")
                print(f"IIS written to rolling_step_{k}.ilp")
            except Exception as e:
                print("IIS generation failed:", e)
        raise RuntimeError(f"Rolling step {k} not optimal. Gurobi status = {m.status}")

    P_bar_plan = np.array([P_bar[t].X for t in range(H)])
    Ramp_plan = np.abs(np.diff(np.r_[P_prev, P_bar_plan]))
    ProcRate_plan = np.array([ProcRate[t].X for t in range(H)])

    W_pred = np.zeros((S, H + 1))
    E_pred = np.zeros((S, H + 1))
    Served_pred = np.zeros((S, H))
    for s in scenarios:
        W_pred[s, :] = [W[s, t].X for t in range(H + 1)]
        E_pred[s, :] = [E[s, t].X for t in range(H + 1)]
        Served_pred[s, :] = [Served[s, t].X for t in range(H)]

    result = {
        "P_exec": P_bar[0].X,
        "P_plan": P_bar_plan,
        "Ramp_plan": Ramp_plan,
        "ProcRate_plan": ProcRate_plan,
        "W_pred": W_pred,
        "E_pred": E_pred,
        "Served_pred": Served_pred,
        "planned_next_soc_mean": float(np.mean(E_pred[:, 1])) if H >= 1 else float(E_now),
        "planned_next_soc_min": float(np.min(E_pred[:, 1])) if H >= 1 else float(E_now),
        "planned_next_soc_max": float(np.max(E_pred[:, 1])) if H >= 1 else float(E_now),
        "obj": m.objVal,
        "expected_energy_cost": sum(omega[s] * sum(price_scen[s, t] * P_grid[s, t].X * dt for t in range(H)) for s in scenarios),
        "expected_pv_charge_MWh": float(sum(omega[s] * sum(P_ch_pv[s, t].X * dt for t in range(H)) for s in scenarios)),
        "expected_grid_charge_MWh": float(sum(omega[s] * sum(P_ch_grid[s, t].X * dt for t in range(H)) for s in scenarios)),
        "expected_carbon_cost": 0.0,
        "expected_battery_cycle_cost": 0.0,
        "peak_excess_plan": 0.0,
        "expected_event_soc_shortage": sum(omega[s] * event_reserve_slack[s].X for s in scenarios),
        "expected_gradual_precharge_shortage": float(sum(
            omega[s] * sum(precharge_soc_slack_plan[s, t].X for t in range(H))
            for s in scenarios
        )),
        "expected_terminal_soc_shortage": 0.0,
        "expected_soc_reserve_shortage": 0.0,
        "recovery_start_step": int(get_soc_recovery_start_step()),
        "recovery_charge_limit_MW": float(P_CH_RECOVERY_MAX),
        "recovery_discharge_limit_MW": float(P_DIS_RECOVERY_MAX),
        "recovery_grid_cap_MW": float(P_grid_max),  # no dedicated recovery peak cap in V11
        "recovery_policy": "single_stage_uniform_soc_ramp",
        "event_reserve_policy": "dynamic_from_rolling_hard_cap_feasibility",
        "terminal_soc_target": float(E_terminal_target),
        "terminal_soc_tolerance": 0.0,
        "feas_slack_low": 0.0 if feas_slack_low is None else feas_slack_low.X,
        "feas_slack_high": 0.0 if feas_slack_high is None else feas_slack_high.X,
        "grid_cap_slack_plan_first_avg": 0.0,
        "grid_cap_slack_plan_first_max": 0.0,
        "grid_cap_slack_plan_horizon_avg": 0.0,
        "recovery_grid_slack_plan_first_avg": 0.0,
        "recovery_grid_slack_plan_horizon_avg": 0.0,
        "recovery_soc_tracking_slack_plan_horizon_avg": float(np.mean([[recovery_soc_tracking_slack_plan[s, t].X for t in range(H)] for s in scenarios])),
        "grid_import_cap_exec": float(curtailment_cap_profile[k]),
        "grid_import_cap_plan": rolling_curtailment_cap.copy(),
        "grid_import_curtailment_active_exec": bool(curtailment_cap_profile[k] < P_grid_max - 1e-6),
        # Backward-compatible names used by the runner/plotter.
        "curtailment_cap_exec": float(curtailment_cap_profile[k]),
        "curtailment_cap_plan": rolling_curtailment_cap.copy(),
        "curtailment_active_exec": bool(curtailment_cap_profile[k] < P_grid_max - 1e-6),
    }
    return result


# =========================================================
# 9. Coupling helpers for lower-layer co-simulation (unchanged)
# =========================================================
def configure_for_lower_layer(idle_power: float = 1.5, power_per_gpu: float = 0.12,
                              gpu_total: int = 64, service_scale: float = 2.6,
                              p_max_margin: float = P_MAX_MARGIN):
    global P_max, P_min, P_idle_service, service_a, service_beta, service_pw_x, service_pw_y
    P_min = idle_power
    P_max = idle_power + power_per_gpu * gpu_total - float(p_max_margin)
    P_idle_service = idle_power
    service_a = float(service_scale)
    service_beta = 0.72
    service_pw_x = np.array([P_min, 2.5, 3.5, 5.0, 6.5, 8.0, P_max], dtype=float)
    service_pw_x = np.unique(np.clip(service_pw_x, P_min, P_max))
    service_pw_y = np.array([service_rate_func(x) for x in service_pw_x], dtype=float)
    # Re-apply curtailment after P_max is updated by the lower-layer envelope.
    configure_seasonal_curtailment(pv_profile_col, enabled=ENABLE_SEASONAL_CURTAILMENT)
    return {"P_min": P_min, "P_max": P_max, "P_peak_base": GRID_EVENT_BASELINE_IMPORT_MW,
            "service_pw_x": service_pw_x, "service_pw_y": service_pw_y,
            "curtailment": summarize_curtailment_profile()}


def sanitize_feasibility_feedback(lower_min_feasible_power=None, lower_max_feasible_power=None):
    """Clamp lower-layer feedback to the upper-layer executable envelope.

    The lower layer reports a one-step execution-feasible power interval based
    on active jobs, discrete GPU levels, and per-job reconfiguration limits.
    This helper prevents numerical or state-transition edge cases from pushing
    the rolling optimizer outside [P_min, P_max].
    """
    lo = None if lower_min_feasible_power is None else float(np.clip(lower_min_feasible_power, P_min, P_max))
    hi = None if lower_max_feasible_power is None else float(np.clip(lower_max_feasible_power, P_min, P_max))
    if lo is not None and hi is not None and lo > hi:
        mid = 0.5 * (lo + hi)
        lo = hi = float(np.clip(mid, P_min, P_max))
    return lo, hi

def solve_initial_day_ahead(seed: int = 42):
    P_pv_scen_da, price_scen_da, A_rate_scen_da, gamma_grid_scen_da = generate_forecast_scenarios(k=0, S=S, seed=seed)
    return solve_rolling_step(0, W0, E_init, P_init, P_pv_scen_da, price_scen_da, A_rate_scen_da, gamma_grid_scen_da)

def solve_one_rolling_target(k: int, W_now: float, E_now: float, P_prev: float, seed: int = 42,
                             lower_min_feasible_power=None, lower_max_feasible_power=None):
    P_pv_scen, price_scen, A_rate_scen, gamma_grid_scen = generate_forecast_scenarios(k, S, seed=seed)
    lower_min_feasible_power, lower_max_feasible_power = sanitize_feasibility_feedback(
        lower_min_feasible_power, lower_max_feasible_power
    )
    return solve_rolling_step(k, W_now, E_now, P_prev, P_pv_scen, price_scen, A_rate_scen, gamma_grid_scen,
                              lower_min_feasible_power, lower_max_feasible_power)

def run_upper_layer_open_loop(use_rolling: bool = True, seed: int = 42):
    P_pv_real, price_real, A_rate_real, gamma_grid_real = generate_real_trajectory(seed=2026)
    W_real = np.zeros(T + 1)
    E_real = np.zeros(T + 1)
    W_real[0] = W0
    E_real[0] = E_init

    P_exec_hist = np.zeros(T)
    P_grid_hist = np.zeros(T)
    P_ch_hist = np.zeros(T)
    P_dis_hist = np.zeros(T)
    P_curt_hist = np.zeros(T)
    served_real_hist = np.zeros(T)

    day_ahead_res = solve_initial_day_ahead(seed=seed)
    P_day_ahead_plan = day_ahead_res["P_plan"].copy()
    grid_cap_profile = get_curtailment_cap_profile()
    P_prev = P_init

    for k in range(T):
        if use_rolling:
            res = day_ahead_res if k == 0 else solve_one_rolling_target(k, W_real[k], E_real[k], P_prev, seed=seed)
            P_exec = res["P_plan"][0]
        else:
            P_exec = P_day_ahead_plan[k]

        P_exec_hist[k] = P_exec
        P_grid, P_ch, P_dis, P_curt, E_next = actual_dispatch(
            P_exec, P_pv_real[k], E_real[k], price_real[k], gamma_grid_real[k],
            grid_import_cap=float(grid_cap_profile[k]),
            step_index=k,
            horizon_steps=T,
            planned_next_soc_target=float(res.get("planned_next_soc_mean", E_real[k])) if use_rolling else None,
        )
        P_grid_hist[k] = P_grid
        P_ch_hist[k] = P_ch
        P_dis_hist[k] = P_dis
        P_curt_hist[k] = P_curt

        available_work_real = W_real[k] + A_rate_real[k] * dt
        served_real = min(np.interp(P_exec, service_pw_x, service_pw_y) * dt, available_work_real)
        served_real_hist[k] = served_real
        W_real[k + 1] = max(0.0, W_real[k] - served_real + A_rate_real[k] * dt)
        E_real[k + 1] = E_next
        P_prev = P_exec

    return {
        "P_exec_hist": P_exec_hist,
        "W_real": W_real,
        "E_real": E_real,
        "P_grid_hist": P_grid_hist,
        "P_ch_hist": P_ch_hist,
        "P_dis_hist": P_dis_hist,
        "P_curt_hist": P_curt_hist,
        "served_real_hist": served_real_hist,
        "P_pv_real": P_pv_real,
        "price_real": price_real,
        "A_rate_real": A_rate_real,
        "gamma_grid_real": gamma_grid_real,
    }


if __name__ == "__main__":
    configure_for_lower_layer()
    res = run_upper_layer_open_loop(use_rolling=True)
    print("Executed upper-layer target P_exec_hist [MW]:")
    print(np.round(res["P_exec_hist"], 3))
    print("Final aggregate backlog:", round(float(res["W_real"][-1]), 3))
    print("Final SOC:", round(float(res["E_real"][-1]), 3))