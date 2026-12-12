"""Early Sensor Drift Warning service using EWMA control statistics and trend slope diagnostics."""

from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np
import pandas as pd

from .config import CANONICAL_PARAMETERS
from .golden_batch import GOLDEN_OPERATING_WINDOWS
from .ml_service import extract_canonical_row, extract_timestamp, load_dataset_dataframe

PROCESS_PARAMS = [p for p in CANONICAL_PARAMETERS if not p["is_lab"]]
PROCESS_KEYS = [p["key"] for p in PROCESS_PARAMS]
KEY_META = {p["key"]: p for p in CANONICAL_PARAMETERS}
GOLDEN_BOUNDS = {w["key"]: (float(w["min"]), float(w["max"])) for w in GOLDEN_OPERATING_WINDOWS}

_DRIFT_HINTS: dict[str, str] = {
    "air_inlet_temp": "Check steam header pressure, air-heater heat transfer, and inlet valve modulation.",
    "air_outlet_temp": "Shift impacts final powder moisture directly; inspect feed rate and evaporative heat load balance.",
    "ifbd_temp": "Inspect integrated fluid-bed air heating damper and distributor plate cleanliness.",
    "vfbd_1st_temp": "Verify Stage-1 vibro-fluidized bed air temperature control and powder retention time.",
    "vfbd_2nd_temp": "Review Stage-2 fluid-bed cooling/conditioning air flow and coil temperature.",
    "vfbd_3rd_temp": "Inspect final vibro-fluidized bed chilling temperature before packaging.",
    "neck_cooling_temp": "Check tower neck cooling jacket airflow to prevent wall build-up near atomizer.",
    "conc_feed_rate": "Review high-pressure feed pump RPM/flow transmitter stability and tank supply.",
    "conc_density": "Check evaporator solids concentration upstream; density shifts alter droplet drying load.",
    "conc_temp": "Verify concentrate pre-heater PID loop; viscosity changes affect atomization.",
    "feed_pump_pressure": "Rising pressure suggests atomizer nozzle buildup; falling pressure suggests pump wear or cavitation.",
    "cyclone_a_vac_a": "Cyclone A differential drift indicates cyclone buildup, rotary valve air-lock leak, or baghouse restriction.",
    "cyclone_a_vac_b": "Secondary Cyclone A vacuum drift suggests dust filter resistance or fines carry-over.",
    "cyclone_b_vac_a": "Cyclone B vacuum shift may indicate cyclone fouling or exhaust damper imbalance.",
    "cyclone_b_vac_b": "Secondary Cyclone B pressure drift warrants filter/line differential inspection.",
    "chamber_vacuum": "Drying chamber vacuum shift indicates exhaust/supply blower imbalance or air-seal leakage.",
    "vfbd_vacuum": "Fluid-bed exhaust vacuum drift signals powder bed height buildup or exhaust filter loading.",
    "steam_flow": "Main header steam flow shift; check upstream boiler pressure and steam trap condition.",
    "motor_current_1": "Atomizer motor load shift suggests concentrate viscosity change, imbalance, or bearing drag.",
    "motor_current_2": "Exhaust fan motor current drift signals fan belt slip, damper shift, or filter fouling.",
    "motor_current_3": "Supply air blower current drift warrants inlet filter and damper linkage inspection.",
}

_DRIFT_LOCK = threading.RLock()
_REF_STATS_CACHE: dict[str, tuple[str, dict[str, dict[str, float]]]] = {}


def invalidate_drift_cache(dataset_id: str | None = None) -> None:
    """Drop cached EWMA baseline stats when an uploaded reference dataset is updated."""
    with _DRIFT_LOCK:
        if not dataset_id:
            _REF_STATS_CACHE.clear()
        else:
            _REF_STATS_CACHE.pop(dataset_id, None)


def _get_reference_stats(reference_dataset: str) -> tuple[str, dict[str, dict[str, float]]]:
    with _DRIFT_LOCK:
        if reference_dataset in _REF_STATS_CACHE:
            return _REF_STATS_CACHE[reference_dataset]

    df, meta = load_dataset_dataframe(reference_dataset)
    records = [extract_canonical_row(r) for r in df.to_dict(orient="records")]
    ref_df = pd.DataFrame(records)
    stats: dict[str, dict[str, float]] = {}
    for key in PROCESS_KEYS:
        s = pd.to_numeric(ref_df[key], errors="coerce").dropna()
        if len(s) < 10:
            continue
        mu = float(s.mean())
        std = max(float(s.std(ddof=1)), 1e-4)
        stats[key] = {
            "mean": mu,
            "std": std,
            "q05": float(s.quantile(0.05)),
            "q95": float(s.quantile(0.95)),
        }
    label = f"{meta['name']} ({meta['records']:,} rows)"
    with _DRIFT_LOCK:
        _REF_STATS_CACHE[reference_dataset] = (label, stats)
    return label, stats


def analyze_sensor_drift(
    dataset_id: str = "dataset2",
    reference_dataset: str = "combined",
    window_size: int = 40,
    ewma_lambda: float = 0.22,
    raw_rows: list[dict[str, Any]] | None = None,
    source_label: str | None = None,
) -> dict[str, Any]:
    """Compute EWMA smoothed process drift statistics & early warnings across continuous plant sensors."""
    win = min(max(int(window_size), 10), 200)
    lam = min(max(float(ewma_lambda), 0.05), 0.60)
    ref_label, ref_stats = _get_reference_stats(reference_dataset)

    if raw_rows is not None:
        tail_rows = raw_rows[-win:]
        src_name = source_label or "Uploaded Batch Sequence"
    else:
        df, meta = load_dataset_dataframe(dataset_id)
        tail_df = df.tail(win).where(pd.notna(df.tail(win)), None)
        tail_rows = tail_df.to_dict(orient="records")
        src_name = f"{meta['name']} (latest {len(tail_rows)} runs)"

    canon_rows = [extract_canonical_row(r) for r in tail_rows]
    timestamps = [extract_timestamp(r) or f"Run #{i + 1}" for i, r in enumerate(tail_rows)]
    win_df = pd.DataFrame(canon_rows)

    sensors_out: list[dict[str, Any]] = []
    series_by_key: dict[str, dict[str, Any]] = {}
    sigma_factor = math.sqrt(lam / (2.0 - lam))

    for key in PROCESS_KEYS:
        if key not in ref_stats or key not in win_df.columns:
            continue
        raw_s = pd.to_numeric(win_df[key], errors="coerce")
        valid_mask = raw_s.notna()
        valid_vals = raw_s[valid_mask].to_numpy(dtype=float)
        valid_ts = [timestamps[i] for i, ok in enumerate(valid_mask) if ok]
        if len(valid_vals) < 5:
            continue

        mu = ref_stats[key]["mean"]
        std = ref_stats[key]["std"]
        ewma_sigma = max(std * sigma_factor, 1e-5)

        ewma_vals: list[float] = []
        z_cur = mu
        for v in valid_vals:
            z_cur = lam * float(v) + (1.0 - lam) * z_cur
            ewma_vals.append(round(float(z_cur), 4))

        ewma_latest = ewma_vals[-1]
        raw_latest = float(valid_vals[-1])
        ewma_z = round((ewma_latest - mu) / ewma_sigma, 2)

        x_idx = np.arange(len(valid_vals), dtype=float)
        slope_per_10 = float(np.polyfit(x_idx, valid_vals, 1)[0] * 10.0) if len(valid_vals) >= 4 else 0.0
        norm_slope = slope_per_10 / std

        g_bounds = GOLDEN_BOUNDS.get(key)
        near_or_breach_golden = False
        if g_bounds:
            g_min, g_max = g_bounds
            span = max(g_max - g_min, 1e-6)
            if ewma_latest < g_min or ewma_latest > g_max:
                near_or_breach_golden = True
            elif (ewma_latest - g_min) / span < 0.08 and norm_slope < -0.15:
                near_or_breach_golden = True
            elif (g_max - ewma_latest) / span < 0.08 and norm_slope > 0.15:
                near_or_breach_golden = True

        abs_z = abs(ewma_z)
        if abs_z >= 2.2 or near_or_breach_golden:
            status = "Critical Drift"
        elif abs_z >= 1.25 or (abs(norm_slope) >= 0.45 and abs_z >= 0.7):
            status = "Early Warning"
        else:
            status = "Stable"

        if slope_per_10 > 0.08 * std:
            direction = "Rising ↑"
        elif slope_per_10 < -0.08 * std:
            direction = "Falling ↓"
        else:
            direction = "Steady →"

        meta = KEY_META[key]
        sensors_out.append(
            {
                "key": key,
                "label": meta["label"],
                "tag": meta["tag"],
                "unit": meta["unit"],
                "baseline_mean": round(mu, 3),
                "baseline_std": round(std, 3),
                "latest_raw": round(raw_latest, 3),
                "latest_ewma": round(ewma_latest, 3),
                "ewma_z": ewma_z,
                "slope_per_10": round(slope_per_10, 3),
                "trend_direction": direction,
                "status": status,
                "golden_min": g_bounds[0] if g_bounds else None,
                "golden_max": g_bounds[1] if g_bounds else None,
                "diagnostic_hint": _DRIFT_HINTS.get(key, "Inspect sensor calibration and local control loop."),
            }
        )

        series_by_key[key] = {
            "label": meta["label"],
            "tag": meta["tag"],
            "unit": meta["unit"],
            "timestamps": [str(t)[:16] for t in valid_ts],
            "raw": [round(float(v), 3) for v in valid_vals],
            "ewma": ewma_vals,
            "baseline_mean": round(mu, 3),
            "ucl": round(mu + 2.2 * ewma_sigma, 3),
            "lcl": round(mu - 2.2 * ewma_sigma, 3),
            "golden_min": g_bounds[0] if g_bounds else None,
            "golden_max": g_bounds[1] if g_bounds else None,
        }

    sensors_out.sort(key=lambda s: ({"Critical Drift": 0, "Early Warning": 1, "Stable": 2}[s["status"]], -abs(s["ewma_z"])))

    crit_cnt = sum(1 for s in sensors_out if s["status"] == "Critical Drift")
    warn_cnt = sum(1 for s in sensors_out if s["status"] == "Early Warning")
    stable_cnt = sum(1 for s in sensors_out if s["status"] == "Stable")
    health = "Critical Drift Detected" if crit_cnt > 0 else "Early Warning Watch" if warn_cnt > 0 else "Process Stable"

    return {
        "source": src_name,
        "reference": ref_label,
        "window_size": len(tail_rows),
        "ewma_lambda": lam,
        "summary": {
            "monitored_sensors": len(sensors_out),
            "critical_count": crit_cnt,
            "early_warning_count": warn_cnt,
            "stable_count": stable_cnt,
            "overall_health": health,
        },
        "sensors": sensors_out,
        "top_series_keys": [s["key"] for s in sensors_out[:12]],
        "series": series_by_key,
    }
