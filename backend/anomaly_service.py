"""Anomaly Detection service: IQR (univariate statistical bounds) and Isolation Forest (multivariate combinations)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import CANONICAL_PARAMETERS
from .ml_service import extract_actual_moisture, extract_canonical_row, extract_timestamp, load_dataset_dataframe

ANOMALY_DISCLAIMER = (
    "Statistical anomalies identify unusual sensor values (IQR) or unusual multi-parameter combinations "
    "(Isolation Forest). They are not confirmed machine failures—verify sensors and process conditions before taking action."
)

PROCESS_PARAMS = [p for p in CANONICAL_PARAMETERS if not p["is_lab"]]
PROCESS_KEYS = [p["key"] for p in PROCESS_PARAMS]
KEY_META = {p["key"]: p for p in CANONICAL_PARAMETERS}

_REF_DF_CACHE: dict[str, tuple[pd.DataFrame, str, dict[str, dict[str, float]]]] = {}
_IFOREST_CACHE: dict[tuple[str, float, tuple[str, ...]], tuple[SimpleImputer, StandardScaler, IsolationForest]] = {}


def _rows_to_canonical_df(raw_rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, list[str], list[float | None]]:
    records = [extract_canonical_row(r) for r in raw_rows]
    timestamps = [extract_timestamp(r) or f"Row {i + 1}" for i, r in enumerate(raw_rows)]
    actuals = [extract_actual_moisture(r) for r in raw_rows]
    df = pd.DataFrame(records)
    return df, timestamps, actuals


def _compute_iqr_bounds(ref_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    iqr_bounds: dict[str, dict[str, float]] = {}
    for key in PROCESS_KEYS:
        series = pd.to_numeric(ref_df[key], errors="coerce").dropna()
        if len(series) < 4:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        iqr_bounds[key] = {
            "q1": round(q1, 3),
            "q3": round(q3, 3),
            "iqr": round(iqr, 3),
            "lower": round(q1 - 1.5 * iqr, 3),
            "upper": round(q3 + 1.5 * iqr, 3),
        }
    return iqr_bounds


def invalidate_anomaly_cache(dataset_id: str | None = None) -> None:
    """Clear cached reference baselines/IsolationForest models when an uploaded dataset updates."""
    if not dataset_id:
        _REF_DF_CACHE.clear()
        _IFOREST_CACHE.clear()
    else:
        _REF_DF_CACHE.pop(dataset_id, None)
        for k in [key for key in _IFOREST_CACHE if key[0] == dataset_id]:
            _IFOREST_CACHE.pop(k, None)


def _get_reference_baseline(reference_dataset: str, fallback_df: pd.DataFrame) -> tuple[pd.DataFrame, str, dict[str, dict[str, float]]]:
    if reference_dataset in _REF_DF_CACHE:
        return _REF_DF_CACHE[reference_dataset]
    try:
        ref_raw_df, ref_meta = load_dataset_dataframe(reference_dataset)
        ref_records = [extract_canonical_row(r) for r in ref_raw_df.to_dict(orient="records")]
        ref_df = pd.DataFrame(ref_records)
        kind_lbl = "uploaded rows" if ref_meta.get("is_uploaded") else "historical rows"
        ref_source_label = f"{ref_meta['name']} ({ref_meta['records']} {kind_lbl})"
        bounds = _compute_iqr_bounds(ref_df)
        _REF_DF_CACHE[reference_dataset] = (ref_df, ref_source_label, bounds)
        return ref_df, ref_source_label, bounds
    except Exception:
        return fallback_df, "Uploaded Batch (Self-Reference)", _compute_iqr_bounds(fallback_df)


def run_anomaly_detection(
    raw_rows: list[dict[str, Any]],
    reference_dataset: str = "combined",
    contamination: float = 0.05,
) -> dict[str, Any]:
    """Run IQR and Isolation Forest anomaly detection on target rows using historical reference bounds."""
    if not raw_rows:
        raise ValueError("No records supplied for anomaly detection.")

    target_df, timestamps, actuals = _rows_to_canonical_df(raw_rows)
    ref_df, ref_source_label, iqr_bounds = _get_reference_baseline(reference_dataset, target_df)

    # 1. IQR Univariate Analysis per process parameter
    affected_param_counts: dict[str, int] = {k: 0 for k in PROCESS_KEYS}

    # 2. Isolation Forest Multivariate Analysis on active process columns
    usable_cols = [
        k for k in PROCESS_KEYS
        if k in ref_df.columns and ref_df[k].notna().sum() >= 10 and target_df[k].notna().sum() >= 1
    ]
    iforest_preds = np.ones(len(target_df), dtype=int)
    iforest_scores = np.zeros(len(target_df), dtype=float)
    contam_clamped = round(min(max(float(contamination), 0.01), 0.25), 3)
    if len(usable_cols) >= 3 and len(ref_df) >= 20:
        cache_key = (ref_source_label, contam_clamped, tuple(usable_cols))
        if cache_key in _IFOREST_CACHE:
            imputer, scaler, iso = _IFOREST_CACHE[cache_key]
        else:
            imputer = SimpleImputer(strategy="median")
            scaler = StandardScaler()
            ref_mat = scaler.fit_transform(imputer.fit_transform(ref_df[usable_cols]))
            iso = IsolationForest(
                n_estimators=150,
                contamination=contam_clamped,
                random_state=42,
            )
            iso.fit(ref_mat)
            if ref_source_label != "Uploaded Batch (Self-Reference)":
                _IFOREST_CACHE[cache_key] = (imputer, scaler, iso)

        tgt_mat = scaler.transform(imputer.transform(target_df[usable_cols]))
        iforest_preds = iso.predict(tgt_mat)  # -1 = anomaly, 1 = normal
        iforest_scores = iso.decision_function(tgt_mat)  # lower = more anomalous

    # 3. Combine per-record details
    records_out: list[dict[str, Any]] = []
    iqr_anomaly_count = 0
    iforest_anomaly_count = 0
    combined_anomaly_count = 0

    for idx in range(len(target_df)):
        row_vals = target_df.iloc[idx]
        flagged_params: list[dict[str, Any]] = []

        for key, bounds in iqr_bounds.items():
            raw_val = row_vals.get(key)
            if pd.isna(raw_val):
                continue
            val = float(raw_val)
            if val < bounds["lower"] or val > bounds["upper"]:
                affected_param_counts[key] += 1
                direction = "below" if val < bounds["lower"] else "above"
                flagged_params.append(
                    {
                        "key": key,
                        "label": KEY_META[key]["label"],
                        "tag": KEY_META[key]["tag"],
                        "unit": KEY_META[key]["unit"],
                        "value": round(val, 3),
                        "lower": bounds["lower"],
                        "upper": bounds["upper"],
                        "direction": direction,
                    }
                )

        iqr_flagged = len(flagged_params) > 0
        iforest_flagged = int(iforest_preds[idx]) == -1
        is_anomaly = iqr_flagged or iforest_flagged

        if iqr_flagged:
            iqr_anomaly_count += 1
        if iforest_flagged:
            iforest_anomaly_count += 1
        if is_anomaly:
            combined_anomaly_count += 1

        records_out.append(
            {
                "row_index": idx + 1,
                "timestamp": timestamps[idx],
                "is_anomaly": is_anomaly,
                "iqr_anomaly": iqr_flagged,
                "iforest_anomaly": iforest_flagged,
                "iforest_score": round(float(iforest_scores[idx]), 4),
                "flagged_parameters": flagged_params,
                "actual_moisture": round(float(actuals[idx]), 4) if actuals[idx] is not None else None,
                "sensor_values": {
                    k: (round(float(row_vals[k]), 3) if pd.notna(row_vals.get(k)) else None)
                    for k in PROCESS_KEYS
                },
            }
        )

    total = len(records_out)
    normal = total - combined_anomaly_count
    anomaly_pct = round((combined_anomaly_count / total) * 100.0, 2) if total > 0 else 0.0

    affected_summary = sorted(
        [
            {
                "key": k,
                "label": KEY_META[k]["label"],
                "tag": KEY_META[k]["tag"],
                "unit": KEY_META[k]["unit"],
                "count": cnt,
                "bounds": iqr_bounds.get(k),
            }
            for k, cnt in affected_param_counts.items()
            if cnt > 0
        ],
        key=lambda x: x["count"],
        reverse=True,
    )

    # Downsample timeline cleanly to <= 120 points for chart performance while keeping all anomalies accessible
    step = max(total // 120, 1)
    timeline = [
        {
            "row_index": r["row_index"],
            "timestamp": r["timestamp"],
            "iforest_score": r["iforest_score"],
            "flagged_count": len(r["flagged_parameters"]),
            "status": "Anomaly" if r["is_anomaly"] else "Normal",
            "iqr_anomaly": r["iqr_anomaly"],
            "iforest_anomaly": r["iforest_anomaly"],
        }
        for r in records_out[::step]
    ]

    return {
        "reference_source": ref_source_label,
        "summary": {
            "total_records": total,
            "normal_records": normal,
            "anomalous_records": combined_anomaly_count,
            "anomaly_percentage": anomaly_pct,
            "iqr_anomalies": iqr_anomaly_count,
            "iforest_anomalies": iforest_anomaly_count,
        },
        "affected_parameters": affected_summary,
        "iqr_bounds": [
            {
                "key": k,
                "label": KEY_META[k]["label"],
                "tag": KEY_META[k]["tag"],
                "unit": KEY_META[k]["unit"],
                **b,
            }
            for k, b in iqr_bounds.items()
        ],
        "timeline": timeline,
        "anomalous_records": [r for r in records_out if r["is_anomaly"]][:250],
        "all_records_preview": records_out[:200],
        "disclaimer": ANOMALY_DISCLAIMER,
    }
