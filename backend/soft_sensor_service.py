"""Auxiliary SCADA-only Soft Sensor for live estimation between laboratory BD/Wettability tests."""

from __future__ import annotations

import logging
import threading
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from .config import CANONICAL_PARAMETERS, COLUMN_ALIASES, TARGET_COLUMN, UPLOAD_MODEL_DIR
from .golden_batch import evaluate_golden_batch
from .ml_service import extract_canonical_row, load_dataset_dataframe

logger = logging.getLogger("spray_dryer.soft_sensor")

PROCESS_PARAMS = [p for p in CANONICAL_PARAMETERS if not p["is_lab"]]
PROCESS_KEYS = [p["key"] for p in PROCESS_PARAMS]
KEY_TO_META = {p["key"]: p for p in CANONICAL_PARAMETERS}

SOFT_SENSOR_DISCLAIMER = (
    "Live SCADA Estimate (Pending QA Lab Verification): Computed strictly from continuous online plant sensors "
    "without laboratory BD or Wettability. Use for between-lab trend awareness only—never as a certified QA substitute."
)

_ALIAS_BY_KEY: dict[str, list[str]] = {}
for p in CANONICAL_PARAMETERS:
    candidates = [p["dataset1_col"], p["dataset2_col"], p["tag"], p["key"]]
    for alias_list_key, alias_vals in COLUMN_ALIASES.items():
        if alias_list_key in (p["dataset1_col"], p["dataset2_col"]):
            candidates.extend(alias_vals)
    _ALIAS_BY_KEY[p["key"]] = list(dict.fromkeys(candidates))


def _vectorized_canonical_frame(df: pd.DataFrame) -> pd.DataFrame:
    df_cols_lower = {str(c).strip().lower(): c for c in df.columns}
    data: dict[str, pd.Series] = {}
    for p in CANONICAL_PARAMETERS:
        matched_col = None
        for cand in _ALIAS_BY_KEY[p["key"]]:
            if cand.lower() in df_cols_lower:
                matched_col = df_cols_lower[cand.lower()]
                break
        if matched_col:
            data[p["key"]] = pd.to_numeric(df[matched_col], errors="coerce")
        else:
            data[p["key"]] = pd.Series(np.nan, index=df.index, dtype=float)
    target_col = df_cols_lower.get(TARGET_COLUMN.lower()) or df_cols_lower.get("moisture")
    data["moisture"] = pd.to_numeric(df[target_col], errors="coerce") if target_col else pd.Series(np.nan, index=df.index, dtype=float)
    return pd.DataFrame(data)


class SoftSensorRegistry:
    """Trains/caches SCADA-only auxiliary ExtraTrees models estimating Moisture, BD, and Wettability."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._bundle: dict[str, Any] | None = None
        self._bundle_path: Path = UPLOAD_MODEL_DIR / "soft_sensor_bundle_v1.joblib"

    def _fit_target_estimator(self, canon_df: pd.DataFrame, target_key: str) -> dict[str, Any]:
        sub = canon_df[canon_df[target_key].notna()].copy()
        imputer = SimpleImputer(strategy="median")
        X_mat = imputer.fit_transform(sub[PROCESS_KEYS])
        y_vec = sub[target_key].to_numpy(dtype=float)

        X_train, X_test, y_train, y_test = train_test_split(X_mat, y_vec, test_size=0.2, random_state=42)
        est = ExtraTreesRegressor(
            n_estimators=120,
            max_depth=22,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        )
        est.fit(X_train, y_train)
        preds = est.predict(X_test)

        pairs = sorted(zip(PROCESS_KEYS, est.feature_importances_), key=lambda x: float(x[1]), reverse=True)
        top_features = [
            {
                "key": k,
                "label": KEY_TO_META[k]["label"],
                "importance": round(float(imp), 4),
            }
            for k, imp in pairs[:8]
        ]

        return {
            "estimator": est,
            "imputer": imputer,
            "medians": {k: round(float(m), 4) for k, m in zip(PROCESS_KEYS, imputer.statistics_)},
            "metrics": {
                "r2": round(float(r2_score(y_test, preds)), 4),
                "mae": round(float(mean_absolute_error(y_test, preds)), 4),
                "rmse": round(float(root_mean_squared_error(y_test, preds)), 4),
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
            },
            "top_features": top_features,
        }

    def get_bundle(self) -> dict[str, Any]:
        with self._lock:
            if self._bundle is not None:
                return self._bundle
            if self._bundle_path.exists():
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        loaded = joblib.load(self._bundle_path)
                    if isinstance(loaded, dict) and loaded.get("version") == 1:
                        self._bundle = loaded
                        return self._bundle
                except Exception as exc:
                    logger.warning("Rebuilding soft sensor bundle after load error: %s", exc)

            df, meta = load_dataset_dataframe("combined")
            canon_df = _vectorized_canonical_frame(df)

            bundle = {
                "version": 1,
                "training_dataset": meta["name"],
                "feature_keys": list(PROCESS_KEYS),
                "targets": {
                    "moisture": self._fit_target_estimator(canon_df, "moisture"),
                    "bd": self._fit_target_estimator(canon_df, "bd"),
                    "wettability": self._fit_target_estimator(canon_df, "wettability"),
                },
            }
            try:
                joblib.dump(bundle, self._bundle_path, compress=3)
            except Exception as exc:
                logger.warning("Could not persist soft sensor bundle: %s", exc)
            self._bundle = bundle
            return self._bundle

    def get_status(self) -> dict[str, Any]:
        bundle = self.get_bundle()
        targets_info = {}
        for tkey, tdata in bundle["targets"].items():
            targets_info[tkey] = {
                "metrics": tdata["metrics"],
                "top_features": tdata["top_features"],
            }
        return {
            "prediction_type": "scada_soft_sensor_estimate",
            "training_dataset": bundle["training_dataset"],
            "process_feature_count": len(PROCESS_KEYS),
            "requires_lab_inputs": False,
            "targets": targets_info,
            "disclaimer": SOFT_SENSOR_DISCLAIMER,
        }

    def predict_between_labs(self, raw_row: dict[str, Any], profile_id: str = "economic") -> dict[str, Any]:
        canonical = extract_canonical_row(raw_row)
        provided_keys = [k for k in PROCESS_KEYS if canonical.get(k) is not None]
        if len(provided_keys) < 6:
            raise ValueError(
                f"SCADA Soft Sensor requires at least 6 continuous online process sensor readings (received {len(provided_keys)})."
            )

        bundle = self.get_bundle()
        row_arr = np.array([[canonical.get(k) if canonical.get(k) is not None else np.nan for k in PROCESS_KEYS]], dtype=float)
        imputed_keys = [KEY_TO_META[k]["label"] for k in PROCESS_KEYS if canonical.get(k) is None]

        estimates: dict[str, dict[str, Any]] = {}
        for tkey, decimals in (("moisture", 3), ("bd", 4), ("wettability", 2)):
            tdata = bundle["targets"][tkey]
            x_imp = tdata["imputer"].transform(row_arr)
            est = tdata["estimator"]
            val = float(est.predict(x_imp)[0])
            tree_preds = np.asarray([tree.predict(x_imp)[0] for tree in est.estimators_], dtype=float)
            std_val = float(np.std(tree_preds))
            ci_half = 1.96 * std_val
            estimates[tkey] = {
                "value": round(val, decimals),
                "ci_95_half": round(ci_half, decimals),
                "ci_lower": round(val - ci_half, decimals),
                "ci_upper": round(val + ci_half, decimals),
                "holdout_mae": tdata["metrics"]["mae"],
                "holdout_r2": tdata["metrics"]["r2"],
            }

        process_only_features = {k: canonical.get(k) for k in PROCESS_KEYS}
        golden = evaluate_golden_batch(process_only_features, profile_id)

        return {
            "prediction_type": "scada_soft_sensor_estimate",
            "requires_qa_lab_verification": True,
            "provided_sensor_count": len(provided_keys),
            "total_process_sensors": len(PROCESS_KEYS),
            "imputed_sensors": imputed_keys,
            "estimates": estimates,
            "golden_batch_process_only": golden,
            "disclaimer": SOFT_SENSOR_DISCLAIMER,
        }


soft_sensor_registry = SoftSensorRegistry()
