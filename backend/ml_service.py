"""Machine Learning service for ExtraTreesRegressor loading, validation, prediction, training, and templates."""

from __future__ import annotations

import io
import logging
import re
import threading
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import openpyxl
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from .config import (
    CANONICAL_PARAMETERS,
    COLUMN_ALIASES,
    DATA_DIR,
    DATASET_SPECS,
    MODEL_DIR,
    MODEL_SPECS,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    UPLOAD_DATA_DIR,
    UPLOAD_MODEL_DIR,
)
from .db import get_uploaded_dataset_meta, list_uploaded_datasets, save_uploaded_dataset_meta

logger = logging.getLogger("spray_dryer.ml")

# Map any alias (lowercase trimmed) -> canonical key
_ALIAS_TO_KEY: dict[str, str] = {}
for param in CANONICAL_PARAMETERS:
    _ALIAS_TO_KEY[param["key"].lower()] = param["key"]
    _ALIAS_TO_KEY[param["tag"].lower()] = param["key"]
    _ALIAS_TO_KEY[param["label"].lower()] = param["key"]
    _ALIAS_TO_KEY[param["dataset1_col"].lower()] = param["key"]
    _ALIAS_TO_KEY[param["dataset2_col"].lower()] = param["key"]

for feat_col, aliases in COLUMN_ALIASES.items():
    # find canonical key using exact column match or canonical key/tag match
    matched_key = None
    alias_lowers = {a.lower() for a in aliases}
    for param in CANONICAL_PARAMETERS:
        if (
            feat_col in (param["dataset1_col"], param["dataset2_col"])
            or param["key"].lower() in alias_lowers
            or param["tag"].lower() in alias_lowers
        ):
            matched_key = param["key"]
            break
    if matched_key:
        for alias in aliases:
            _ALIAS_TO_KEY[alias.lower()] = matched_key

_KEY_TO_PARAM = {p["key"]: p for p in CANONICAL_PARAMETERS}

# In-memory dataset cache keyed by dataset_id -> (path_str, mtime, df, meta)
_DATASET_LOCK = threading.RLock()
_DATASET_CACHE: dict[str, tuple[str, float, pd.DataFrame, dict[str, Any]]] = {}


def resolve_model_path(model_id: str) -> tuple[Path | None, str]:
    """Return (path, origin) checking newly trained/uploaded models first, then original MODEL_DIR."""
    spec = MODEL_SPECS.get(model_id)
    if not spec:
        return None, "unknown"
    filename = spec["filename"]
    uploaded_trained = UPLOAD_MODEL_DIR / f"trained_{filename}"
    if uploaded_trained.exists():
        return uploaded_trained, "newly_trained"
    uploaded_raw = UPLOAD_MODEL_DIR / filename
    if uploaded_raw.exists():
        return uploaded_raw, "uploaded_saved"
    original = MODEL_DIR / filename
    if original.exists():
        return original, "original_saved"
    return None, "missing"


def resolve_dataset_path(dataset_id: str) -> Path | None:
    spec = DATASET_SPECS.get(dataset_id)
    if not spec:
        return None
    uploaded = UPLOAD_DATA_DIR / spec["filename"]
    if uploaded.exists():
        return uploaded
    original = DATA_DIR / spec["filename"]
    if original.exists():
        return original
    return None


def _read_tabular_bytes(filename: str, content: bytes) -> pd.DataFrame:
    lower = (filename or "").lower()
    if lower.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(content))
    elif lower.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(content))
    else:
        raise ValueError("Unsupported file format. Please upload a .xlsx, .xls, or .csv file.")
    if df.empty:
        raise ValueError("Uploaded file contains 0 data rows.")
    return df


def register_uploaded_dataset(filename: str, content: bytes, created_by: str = "operator_session") -> dict[str, Any]:
    """Persist an uploaded .xlsx/.xls/.csv dataset to UPLOAD_DATA_DIR & SQLite so all pages can select it."""
    clean_name = Path(filename or "upload.xlsx").name
    df = _read_tabular_bytes(clean_name, content)
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(clean_name).stem).strip("_").lower()[:48] or "dataset"
    ext = Path(clean_name).suffix.lower() or ".xlsx"
    dataset_id = f"upload:{stem}"

    UPLOAD_DATA_DIR.mkdir(parents=True, exist_ok=True)
    stored_path = UPLOAD_DATA_DIR / f"up_{stem}{ext}"
    stored_path.write_bytes(content)

    has_moisture = any(str(c).strip().lower() in ("moisture (%)", "moisture", "actual_moisture", "actual moisture") for c in df.columns)
    meta = {
        "dataset_id": dataset_id,
        "name": f"Uploaded · {clean_name}",
        "filename": clean_name,
        "stored_path": str(stored_path),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "has_actual_moisture": has_moisture,
        "created_by": created_by,
    }
    save_uploaded_dataset_meta(meta)

    with _DATASET_LOCK:
        _DATASET_CACHE.pop(dataset_id, None)

    return {
        **meta,
        "records": int(len(df)),
        "columns": int(len(df.columns)),
        "is_uploaded": True,
    }


def list_all_datasets() -> list[dict[str, Any]]:
    """Return all uploaded datasets followed by built-in datasets in UI display order."""
    items: list[dict[str, Any]] = []
    for u in list_uploaded_datasets():
        p = Path(u["stored_path"])
        if not p.exists():
            continue
        items.append(
            {
                "dataset_id": u["dataset_id"],
                "name": u["name"],
                "filename": u["filename"],
                "records": int(u["row_count"]),
                "columns": int(u["column_count"]),
                "has_actual_moisture": bool(u["has_actual_moisture"]),
                "created_at": u["created_at"],
                "is_uploaded": True,
            }
        )

    for ds_id in ("dataset2", "dataset1", "combined"):
        spec = DATASET_SPECS[ds_id]
        items.append(
            {
                "dataset_id": ds_id,
                "name": spec["name"],
                "filename": spec["filename"],
                "records": spec["expected_records"],
                "columns": spec["expected_columns"],
                "has_actual_moisture": True,
                "is_uploaded": False,
            }
        )
    return items


def _short_ds_name(filename: str, max_len: int = 22) -> str:
    if len(filename) <= max_len:
        return filename
    keep_start = max_len - 10
    return f"{filename[:keep_start]}…{filename[-9:]}"


def get_dataset_dropdown_options(reference_mode: bool = False) -> list[dict[str, str]]:
    """Build dropdown options pairing built-in datasets with any user-uploaded spreadsheets."""
    all_ds = list_all_datasets()
    uploaded = [d for d in all_ds if d["is_uploaded"]]
    if reference_mode:
        opts = [
            {"label": "Combined Historical Baseline", "value": "combined"},
            {"label": "Dataset 1 Baseline", "value": "dataset1"},
            {"label": "Dataset 2 Baseline", "value": "dataset2"},
        ]
        for d in uploaded:
            opts.append({"label": f"Uploaded: {_short_ds_name(d['filename'])} ({d['records']:,})", "value": d["dataset_id"]})
        return opts

    opts = [{"label": f"Uploaded: {_short_ds_name(d['filename'])} ({d['records']:,})", "value": d["dataset_id"]} for d in uploaded]
    for d in all_ds:
        if not d["is_uploaded"]:
            opts.append({"label": f"{d['name']} ({d['records']:,} rows)", "value": d["dataset_id"]})
    return opts


def load_dataset_dataframe(dataset_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    if dataset_id.startswith("upload:"):
        up_meta = get_uploaded_dataset_meta(dataset_id)
        if not up_meta:
            raise ValueError(f"Uploaded dataset '{dataset_id}' was not found.")
        path = Path(up_meta["stored_path"])
        if not path.exists():
            raise FileNotFoundError(f"Uploaded dataset file '{up_meta['filename']}' no longer exists on disk.")
        mtime = path.stat().st_mtime
        with _DATASET_LOCK:
            cached = _DATASET_CACHE.get(dataset_id)
            if cached and cached[0] == str(path) and cached[1] == mtime:
                return cached[2], cached[3]
            df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
            meta = {
                "dataset_id": dataset_id,
                "name": up_meta["name"],
                "filename": up_meta["filename"],
                "records": int(len(df)),
                "columns": int(len(df.columns)),
                "expected_records": int(len(df)),
                "expected_columns": int(len(df.columns)),
                "is_uploaded": True,
            }
            _DATASET_CACHE[dataset_id] = (str(path), mtime, df, meta)
            return df, meta

    spec = DATASET_SPECS.get(dataset_id)
    if not spec:
        raise ValueError(f"Unknown dataset_id: {dataset_id}")
    path = resolve_dataset_path(dataset_id)
    if not path or not path.exists():
        raise FileNotFoundError(f"Dataset file '{spec['filename']}' not found in {DATA_DIR} or {UPLOAD_DATA_DIR}.")

    mtime = path.stat().st_mtime
    with _DATASET_LOCK:
        cached = _DATASET_CACHE.get(dataset_id)
        if cached and cached[0] == str(path) and cached[1] == mtime:
            return cached[2], cached[3]

        xl = pd.ExcelFile(path)
        sheet = spec["sheet_name"] if spec["sheet_name"] in xl.sheet_names else xl.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet)
        meta = {
            "dataset_id": dataset_id,
            "name": spec["name"],
            "filename": path.name,
            "records": int(len(df)),
            "columns": int(len(df.columns)),
            "expected_records": spec["expected_records"],
            "expected_columns": spec["expected_columns"],
            "is_uploaded": False,
        }
        _DATASET_CACHE[dataset_id] = (str(path), mtime, df, meta)
        return df, meta


def extract_canonical_row(raw_row: dict[str, Any]) -> dict[str, float | None]:
    """Convert any incoming dictionary (canonical keys, tags, or Excel column headers) to canonical float dict."""
    canonical: dict[str, float | None] = {p["key"]: None for p in CANONICAL_PARAMETERS}
    for raw_k, raw_v in raw_row.items():
        if raw_k is None:
            continue
        norm_k = str(raw_k).strip().lower()
        key = _ALIAS_TO_KEY.get(norm_k)
        if not key:
            continue
        if raw_v is None or (isinstance(raw_v, str) and raw_v.strip() == ""):
            continue
        try:
            num = float(raw_v)
            if np.isfinite(num):
                canonical[key] = num
        except (TypeError, ValueError):
            continue
    return canonical


def extract_actual_moisture(raw_row: dict[str, Any]) -> float | None:
    for k, v in raw_row.items():
        if k is None:
            continue
        lk = str(k).strip().lower()
        if lk in ("moisture (%)", "moisture", "actual_moisture", "actual moisture"):
            if v is None or (isinstance(v, str) and v.strip() == ""):
                return None
            try:
                num = float(v)
                return num if np.isfinite(num) else None
            except (TypeError, ValueError):
                return None
    return None


def extract_timestamp(raw_row: dict[str, Any]) -> str | None:
    for k, v in raw_row.items():
        if k is None:
            continue
        if str(k).strip().lower() in ("eventstamp", "timestamp", "record_timestamp", "date", "time"):
            if v is None or pd.isna(v):
                return None
            return str(v)
    return None


class ModelRegistry:
    """Thread-safe lazy loader and evaluator for the three ExtraTreesRegressor models."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cache: dict[str, tuple[Any, str, Path]] = {}
        self._eval_cache: dict[str, Any] | None = None
        self._status_cache: list[dict[str, Any]] | None = None
        self._bounds_cache: dict[str, dict[str, tuple[float, float]]] = {}

    def invalidate(self, model_id: str | None = None) -> None:
        with self._lock:
            if model_id:
                self._cache.pop(model_id, None)
                self._bounds_cache.pop(model_id, None)
            else:
                self._cache.clear()
                self._bounds_cache.clear()
            self._eval_cache = None
            self._status_cache = None

    def get_training_bounds(self, model_id: str) -> dict[str, tuple[float, float]]:
        """Cached [q01, q99] training distribution bounds per model feature for extrapolation checks."""
        with self._lock:
            if model_id in self._bounds_cache:
                return self._bounds_cache[model_id]
        spec = MODEL_SPECS.get(model_id)
        if not spec:
            return {}
        bounds: dict[str, tuple[float, float]] = {}
        try:
            df, _ = load_dataset_dataframe(spec["dataset_id"])
            df_cols_lower = {str(c).strip().lower(): c for c in df.columns}
            for feat in spec["features"]:
                col_name = feat if feat in df.columns else None
                if not col_name:
                    for alias in COLUMN_ALIASES.get(feat, [feat]):
                        if alias.lower() in df_cols_lower:
                            col_name = df_cols_lower[alias.lower()]
                            break
                if col_name:
                    s = pd.to_numeric(df[col_name], errors="coerce").dropna()
                    if len(s) >= 10:
                        bounds[feat] = (float(s.quantile(0.01)), float(s.quantile(0.99)))
        except Exception as exc:
            logger.warning("Skipped training bounds cache for %s: %s", model_id, exc)
        with self._lock:
            self._bounds_cache[model_id] = bounds
        return bounds

    def load_model(self, model_id: str) -> tuple[Any | None, str, Path | None, str | None]:
        with self._lock:
            if model_id not in MODEL_SPECS:
                return None, "unknown", None, f"Unknown model_id '{model_id}'."
            path, origin = resolve_model_path(model_id)
            if not path:
                return (
                    None,
                    "missing",
                    None,
                    f"Model file '{MODEL_SPECS[model_id]['filename']}' was not found. Please upload the .pkl binary or train a new model using the Combined Dataset.",
                )
            cached = self._cache.get(model_id)
            if cached and cached[2] == path:
                return cached[0], cached[1], cached[2], None

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = joblib.load(path)
                self._cache[model_id] = (model, origin, path)
                return model, origin, path, None
            except Exception as exc:
                logger.exception("Failed loading model %s from %s", model_id, path)
                return None, "error", path, f"Failed to load model binary: {exc}"

    def get_models_status(self) -> list[dict[str, Any]]:
        if self._status_cache is not None:
            return self._status_cache
        statuses: list[dict[str, Any]] = []
        for model_id, spec in MODEL_SPECS.items():
            model, origin, path, err = self.load_model(model_id)
            algo_params = {}
            if model is not None and hasattr(model, "get_params"):
                p = model.get_params()
                algo_params = {
                    "algorithm": type(model).__name__,
                    "n_estimators": p.get("n_estimators"),
                    "criterion": p.get("criterion"),
                    "max_depth": p.get("max_depth"),
                    "max_features": p.get("max_features"),
                    "min_samples_split": p.get("min_samples_split"),
                    "min_samples_leaf": p.get("min_samples_leaf"),
                    "bootstrap": p.get("bootstrap"),
                    "random_state": p.get("random_state"),
                }
            statuses.append(
                {
                    "id": model_id,
                    "name": spec["name"],
                    "filename": spec["filename"],
                    "dataset_id": spec["dataset_id"],
                    "available": model is not None,
                    "origin": origin,
                    "path": str(path) if path else None,
                    "error": err,
                    "feature_count": spec["feature_count"],
                    "features": spec["features"],
                    "requires_bd": spec["requires_bd"],
                    "requires_wettability": spec["requires_wettability"],
                    "description": spec["description"],
                    "reported_metrics": spec["reported_metrics"],
                    "algorithm_params": algo_params,
                    "original_sklearn_version": "1.6.1",
                    "runtime_sklearn_version": sklearn.__version__,
                }
            )
        self._status_cache = statuses
        return statuses

    def build_feature_vector(self, model_id: str, raw_row: dict[str, Any]) -> tuple[list[float], list[str], dict[str, float | None]]:
        spec = MODEL_SPECS[model_id]
        canonical = extract_canonical_row(raw_row)
        missing_features: list[str] = []
        vector: list[float] = []

        for feat_name in spec["features"]:
            # 1. Exact feature column match first
            val: float | None = None
            if feat_name in raw_row and raw_row[feat_name] is not None and str(raw_row[feat_name]).strip() != "":
                try:
                    num = float(raw_row[feat_name])
                    if np.isfinite(num):
                        val = num
                except (TypeError, ValueError):
                    val = None
            # 2. Fallback to canonical parameter lookup
            if val is None:
                c_key = _ALIAS_TO_KEY.get(feat_name.lower())
                if c_key:
                    val = canonical.get(c_key)

            if val is None:
                missing_features.append(feat_name)
            else:
                vector.append(float(val))
        return vector, missing_features, canonical

    def predict_rows(self, model_id: str, raw_rows: list[dict[str, Any]]) -> dict[str, Any]:
        model, origin, _, err = self.load_model(model_id)
        if model is None:
            raise ValueError(err or f"Model {model_id} is unavailable.")
        if not raw_rows:
            raise ValueError("No input records provided for prediction.")

        spec = MODEL_SPECS[model_id]
        expected_features = spec["features"]
        vectors: list[list[float]] = []
        row_meta: list[dict[str, Any]] = []
        row_errors: list[dict[str, Any]] = []

        for idx, row in enumerate(raw_rows):
            vec, missing, canonical = self.build_feature_vector(model_id, row)
            if missing:
                lab_missing = [m for m in missing if m in ("BD", "Wettability")]
                hint = (
                    f" Laboratory measurements ({', '.join(lab_missing)}) are required by {spec['name']} and are not fabricated."
                    if lab_missing
                    else ""
                )
                row_errors.append(
                    {
                        "row_index": idx + 1,
                        "missing_features": missing,
                        "message": f"Row {idx + 1} missing required features: {', '.join(missing)}.{hint}",
                    }
                )
                continue
            vectors.append(vec)
            row_meta.append(
                {
                    "row_index": idx + 1,
                    "timestamp": extract_timestamp(row) or datetime.now(timezone.utc).isoformat(),
                    "actual_moisture": extract_actual_moisture(row),
                    "canonical": canonical,
                }
            )

        if not vectors:
            first_msg = row_errors[0]["message"] if row_errors else "All rows failed validation."
            raise ValueError(first_msg)

        x_df = pd.DataFrame(vectors, columns=expected_features)
        preds = model.predict(x_df)

        # Compute tree-ensemble spread (95% confidence band across 200 ExtraTrees) + out-of-bounds check
        tree_preds = None
        if hasattr(model, "estimators_") and len(getattr(model, "estimators_", [])) > 1:
            x_arr = x_df.to_numpy(dtype=float)
            tree_preds = np.asarray([est.predict(x_arr) for est in model.estimators_], dtype=float)
        bounds_map = self.get_training_bounds(model_id)

        results: list[dict[str, Any]] = []
        ci_half_list: list[float] = []
        for idx, (meta, pred) in enumerate(zip(row_meta, preds)):
            pred_val = round(float(pred), 4)
            actual_val = meta["actual_moisture"]
            err_val = round(pred_val - float(actual_val), 4) if actual_val is not None else None
            abs_err = round(abs(err_val), 4) if err_val is not None else None

            row_vec = vectors[idx]
            oob: list[str] = []
            for feat_name, val in zip(expected_features, row_vec):
                if feat_name in bounds_map:
                    lo, hi = bounds_map[feat_name]
                    if val < lo or val > hi:
                        c_key = _ALIAS_TO_KEY.get(feat_name.lower())
                        oob.append(_KEY_TO_PARAM[c_key]["label"] if c_key in _KEY_TO_PARAM else feat_name)

            if tree_preds is not None:
                std_val = float(np.std(tree_preds[:, idx]))
                ci_half = round(1.96 * std_val, 4)
            else:
                std_val = 0.0
                ci_half = 0.0
            ci_half_list.append(ci_half)
            if oob and std_val > 0.18:
                conf_level = "Low (Extrapolation)"
            elif std_val <= 0.14 and not oob:
                conf_level = "High"
            elif std_val <= 0.28:
                conf_level = "Moderate"
            else:
                conf_level = "Low (Wide Tree Spread)"

            results.append(
                {
                    "row_index": meta["row_index"],
                    "timestamp": meta["timestamp"],
                    "predicted_moisture": pred_val,
                    "actual_moisture": round(float(actual_val), 4) if actual_val is not None else None,
                    "prediction_error": err_val,
                    "abs_error": abs_err,
                    "canonical_features": meta["canonical"],
                    "confidence": {
                        "tree_std": round(std_val, 4),
                        "ci_95_half": ci_half,
                        "ci_lower": round(pred_val - ci_half, 4),
                        "ci_upper": round(pred_val + ci_half, 4),
                        "level": conf_level,
                        "out_of_bounds_features": oob[:6],
                    },
                }
            )

        actuals = [r["actual_moisture"] for r in results if r["actual_moisture"] is not None]
        matched_preds = [r["predicted_moisture"] for r in results if r["actual_moisture"] is not None]
        metrics = None
        if len(actuals) >= 2:
            metrics = {
                "evaluated_count": len(actuals),
                "r2": round(float(r2_score(actuals, matched_preds)), 4),
                "mae": round(float(mean_absolute_error(actuals, matched_preds)), 4),
                "rmse": round(float(root_mean_squared_error(actuals, matched_preds)), 4),
                "avg_ci_95_half": round(float(np.mean(ci_half_list)), 4) if ci_half_list else None,
            }
        elif len(actuals) == 1:
            metrics = {
                "evaluated_count": 1,
                "r2": None,
                "mae": round(abs(matched_preds[0] - actuals[0]), 4),
                "rmse": round(abs(matched_preds[0] - actuals[0]), 4),
                "avg_ci_95_half": round(float(ci_half_list[0]), 4) if ci_half_list else None,
            }

        return {
            "model_id": model_id,
            "model_name": spec["name"],
            "model_origin": origin,
            "predictions": results,
            "skipped_rows": row_errors,
            "batch_metrics": metrics,
        }

    def train_model_from_dataframe(self, model_id: str, df: pd.DataFrame) -> dict[str, Any]:
        """Train a fresh ExtraTreesRegressor with exact project hyperparameters when .pkl is missing or user retrains."""
        if model_id not in MODEL_SPECS:
            raise ValueError(f"Unknown model_id '{model_id}'")
        spec = MODEL_SPECS[model_id]
        features = spec["features"]

        # Normalize columns from dataframe using aliases so either Dataset 1 or Dataset 2 format trains cleanly
        col_map: dict[str, str] = {}
        df_cols_lower = {str(c).strip().lower(): c for c in df.columns}
        for feat in features:
            if feat in df.columns:
                col_map[feat] = feat
            else:
                aliases = COLUMN_ALIASES.get(feat, [feat])
                found = None
                for a in aliases:
                    if a.lower() in df_cols_lower:
                        found = df_cols_lower[a.lower()]
                        break
                if not found:
                    raise ValueError(f"Training dataset is missing required feature column '{feat}'.")
                col_map[feat] = found

        target_col = df_cols_lower.get(TARGET_COLUMN.lower()) or df_cols_lower.get("moisture")
        if not target_col:
            raise ValueError(f"Training dataset must contain target column '{TARGET_COLUMN}'.")

        work_df = pd.DataFrame()
        for feat in features:
            work_df[feat] = pd.to_numeric(df[col_map[feat]], errors="coerce")
        work_df[TARGET_COLUMN] = pd.to_numeric(df[target_col], errors="coerce")
        work_df = work_df.dropna()
        if len(work_df) < 30:
            raise ValueError(f"Insufficient valid rows ({len(work_df)}) after cleaning NaNs; need at least 30 rows to train.")

        X = work_df[features]
        y = work_df[TARGET_COLUMN]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = ExtraTreesRegressor(
            n_estimators=200,
            criterion="squared_error",
            max_depth=None,
            max_features=1.0,
            min_samples_split=2,
            min_samples_leaf=1,
            bootstrap=False,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        out_path = UPLOAD_MODEL_DIR / f"trained_{spec['filename']}"
        joblib.dump(model, out_path)
        self.invalidate(model_id)

        return {
            "model_id": model_id,
            "origin": "newly_trained",
            "saved_path": str(out_path),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_metrics": {
                "r2": round(float(r2_score(y_test, preds)), 4),
                "mae": round(float(mean_absolute_error(y_test, preds)), 4),
                "rmse": round(float(root_mean_squared_error(y_test, preds)), 4),
            },
        }

    def evaluate_all_models_on_sources(self) -> dict[str, Any]:
        """Evaluate loaded models against their corresponding real source Excel datasets (cached in memory)."""
        if self._eval_cache is not None:
            return self._eval_cache
        evaluations: list[dict[str, Any]] = []
        for model_id, spec in MODEL_SPECS.items():
            model, origin, _, err = self.load_model(model_id)
            dspec = DATASET_SPECS[spec["dataset_id"]]
            try:
                df, dmeta = load_dataset_dataframe(spec["dataset_id"])
            except Exception as exc:
                evaluations.append(
                    {
                        "model_id": model_id,
                        "model_name": spec["name"],
                        "model_origin": origin,
                        "dataset_name": dspec["name"],
                        "available": False,
                        "error": str(exc),
                        "reported_metrics": spec["reported_metrics"],
                    }
                )
                continue

            if model is None:
                evaluations.append(
                    {
                        "model_id": model_id,
                        "model_name": spec["name"],
                        "model_origin": origin,
                        "dataset_name": dspec["name"],
                        "dataset_records": dmeta["records"],
                        "available": False,
                        "error": err,
                        "reported_metrics": spec["reported_metrics"],
                    }
                )
                continue

            features = spec["features"]
            sub = df[features + [TARGET_COLUMN]].dropna()
            preds = model.predict(sub[features])
            actuals = sub[TARGET_COLUMN].to_numpy(dtype=float)

            # Top feature importances
            importances = []
            if hasattr(model, "feature_importances_"):
                pairs = sorted(
                    zip(features, model.feature_importances_),
                    key=lambda x: float(x[1]),
                    reverse=True,
                )
                importances = [
                    {"feature": f, "importance": round(float(imp), 4)}
                    for f, imp in pairs[:10]
                ]

            # Sample 60 evenly spaced actual-vs-predicted points for charting
            step = max(len(sub) // 60, 1)
            sampled = []
            timestamps = df.loc[sub.index, TIMESTAMP_COLUMN].astype(str).tolist() if TIMESTAMP_COLUMN in df.columns else [str(i) for i in range(len(sub))]
            for i in range(0, len(sub), step):
                sampled.append(
                    {
                        "index": int(i + 1),
                        "timestamp": timestamps[i],
                        "actual": round(float(actuals[i]), 4),
                        "predicted": round(float(preds[i]), 4),
                        "error": round(float(preds[i] - actuals[i]), 4),
                    }
                )

            evaluations.append(
                {
                    "model_id": model_id,
                    "model_name": spec["name"],
                    "model_origin": origin,
                    "dataset_id": spec["dataset_id"],
                    "dataset_name": dspec["name"],
                    "dataset_records": dmeta["records"],
                    "valid_records": int(len(sub)),
                    "available": True,
                    "live_full_dataset_metrics": {
                        "r2": round(float(r2_score(actuals, preds)), 4),
                        "mae": round(float(mean_absolute_error(actuals, preds)), 4),
                        "rmse": round(float(root_mean_squared_error(actuals, preds)), 4),
                    },
                    "reported_metrics": spec["reported_metrics"],
                    "feature_importances": importances,
                    "sample_series": sampled[:60],
                }
            )

        result = {
            "evaluations": evaluations,
            "historical_iqr_summary": [
                {"dataset": "Dataset 1", "records": 2391, "columns": 25, "r2": 0.339, "mae": 0.119, "rmse": 0.159},
                {"dataset": "Dataset 2", "records": 1488, "columns": 25, "r2": 0.507, "mae": 0.098, "rmse": 0.127},
                {"dataset": "Combined", "records": 3879, "columns": 25, "r2": 0.413, "mae": 0.109, "rmse": 0.145},
            ],
            "asset_metric_note": (
                "Presentation Audit Note: The internal presentation names moisture_Dataset2.pkl (Extra Tree T10 with IQR-processed data) "
                "as the final deployment asset, while the reported MAE 0.109 and RMSE 0.145 match the Combined Dataset IQR summary "
                "(Dataset 2 IQR summary is R² 0.507, MAE 0.098, RMSE 0.127). Both are shown separately here for traceability."
            ),
        }
        self._eval_cache = result
        return result


def generate_input_template(model_id: str, file_format: str = "xlsx") -> tuple[bytes, str, str]:
    """Generate an Excel (.xlsx) or CSV input template with exact required columns and units."""
    if model_id not in MODEL_SPECS:
        raise ValueError(f"Unknown model_id '{model_id}'")
    spec = MODEL_SPECS[model_id]
    headers = [TIMESTAMP_COLUMN, *spec["features"], TARGET_COLUMN]

    if file_format.lower() == "csv":
        df = pd.DataFrame(columns=headers)
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return buf.getvalue().encode("utf-8"), f"{model_id}_template.csv", "text/csv"

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Prediction_Input"
    ws.append(headers)

    ws_guide = wb.create_sheet("Column_Units_Guide")
    ws_guide.append(["Column Name (Exact)", "Parameter Label", "Unit", "Tag", "Required for Model", "Notes"])
    ws_guide.append([TIMESTAMP_COLUMN, "Event Timestamp", "ISO-8601 / Datetime", "-", "Optional", "Sample timestamp for history tracking"])
    for feat in spec["features"]:
        c_key = _ALIAS_TO_KEY.get(feat.lower())
        p = _KEY_TO_PARAM.get(c_key or "")
        note = "Lab measurement required before prediction (do not fabricate)." if feat in ("BD", "Wettability") else "Process sensor reading"
        ws_guide.append([
            feat,
            p["label"] if p else feat,
            p["unit"] if p else "",
            p["tag"] if p else "",
            "Yes",
            note,
        ])
    ws_guide.append([TARGET_COLUMN, "Actual Lab Moisture", "%", "LAB_MOISTURE", "Optional (Evaluation Only)", "Never used as model input; used only for Actual vs Predicted error."])

    out = io.BytesIO()
    wb.save(out)
    return (
        out.getvalue(),
        f"{model_id}_template.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def parse_uploaded_tabular_file(filename: str, content: bytes) -> list[dict[str, Any]]:
    df = _read_tabular_bytes(filename, content)
    df = df.where(pd.notna(df), None)
    return df.to_dict(orient="records")


model_registry = ModelRegistry()
