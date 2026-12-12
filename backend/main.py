"""FastAPI server for Spray Dryer Moisture Prediction, Anomaly Detection, and Golden Batch Optimization."""

from __future__ import annotations

import io
import logging
import os
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Any

import openpyxl
import pandas as pd
from a2wsgi import WSGIMiddleware
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .anomaly_service import invalidate_anomaly_cache, run_anomaly_detection
from .config import (
    CANONICAL_PARAMETERS,
    DATASET_SPECS,
    MODEL_SPECS,
    STATIC_DIR,
    TARGET_COLUMN,
    UPLOAD_MODEL_DIR,
)
from .dash_app.app import create_dash_app, warm_dash_pages
from .drift_service import analyze_sensor_drift, invalidate_drift_cache
from .db import (
    clear_prediction_history,
    get_dashboard_summary,
    init_db,
    list_prediction_history,
    save_anomaly_run,
    save_prediction_records,
    utc_now_iso,
)
from .golden_batch import AIR_INLET_MEDIAN, GOLDEN_OPERATING_WINDOWS, GOLDEN_PROFILES, SAFETY_DISCLAIMER, evaluate_golden_batch
from .ml_service import (
    extract_actual_moisture,
    extract_canonical_row,
    extract_timestamp,
    generate_input_template,
    list_all_datasets,
    load_dataset_dataframe,
    model_registry,
    parse_uploaded_tabular_file,
    register_uploaded_dataset,
)
from .soft_sensor_service import soft_sensor_registry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("spray_dryer.api")


def _warm_caches() -> None:
    try:
        model_registry.get_models_status()
        model_registry.evaluate_all_models_on_sources()
        soft_sensor_registry.get_bundle()
        analyze_sensor_drift("dataset2", "combined")
        warm_dash_pages()
        logger.info("Pre-warmed datasets, ExtraTrees, soft-sensor bundle, drift baselines, and Dash page caches.")
    except Exception as exc:
        logger.warning("Cache warm-up skipped: %s", exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    if os.environ.get("SPRAY_DRYER_SKIP_WARMUP") != "1":
        threading.Thread(target=_warm_caches, daemon=True).start()
    logger.info("Initialized SQLite DB for open Spray Dryer AI session.")
    yield


app = FastAPI(
    title="Spray Dryer AI Prediction & Optimization API",
    version="1.0.0",
    description="ExtraTreesRegressor moisture prediction, IQR + Isolation Forest anomaly detection, and Golden Batch advisory engine for SDP1.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SinglePredictionRequest(BaseModel):
    model_id: str = Field(default="moisture_Dataset2")
    profile_id: str = Field(default="economic")
    timestamp: str | None = None
    actual_moisture: float | None = None
    features: dict[str, Any]


class GoldenBatchRequest(BaseModel):
    profile_id: str = Field(default="economic")
    features: dict[str, Any]


class TrainModelRequest(BaseModel):
    model_id: str = Field(default="moisture_Dataset2")
    dataset_id: str = Field(default="combined")


class SoftSensorRequest(BaseModel):
    profile_id: str = Field(default="economic")
    features: dict[str, Any]


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    statuses = model_registry.get_models_status()
    available_count = sum(1 for m in statuses if m["available"])
    return {
        "status": "ok",
        "timestamp": utc_now_iso(),
        "models_available": available_count,
        "models_total": len(statuses),
        "ui_engine": "plotly-dash",
    }


@app.get("/api/metadata")
def get_metadata() -> dict[str, Any]:
    datasets_meta = []
    for ds_id, spec in DATASET_SPECS.items():
        try:
            df, meta = load_dataset_dataframe(ds_id)
            datasets_meta.append({**meta, "available": True, "historical_iqr_metrics": spec["historical_iqr_metrics"]})
        except Exception as exc:
            datasets_meta.append(
                {
                    "dataset_id": ds_id,
                    "name": spec["name"],
                    "filename": spec["filename"],
                    "records": spec["expected_records"],
                    "columns": spec["expected_columns"],
                    "available": False,
                    "error": str(exc),
                    "historical_iqr_metrics": spec["historical_iqr_metrics"],
                }
            )

    return {
        "parameters": CANONICAL_PARAMETERS,
        "target_column": TARGET_COLUMN,
        "models": model_registry.get_models_status(),
        "datasets": datasets_meta,
        "uploaded_datasets": [d for d in list_all_datasets() if d["is_uploaded"]],
        "golden_windows": GOLDEN_OPERATING_WINDOWS,
        "air_inlet_median": AIR_INLET_MEDIAN,
        "golden_profiles": list(GOLDEN_PROFILES.values()),
        "golden_disclaimer": SAFETY_DISCLAIMER,
    }


@app.get("/api/datasets")
def get_all_datasets() -> dict[str, Any]:
    return {"datasets": list_all_datasets()}


@app.get("/api/dashboard")
def dashboard_summary() -> dict[str, Any]:
    summary = get_dashboard_summary()
    statuses = model_registry.get_models_status()
    default_model = next((m for m in statuses if m["id"] == "moisture_Dataset2"), statuses[0])

    # Load a real sample record from Dataset 2 if no predictions exist yet (for visual preview reference only, clearly labeled)
    sample_golden = None
    if summary["latest_prediction"]:
        sample_golden = evaluate_golden_batch(summary["latest_prediction"]["input_features"], "economic")

    return {
        **summary,
        "models": statuses,
        "default_model": default_model,
        "latest_golden": sample_golden,
    }


@app.get("/api/sample-row")
def get_sample_row(dataset_id: str = Query(default="dataset2"), row_index: int = Query(default=0, ge=0)) -> dict[str, Any]:
    """Return a real historical row from the source Excel dataset for quick operator testing (never fabricated)."""
    try:
        df, meta = load_dataset_dataframe(dataset_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if row_index >= len(df):
        row_index = len(df) - 1
    raw = df.iloc[row_index].where(pd.notna(df.iloc[row_index]), None).to_dict()
    canonical = extract_canonical_row(raw)
    return {
        "dataset_id": dataset_id,
        "dataset_name": meta["name"],
        "row_index": row_index,
        "total_rows": meta["records"],
        "timestamp": extract_timestamp(raw),
        "actual_moisture": extract_actual_moisture(raw),
        "canonical_features": canonical,
    }


@app.get("/api/template")
def download_template(
    model_id: str = Query(default="moisture_Dataset2"),
    file_format: str = Query(default="xlsx", pattern="^(xlsx|csv)$"),
) -> Response:
    try:
        payload, filename, media_type = generate_input_template(model_id, file_format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=payload,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/predict/single")
def predict_single(req: SinglePredictionRequest) -> dict[str, Any]:
    user = None
    row = dict(req.features)
    if req.timestamp:
        row["Eventstamp"] = req.timestamp
    if req.actual_moisture is not None:
        row[TARGET_COLUMN] = req.actual_moisture

    try:
        res = model_registry.predict_rows(req.model_id, [row])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pred_item = res["predictions"][0]
    golden = evaluate_golden_batch(pred_item["canonical_features"], req.profile_id)
    anomaly_summary = None
    try:
        anom = run_anomaly_detection([row], reference_dataset="combined")
        anomaly_summary = anom["all_records_preview"][0]
    except Exception as exc:
        logger.warning("Anomaly check skipped for single prediction: %s", exc)

    batch_id = f"SINGLE-{uuid.uuid4().hex[:8].upper()}"
    actor = user["username"] if user else "operator_session"
    saved_ids = save_prediction_records(
        [
            {
                "batch_id": batch_id,
                "source_type": "manual",
                "filename": None,
                "model_id": res["model_id"],
                "model_origin": res["model_origin"],
                "record_timestamp": pred_item["timestamp"],
                "predicted_moisture": pred_item["predicted_moisture"],
                "actual_moisture": pred_item["actual_moisture"],
                "prediction_error": pred_item["prediction_error"],
                "abs_error": pred_item["abs_error"],
                "golden_status": golden["overall_status"],
                "anomaly_flag": bool(anomaly_summary["is_anomaly"]) if anomaly_summary else False,
                "input_features": pred_item["canonical_features"],
                "created_by": actor,
            }
        ]
    )

    return {
        "batch_id": batch_id,
        "record_id": saved_ids[0] if saved_ids else None,
        "model_id": res["model_id"],
        "model_name": res["model_name"],
        "model_origin": res["model_origin"],
        "prediction": pred_item,
        "golden_batch": golden,
        "anomaly": anomaly_summary,
    }


@app.post("/api/predict/batch")
async def predict_batch(
    file: UploadFile = File(...),
    model_id: str = Form(default="moisture_Dataset2"),
    profile_id: str = Form(default="economic"),
    run_anomaly: bool = Form(default=True),
) -> dict[str, Any]:
    user = None
    content = await file.read()
    try:
        rows = parse_uploaded_tabular_file(file.filename or "upload.xlsx", content)
        res = model_registry.predict_rows(model_id, rows)
        reg = register_uploaded_dataset(file.filename or "upload.xlsx", content, created_by="operator_session")
        invalidate_anomaly_cache(reg["dataset_id"])
        invalidate_drift_cache(reg["dataset_id"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    anomaly_result = None
    anomaly_by_row: dict[int, bool] = {}
    if run_anomaly:
        try:
            anomaly_result = run_anomaly_detection(rows, reference_dataset="combined")
            for r in anomaly_result["all_records_preview"]:
                anomaly_by_row[r["row_index"]] = r["is_anomaly"]
            for r in anomaly_result["anomalous_records"]:
                anomaly_by_row[r["row_index"]] = True
            save_anomaly_run(
                {
                    "run_name": f"Batch Upload ({file.filename})",
                    "source_type": "upload",
                    "reference_dataset": anomaly_result["reference_source"],
                    "total_records": anomaly_result["summary"]["total_records"],
                    "normal_records": anomaly_result["summary"]["normal_records"],
                    "anomalous_records": anomaly_result["summary"]["anomalous_records"],
                    "anomaly_percentage": anomaly_result["summary"]["anomaly_percentage"],
                    "iqr_anomalies": anomaly_result["summary"]["iqr_anomalies"],
                    "iforest_anomalies": anomaly_result["summary"]["iforest_anomalies"],
                    "affected_parameters": anomaly_result["affected_parameters"][:10],
                    "created_by": user["username"] if user else "operator_session",
                }
            )
        except Exception as exc:
            logger.warning("Batch anomaly check skipped: %s", exc)

    batch_id = f"BATCH-{uuid.uuid4().hex[:8].upper()}"
    actor = user["username"] if user else "operator_session"

    db_rows = []
    enriched_predictions = []
    for pred_item in res["predictions"]:
        golden = evaluate_golden_batch(pred_item["canonical_features"], profile_id)
        is_anom = anomaly_by_row.get(pred_item["row_index"], False)
        db_rows.append(
            {
                "batch_id": batch_id,
                "source_type": "batch_upload",
                "filename": file.filename,
                "model_id": res["model_id"],
                "model_origin": res["model_origin"],
                "record_timestamp": pred_item["timestamp"],
                "predicted_moisture": pred_item["predicted_moisture"],
                "actual_moisture": pred_item["actual_moisture"],
                "prediction_error": pred_item["prediction_error"],
                "abs_error": pred_item["abs_error"],
                "golden_status": golden["overall_status"],
                "anomaly_flag": is_anom,
                "input_features": pred_item["canonical_features"],
                "created_by": actor,
            }
        )
        enriched_predictions.append(
            {
                **pred_item,
                "golden_status": golden["overall_status"],
                "golden_counts": golden["counts"],
                "anomaly_flag": is_anom,
            }
        )

    save_prediction_records(db_rows)
    latest_golden = (
        evaluate_golden_batch(res["predictions"][-1]["canonical_features"], profile_id)
        if res["predictions"]
        else None
    )

    return {
        "batch_id": batch_id,
        "uploaded_dataset_id": reg["dataset_id"],
        "filename": file.filename,
        "model_id": res["model_id"],
        "model_name": res["model_name"],
        "model_origin": res["model_origin"],
        "total_uploaded_rows": len(rows),
        "predicted_count": len(enriched_predictions),
        "skipped_rows": res["skipped_rows"],
        "batch_metrics": res["batch_metrics"],
        "predictions": enriched_predictions[:300],
        "anomaly_summary": anomaly_result["summary"] if anomaly_result else None,
        "latest_golden_batch": latest_golden,
    }


@app.post("/api/anomaly/analyze-dataset")
def analyze_source_dataset(
    dataset_id: str = Query(default="dataset2"),
    reference_dataset: str = Query(default="combined"),
    contamination: float = Query(default=0.05, ge=0.01, le=0.25),
) -> dict[str, Any]:
    user = None
    try:
        df, meta = load_dataset_dataframe(dataset_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    rows = df.where(pd.notna(df), None).to_dict(orient="records")
    result = run_anomaly_detection(rows, reference_dataset=reference_dataset, contamination=contamination)
    save_anomaly_run(
        {
            "run_name": f"Dataset Scan ({meta['name']})",
            "source_type": "historical_dataset",
            "reference_dataset": result["reference_source"],
            "total_records": result["summary"]["total_records"],
            "normal_records": result["summary"]["normal_records"],
            "anomalous_records": result["summary"]["anomalous_records"],
            "anomaly_percentage": result["summary"]["anomaly_percentage"],
            "iqr_anomalies": result["summary"]["iqr_anomalies"],
            "iforest_anomalies": result["summary"]["iforest_anomalies"],
            "affected_parameters": result["affected_parameters"][:10],
            "created_by": user["username"] if user else "operator_session",
        }
    )
    return {
        "source_name": meta["name"],
        "filename": meta["filename"],
        **result,
    }


@app.post("/api/anomaly/analyze-upload")
async def analyze_uploaded_file(
    file: UploadFile = File(...),
    reference_dataset: str = Form(default="combined"),
    contamination: float = Form(default=0.05),
) -> dict[str, Any]:
    user = None
    content = await file.read()
    try:
        rows = parse_uploaded_tabular_file(file.filename or "upload.xlsx", content)
        reg = register_uploaded_dataset(file.filename or "upload.xlsx", content, created_by="operator_session")
        invalidate_anomaly_cache(reg["dataset_id"])
        invalidate_drift_cache(reg["dataset_id"])
        result = run_anomaly_detection(rows, reference_dataset=reference_dataset, contamination=contamination)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    save_anomaly_run(
        {
            "run_name": f"Upload Scan ({file.filename})",
            "source_type": "upload",
            "reference_dataset": result["reference_source"],
            "total_records": result["summary"]["total_records"],
            "normal_records": result["summary"]["normal_records"],
            "anomalous_records": result["summary"]["anomalous_records"],
            "anomaly_percentage": result["summary"]["anomaly_percentage"],
            "iqr_anomalies": result["summary"]["iqr_anomalies"],
            "iforest_anomalies": result["summary"]["iforest_anomalies"],
            "affected_parameters": result["affected_parameters"][:10],
            "created_by": user["username"] if user else "operator_session",
        }
    )
    return {
        "source_name": file.filename,
        **result,
    }


@app.post("/api/golden-batch/evaluate")
def golden_batch_evaluate(req: GoldenBatchRequest) -> dict[str, Any]:
    canonical = extract_canonical_row(req.features)
    return evaluate_golden_batch(canonical, req.profile_id)


@app.get("/api/models/performance")
def model_performance() -> dict[str, Any]:
    return model_registry.evaluate_all_models_on_sources()


@app.post("/api/models/upload")
async def upload_model_binary(
    file: UploadFile = File(...),
    model_id: str = Form(...),
) -> dict[str, Any]:
    if model_id not in MODEL_SPECS:
        raise HTTPException(status_code=400, detail=f"Unknown model_id '{model_id}'")
    if not (file.filename or "").lower().endswith(".pkl"):
        raise HTTPException(status_code=400, detail="Only .pkl model files are accepted.")
    dest = UPLOAD_MODEL_DIR / MODEL_SPECS[model_id]["filename"]
    data = await file.read()
    dest.write_bytes(data)
    model_registry.invalidate(model_id)
    model, origin, _, err = model_registry.load_model(model_id)
    if model is None:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=err or "Invalid .pkl model file")
    logger.info("Uploaded model %s", model_id)
    return {"status": "uploaded", "model_id": model_id, "origin": origin}


@app.post("/api/models/train")
def train_model_from_source(req: TrainModelRequest) -> dict[str, Any]:
    try:
        df, meta = load_dataset_dataframe(req.dataset_id)
        result = model_registry.train_model_from_dataframe(req.model_id, df)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    logger.info("Trained %s on %s", req.model_id, meta["filename"])
    return {**result, "training_dataset": meta["name"]}


@app.post("/api/models/train-upload")
async def train_model_from_upload(
    file: UploadFile = File(...),
    model_id: str = Form(default="moisture_DatasetAll"),
) -> dict[str, Any]:
    content = await file.read()
    try:
        rows = parse_uploaded_tabular_file(file.filename or "combined.xlsx", content)
        df = pd.DataFrame(rows)
        result = model_registry.train_model_from_dataframe(model_id, df)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    logger.info("Trained %s from uploaded file %s", model_id, file.filename)
    return {**result, "training_dataset": file.filename}


@app.get("/api/history")
def get_history(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    model_id: str | None = Query(default=None),
    source_type: str | None = Query(default=None),
    search: str | None = Query(default=None),
) -> dict[str, Any]:
    items, total = list_prediction_history(
        limit=limit,
        offset=offset,
        model_id=model_id or None,
        source_type=source_type or None,
        search=search or None,
    )
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@app.get("/api/history/export")
def export_history(file_format: str = Query(default="csv", pattern="^(csv|xlsx)$")) -> Response:
    items, _ = list_prediction_history(limit=2000, offset=0)
    flat = [
        {
            "id": item["id"],
            "batch_id": item["batch_id"],
            "source_type": item["source_type"],
            "filename": item["filename"] or "",
            "model_id": item["model_id"],
            "model_origin": item["model_origin"],
            "record_timestamp": item["record_timestamp"] or "",
            "predicted_moisture": item["predicted_moisture"],
            "actual_moisture": item["actual_moisture"],
            "prediction_error": item["prediction_error"],
            "abs_error": item["abs_error"],
            "golden_status": item["golden_status"] or "",
            "anomaly_flag": item["anomaly_flag"],
            "created_by": item["created_by"],
            "created_at": item["created_at"],
        }
        for item in items
    ]
    df = pd.DataFrame(flat)
    if file_format == "csv":
        return Response(
            content=df.to_csv(index=False).encode("utf-8"),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="spray_dryer_prediction_history.csv"'},
        )
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Prediction_History")
    return Response(
        content=out.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="spray_dryer_prediction_history.xlsx"'},
    )


@app.delete("/api/history")
def delete_history() -> dict[str, Any]:
    deleted = clear_prediction_history()
    return {"deleted": deleted}


@app.post("/api/ai/drift/analyze")
def ai_analyze_drift(
    dataset_id: str = Query(default="dataset2"),
    reference_dataset: str = Query(default="combined"),
    window_size: int = Query(default=40, ge=10, le=200),
    ewma_lambda: float = Query(default=0.22, ge=0.05, le=0.60),
) -> dict[str, Any]:
    try:
        return analyze_sensor_drift(
            dataset_id=dataset_id,
            reference_dataset=reference_dataset,
            window_size=window_size,
            ewma_lambda=ewma_lambda,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ai/drift/analyze-upload")
async def ai_analyze_drift_upload(
    file: UploadFile = File(...),
    reference_dataset: str = Form(default="combined"),
    window_size: int = Form(default=40),
    ewma_lambda: float = Form(default=0.22),
) -> dict[str, Any]:
    content = await file.read()
    try:
        rows = parse_uploaded_tabular_file(file.filename or "upload.xlsx", content)
        reg = register_uploaded_dataset(file.filename or "upload.xlsx", content, created_by="operator_session")
        invalidate_anomaly_cache(reg["dataset_id"])
        invalidate_drift_cache(reg["dataset_id"])
        drift_out = analyze_sensor_drift(
            reference_dataset=reference_dataset,
            window_size=window_size,
            ewma_lambda=ewma_lambda,
            raw_rows=rows,
            source_label=f"Upload ({file.filename})",
        )
        return {**drift_out, "uploaded_dataset_id": reg["dataset_id"]}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/ai/soft-sensor/status")
def ai_soft_sensor_status() -> dict[str, Any]:
    return soft_sensor_registry.get_status()


@app.post("/api/ai/soft-sensor/predict")
def ai_soft_sensor_predict(req: SoftSensorRequest) -> dict[str, Any]:
    try:
        return soft_sensor_registry.predict_between_labs(req.features, profile_id=req.profile_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Serve static assets, PWA files, and mount Pure Python Plotly Dash UI at "/"
@app.middleware("http")
async def _no_stale_css_cache(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path.endswith(".css") or path == "/sw.js":
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/manifest.webmanifest")
    def pwa_manifest():
        return FileResponse(str(STATIC_DIR / "manifest.webmanifest"), media_type="application/manifest+json")

    @app.get("/sw.js")
    def pwa_sw():
        return FileResponse(str(STATIC_DIR / "sw.js"), media_type="application/javascript")

dash_app = create_dash_app()
app.mount("/", WSGIMiddleware(dash_app.server))
