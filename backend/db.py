"""SQLite persistence layer for predictions, anomaly runs, and users."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from .config import DB_PATH


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                source_type TEXT NOT NULL,
                filename TEXT,
                model_id TEXT NOT NULL,
                model_origin TEXT NOT NULL,
                record_timestamp TEXT,
                predicted_moisture REAL NOT NULL,
                actual_moisture REAL,
                prediction_error REAL,
                abs_error REAL,
                golden_status TEXT,
                anomaly_flag INTEGER DEFAULT 0,
                input_features_json TEXT NOT NULL,
                created_by TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS anomaly_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                reference_dataset TEXT NOT NULL,
                total_records INTEGER NOT NULL,
                normal_records INTEGER NOT NULL,
                anomalous_records INTEGER NOT NULL,
                anomaly_percentage REAL NOT NULL,
                iqr_anomalies INTEGER NOT NULL,
                iforest_anomalies INTEGER NOT NULL,
                affected_parameters_json TEXT NOT NULL,
                created_by TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_pred_created_at ON prediction_history(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_pred_model ON prediction_history(model_id);
            CREATE INDEX IF NOT EXISTS idx_pred_batch ON prediction_history(batch_id);

            CREATE TABLE IF NOT EXISTS uploaded_datasets (
                dataset_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                column_count INTEGER NOT NULL,
                has_actual_moisture INTEGER DEFAULT 0,
                created_by TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


def save_uploaded_dataset_meta(meta: dict[str, Any]) -> None:
    """Persist or update metadata for a user-uploaded Excel/CSV dataset."""
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO uploaded_datasets (
                dataset_id, name, filename, stored_path,
                row_count, column_count, has_actual_moisture, created_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(dataset_id) DO UPDATE SET
                name = excluded.name,
                filename = excluded.filename,
                stored_path = excluded.stored_path,
                row_count = excluded.row_count,
                column_count = excluded.column_count,
                has_actual_moisture = excluded.has_actual_moisture,
                created_by = excluded.created_by,
                created_at = excluded.created_at
            """,
            (
                meta["dataset_id"],
                meta["name"],
                meta["filename"],
                meta["stored_path"],
                int(meta["row_count"]),
                int(meta["column_count"]),
                1 if meta.get("has_actual_moisture") else 0,
                meta.get("created_by") or "operator_session",
                meta.get("created_at") or utc_now_iso(),
            ),
        )


def get_uploaded_dataset_meta(dataset_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM uploaded_datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["has_actual_moisture"] = bool(d["has_actual_moisture"])
        return d


def list_uploaded_datasets() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM uploaded_datasets ORDER BY created_at DESC").fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["has_actual_moisture"] = bool(d["has_actual_moisture"])
        out.append(d)
    return out


def save_prediction_records(records: list[dict[str, Any]]) -> list[int]:
    if not records:
        return []
    inserted_ids: list[int] = []
    with get_conn() as conn:
        cur = conn.cursor()
        for rec in records:
            cur.execute(
                """
                INSERT INTO prediction_history (
                    batch_id, source_type, filename, model_id, model_origin,
                    record_timestamp, predicted_moisture, actual_moisture,
                    prediction_error, abs_error, golden_status, anomaly_flag,
                    input_features_json, created_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["batch_id"],
                    rec["source_type"],
                    rec.get("filename"),
                    rec["model_id"],
                    rec["model_origin"],
                    rec.get("record_timestamp"),
                    float(rec["predicted_moisture"]),
                    float(rec["actual_moisture"]) if rec.get("actual_moisture") is not None else None,
                    float(rec["prediction_error"]) if rec.get("prediction_error") is not None else None,
                    float(rec["abs_error"]) if rec.get("abs_error") is not None else None,
                    rec.get("golden_status"),
                    1 if rec.get("anomaly_flag") else 0,
                    json.dumps(rec.get("input_features", {})),
                    rec["created_by"],
                    rec.get("created_at") or utc_now_iso(),
                ),
            )
            if cur.lastrowid is not None:
                inserted_ids.append(int(cur.lastrowid))
    return inserted_ids


def list_prediction_history(
    limit: int = 100,
    offset: int = 0,
    model_id: str | None = None,
    search: str | None = None,
    source_type: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    clauses: list[str] = []
    params: list[Any] = []
    if model_id:
        clauses.append("model_id = ?")
        params.append(model_id)
    if source_type:
        clauses.append("source_type = ?")
        params.append(source_type)
    if search:
        clauses.append("(batch_id LIKE ? OR filename LIKE ? OR created_by LIKE ? OR record_timestamp LIKE ?)")
        like = f"%{search}%"
        params.extend([like, like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_conn() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM prediction_history {where_sql}", params).fetchone()[0]
        rows = conn.execute(
            f"""
            SELECT * FROM prediction_history
            {where_sql}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()

    items: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["anomaly_flag"] = bool(item["anomaly_flag"])
        item["input_features"] = json.loads(item.pop("input_features_json"))
        items.append(item)
    return items, int(total)


def clear_prediction_history() -> int:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM prediction_history")
        return cur.rowcount


def save_anomaly_run(run: dict[str, Any]) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO anomaly_runs (
                run_name, source_type, reference_dataset, total_records,
                normal_records, anomalous_records, anomaly_percentage,
                iqr_anomalies, iforest_anomalies, affected_parameters_json,
                created_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run["run_name"],
                run["source_type"],
                run["reference_dataset"],
                int(run["total_records"]),
                int(run["normal_records"]),
                int(run["anomalous_records"]),
                float(run["anomaly_percentage"]),
                int(run["iqr_anomalies"]),
                int(run["iforest_anomalies"]),
                json.dumps(run.get("affected_parameters", [])),
                run["created_by"],
                run.get("created_at") or utc_now_iso(),
            ),
        )
        return int(cur.lastrowid or 0)


def get_latest_anomaly_run() -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM anomaly_runs ORDER BY id DESC LIMIT 1").fetchone()
        if not row:
            return None
        d = dict(row)
        d["affected_parameters"] = json.loads(d.pop("affected_parameters_json"))
        return d


def get_dashboard_summary() -> dict[str, Any]:
    with get_conn() as conn:
        total_predictions = conn.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0]
        latest = conn.execute(
            "SELECT * FROM prediction_history ORDER BY id DESC LIMIT 1"
        ).fetchone()
        with_actual = conn.execute(
            """
            SELECT COUNT(*) as cnt, AVG(abs_error) as avg_abs_err
            FROM prediction_history WHERE actual_moisture IS NOT NULL
            """
        ).fetchone()
        recent_rows = conn.execute(
            """
            SELECT id, batch_id, model_id, record_timestamp, predicted_moisture,
                   actual_moisture, prediction_error, golden_status, anomaly_flag, created_at
            FROM prediction_history
            ORDER BY id DESC LIMIT 40
            """
        ).fetchall()

    latest_dict = None
    if latest:
        latest_dict = dict(latest)
        latest_dict["anomaly_flag"] = bool(latest_dict["anomaly_flag"])
        latest_dict["input_features"] = json.loads(latest_dict.pop("input_features_json"))

    return {
        "total_predictions": int(total_predictions),
        "latest_prediction": latest_dict,
        "evaluated_count": int(with_actual["cnt"] or 0),
        "avg_abs_error": round(float(with_actual["avg_abs_err"]), 4) if with_actual["avg_abs_err"] is not None else None,
        "latest_anomaly_run": get_latest_anomaly_run(),
        "recent_trend": [dict(r) for r in reversed(recent_rows)],
    }
