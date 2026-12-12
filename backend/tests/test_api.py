"""End-to-end HTTP integration tests verifying real .pkl models, Excel datasets, anomaly detection, Golden Batch, and auth."""

from __future__ import annotations

import json
import mimetypes
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from backend.config import DATA_DIR, DATASET_SPECS, UPLOAD_DATA_DIR  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _req(url: str, method: str = "GET", data: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def _multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes]]) -> tuple[bytes, str]:
    boundary = f"----SprayDryerTest{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))
    for k, (fname, raw) in files.items():
        ctype = mimetypes.guess_type(fname)[0] or "application/octet-stream"
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fname}\"\r\nContent-Type: {ctype}\r\n\r\n".encode("utf-8")
            + raw
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def run_all_tests() -> None:
    test_db = Path(__file__).resolve().parent / "test_spray_dryer.db"
    if test_db.exists():
        test_db.unlink()

    port = _free_port()
    env = dict(os.environ)
    env["SPRAY_DRYER_DB_PATH"] = str(test_db)
    env["SPRAY_DRYER_SKIP_WARMUP"] = "1"

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT_DIR),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        # Wait for server
        for _ in range(40):
            try:
                code, body = _req(f"{base}/api/health")
                if code == 200:
                    break
            except Exception:
                time.sleep(0.3)
        else:
            raise RuntimeError("Uvicorn test server failed to start.")

        health = json.loads(body.decode("utf-8"))
        assert health["status"] == "ok"
        assert health["models_available"] == 3, health

        # Metadata
        code, raw = _req(f"{base}/api/metadata")
        assert code == 200
        mdata = json.loads(raw.decode("utf-8"))
        assert len(mdata["models"]) == 3
        assert len(mdata["golden_windows"]) == 20
        assert len(mdata["golden_profiles"]) == 2

        json_headers = {"Content-Type": "application/json"}

        # Real sample row + single prediction for all 3 models (open unauthenticated session)
        code, raw = _req(f"{base}/api/sample-row?dataset_id=dataset2&row_index=0")
        assert code == 200
        sample = json.loads(raw.decode("utf-8"))
        feats = sample["canonical_features"]
        assert feats["bd"] is not None

        for model_id in ["moisture_Dataset1", "moisture_Dataset2", "moisture_DatasetAll"]:
            code, raw = _req(
                f"{base}/api/predict/single",
                method="POST",
                data=json.dumps(
                    {
                        "model_id": model_id,
                        "profile_id": "economic",
                        "actual_moisture": sample["actual_moisture"],
                        "features": feats,
                    }
                ).encode("utf-8"),
                headers=json_headers,
            )
            assert code == 200, f"{model_id} failed: {raw}"
            pdata = json.loads(raw.decode("utf-8"))
            assert pdata["model_origin"] in {"original_saved", "newly_trained", "uploaded_saved"}
            assert 1.5 <= pdata["prediction"]["predicted_moisture"] <= 7.0
            conf = pdata["prediction"]["confidence"]
            assert conf["ci_95_half"] >= 0 and conf["ci_lower"] <= pdata["prediction"]["predicted_moisture"] <= conf["ci_upper"]
            assert conf["level"] in {"High", "Moderate", "Low (Extrapolation)", "Low (Wide Tree Spread)"}
            counts = pdata["golden_batch"]["counts"]
            assert counts["green"] + counts["orange"] + counts["red"] == 20

        # Verify missing BD is rejected (never fabricated)
        missing_bd = dict(feats)
        missing_bd.pop("bd", None)
        code, raw = _req(
            f"{base}/api/predict/single",
            method="POST",
            data=json.dumps({"model_id": "moisture_Dataset2", "features": missing_bd}).encode("utf-8"),
            headers=json_headers,
        )
        assert code == 400
        assert "BD" in json.loads(raw.decode("utf-8"))["detail"]

        # Template downloads
        code, raw = _req(f"{base}/api/template?model_id=moisture_Dataset2&file_format=xlsx")
        assert code == 200 and len(raw) > 1000
        code, raw = _req(f"{base}/api/template?model_id=moisture_DatasetAll&file_format=csv")
        assert code == 200 and b"Vfbd Vaccum mmWc SDP1_12_430PT" in raw

        # Batch upload prediction with real Dataset Moisture2.xlsx
        ds2_bytes = (DATA_DIR / DATASET_SPECS["dataset2"]["filename"]).read_bytes()
        mp_body, mp_ct = _multipart(
            {"model_id": "moisture_Dataset2", "profile_id": "max_moisture", "run_anomaly": "true"},
            {"file": ("Dataset Moisture2.xlsx", ds2_bytes)},
        )
        code, raw = _req(
            f"{base}/api/predict/batch",
            method="POST",
            data=mp_body,
            headers={"Content-Type": mp_ct},
        )
        assert code == 200, raw
        bdata = json.loads(raw.decode("utf-8"))
        assert bdata["predicted_count"] == 1488
        assert bdata["uploaded_dataset_id"] == "upload:dataset_moisture2"
        assert bdata["batch_metrics"]["mae"] < 0.2
        assert bdata["batch_metrics"]["avg_ci_95_half"] >= 0

        # Verify uploaded dataset appears dynamically in /api/datasets & runs in Anomaly and Drift APIs
        code, raw = _req(f"{base}/api/datasets")
        assert code == 200, raw
        ds_list = json.loads(raw.decode("utf-8"))["datasets"]
        up_entry = next((d for d in ds_list if d["dataset_id"] == "upload:dataset_moisture2"), None)
        assert up_entry is not None and up_entry["is_uploaded"] is True and up_entry["records"] == 1488

        code, raw = _req(f"{base}/api/anomaly/analyze-dataset?dataset_id=upload:dataset_moisture2&reference_dataset=combined", method="POST")
        assert code == 200, raw
        assert json.loads(raw.decode("utf-8"))["summary"]["total_records"] == 1488

        code, raw = _req(f"{base}/api/ai/drift/analyze?dataset_id=upload:dataset_moisture2&reference_dataset=combined", method="POST")
        assert code == 200, raw
        assert json.loads(raw.decode("utf-8"))["summary"]["monitored_sensors"] >= 20

        # Early Sensor Drift Warning (EWMA SPC)
        code, raw = _req(
            f"{base}/api/ai/drift/analyze?dataset_id=dataset2&reference_dataset=combined&window_size=40&ewma_lambda=0.22",
            method="POST",
        )
        assert code == 200, raw
        drift_data = json.loads(raw.decode("utf-8"))
        assert drift_data["summary"]["monitored_sensors"] >= 20
        assert len(drift_data["sensors"]) == drift_data["summary"]["monitored_sensors"]
        assert drift_data["top_series_keys"] and drift_data["series"][drift_data["top_series_keys"][0]]["ewma"]

        # Between-Lab SCADA Soft Sensor Status & Prediction (strictly non-lab)
        code, raw = _req(f"{base}/api/ai/soft-sensor/status")
        assert code == 200, raw
        ss_stat = json.loads(raw.decode("utf-8"))
        assert ss_stat["prediction_type"] == "scada_soft_sensor_estimate"
        assert ss_stat["requires_lab_inputs"] is False
        assert ss_stat["process_feature_count"] == 21
        assert ss_stat["targets"]["moisture"]["metrics"]["r2"] > 0.25
        assert ss_stat["targets"]["moisture"]["metrics"]["mae"] < 0.20
        assert ss_stat["targets"]["bd"]["metrics"]["mae"] < 0.02
        assert ss_stat["targets"]["wettability"]["metrics"]["mae"] < 1.0

        process_only = {k: v for k, v in feats.items() if k not in ("bd", "wettability")}
        code, raw = _req(
            f"{base}/api/ai/soft-sensor/predict",
            method="POST",
            data=json.dumps({"features": process_only, "profile_id": "economic"}).encode("utf-8"),
            headers=json_headers,
        )
        assert code == 200, raw
        ss_pred = json.loads(raw.decode("utf-8"))
        assert ss_pred["requires_qa_lab_verification"] is True
        assert 1.5 <= ss_pred["estimates"]["moisture"]["value"] <= 7.0
        assert ss_pred["estimates"]["bd"]["value"] > 0.1
        assert ss_pred["estimates"]["wettability"]["value"] > 0

        code, raw = _req(
            f"{base}/api/ai/soft-sensor/predict",
            method="POST",
            data=json.dumps({"features": {"air_inlet_temp": 183.0}, "profile_id": "economic"}).encode("utf-8"),
            headers=json_headers,
        )
        assert code == 400

        # Anomaly detection on real dataset
        code, raw = _req(f"{base}/api/anomaly/analyze-dataset?dataset_id=dataset2&reference_dataset=combined", method="POST")
        assert code == 200, raw
        adata = json.loads(raw.decode("utf-8"))
        assert adata["summary"]["total_records"] == 1488
        assert adata["summary"]["iforest_anomalies"] > 0

        # Model performance across all 3 models
        code, raw = _req(f"{base}/api/models/performance")
        assert code == 200, raw
        perf = json.loads(raw.decode("utf-8"))
        assert len(perf["evaluations"]) == 3
        assert all(e["available"] for e in perf["evaluations"])

        # History & Export
        code, raw = _req(f"{base}/api/history?limit=10")
        assert code == 200
        assert json.loads(raw.decode("utf-8"))["total"] >= 1491

        code, raw = _req(f"{base}/api/history/export?file_format=csv")
        assert code == 200 and b"predicted_moisture" in raw

        print("ALL_BACKEND_TESTS_PASSED")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        if test_db.exists():
            test_db.unlink()
        test_up = UPLOAD_DATA_DIR / "up_dataset_moisture2.xlsx"
        if test_up.exists():
            test_up.unlink()


if __name__ == "__main__":
    run_all_tests()
