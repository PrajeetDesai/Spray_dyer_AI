# Spray Dryer AI — SDP-AI Cloud Analytics & Optimization Studio

A full-stack **Python (FastAPI + Plotly Dash)** intelligent process analytics platform for **Milk Spray Dryer (SDP1)** operations. It combines ExtraTrees ensemble moisture forecasting with 95% confidence bounds, a continuous-sensor-only between-lab soft sensor, EWMA early sensor drift warning, IQR + Isolation Forest anomaly detection, and Golden Batch advisory benchmarking—without any Node.js or TypeScript build pipeline.

---

## Key Features

- **Certified Moisture Prediction & 95% Confidence Bounds (`Predict`)**
  - Supports three trained `ExtraTreesRegressor` models (`moisture_Dataset1.pkl` with 23 features, `moisture_Dataset2.pkl` with 10 features, and `moisture_DatasetAll.pkl` with 10 features).
  - Enforces strict laboratory integrity: `BD` (Bulk Density) and `Wettability` are never fabricated for certified predictions (missing required lab inputs return validation errors).
  - Computes per-prediction **95% Ensemble Confidence Intervals** (`±1.96 × tree_std` across 200 trees), confidence classifications (`High`, `Moderate`, `Low`), and `1st–99th` percentile out-of-bounds extrapolation warnings.
  - Includes Manual Single Entry (with a Real Historical Row loader), `.xlsx`/`.csv` Batch Upload, downloadable templates, and Actual vs. Predicted error tracking.

- **Live SCADA Between-Lab Soft Sensor (`Predict → Live SCADA Soft Sensor`)**
  - Uses auxiliary `ExtraTreesRegressor` models (`soft_sensor_service.py`) trained strictly on the **21 continuous online SCADA process sensors** (excluding laboratory `BD` and `Wettability`) to estimate **Moisture (%)**, **Bulk Density (`BD`)**, and **Wettability (sec)** with `±95% CI` while waiting for QA lab results.
  - Clearly flagged *"Live SCADA Estimate (Pending QA Lab Verification)"* and isolated from certified QA logs.

- **Early Sensor Drift Warning (`Drift AI`)**
  - Sequential **EWMA Statistical Process Control (SPC)** engine (`drift_service.py`) across all 21 continuous process tags with configurable rolling horizon (`window_size`) and smoothing factor (`ewma_lambda`).
  - Plots rolling EWMA trajectories against `±2.2σ` control limits (`UCL`/`LCL`) and Golden operating bands, classifying sensors into `Critical Drift`, `Early Warning`, or `Stable` with SDP1 maintenance check hints.

- **Sensor Anomaly Detection (`Anomalies`)**
  - Combines univariate **Interquartile Range (IQR)** bounds with multivariate **Isolation Forest** (`anomaly_service.py`), interactive decision score timelines, affected-parameter bar charts, and paginated anomaly inspection tables (10 records/page).

- **Golden Batch Optimization (`Golden`)**
  - Benchmarks plant readings against **20 historical Golden operating windows**, the `Air Inlet Temp` median (`183°C`), and two reference profiles (**Profile 1: Economic Profile** and **Profile 2: Maximum Moisture Profile at 4.77%**) as operator advisories (never auto-adjusts plant equipment).

- **Model Management, Batch Upload, History & Theme-Synced Guide**
  - **Models**: Cross-dataset evaluation (`R²`, `MAE`, `RMSE`), custom `.pkl` uploads, and on-demand retraining from the Combined Dataset (`200` trees, `squared_error`, `random_state=42`).
  - **History**: SQLite persistence (`spray_dryer.db`) with model filters, search, pagination, and `.csv`/`.xlsx` exports.
  - **Modern Responsive UI**: Sticky floating pill top navigation bar (no left sidebar, direct open workspace), Light/Dark glassmorphism theme toggle (`dash_theme.css`), instant keep-alive pane switching, PWA manifest & service worker, and an illustrated 7-section User Guide with theme-matched screenshots and an iOS Safari walkthrough.

---

## Technologies Used

| Layer | Stack / Libraries |
| :--- | :--- |
| **Backend API** | Python 3.12, **FastAPI**, **Uvicorn**, **Pydantic**, **A2WSGI** |
| **Frontend UI & Visualization** | **Plotly Dash (v4+)**, **Dash Bootstrap Components (v2+)**, **Plotly**, Custom CSS (`dash_theme.css`), PWA (`manifest.webmanifest`, `sw.js`) |
| **Machine Learning & Data** | **Scikit-learn** (`ExtraTreesRegressor`, `IsolationForest`, `SimpleImputer`), **Pandas**, **NumPy**, **Joblib**, **OpenPyXL** |
| **Persistence** | **SQLite** (`sqlite3`) |
| **Testing & Containers** | **Pytest**, **HTTPX**, **Docker**, **Docker Compose** |

---

## Project Structure

```text
├── backend/
│   ├── main.py                  # FastAPI server, REST API endpoints, cache warm-up, Dash WSGI mount
│   ├── config.py                # Paths, canonical 25-column SDP1 schema, dataset/model specs & aliases
│   ├── ml_service.py            # ExtraTrees loading, prediction, 95% CI, OOB bounds, Excel/CSV parsing
│   ├── soft_sensor_service.py   # Between-lab SCADA-only ExtraTrees estimator (Moisture, BD, Wettability)
│   ├── drift_service.py         # Rolling EWMA SPC drift analyzer & SDP1 equipment hints
│   ├── anomaly_service.py       # IQR + Isolation Forest multi-sensor anomaly engine
│   ├── golden_batch.py          # 20 historical Golden operating windows & Economic / 4.77% profiles
│   ├── db.py                    # SQLite schema & history/anomaly CRUD queries
│   ├── auth.py                  # Optional legacy auth/session utilities
│   ├── requirements.txt         # Python package dependencies
│   ├── dash_app/
│   │   ├── app.py               # Multi-pane Dash shell, clientside routing & interactive callbacks
│   │   ├── components.py        # Navigation items, hero banners, KPI cards, Plotly theme helpers
│   │   ├── pages_core.py        # Dashboard, Predict (+Soft Sensor), Anomalies, Drift AI, Golden Batch
│   │   └── pages_extra.py       # Model Performance, Data Upload, Prediction History, User Guide
│   ├── static/                  # Custom CSS, Spray Dryer AI SVG logo, PWA icons/SW, guide screenshots
│   └── tests/
│       └── test_api.py          # End-to-end FastAPI & ML verification suite
├── Dockerfile
├── docker-compose.yml
├── run_app.bat                  # Windows one-click dependency install + server launch
├── start_server.ps1             # Windows PowerShell server launcher
└── README.md
```

---

## How It Works

1. **Canonical Schema & Alias Mapping (`backend/config.py`)**: Raw SCADA plant spreadsheets vary slightly in tag spelling across datasets. `extract_canonical_row()` normalizes incoming columns across **21 continuous SCADA tags**, **2 QA lab measurements** (`BD`, `Wettability`), `Eventstamp`, and target `Moisture (%)`.
2. **Unified Serving & Instant Navigation (`backend/main.py`, `backend/dash_app/app.py`)**: FastAPI serves `/api/*` REST endpoints and static/PWA assets while mounting the Plotly Dash application at `/` via `WSGIMiddleware`. A startup background thread pre-warms model evaluations, builds/caches `soft_sensor_bundle_v1.joblib`, pre-computes drift baselines, and caches Light/Dark Dash panes.
3. **Dual Prediction Paths**:
   - **Certified QA Inference**: `predict_rows()` validates required laboratory inputs, averages 200 decision trees, computes `1.96 × std` intervals, checks `[1st, 99th]` percentile training bounds, evaluates Golden Batch compliance, screens anomalies, and logs results to SQLite.
   - **Continuous Soft Sensor**: `predict_between_labs()` relies strictly on online continuous tags (median-imputing missing optional sensors when at least 6 tags are provided) for interim between-lab visibility without polluting certified logs.
4. **Preventive Drift & Anomaly Diagnostics**: `analyze_sensor_drift()` applies EWMA (`λ = 0.22` default) over recent windows to spot slow drift early (`Drift AI`), complementing row-level IQR and multivariate `IsolationForest` outlier detection (`Anomalies`).

---

## Installation & Setup

### Prerequisites
- **Python 3.12+** recommended
- Source model binaries (`moisture_Dataset1.pkl`, `moisture_Dataset2.pkl`, `moisture_DatasetAll.pkl`) and Excel datasets (`Datatset Mositure1.xlsx`, `Dataset Moisture2.xlsx`, `Datatset MositureALL.xlsx`) placed in `./assets/` or configured via environment variables.

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/prajeet-desai-ssm/Spray_dyer_AI.git
cd Spray_dyer_AI
python -m venv .venv
```

Activate the virtual environment and install dependencies:

- **Windows (PowerShell)**:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pip install -r backend/requirements.txt
  ```
- **Linux / macOS**:
  ```bash
  source .venv/bin/activate
  pip install -r backend/requirements.txt
  ```

### 2. Configure Assets (Optional Environment Variables)

By default, `backend/config.py` checks `./assets/` first and falls back to `SPRAY_DRYER_MODEL_DIR` / `SPRAY_DRYER_DATA_DIR`. Set these environment variables if your `.pkl` models and `.xlsx` datasets live elsewhere:

```powershell
$env:SPRAY_DRYER_MODEL_DIR = "path\to\models"
$env:SPRAY_DRYER_DATA_DIR = "path\to\datasets"
```

---

## Running the Application

### Option A: Uvicorn CLI
```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Then open `http://127.0.0.1:8000` in your browser.

### Option B: Windows Scripts
- **PowerShell**:
  ```powershell
  .\start_server.ps1
  ```
- **Double-click Launcher (`run_app.bat`)**: Installs dependencies, opens `http://127.0.0.1:8000`, and starts Uvicorn.

### Option C: Docker Compose
Place model `.pkl` and dataset `.xlsx` files in `./assets/`, then run:
```bash
docker compose up --build
```

---

## Running Tests

Verify health, prediction models, confidence bounds, missing-lab validation, batch processing, anomaly detection, EWMA drift analysis, soft-sensor predictions, and history exports:

```bash
python -u backend/tests/test_api.py
```

---

## Selected API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health & model readiness check |
| `GET` | `/api/metadata` | Canonical SDP1 parameters, dataset info & Golden windows |
| `POST` | `/api/predict/single` | Single-row Moisture prediction with `±95% CI` & OOB check |
| `POST` | `/api/predict/batch` | Batch `.xlsx`/`.csv` prediction + Golden Batch & anomaly scan |
| `POST` | `/api/ai/drift/analyze` | Rolling EWMA early sensor drift scan on datasets |
| `POST` | `/api/ai/drift/analyze-upload` | Rolling EWMA drift scan on uploaded `.xlsx`/`.csv` logs |
| `GET` | `/api/ai/soft-sensor/status` | Between-lab SCADA soft sensor metrics & feature importances |
| `POST` | `/api/ai/soft-sensor/predict` | Interim Moisture, `BD` & Wettability estimates from SCADA tags |
| `POST` | `/api/anomaly/analyze-dataset` | IQR + Isolation Forest scan on historical datasets |
| `POST` | `/api/golden-batch/evaluate` | Evaluate inputs against 20 Golden windows & selected profile |
| `GET` | `/api/models/performance` | Evaluate all 3 ExtraTrees models across source datasets |
| `POST` | `/api/models/train` | Train an ExtraTrees model from a selected dataset |
| `GET` | `/api/history/export` | Export prediction logs as `.csv` or `.xlsx` |
