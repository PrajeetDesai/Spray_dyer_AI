# Spray Dryer AI — SDP-AI Cloud Analytics & Optimization Studio

<p align="center">
  <img src="backend/static/icons/spray-dryer-logo.svg" width="84" alt="Spray Dryer AI Logo" />
</p>

A full-stack **Python (FastAPI + Plotly Dash)** intelligent process analytics platform for **Milk Spray Dryer (SDP1)** operations. It combines 200-tree **ExtraTrees** moisture forecasting with **±95% ensemble confidence bounds**, a **21-sensor continuous between-lab soft sensor**, **EWMA early sensor drift detection**, **IQR + Isolation Forest anomaly diagnostics**, and **20-window Golden Batch benchmarking**—without any Node.js or TypeScript build pipeline.

| Dark Mode (Matte Onyx & Fire-Gold) | Light Mode (Warm Ivory & Crimson-Copper) |
| :---: | :---: |
| ![Spray Dryer AI Dark Dashboard](backend/static/screenshots/dark/dashboard.png) | ![Spray Dryer AI Light Dashboard](backend/static/screenshots/light/dashboard.png) |

---

## End-to-End Input-to-Output Process Architecture

Every single prediction, uploaded plant spreadsheet, and batch diagnostic run flows through a deterministic **4-stage pipeline**:

![Spray Dryer AI End-to-End Input to Output Process Pipeline](docs/images/input_to_output_pipeline.png)

---

## How the Full Process Works (Stage by Stage)

### Stage 1 — Data Ingestion (Inputs)

Spray Dryer AI accepts process and laboratory readings across **three input channels**—the **Predict** single-row form, **Excel/CSV Batch Upload** (`Upload` / `Predict` / `Anomalies` / `Drift AI`), or `/api/*` JSON/multipart REST requests—and normalizes every incoming record into a **canonical 25-column SDP1 schema** (`backend/config.py`):

- **21 Continuous Online SCADA Sensors:**
  - **Temperatures (8):** `Air Inlet Temp` (`SDP1_02_263TT`), `Air Outlet Temp` (`SDP1_01_350TT`), `IFBD Temp` (`SDP1_07_461TT`), `VFBD 1st/2nd/3rd Temps` (`SDP1_07_462TT`, `761TT`, `861TT`), `Neck Cooling Temp` (`SDP1_03_161TT`), `Concentrate Temp` (`SDP1_01_365TT`).
  - **Flows & Feed Properties (3):** `Concentrate Feed Rate` (`SDP1_01_365FT`), `Concentrate Density` (`SDP1_01_365DT`), `Steam Flow Rate` (`USW1_26_160FT`).
  - **Pressures & Vacuums (7):** `Feed Pump Pressure` (`SDP1_01_365PT`), `Cyclone A Vacuum A/B` (`364DPTA`/`DPTB`), `Cyclone B Vacuum A/B` (`365DPTA`/`DPTB`), `Chamber Vacuum` (`SDP1_12_230PT`), `VFBD Vacuum` (`SDP1_12_430PT`).
  - **Electrical / Motor Loads (3):** `Atomizer Motor Current 1` (`SDP1_03_139M_ACT_CURR`), `Exhaust Fan Motor Current 2` (`SDP1_12_230M_ACT_CURR`), `Air Blower Motor Current 3` (`SDP1_02_230M_ACT_CURR`).
- **2 QA Laboratory Properties (`BD` & `Wettability`):**
  - `BD` (Bulk Density, `g/ml`) and `Wettability` (`sec`). Required strictly when running certified ExtraTrees models.
- **Metadata & Optional Audit Target:**
  - `Eventstamp` (timestamp/sequence key) and optional laboratory-confirmed `Moisture (%)` (used **only** for post-prediction error comparison—never supplied as a model input).

![Stage 1 Populated Sensor and QA Lab Input Form](docs/images/stage1_input_populated.png)

> Uploaded `.xlsx`, `.xls`, and `.csv` spreadsheets are validated via `register_uploaded_dataset()`, persisted in `backend/uploaded_data/`, indexed in SQLite, and made selectable across **Predict**, **Anomalies**, **Drift AI**, and **Golden Batch**.

---

### Stage 2 — Schema Normalization, Validation & Dual-Path Routing

Before any model executes, incoming records pass through `backend/config.py` and `backend/ml_service.py`:

1. **Tag & Alias Normalization (`extract_canonical_row`):** Plant historian exports frequently differ in capitalization and spelling (e.g., `Air Oulet Temp`, `Vfbd 1St Temp`, `Cyclon A Vaccum`, `SDP1_07_461TT`). Every header alias is mapped automatically to its canonical tag key.
2. **Strict Laboratory Integrity Gate:** For certified QA predictions (`predict_rows`), **Spray Dryer AI never fabricates missing lab inputs**:
   - **Model 1 (`moisture_Dataset1.pkl`, 23 features)** and **Model 2 (`moisture_Dataset2.pkl`, 10 features)** require both `BD` and `Wettability`. Missing/non-numeric values trigger row-level validation errors rather than silent imputation.
   - **Model 3 (`moisture_DatasetAll.pkl`, 10 features)** requires confirmed `BD` (does not require `Wettability`).
3. **Exact Scikit-Learn Vector Alignment:** Validated feature dictionaries are assembled in the exact feature sequence expected by each `.pkl` asset (`23` or `10` columns).
4. **Between-Lab Fork (`SoftSensorRegistry`):** When lab tests are not yet available, operators can switch to **Live SCADA Soft Sensor** (`predict_between_labs`), which runs strictly on the `21` online SCADA tags (`>= 6` tags required; missing optional tags median-imputed via `SimpleImputer`).

![Dual Prediction Paths — Certified QA Inference vs Live SCADA Soft Sensor](docs/images/dual_inference_architecture.png)

---

### Stage 3 — Parallel AI Inference, Confidence Bounds & Process Diagnostics

Once validated, data enters the analytical core (`ml_service.py`, `soft_sensor_service.py`, `anomaly_service.py`, `drift_service.py`, `golden_batch.py`):

#### A. 200-Tree Moisture Prediction + Confidence Intervals + OOB Extrapolation
- **Ensemble Forecast:** Each trained `ExtraTreesRegressor` (200 decision trees, `squared_error`, `random_state=42`) evaluates all 200 individual trees (`estimators_`) per row.
- **Per-Prediction 95% CI:** Computes tree dispersion (`tree_std`) across all 200 trees and outputs a `±1.96 × tree_std` **95% Confidence Interval** (`ci_lower` to `ci_upper`).
- **Training-Bound Extrapolation (`1st–99th` Percentile):** Compares every input tag against cached `[q01, q99]` quantiles of the model's training dataset and classifies confidence into `High`, `Moderate`, `Low (Wide Tree Spread)`, or `Low (Extrapolation)`.

#### B. Univariate IQR & Multivariate Isolation Forest (`Anomalies`)
- **Univariate IQR Bounds:** Computes `[Q1 − 1.5×IQR, Q3 + 1.5×IQR]` per process parameter against the selected reference baseline (`Combined Dataset`, `Dataset 1`, `Dataset 2`, or an uploaded baseline) to count single-sensor excursions.
- **Multivariate Isolation Forest:** Standardizes active SCADA columns (`StandardScaler` + median `SimpleImputer`) and scores rows with `IsolationForest` (configurable contamination slider `1%–20%`, default `0.05`), identifying unusual multi-sensor combinations even when individual tags look normal.

![Stage 3 Anomaly Detection — IQR Bounds and Isolation Forest Diagnostics](backend/static/screenshots/dark/anomaly.png)

#### C. Rolling EWMA Early Sensor Drift (`Drift AI`)
- **Statistical Process Control (SPC):** `analyze_sensor_drift()` smooths rolling sequences (`window_size` `10–200`, default `40`; smoothing factor `λ` `0.05–0.60`, default `0.22`) across all `21` continuous SCADA tags.
- **Drift Classification & Equipment Hints:** Measures EWMA Z-scores against `±2.2σ` control limits (`UCL`/`LCL`) and Golden windows, tagging each sensor as **`Critical Drift`**, **`Early Warning`**, or **`Stable`** alongside targeted SDP1 inspection advice (atomizer buildup, steam header pressure, cyclone fouling, fluid-bed coil/air shifts).

![Stage 3 Early Sensor Drift — EWMA Trajectory and Equipment Diagnostics](docs/images/stage3_drift_output.png)

#### D. Golden Batch Advisory Benchmarking (`Golden`)
- Evaluates current process readings across **20 documented Golden operating windows** plus the nominal `Air Inlet Temp` median (`183°C`) and switches between **Profile 1: Economic Profile** (`Air Outlet 82.995°C`) and **Profile 2: Maximum Moisture Profile (`4.77%`, `Air Outlet 81.33°C`)** (`Green` / `Orange` / `Red` / `Grey` status indicators; strictly advisory—never auto-controls hardware).

---

### Stage 4 — Interactive Outputs, Persistence & Exportable Reports

Outputs from Stages 1–3 surface immediately across the UI and database:

- **Single & Batch Prediction Verdict (`Predict`):** Displays Predicted Moisture (%), `±95% CI` interval & confidence tier, out-of-bounds feature badges, optional **Actual vs. Error** delta, **Golden Batch** compliance verdict, and **IQR / Isolation Forest** row screening.
- **Interactive Telemetry Dashboard (`Home`):** Live Moisture Arc Gauge, 4-tile micro-KPI workbench strip, `Actual vs Predicted Moisture (%)` spline charts with theme-synced dark/light hover tooltips, and `Anomaly Distribution` breakdowns.
- **SQLite Audit Log & Reports (`History`):** Every certified single/batch prediction is persisted in `backend/spray_dryer.db` with timestamp, model ID, predicted/actual/error values, Golden status, and anomaly flags—filterable and exportable to formatted `.csv` and `.xlsx` files.
- **Responsive Desktop & Mobile PWA:** Works across desktop (`1440×900` unified header) and mobile/tablet (`Android Chrome` & `iPhone Safari` Add-to-Home-Screen PWA support).

| Stage 4 Output — Prediction Verdict, 95% CI & Golden Check | Mobile Responsive PWA Telemetry View |
| :---: | :---: |
| ![Stage 4 Prediction Result Output and Confidence Cards](docs/images/stage2_prediction_output.png) | ![Spray Dryer AI Responsive Mobile View](backend/static/screenshots/dark/mobile.png) |

---

## Available ML Assets & Models

| Asset | Dataset Source | Features | Lab Requirements | Historical IQR Benchmark (`R²` / `MAE` / `RMSE`) |
| :--- | :--- | :---: | :--- | :--- |
| `moisture_Dataset1.pkl` | Dataset 1 (`2,391` rows) | 23 | `BD` + `Wettability` | `0.339` / `0.119` / `0.159` |
| `moisture_Dataset2.pkl` | Dataset 2 (`1,488` rows) | 10 | `BD` + `Wettability` | `0.507` / `0.098` / `0.127` |
| `moisture_DatasetAll.pkl` | Combined (`3,879` rows) | 10 | `BD` only | `0.413` / `0.109` / `0.145` |
| `soft_sensor_bundle_v1.joblib` | Combined Continuous SCADA | 21 | **None** (`≥ 6` sensors) | Estimates Moisture, `BD` & `Wettability` (120 trees each) |

---

## Technologies Used

| Layer | Stack / Libraries |
| :--- | :--- |
| **Backend API** | Python 3.12, **FastAPI**, **Uvicorn**, **Pydantic**, **A2WSGI** |
| **Frontend UI & Visualization** | **Plotly Dash (v4+)**, **Dash Bootstrap Components (v2+)**, **Plotly**, Custom CSS (`dash_theme.css`), PWA (`manifest.webmanifest`, `sw.js`) |
| **Machine Learning & Data** | **Scikit-learn** (`ExtraTreesRegressor`, `IsolationForest`, `SimpleImputer`, `StandardScaler`), **Pandas**, **NumPy**, **Joblib**, **OpenPyXL** |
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
│   ├── db.py                    # SQLite schema & history/anomaly/uploaded-dataset CRUD queries
│   ├── auth.py                  # Optional legacy auth/session utilities
│   ├── requirements.txt         # Python package dependencies
│   ├── dash_app/
│   │   ├── app.py               # Multi-pane Dash shell, clientside routing & interactive callbacks
│   │   ├── components.py        # Navigation items, hero banners, KPI cards, Plotly theme helpers
│   │   ├── pages_core.py        # Dashboard, Predict (+Soft Sensor), Anomalies, Drift AI, Golden Batch
│   │   └── pages_extra.py       # Model Performance, Data Upload, Prediction History, User Guide
│   ├── static/                  # Theme CSS, Spray Dryer AI SVG/PNG icons, SW, live Light/Dark screenshots
│   └── tests/
│       └── test_api.py          # End-to-end FastAPI & ML verification suite
├── docs/
│   └── images/                  # Process architecture diagrams & populated input/output stage captures
├── Dockerfile
├── docker-compose.yml
├── run_app.bat                  # Windows one-click dependency install + server launch
├── start_server.ps1             # Windows PowerShell server launcher
├── LICENSE
└── README.md
```

---

## Installation & Setup

### Prerequisites
- **Python 3.12+** recommended
- Source model binaries (`moisture_Dataset1.pkl`, `moisture_Dataset2.pkl`, `moisture_DatasetAll.pkl`) and Excel datasets (`Datatset Mositure1.xlsx`, `Dataset Moisture2.xlsx`, `Datatset MositureALL.xlsx`) placed in `./assets/` or configured via environment variables.

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/PrajeetDesai/Spray_dyer_AI.git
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
