"""Additional Plotly Dash pages: Model Performance, Data Upload, Prediction History, and Theme-Aware User Guide."""

from __future__ import annotations

from typing import Any

import dash_bootstrap_components as dbc
from dash import dcc, html

from ..config import CANONICAL_PARAMETERS
from ..db import list_prediction_history
from ..ml_service import get_dataset_dropdown_options, list_all_datasets, model_registry
from .components import hero_banner, plotly_layout_theme, section_card, status_badge


def render_model_performance_page(theme: str = "light", selected_model: str = "moisture_Dataset2") -> html.Div:
    perf = model_registry.evaluate_all_models_on_sources()
    evals = perf["evaluations"]
    active_ev = next((e for e in evals if e["model_id"] == selected_model and e.get("available")), None)
    if active_ev is None:
        active_ev = next((e for e in evals if e.get("available")), evals[0])

    is_dark = theme == "dark"
    actual_col = "#E7D8C9" if is_dark else "#1C1917"
    indigo = "#F48C16" if is_dark else "#BC4A0F"

    # Historical IQR summary cards
    iqr_cols = [
        dbc.Col(
            md=4,
            children=html.Div(
                className="sdp-stat-tile",
                children=[
                    html.Div(
                        className="d-flex justify-content-between align-items-center mb-2",
                        children=[
                            html.Span(row["dataset"], className="fw-bold"),
                            status_badge("indigo", f"{row['records']:,} rows"),
                        ],
                    ),
                    dbc.Row(
                        className="g-2 text-center",
                        children=[
                            dbc.Col(width=4, children=html.Div([html.Div("IQR R²", className="small text-muted"), html.Div(str(row["r2"]), className="fw-bold sdp-mono")])),
                            dbc.Col(width=4, children=html.Div([html.Div("IQR MAE", className="small text-muted"), html.Div(str(row["mae"]), className="fw-bold sdp-mono", style={"color": "var(--accent-indigo)"})])),
                            dbc.Col(width=4, children=html.Div([html.Div("IQR RMSE", className="small text-muted"), html.Div(str(row["rmse"]), className="fw-bold sdp-mono")])),
                        ],
                    ),
                ],
            ),
        )
        for row in perf["historical_iqr_summary"]
    ]

    # Live model cards
    live_cols = []
    for ev in evals:
        m = ev.get("live_full_dataset_metrics")
        is_sel = ev["model_id"] == active_ev["model_id"]
        live_cols.append(
            dbc.Col(
                md=4,
                children=html.Div(
                    className="sdp-glass-card p-3 h-100 d-flex flex-column justify-content-between",
                    style={"border": "2px solid var(--accent-indigo)" if is_sel else "1px solid var(--border-glass)"},
                    children=[
                        html.Div(
                            [
                                html.Div(
                                    className="d-flex justify-content-between align-items-center",
                                    children=[
                                        html.Span(ev["model_id"], className="fw-bold small"),
                                        status_badge(
                                            "green" if ev.get("available") and ev.get("model_origin") != "newly_trained" else "blue" if ev.get("available") else "red",
                                            "Original .pkl" if ev.get("model_origin") == "original_saved" else "Newly Trained" if ev.get("available") else "Missing",
                                        ),
                                    ],
                                ),
                                html.Div(f"{ev.get('dataset_name', '')} ({ev.get('valid_records', 0)} valid rows)", className="small text-muted mt-1"),
                            ]
                        ),
                        dbc.Row(
                            className="g-2 text-center my-2",
                            children=[
                                dbc.Col(width=4, children=html.Div([html.Div("Live R²", className="small text-muted"), html.Div(str(m["r2"]) if m else "—", className="fw-bold sdp-mono")])),
                                dbc.Col(width=4, children=html.Div([html.Div("Live MAE", className="small text-muted"), html.Div(str(m["mae"]) if m else "—", className="fw-bold sdp-mono", style={"color": "var(--accent-indigo)"})])),
                                dbc.Col(width=4, children=html.Div([html.Div("Live RMSE", className="small text-muted"), html.Div(str(m["rmse"]) if m else "—", className="fw-bold sdp-mono")])),
                            ],
                        ),
                        dbc.Button(
                            "Inspect Charts",
                            id={"type": "perf-select-model", "model_id": ev["model_id"]},
                            size="sm",
                            className="sdp-btn-aurora w-100" if is_sel else "rounded-pill btn-outline-secondary w-100 fw-semibold",
                            outline=not is_sel,
                            color="primary" if is_sel else "secondary",
                        ),
                    ],
                ),
            )
        )

    avp_traces: list[dict[str, Any]] = []
    imp_traces: list[dict[str, Any]] = []
    if active_ev.get("available"):
        series = active_ev.get("sample_series", [])
        avp_traces = [
            {
                "type": "scatter",
                "x": [s["index"] for s in series],
                "y": [s["actual"] for s in series],
                "mode": "lines",
                "name": "Actual (%)",
                "line": {"color": actual_col, "width": 2.4, "shape": "spline"},
            },
            {
                "type": "scatter",
                "x": [s["index"] for s in series],
                "y": [s["predicted"] for s in series],
                "mode": "lines",
                "name": "Predicted (%)",
                "line": {"color": indigo, "width": 2.4, "shape": "spline"},
            },
        ]
        imps = list(reversed(active_ev.get("feature_importances", [])))
        imp_traces = [
            {
                "type": "bar",
                "y": [i["feature"] for i in imps],
                "x": [i["importance"] for i in imps],
                "orientation": "h",
                "marker": {"color": indigo},
            }
        ]
    avp_layout = plotly_layout_theme(theme, 315)
    avp_layout["yaxis"] = {**avp_layout["yaxis"], "title": {"text": "Moisture (%)"}}
    imp_layout = plotly_layout_theme(theme, 315)
    imp_layout["margin"] = {"l": 235, "r": 18, "t": 22, "b": 34}

    return html.Div(
        className="d-flex flex-column gap-4",
        children=[
            hero_banner(
                "ExtraTreesRegressor Benchmark",
                "Model Performance & Feature Attribution",
                "Compare historical IQR validation metrics against live evaluations across Dataset 1, Dataset 2, and Combined Dataset, inspect feature weights, and retrain on demand.",
                "/static/illustrations/industrial-sensors.jpg",
            ),
            html.Div(
                className="p-3 rounded-4 small sdp-notice-info fw-medium",
                children=perf["asset_metric_note"],
            ),
            section_card(
                "Historical IQR Model Performance Summary",
                "Extra Trees Regression (200 trees, squared_error, random_state=42, original scikit-learn 1.6.1)",
                dbc.Row(iqr_cols, className="g-3"),
                sys_tag="Validation",
            ),
            dbc.Row(live_cols, className="g-3 sdp-stagger-2"),
            dbc.Row(
                className="g-4 sdp-stagger-3",
                children=[
                    dbc.Col(
                        xl=7,
                        children=section_card(
                            f"Actual vs Predicted Moisture — {active_ev.get('model_name', '')}",
                            f"Evaluated on {active_ev.get('dataset_name', '')}",
                            dcc.Graph(figure={"data": avp_traces, "layout": avp_layout}, config={"displayModeBar": False}),
                            sys_tag="Time Series",
                        ),
                    ),
                    dbc.Col(
                        xl=5,
                        children=section_card(
                            "Top Feature Importances",
                            "ExtraTreesRegressor split importance weights",
                            dcc.Graph(figure={"data": imp_traces, "layout": imp_layout}, config={"displayModeBar": False}),
                            sys_tag="Feature Drivers",
                        ),
                    ),
                ],
            ),
            section_card(
                "Model Setup & Dataset Training",
                "Train a fresh ExtraTreesRegressor directly from any historical or uploaded dataset",
                html.Div(
                    className="d-flex flex-wrap align-items-center gap-2",
                    children=[
                        dbc.Select(
                            id="perf-train-model-id",
                            options=[
                                {"label": "moisture_Dataset1", "value": "moisture_Dataset1"},
                                {"label": "moisture_Dataset2", "value": "moisture_Dataset2"},
                                {"label": "moisture_DatasetAll", "value": "moisture_DatasetAll"},
                            ],
                            value=active_ev["model_id"],
                            style={"maxWidth": "220px"},
                        ),
                        dbc.Select(
                            id="perf-train-ds",
                            options=get_dataset_dropdown_options(reference_mode=False),
                            value="combined",
                            style={"maxWidth": "280px"},
                        ),
                        dbc.Button("Train Selected Model", id="perf-train-btn", className="sdp-btn-aurora px-3"),
                        dcc.Loading(html.Div(id="perf-train-status", className="small ms-2")),
                    ],
                ),
                sys_tag="Training",
            ),
        ],
    )


def build_registered_datasets_strip() -> list[Any]:
    return [
        status_badge(
            "cyan" if d["is_uploaded"] else "indigo",
            f"{d['name']} ({d['records']:,} rows)",
        )
        for d in list_all_datasets()
    ]


def render_data_upload_page() -> html.Div:
    statuses = model_registry.get_models_status()
    model_options = [{"label": f"{m['name']} ({m['feature_count']} features)", "value": m["id"]} for m in statuses]
    param_rows = [
        html.Tr(
            [
                html.Td(p["label"], className="fw-semibold"),
                html.Td(html.Code(p["tag"])),
                html.Td(p["unit"]),
                html.Td(status_badge("orange" if p["is_lab"] else "indigo", p["category"])),
                html.Td(html.Code(p["dataset2_col"]), style={"fontSize": "11px"}),
            ]
        )
        for p in CANONICAL_PARAMETERS
    ]

    return html.Div(
        className="d-flex flex-column gap-4",
        children=[
            hero_banner(
                "Batch Ingestion & Templates",
                "Plant Data Upload & Schema Validation",
                "Download ready-made Excel or CSV templates with exact SDP1 tags and units, or drop historical SCADA/Lab exports to run prediction, anomaly scanning, and Golden Batch checks.",
                "/static/illustrations/milk-powder-process.jpg",
            ),
            section_card(
                "Excel & CSV Batch Pipeline",
                "Validates exact column names, checks BD/Wettability presence, and saves history to SQLite",
                html.Div(
                    className="d-flex flex-column gap-3",
                    children=[
                        dbc.Row(
                            className="g-3",
                            children=[
                                dbc.Col(
                                    md=6,
                                    children=[
                                        html.Label("Prediction Model", className="small fw-semibold"),
                                        dbc.Select(id="up-model-id", options=model_options, value="moisture_Dataset2"),
                                    ],
                                ),
                                dbc.Col(
                                    md=6,
                                    children=[
                                        html.Label("Golden Batch Profile Comparison", className="small fw-semibold"),
                                        dbc.Select(
                                            id="up-profile-id",
                                            options=[
                                                {"label": "Profile 1: Economic Profile", "value": "economic"},
                                                {"label": "Profile 2: Maximum Moisture Profile (4.77%)", "value": "max_moisture"},
                                            ],
                                            value="economic",
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            className="d-flex flex-wrap gap-2",
                            children=[
                                html.A("Download Excel Template (.xlsx)", id="up-tpl-xlsx", href="/api/template?model_id=moisture_Dataset2&file_format=xlsx", className="btn btn-sm btn-outline-primary rounded-pill px-3 fw-semibold"),
                                html.A("Download CSV Template (.csv)", id="up-tpl-csv", href="/api/template?model_id=moisture_Dataset2&file_format=csv", className="btn btn-sm btn-outline-info rounded-pill px-3 fw-semibold"),
                            ],
                        ),
                        dcc.Upload(
                            id="up-file-upload",
                            className="sdp-upload-box",
                            children=html.Div(
                                [
                                    html.I(className="bi bi-file-earmark-arrow-up fs-2 text-primary"),
                                    html.Div("Drag & Drop .xlsx, .xls, or .csv here — or click to browse", className="fw-bold mt-2"),
                                    html.Div("Processes Moisture Prediction + Golden Batch + IQR/Isolation Forest", className="small text-muted"),
                                ]
                            ),
                        ),
                        html.Div(
                            className="p-3 rounded-4",
                            style={"border": "1px solid var(--border-subtle)", "background": "var(--card-bg-soft)"},
                            children=[
                                html.Div("Available Datasets Across Studio (Built-in & Uploaded)", className="small fw-semibold mb-2"),
                                html.Div(id="up-dataset-strip", className="d-flex flex-wrap gap-2", children=build_registered_datasets_strip()),
                            ],
                        ),
                        dcc.Loading(html.Div(id="up-result-area")),
                    ],
                ),
                sys_tag="Cloud Pipeline",
            ),
            section_card(
                "Canonical 23-Parameter Dictionary",
                "Exact process tags, units, and spreadsheet header mappings",
                html.Div(
                    children=[
                        dbc.Input(id="up-param-search", placeholder="Filter parameters by name, tag, or header...", size="sm", className="mb-3", style={"maxWidth": "360px"}),
                        html.Div(
                            className="table-responsive",
                            style={"maxHeight": "340px"},
                            children=html.Table(
                                className="sdp-table",
                                children=[
                                    html.Thead(html.Tr([html.Th("Parameter"), html.Th("Tag"), html.Th("Unit"), html.Th("Category"), html.Th("Dataset Header")])),
                                    html.Tbody(id="up-param-tbody", children=param_rows),
                                ],
                            ),
                        ),
                    ]
                ),
                sys_tag="Schema Reference",
            ),
        ],
    )


def render_history_page() -> html.Div:
    items, total = list_prediction_history(limit=10, offset=0)
    return html.Div(
        className="d-flex flex-column gap-4",
        children=[
            section_card(
                "Prediction History & Audit Log",
                f"SQLite persistence · {total:,} total logged predictions (10 per page)",
                html.Div(
                    children=[
                        dbc.Row(
                            className="g-2 mb-3 align-items-center",
                            children=[
                                dbc.Col(md=4, children=dbc.Input(id="hist-search", placeholder="Search batch ID, filename, or source...", size="sm")),
                                dbc.Col(
                                    md=4,
                                    children=dbc.Select(
                                        id="hist-model-filter",
                                        options=[
                                            {"label": "All Models", "value": "all"},
                                            {"label": "Model 1 (Dataset 1)", "value": "moisture_Dataset1"},
                                            {"label": "Model 2 (Dataset 2)", "value": "moisture_Dataset2"},
                                            {"label": "Model 3 (Combined)", "value": "moisture_DatasetAll"},
                                        ],
                                        value="all",
                                        size="sm",
                                    ),
                                ),
                                dbc.Col(md=2, children=dbc.Button("Apply Filter", id="hist-filter-btn", size="sm", className="sdp-btn-aurora w-100")),
                                dbc.Col(
                                    md=2,
                                    className="d-flex gap-1",
                                    children=[
                                        html.A("CSV", href="/api/history/export?file_format=csv", className="btn btn-sm btn-outline-info w-50 fw-semibold rounded-pill"),
                                        html.A("Excel", href="/api/history/export?file_format=xlsx", className="btn btn-sm btn-outline-primary w-50 fw-semibold rounded-pill"),
                                    ],
                                ),
                            ],
                        ),
                        dcc.Store(id="hist-offset", data=0),
                        html.Div(id="hist-table-wrap", children=build_history_table(items, total, 0, 10)),
                    ]
                ),
                sys_tag="Audit Trail",
            )
        ],
    )


def build_history_table(items: list[dict[str, Any]], total: int, offset: int, limit: int = 10) -> html.Div:
    rows = []
    for item in items:
        g = item.get("golden_status") or "N/A"
        g_color = "green" if g == "Within Golden Window" else "orange" if g == "Near Boundary" else "red" if g == "Outside Golden Window" else "grey"
        rows.append(
            html.Tr(
                [
                    html.Td(html.Code(item["batch_id"]), className="fw-bold sdp-mono"),
                    html.Td(item["model_id"].replace("moisture_", "")),
                    html.Td(str(item.get("record_timestamp") or item.get("created_at"))[:19], className="sdp-mono"),
                    html.Td(f"{item['predicted_moisture']:.3f}%", className="sdp-mono", style={"textAlign": "right", "fontWeight": 700, "color": "var(--accent-indigo)"}),
                    html.Td(f"{item['actual_moisture']:.3f}%" if item.get("actual_moisture") is not None else "—", className="sdp-mono", style={"textAlign": "right"}),
                    html.Td(f"{item['prediction_error']:+.3f}" if item.get("prediction_error") is not None else "—", className="sdp-mono", style={"textAlign": "right"}),
                    html.Td(status_badge(g_color, g)),
                    html.Td(status_badge("orange" if item.get("anomaly_flag") else "green", "Flagged" if item.get("anomaly_flag") else "Normal")),
                    html.Td(item.get("source_type", "manual").replace("_", " ").title()),
                ]
            )
        )

    cur_page = (offset // limit) + 1 if total > 0 else 1
    total_pages = max((total + limit - 1) // limit, 1)

    return html.Div(
        children=[
            html.Div(
                className="table-responsive",
                children=html.Table(
                    className="sdp-table",
                    children=[
                        html.Thead(html.Tr([html.Th("Batch ID"), html.Th("Model"), html.Th("Timestamp"), html.Th("Predicted", style={"textAlign": "right"}), html.Th("Actual", style={"textAlign": "right"}), html.Th("Error", style={"textAlign": "right"}), html.Th("Golden Batch"), html.Th("Anomaly"), html.Th("Origin")])),
                        html.Tbody(rows if rows else [html.Tr([html.Td("No predictions recorded yet.", colSpan=9, className="text-center py-4 text-muted")])]),
                    ],
                ),
            ),
            html.Div(
                className="d-flex flex-wrap justify-content-between align-items-center gap-2 mt-3 small text-muted",
                children=[
                    html.Span(f"Page {cur_page} of {total_pages} · Showing {0 if total == 0 else offset + 1}–{min(offset + limit, total)} of {total:,}"),
                    html.Div(
                        className="d-flex gap-2",
                        children=[
                            dbc.Button("Prev", id="hist-prev-btn", size="sm", color="secondary", outline=True, className="sdp-btn-pill-soft px-3", disabled=offset == 0),
                            dbc.Button("Next", id="hist-next-btn", size="sm", color="secondary", outline=True, className="sdp-btn-pill-soft px-3", disabled=(offset + limit) >= total),
                        ],
                    ),
                ],
            ),
        ]
    )


def render_user_guide_page(theme: str = "light") -> html.Div:
    is_dark = theme == "dark"
    shot_dir = "dark" if is_dark else "light"
    mode_badge_text = "Dark Mode Screenshots Active" if is_dark else "Light Mode Screenshots Active"
    ios_share_svg = f"/static/illustrations/ios-safari-share-{shot_dir}.svg?v=4"

    web_steps = [
        ("1. Open Application URL", "Launch Chrome, Edge, or Safari and open the Spray Dryer AI URL."),
        ("2. Use Sticky Top Navbar", "Switch instantly between Home, Predict, Anomalies, Golden, Models, Upload, History, and Guide from the sticky top bar."),
        ("3. Switch Light / Dark Mode", "Click Night or Light in the top bar; all charts and User Guide screenshots adapt immediately."),
        ("4. Review Live Dashboard", "Check the Hero moisture gauge, 2×2 plant stats, spline curves, and dataset readiness."),
        ("5. Select ExtraTrees Model", "Open Predict and choose Dataset 1 (23 features), Dataset 2 (10 features), or Combined Dataset (10 features)."),
        ("6. Download Template", "Click Download Excel Template or Download CSV Template for exact column headers and units."),
        ("7. Enter Sensor & Lab Readings", "Fill process tags plus required Bulk Density (BD) and Wettability values."),
        ("8. Manual or Batch Upload", "Use Manual Single Entry (or Load Real Historical Row) or drop an Excel/CSV batch file."),
        ("9. Run Moisture Prediction", "Click Predict Moisture (%) to compute moisture %, ±95% Confidence Interval (CI), OOB check, and Golden Batch status."),
        ("10. Live SCADA Soft Sensor", "Switch to the Live SCADA Soft Sensor tab inside Predict to estimate Moisture, BD, and Wettability between lab shifts (flagged Pending QA)."),
        ("11. Early Sensor Drift (EWMA)", "Open Drift AI to detect slow cyclone/heater/pump drift via rolling EWMA Z-scores and equipment hints."),
        ("12. Scan Sensor Anomalies", "Open Anomalies to scan datasets or uploads with IQR bounds and Isolation Forest."),
        ("13. Check Golden Batch", "Benchmark 20 operating windows and switch between Economic & Maximum Moisture (4.77%) profiles."),
        ("14. Export History Reports", "Open History to filter runs (10 rows/page) and download CSV or Excel logs."),
    ]

    android_steps = [
        "Open Chrome on your Android phone and navigate to the application URL.",
        "Use the sticky top pill navigation bar (scrollable row of tabs) to switch between Home, Predict, Anomalies, Golden, Models, Upload, History, and Guide.",
        "Tap Night or Light at top-right to switch theme cleanly for bright plant floors or dim control rooms.",
        "Open Predict to enter readings manually or upload an .xlsx/.csv sheet from phone storage.",
        "Tap Predict Moisture (%) to view gauge output, Golden Batch badges, and anomaly diagnostics.",
        "Tap Chrome Menu (⋮) → Install app / Add to Home screen for full-screen Android PWA access.",
    ]

    iphone_steps = [
        "Open Safari on your iPhone and enter the application URL shown above.",
        "Browse effortlessly using the sticky top pill menu (scroll left/right across the tabs at the top).",
        "Tap the Share icon (square with an upward arrow □↑) in Safari's toolbar.",
        "Scroll down the iOS Share menu, tap Add to Home Screen (＋), and confirm Add in the top-right corner.",
        "Launch Spray Dryer AI from your iPhone Home Screen, upload spreadsheets via Files/iCloud Drive, and export reports anytime.",
    ]

    glossary = [
        ("Predicted Moisture (%)", "Moisture percentage predicted by the selected ExtraTreesRegressor model."),
        ("95% CI Confidence Bound", "Per-prediction ±1.96×std interval across all 200 ExtraTrees trees plus 1st–99th training-percentile extrapolation warnings."),
        ("Live SCADA Soft Sensor", "Between-lab estimator predicting Moisture, Bulk Density, and Wettability from online process sensors only (pending QA verification)."),
        ("Early Sensor Drift (EWMA)", "Rolling Exponentially Weighted Moving Average Z-score (±2.2σ UCL/LCL) and trend slope alerting slow plant drift before hard alarms."),
        ("Actual Moisture (%)", "Confirmed laboratory moisture result (used only for error comparison, never as model input)."),
        ("Prediction Error", "Predicted Moisture minus Actual Moisture."),
        ("IQR Outliers", "Individual sensor readings outside [Q1 − 1.5×IQR, Q3 + 1.5×IQR]."),
        ("Isolation Forest Anomalies", "Unusual multi-sensor combinations isolated across process parameters."),
        ("Normal vs Anomalous", "Normal = no IQR/IsoForest flags. Anomalous = statistical warning for review, not confirmed machine failure."),
        ("Golden Batch Ranges", "20 historical operating windows with Green/Orange/Red/Grey indicators (advisory only)."),
        ("Economic Profile", "Nominal throughput/energy reference (Air Inlet 183°C, Expected Air Outlet 82.995°C)."),
        ("Maximum Moisture Profile", "Historical operating profile linked to 4.77% target moisture (Air Inlet 183.36°C, Air Outlet 81.33°C)."),
        ("MAE, RMSE, and R²", "MAE = mean absolute error; RMSE = root mean squared error; R² = variance explained."),
    ]

    troubleshooting = [
        ("File upload fails", "Confirm .xlsx, .xls, or .csv format and at least 1 data row."),
        ("Missing columns", "Download the exact Excel/CSV template for the chosen model."),
        ("Invalid/missing BD or Wettability", "Enter confirmed QA lab values; the system never fabricates lab inputs."),
        ("Model loading error", "Verify SPRAY_DRYER_MODEL_DIR or train a new model on Combined Dataset in Model Performance."),
        ("Initial cold startup", "The server pre-warms ExtraTrees evaluation and page caches in the background after startup."),
        ("Outdated screenshots cached", "Hard-refresh once (Ctrl+Shift+R) after deployment to refresh browser static assets."),
    ]

    faqs = [
        ("Why are BD and Wettability required?", "Models 1 & 2 expect both BD and Wettability in their trained feature vector (Model 3 requires BD). Use Live SCADA Soft Sensor between QA lab checks."),
        ("When should I use Live SCADA Soft Sensor vs certified models?", "Use certified Models 1–3 for official QA logging when lab BD & Wettability exist; use Live SCADA Soft Sensor only for real-time trend estimates pending lab tests."),
        ("How does Early Drift differ from Anomalies?", "Anomalies flags sudden single-row IQR spikes or Isolation Forest outliers; Early Drift tracks gradual sequential EWMA mean shifts over recent hours."),
        ("Is Actual Moisture (%) used as an input?", "No—never. It is only used for Actual vs Predicted error when available."),
        ("Does Golden Batch auto-adjust plant equipment?", "No. All recommendations are advisory benchmarks only."),
    ]

    return html.Div(
        className="d-flex flex-column gap-4",
        children=[
            hero_banner(
                "Operator Handbook · Theme-Synchronized Visual Guide",
                "Spray Dryer AI User Guide",
                "Visual instructions automatically adapt to match your current Light or Dark Mode theme, including dedicated iOS Safari & Android walkthrough diagrams.",
                "/static/illustrations/milk-powder-process.jpg",
            ),
            section_card(
                "Guide Navigator & Progress",
                html.Div(
                    className="d-flex flex-wrap align-items-center gap-2 mt-1",
                    children=[
                        html.Span(id="guide-live-url", children="Active URL: detecting..."),
                        status_badge("indigo" if not is_dark else "cyan", mode_badge_text),
                    ],
                ),
                html.Div(
                    children=[
                        dbc.Row(
                            className="g-2 align-items-center mb-3",
                            children=[
                                dbc.Col(md=6, children=dbc.Input(id="guide-search", placeholder="Search guide topics (e.g., Android, Safari, iOS, IQR, BD)...", size="sm")),
                                dbc.Col(
                                    md=6,
                                    className="d-flex flex-wrap gap-2 justify-content-md-end align-items-center",
                                    children=[
                                        html.Span(id="guide-progress-badge", className="sdp-badge sdp-badge-indigo", children="1/7 Sections Reviewed"),
                                        dbc.Checklist(
                                            id="guide-reviewed-checks",
                                            options=[{"label": s, "value": s} for s in ["A", "B", "C", "D", "E", "F", "G"]],
                                            value=["A"],
                                            inline=True,
                                            className="small",
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        dbc.Progress(id="guide-progress-bar", value=14, color="warning", style={"height": "8px", "borderRadius": "999px"}),
                    ]
                ),
                sys_tag="Checklist",
            ),
            dbc.Accordion(
                id="guide-accordion",
                always_open=True,
                active_item=["sec-A", "sec-B", "sec-D"],
                children=[
                    dbc.AccordionItem(
                        title="A. Getting Started — Overview & Capabilities",
                        item_id="sec-A",
                        children=[
                            dbc.Row(
                                className="g-3 mb-2",
                                children=[
                                    dbc.Col(md=4, children=html.Div([html.Div(html.Img(src="/static/illustrations/spray-dryer-tower.jpg", className="w-100 rounded-3", style={"height": "140px", "objectFit": "contain"}), className="sdp-media-frame mb-2"), html.H6("What the App Does", className="fw-bold"), html.P("Turns SDP1 telemetry and QA lab tests into Moisture (%) forecasts, anomaly alerts, and Golden Batch comparisons.", className="small text-muted")])),
                                    dbc.Col(md=4, children=html.Div([html.Div(html.Img(src="/static/illustrations/milk-powder-process.jpg", className="w-100 rounded-3", style={"height": "140px", "objectFit": "contain"}), className="sdp-media-frame mb-2"), html.H6("Moisture Prediction", className="fw-bold"), html.P("Uses 3 ExtraTreesRegressor models (200 trees) trained on historical SDP1 datasets.", className="small text-muted")])),
                                    dbc.Col(md=4, children=html.Div([html.Div(html.Img(src="/static/illustrations/industrial-sensors.jpg", className="w-100 rounded-3", style={"height": "140px", "objectFit": "contain"}), className="sdp-media-frame mb-2"), html.H6("Anomaly & Golden Batch", className="fw-bold"), html.P("IQR + Isolation Forest flag unusual readings; Golden Batch benchmarks 20 tags against Economic & 4.77% profiles.", className="small text-muted")])),
                                ],
                            ),
                        ],
                    ),
                    dbc.AccordionItem(
                        title=f"B. Computer / Web Browser ({'Dark' if is_dark else 'Light'} Mode Screenshots)",
                        item_id="sec-B",
                        children=[
                            dbc.Row([dbc.Col(md=4, children=html.Div(className="sdp-stat-tile p-3 mb-2 small h-100", children=[html.Strong(t), html.Div(d, className="text-muted mt-1")])) for t, d in web_steps], className="g-3 mb-4"),
                            dbc.Row(
                                className="g-3",
                                children=[
                                    dbc.Col(md=4, children=html.Div([html.Div("Dashboard Overview", className="small fw-bold mb-2"), html.Div(html.Img(src=f"/static/screenshots/{shot_dir}/dashboard.png?v=4", className="w-100 rounded-3"), className="sdp-media-frame")])),
                                    dbc.Col(md=4, children=html.Div([html.Div("Moisture Prediction", className="small fw-bold mb-2"), html.Div(html.Img(src=f"/static/screenshots/{shot_dir}/prediction.png?v=4", className="w-100 rounded-3"), className="sdp-media-frame")])),
                                    dbc.Col(md=4, children=html.Div([html.Div("Anomaly Detection", className="small fw-bold mb-2"), html.Div(html.Img(src=f"/static/screenshots/{shot_dir}/anomaly.png?v=4", className="w-100 rounded-3"), className="sdp-media-frame")])),
                                ],
                            ),
                        ],
                    ),
                    dbc.AccordionItem(
                        title=f"C. Android Mobile ({'Dark' if is_dark else 'Light'} Mode + PWA Install)",
                        item_id="sec-C",
                        children=[
                            dbc.Row(
                                className="g-4 align-items-center",
                                children=[
                                    dbc.Col(
                                        md=8,
                                        children=[
                                            html.Ol([html.Li(s, className="small mb-2") for s in android_steps]),
                                            html.Div("PWA Install: In Android Chrome, tap the ⋮ Menu → Install app / Add to Home screen to use Spray Dryer AI like a native Android app.", className="p-3 rounded-4 small sdp-notice-info fw-medium"),
                                        ],
                                    ),
                                    dbc.Col(
                                        md=4,
                                        children=html.Div(
                                            className="sdp-media-frame text-center",
                                            children=[
                                                html.Img(src=f"/static/screenshots/{shot_dir}/mobile.png?v=4", className="w-100 rounded-3", style={"maxHeight": "340px", "objectFit": "contain"}),
                                                html.Div(f"Live Android Mobile View ({'Dark' if is_dark else 'Light'} Mode)", className="small text-muted mt-2 fw-semibold"),
                                            ],
                                        ),
                                    ),
                                ],
                            )
                        ],
                    ),
                    dbc.AccordionItem(
                        title=f"D. iPhone / iOS Safari Guide ({'Dark' if is_dark else 'Light'} Mode Visual Walkthrough)",
                        item_id="sec-D",
                        children=[
                            html.Ol([html.Li(s, className="small mb-2") for s in iphone_steps], className="mb-4"),
                            dbc.Row(
                                className="g-4",
                                children=[
                                    dbc.Col(
                                        md=4,
                                        children=html.Div(
                                            className="sdp-stat-tile p-3 h-100 d-flex flex-column justify-content-between",
                                            children=[
                                                html.Div(
                                                    [
                                                        html.Span("Step 1 & 2 · Safari Share", className="sdp-eyebrow-pill mb-2"),
                                                        html.Div(
                                                            html.Img(src=ios_share_svg, className="w-100 rounded-3", style={"maxHeight": "300px", "objectFit": "contain"}),
                                                            className="sdp-media-frame mb-3",
                                                        ),
                                                        html.Div("Open URL in Safari & Tap Share (□↑)", className="fw-bold small mb-1"),
                                                        html.Div("Enter the app URL in iPhone Safari, then tap the center Share icon on the bottom Safari bar.", className="small text-muted"),
                                                    ]
                                                )
                                            ],
                                        ),
                                    ),
                                    dbc.Col(
                                        md=4,
                                        children=html.Div(
                                            className="sdp-stat-tile p-3 h-100 d-flex flex-column justify-content-between",
                                            children=[
                                                html.Div(
                                                    [
                                                        html.Span("Step 3 · Install App Icon", className="sdp-eyebrow-pill mb-2"),
                                                        html.Div(
                                                            html.Img(src="/static/illustrations/ios-add-homescreen.jpg", className="w-100 rounded-3", style={"maxHeight": "300px", "objectFit": "contain"}),
                                                            className="sdp-media-frame mb-3",
                                                        ),
                                                        html.Div("Tap Add to Home Screen (＋)", className="fw-bold small mb-1"),
                                                        html.Div("Scroll down the Share sheet, select Add to Home Screen, and tap Add to pin Spray Dryer AI to your iPhone.", className="small text-muted"),
                                                    ]
                                                )
                                            ],
                                        ),
                                    ),
                                    dbc.Col(
                                        md=4,
                                        children=html.Div(
                                            className="sdp-stat-tile p-3 h-100 d-flex flex-column justify-content-between",
                                            children=[
                                                html.Div(
                                                    [
                                                        html.Span(f"Step 4 & 5 · {'Dark' if is_dark else 'Light'} iOS View", className="sdp-eyebrow-pill mb-2"),
                                                        html.Div(
                                                            html.Img(src=f"/static/screenshots/{shot_dir}/mobile.png?v=4", className="w-100 rounded-3", style={"maxHeight": "300px", "objectFit": "contain"}),
                                                            className="sdp-media-frame mb-3",
                                                        ),
                                                        html.Div("Predict, Scan & Export Reports", className="fw-bold small mb-1"),
                                                        html.Div("Use the sticky top navigation pills, attach Excel/CSV files from iPhone Files/iCloud, and view interactive charts.", className="small text-muted"),
                                                    ]
                                                )
                                            ],
                                        ),
                                    ),
                                ],
                            ),
                        ],
                    ),
                    dbc.AccordionItem(
                        title="E. Understanding Results",
                        item_id="sec-E",
                        children=dbc.Row([dbc.Col(md=6, children=html.Div(className="sdp-stat-tile p-3 mb-2 small", children=[html.Strong(k, style={"color": "var(--accent-indigo)"}), html.Div(v, className="text-muted mt-1")])) for k, v in glossary], className="g-2"),
                    ),
                    dbc.AccordionItem(
                        title="F. Troubleshooting",
                        item_id="sec-F",
                        children=dbc.Row([dbc.Col(md=4, children=html.Div(className="sdp-stat-tile p-3 mb-2 small", children=[html.Strong(k, className="text-danger"), html.Div(v, className="text-muted mt-1")])) for k, v in troubleshooting], className="g-2"),
                    ),
                    dbc.AccordionItem(
                        title="G. Frequently Asked Questions",
                        item_id="sec-G",
                        children=[html.Div(className="sdp-stat-tile p-3 mb-2 small", children=[html.Strong(q), html.Div(a, className="text-muted mt-1")]) for q, a in faqs],
                    ),
                ],
            ),
            html.Div(id="guide-search-results"),
        ],
    )
