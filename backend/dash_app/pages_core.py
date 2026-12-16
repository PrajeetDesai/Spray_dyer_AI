"""Core Plotly Dash pages: Dashboard, Moisture Prediction, Anomaly Detection, Golden Batch."""

from __future__ import annotations

from typing import Any

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import dcc, html

from ..config import CANONICAL_PARAMETERS, DATASET_SPECS, MODEL_SPECS
from ..db import get_dashboard_summary
from ..golden_batch import AIR_INLET_MEDIAN, GOLDEN_PROFILES, SAFETY_DISCLAIMER, evaluate_golden_batch
from ..ml_service import extract_canonical_row, get_dataset_dropdown_options, list_all_datasets, load_dataset_dataframe, model_registry
from .components import (
    hero_banner,
    kpi_card,
    micro_metric_cell,
    moisture_arc_gauge,
    plotly_layout_theme,
    section_card,
    status_badge,
)
from ..drift_service import analyze_sensor_drift
from ..soft_sensor_service import PROCESS_PARAMS as SOFT_PROCESS_PARAMS, soft_sensor_registry


def _clean_scan_label(run_name: str | None) -> str:
    if not run_name:
        return "Baseline ready"
    if run_name.startswith("Dataset Scan (") and run_name.endswith(")"):
        run_name = run_name[len("Dataset Scan (") : -1]
    if len(run_name) > 22:
        return f"{run_name[:12]}…{run_name[-8:]}"
    return run_name


def render_dashboard(theme: str = "light") -> html.Div:
    dash_data = get_dashboard_summary()
    statuses = model_registry.get_models_status()
    default_model = next((m for m in statuses if m["id"] == "moisture_Dataset2"), statuses[0])

    latest_pred = dash_data.get("latest_prediction")
    latest_anom = dash_data.get("latest_anomaly_run")
    latest_golden = evaluate_golden_batch(latest_pred["input_features"], "economic") if latest_pred else None
    trend = dash_data.get("recent_trend", [])

    is_dark = theme == "dark"
    actual_col = "#E7D8C9" if is_dark else "#1C1917"
    actual_fill = "rgba(231, 216, 201, 0.09)" if is_dark else "rgba(28, 25, 23, 0.06)"
    normal_bar = "#D6C3B3" if is_dark else "#3F3530"
    warn_bar = "#F48C16" if is_dark else "#D97706"
    anom_bar = "#EF4444" if is_dark else "#DC2626"
    indigo = "#F48C16" if is_dark else "#BC4A0F"
    cyan = "#FAAF33" if is_dark else "#DA670C"

    # Build fast dict-serialized Plotly charts (eliminates per-visit schema rebuilding cost)
    avp_traces: list[dict[str, Any]] = []
    if any(r.get("actual_moisture") is not None for r in trend):
        matched = [r for r in trend if r.get("actual_moisture") is not None][-40:]
        x_vals = [str(r.get("record_timestamp") or f"#{r['id']}")[:16] for r in matched]
        avp_traces.append(
            {
                "type": "scatter",
                "x": x_vals,
                "y": [r["actual_moisture"] for r in matched],
                "mode": "lines+markers",
                "name": "Actual Lab (%)",
                "line": {"color": actual_col, "width": 3, "shape": "spline", "smoothing": 0.65},
                "marker": {"size": 6, "color": actual_col},
                "fill": "tozeroy",
                "fillcolor": actual_fill,
            }
        )
        avp_traces.append(
            {
                "type": "scatter",
                "x": x_vals,
                "y": [r["predicted_moisture"] for r in matched],
                "mode": "lines+markers",
                "name": "Predicted (%)",
                "line": {"color": indigo, "width": 3, "shape": "spline", "smoothing": 0.65},
                "marker": {"size": 6, "color": indigo},
            }
        )
    else:
        perf = model_registry.evaluate_all_models_on_sources()
        ev2 = next((e for e in perf["evaluations"] if e["model_id"] == "moisture_Dataset2" and e.get("available")), None)
        if ev2:
            series = ev2["sample_series"]
            avp_traces.append(
                {
                    "type": "scatter",
                    "x": [s["index"] for s in series],
                    "y": [s["actual"] for s in series],
                    "mode": "lines",
                    "name": "Actual Lab (%)",
                    "line": {"color": actual_col, "width": 2.6, "shape": "spline"},
                    "fill": "tozeroy",
                    "fillcolor": actual_fill,
                }
            )
            avp_traces.append(
                {
                    "type": "scatter",
                    "x": [s["index"] for s in series],
                    "y": [s["predicted"] for s in series],
                    "mode": "lines",
                    "name": "Predicted (%)",
                    "line": {"color": indigo, "width": 2.6, "shape": "spline"},
                }
            )
    avp_layout = plotly_layout_theme(theme, 295)
    avp_layout["xaxis"] = {**avp_layout["xaxis"], "type": "category", "nticks": 6}
    avp_layout["yaxis"] = {**avp_layout["yaxis"], "title": {"text": "Moisture (%)"}}
    fig_avp = {"data": avp_traces, "layout": avp_layout}

    anom_traces = (
        [
            {
                "type": "bar",
                "x": ["Normal", "IQR Warn", "IsoForest"],
                "y": [latest_anom["normal_records"], latest_anom["iqr_anomalies"], latest_anom["iforest_anomalies"]],
                "marker": {"color": [normal_bar, warn_bar, anom_bar]},
                "width": 0.5,
            }
        ]
        if latest_anom
        else []
    )
    anom_layout = plotly_layout_theme(theme, 260)
    anom_layout["yaxis"] = {**anom_layout["yaxis"], "title": {"text": "Records"}}
    fig_anom = {"data": anom_traces, "layout": anom_layout}

    trend_traces = (
        [
            {
                "type": "scatter",
                "x": [str(r.get("record_timestamp") or f"#{r['id']}")[:16] for r in trend[-40:]],
                "y": [r["predicted_moisture"] for r in trend[-40:]],
                "mode": "lines+markers",
                "fill": "tozeroy",
                "name": "Predicted (%)",
                "line": {"color": cyan, "width": 2.8, "shape": "spline", "smoothing": 0.65},
                "marker": {"size": 5, "color": cyan},
                "fillcolor": "rgba(244, 140, 22, 0.15)" if is_dark else "rgba(218, 103, 12, 0.14)",
            }
        ]
        if trend
        else []
    )
    trend_layout = plotly_layout_theme(theme, 255)
    trend_layout["xaxis"] = {**trend_layout["xaxis"], "type": "category", "nticks": 5}
    trend_layout["yaxis"] = {**trend_layout["yaxis"], "title": {"text": "Moisture (%)"}}
    fig_trend = {"data": trend_traces, "layout": trend_layout}

    # Dataset Summary rows (Built-in + Uploaded)
    all_ds = list_all_datasets()
    uploaded_ds = [d for d in all_ds if d["is_uploaded"]]
    ds_rows = []
    for d in all_ds:
        if not d["is_uploaded"]:
            spec = DATASET_SPECS[d["dataset_id"]]
            try:
                _, meta = load_dataset_dataframe(d["dataset_id"])
                avail = True
                recs = meta["records"]
                cols = meta["columns"]
            except Exception:
                avail = False
                recs = spec["expected_records"]
                cols = spec["expected_columns"]
            mae_str = str(spec["historical_iqr_metrics"]["mae"])
            lbl = spec["name"]
            badge = status_badge("green" if avail else "red", "Ready" if avail else "Missing")
        else:
            recs = d["records"]
            cols = d["columns"]
            mae_str = "Lab" if d.get("has_actual_moisture") else "Blind"
            lbl = d["filename"] if len(d["filename"]) <= 22 else f"{d['filename'][:13]}…{d['filename'][-7:]}"
            badge = status_badge("cyan", "Uploaded")

        ds_rows.append(
            html.Tr(
                [
                    html.Td(lbl, style={"fontWeight": 600}),
                    html.Td(f"{recs:,}", className="sdp-mono", style={"textAlign": "right"}),
                    html.Td(str(cols), className="sdp-mono", style={"textAlign": "right"}),
                    html.Td(mae_str, className="sdp-mono", style={"textAlign": "right"}),
                    html.Td(badge, style={"textAlign": "right"}),
                ]
            )
        )

    drift_preview = analyze_sensor_drift("dataset2", "combined", window_size=40, ewma_lambda=0.22)["summary"]

    golden_status = latest_golden["overall_status"] if latest_golden else "Not Evaluated"
    golden_accent = (
        "green"
        if golden_status == "Within Golden Window"
        else "orange"
        if golden_status == "Near Boundary"
        else "red"
        if golden_status == "Outside Golden Window"
        else "grey"
    )
    latest_val = latest_pred["predicted_moisture"] if latest_pred else None
    fig_gauge = moisture_arc_gauge(latest_val, theme)
    golden_summary = (
        f"{latest_golden['counts']['green']}G · {latest_golden['counts']['orange']}O · {latest_golden['counts']['red']}R"
        if latest_golden
        else "20 operating windows"
    )

    return html.Div(
        className="d-flex flex-column gap-4",
        children=[
            # OPTION 4 + OPTION 2 TOP WORKBENCH TELEMETRY STRIP (SCANNABLE PRECISION)
            html.Div(
                className="sdp-bench-strip sdp-stagger-1",
                children=[
                    micro_metric_cell(
                        "Latest Prediction",
                        f"{latest_val:.2f}%" if latest_val is not None else "—",
                        f"Golden: {golden_status}",
                        "indigo",
                        "bi-droplet-fill",
                    ),
                    micro_metric_cell(
                        "Anomaly Screen",
                        f"{latest_anom['anomaly_percentage']}%" if latest_anom else "Ready",
                        f"{latest_anom['anomalous_records']} flagged · IQR + IsoForest" if latest_anom else "Baseline active",
                        "orange" if latest_anom and latest_anom["anomalous_records"] > 0 else "green",
                        "bi-shield-check",
                    ),
                    micro_metric_cell(
                        "Early Drift SPC",
                        f"{drift_preview['critical_count']} Critical",
                        f"{drift_preview['early_warning_count']} early warn · {drift_preview['stable_count']} stable",
                        "red" if drift_preview["critical_count"] > 0 else "orange" if drift_preview["early_warning_count"] > 0 else "green",
                        "bi-soundwave",
                    ),
                    micro_metric_cell(
                        "Studio Datasets",
                        f"{len(all_ds)} Loaded",
                        f"{len(uploaded_ds)} uploaded · 3 historical · Press Ctrl+K",
                        "cyan",
                        "bi-database-check",
                    ),
                ],
            ),
            # ROW 1: Panoramic Moisture Showcase + Cloud Overview Grid
            dbc.Row(
                className="g-4 align-items-stretch sdp-stagger-1",
                children=[
                    dbc.Col(
                        xl=7,
                        children=html.Div(
                            className="sdp-aurora-hero h-100 d-flex flex-column justify-content-between",
                            children=[
                                html.Div(
                                    className="d-flex flex-wrap justify-content-between align-items-center gap-2",
                                    children=[
                                        html.Span(
                                            [
                                                html.Span(className="sdp-pulse-dot me-2", style={"background": "#FDE68A"}),
                                                "Live Spray Dryer SDP1 Telemetry",
                                            ],
                                            className="px-3 py-1 rounded-pill d-inline-flex align-items-center",
                                            style={"fontSize": "11.5px", "fontWeight": 600, "background": "rgba(255,255,255,0.18)"},
                                        ),
                                        html.Span(
                                            f"Golden Batch: {golden_status}",
                                            className="px-3 py-1 rounded-pill",
                                            style={"fontSize": "11.5px", "fontWeight": 700, "background": "rgba(255,255,255,0.22)", "color": "#FFFFFF"},
                                        ),
                                    ],
                                ),
                                dbc.Row(
                                    className="align-items-center g-3 my-2",
                                    children=[
                                        dbc.Col(
                                            sm=6,
                                            children=[
                                                html.Div("LATEST MOISTURE PREDICTION", style={"fontSize": "11px", "fontWeight": 700, "letterSpacing": "0.08em", "opacity": 0.85}),
                                                html.Div(
                                                    f"{latest_val:.2f}%" if latest_val is not None else "—",
                                                    className="sdp-display mt-1",
                                                    style={"fontSize": "52px", "fontWeight": 800, "lineHeight": 1.0},
                                                ),
                                                html.Div(
                                                    f"Lab Actual: {latest_pred['actual_moisture']:.2f}%  ·  Error {latest_pred['prediction_error']:+.3f}%"
                                                    if latest_pred and latest_pred.get("actual_moisture") is not None and latest_pred.get("prediction_error") is not None
                                                    else "Run inference to log live moisture",
                                                    className="mt-2",
                                                    style={"fontSize": "12.5px", "opacity": 0.94, "fontWeight": 500},
                                                ),
                                                html.Div(
                                                    f"Engine: {default_model['name']} · {default_model['feature_count']} tags",
                                                    className="mt-1",
                                                    style={"fontSize": "11.5px", "opacity": 0.8},
                                                ),
                                            ],
                                        ),
                                        dbc.Col(
                                            sm=6,
                                            children=dcc.Graph(figure=fig_gauge, config={"displayModeBar": False}),
                                        ),
                                    ],
                                ),
                                html.Div(
                                    className="d-flex flex-wrap gap-2 pt-2",
                                    children=[
                                        dbc.Button(
                                            [html.I(className="bi bi-stars me-2"), "Predict Moisture"],
                                            id={"type": "nav-jump", "page": "predict"},
                                            size="sm",
                                            className="rounded-pill px-3 py-2 fw-bold border-0",
                                            style={"background": "#FFFFFF", "color": "#8C2D0F", "boxShadow": "0 8px 20px rgba(0,0,0,0.18)"},
                                        ),
                                        dbc.Button(
                                            [html.I(className="bi bi-cloud-arrow-up me-2"), "Upload Batch"],
                                            id={"type": "nav-jump", "page": "upload"},
                                            size="sm",
                                            className="rounded-pill px-3 py-2 fw-semibold",
                                            style={"background": "rgba(255,255,255,0.18)", "borderColor": "rgba(255,255,255,0.34)", "color": "#FFFFFF"},
                                        ),
                                        dbc.Button(
                                            [html.I(className="bi bi-shield-exclamation me-2"), "Scan Anomalies"],
                                            id={"type": "nav-jump", "page": "anomaly"},
                                            size="sm",
                                            className="rounded-pill px-3 py-2 fw-semibold",
                                            style={"background": "rgba(255,255,255,0.18)", "borderColor": "rgba(255,255,255,0.34)", "color": "#FFFFFF"},
                                        ),
                                        dbc.Button(
                                            [html.I(className="bi bi-soundwave me-2"), "Early Drift"],
                                            id={"type": "nav-jump", "page": "drift"},
                                            size="sm",
                                            className="rounded-pill px-3 py-2 fw-semibold",
                                            style={"background": "rgba(255,255,255,0.18)", "borderColor": "rgba(255,255,255,0.34)", "color": "#FFFFFF"},
                                        ),
                                    ],
                                ),
                            ],
                        ),
                    ),
                    dbc.Col(
                        xl=5,
                        children=html.Div(
                            className="sdp-glass-card h-100 p-4 d-flex flex-column justify-content-between",
                            children=[
                                html.Div(
                                    className="d-flex justify-content-between align-items-center mb-3",
                                    children=[
                                        html.Span("Cloud Plant Overview", className="sdp-display", style={"fontSize": "16.5px", "fontWeight": 700}),
                                        status_badge(golden_accent, golden_summary),
                                    ],
                                ),
                                dbc.Row(
                                    className="g-3 flex-grow-1",
                                    children=[
                                        dbc.Col(width=6, children=micro_metric_cell("Logged Predictions", f"{dash_data['total_predictions']:,}", f"{dash_data['evaluated_count']} with lab check", "indigo", "bi-graph-up-arrow")),
                                        dbc.Col(width=6, children=micro_metric_cell("Flagged Anomalies", f"{latest_anom['anomalous_records']:,}" if latest_anom else "—", f"{latest_anom['anomaly_percentage']}% of scan" if latest_anom else "No scan yet", "orange" if latest_anom and latest_anom["anomalous_records"] > 0 else "green", "bi-shield-exclamation")),
                                        dbc.Col(width=6, children=micro_metric_cell("Normal Records", f"{latest_anom['normal_records']:,}" if latest_anom else "—", _clean_scan_label(latest_anom["run_name"]) if latest_anom else "Baseline", "green", "bi-check-circle-fill")),
                                        dbc.Col(width=6, children=micro_metric_cell("Active ML Asset", default_model["id"].replace("moisture_", ""), "200-Tree Ensemble", "blue", "bi-cpu-fill")),
                                    ],
                                ),
                            ],
                        ),
                    ),
                ],
            ),
            # ROW 2: Moisture Oscilloscope Wave + Anomaly Breakdown
            dbc.Row(
                className="g-4 sdp-stagger-2",
                children=[
                    dbc.Col(
                        xl=8,
                        children=section_card(
                            "Actual vs Predicted Moisture (%)",
                            "Smooth spline comparison of laboratory moisture vs ExtraTrees predictions",
                            dcc.Graph(figure=fig_avp, config={"displayModeBar": False}),
                            sys_tag="Moisture Accuracy Wave",
                        ),
                    ),
                    dbc.Col(
                        xl=4,
                        children=section_card(
                            "Anomaly Distribution",
                            latest_anom["run_name"] if latest_anom else "Run an IQR + Isolation Forest scan",
                            dcc.Graph(figure=fig_anom, config={"displayModeBar": False})
                            if latest_anom
                            else html.Div("No anomaly scan recorded yet. Open Anomaly Detection to scan.", className="text-muted small py-5 text-center"),
                            sys_tag="IQR & Isolation Forest",
                        ),
                    ),
                ],
            ),
            # ROW 3: SQLite Stream + Dataset Assets + Digital Twin Tower
            dbc.Row(
                className="g-4 align-items-stretch sdp-stagger-3",
                children=[
                    dbc.Col(
                        xl=5,
                        children=section_card(
                            "Prediction Stream",
                            "Recent logged predictions persisted in SQLite",
                            dcc.Graph(figure=fig_trend, config={"displayModeBar": False})
                            if trend
                            else html.Div("No logged predictions yet.", className="text-muted small py-5 text-center"),
                            sys_tag="SQLite Audit",
                        ),
                    ),
                    dbc.Col(
                        xl=4,
                        children=section_card(
                            "Verified Dataset & Golden Assets",
                            "Loaded historical sources & operating profiles",
                            html.Div(
                                [
                                    html.Div(
                                        className="p-3 rounded-4 mb-3 d-flex justify-content-between align-items-center gap-2",
                                        style={"border": "1px solid var(--border-subtle)", "background": "var(--card-bg-soft)"},
                                        children=[
                                            html.Div(
                                                [
                                                    html.Div("Economic & 4.77% Profiles", style={"fontSize": "12.5px", "fontWeight": 700}),
                                                    html.Div("20 Golden operating windows", style={"fontSize": "11.5px", "color": "var(--text-muted)"}),
                                                ]
                                            ),
                                            status_badge(golden_accent, golden_status),
                                        ],
                                    ),
                                    html.Div(
                                        className="table-responsive",
                                        style={"maxHeight": "260px", "overflowY": "auto"},
                                        children=html.Table(
                                            className="sdp-table sdp-table-compact",
                                            children=[
                                                html.Thead(html.Tr([html.Th("Dataset"), html.Th("Rows", style={"textAlign": "right"}), html.Th("Cols", style={"textAlign": "right"}), html.Th("MAE / Type", style={"textAlign": "right"}), html.Th("State", style={"textAlign": "right"})])),
                                                html.Tbody(ds_rows),
                                            ],
                                        ),
                                    ),
                                ]
                            ),
                            sys_tag="Plant Data",
                        ),
                    ),
                    dbc.Col(
                        xl=3,
                        children=html.Div(
                            className="sdp-glass-card h-100 p-4 d-flex flex-column justify-content-between",
                            children=[
                                html.Div(
                                    [
                                        html.Div("SDP1 Unit Schematic", className="sdp-eyebrow-pill mb-3"),
                                        html.Div(
                                            className="sdp-media-frame mb-3",
                                            children=html.Img(
                                                src="/static/illustrations/spray-dryer-tower.jpg",
                                                alt="SDP1 Spray Dryer Tower",
                                                style={"width": "100%", "height": "155px", "objectFit": "contain"},
                                            ),
                                        ),
                                        html.Div("SDP1 Milk Powder Dryer", className="sdp-display fw-bold", style={"fontSize": "15px"}),
                                        html.Div("Advisory control bounds & operator handbook.", style={"fontSize": "12px", "color": "var(--text-muted)", "marginTop": "4px"}),
                                    ]
                                ),
                                html.Div(
                                    className="d-flex gap-2 mt-3",
                                    children=[
                                        dbc.Button("Golden Batch", id={"type": "nav-jump", "page": "golden-batch"}, size="sm", className="sdp-btn-aurora flex-grow-1"),
                                        dbc.Button("Guide", id={"type": "nav-jump", "page": "guide"}, size="sm", color="secondary", outline=True, className="rounded-pill px-3 fw-semibold"),
                                    ],
                                ),
                            ],
                        ),
                    ),
                ],
            ),
        ],
    )


def _sensor_input_col(
    id_type: str,
    key: str,
    label: str,
    unit: str,
    tag: str,
    value: Any,
    is_lab: bool = False,
    placeholder: str = "Enter reading",
) -> dbc.Col:
    return dbc.Col(
        sm=6,
        lg=4,
        children=html.Div(
            className="p-3 rounded-4 h-100",
            style={
                "border": "1.5px solid rgba(217,119,6,0.52)" if is_lab else "1px solid var(--border-subtle)",
                "background": "var(--card-bg-strong)" if is_lab else "var(--card-bg-soft)",
            },
            children=[
                html.Div(
                    className="d-flex justify-content-between align-items-center mb-1",
                    children=[
                        html.Label(label, style={"fontSize": "12px", "fontWeight": 700, "margin": 0}),
                        html.Span(unit, className="sdp-badge sdp-badge-indigo", style={"fontSize": "10px", "padding": "2px 7px"}) if unit else None,
                    ],
                ),
                html.Div(tag, className="sdp-mono", style={"fontSize": "10.5px", "color": "var(--text-muted)", "marginBottom": "8px"}),
                dbc.Input(
                    id={"type": id_type, "key": key},
                    type="number",
                    step="any",
                    value=value,
                    placeholder=placeholder,
                    size="sm",
                ),
            ],
        ),
    )


def build_soft_sensor_inputs(values_by_key: dict[str, Any] | None = None) -> list[Any]:
    vals = values_by_key or {}
    return [
        _sensor_input_col(
            "soft-feat",
            meta["key"],
            meta["label"],
            meta["unit"],
            meta["tag"],
            vals.get(meta["key"]),
            is_lab=False,
            placeholder="Online SCADA tag",
        )
        for meta in SOFT_PROCESS_PARAMS
    ]


def build_feature_inputs(model_id: str, values_by_key: dict[str, Any] | None = None) -> list[Any]:
    spec = MODEL_SPECS[model_id]
    by_col = {}
    for p in CANONICAL_PARAMETERS:
        by_col[p["dataset1_col"]] = p
        by_col[p["dataset2_col"]] = p

    cols = []
    for feat in spec["features"]:
        meta = by_col.get(feat)
        key = meta["key"] if meta else feat
        label = meta["label"] if meta else feat
        unit = meta["unit"] if meta else ""
        tag = meta["tag"] if meta else feat
        is_lab = (meta["is_lab"] if meta else False) or feat in ("BD", "Wettability")
        val = (values_by_key or {}).get(key)
        cols.append(
            _sensor_input_col(
                "pred-feat",
                key,
                label,
                unit,
                tag,
                val,
                is_lab=is_lab,
                placeholder="Lab reading required" if is_lab else "Enter reading",
            )
        )
    return cols


def render_prediction_page() -> html.Div:
    statuses = model_registry.get_models_status()
    model_options = [{"label": f"{m['name']} ({m['feature_count']} inputs · {m['origin']})", "value": m["id"]} for m in statuses]
    spec_default = MODEL_SPECS["moisture_Dataset2"]
    init_lab_msg = f"Lab Dependency: {spec_default['filename']} requires BD and Wettability values. Missing lab measurements are never fabricated; Moisture (%) is never an input."

    return html.Div(
        className="d-flex flex-column gap-4",
        children=[
            hero_banner(
                "ExtraTreesRegressor Cloud Engine",
                "Moisture Prediction Workspace",
                "Choose any trained ExtraTreesRegressor asset, populate live sensor & laboratory inputs, and run instant single-point or Excel/CSV batch forecasting.",
                "/static/illustrations/industrial-sensors.jpg",
            ),
            dbc.Row(
                className="g-4 sdp-stagger-2",
                children=[
                    dbc.Col(
                        xl=4,
                        children=section_card(
                            "1. Model & Golden Profile",
                            "200 Trees · squared_error · random_state=42",
                            html.Div(
                                className="d-flex flex-column gap-3",
                                children=[
                                    dbc.RadioItems(
                                        id="pred-model-select",
                                        options=model_options,
                                        value="moisture_Dataset2",
                                        className="small",
                                    ),
                                    html.Div(
                                        id="pred-lab-warning",
                                        children=init_lab_msg,
                                        className="p-3 rounded-4 small sdp-notice-warn fw-medium",
                                    ),
                                    html.Div(
                                        className="d-flex flex-wrap gap-2",
                                        children=[
                                            html.A("Download Excel Template", id="pred-tpl-xlsx", href="/api/template?model_id=moisture_Dataset2&file_format=xlsx", className="btn btn-sm btn-outline-primary rounded-pill px-3"),
                                            html.A("Download CSV Template", id="pred-tpl-csv", href="/api/template?model_id=moisture_Dataset2&file_format=csv", className="btn btn-sm btn-outline-info rounded-pill px-3"),
                                        ],
                                    ),
                                    html.Hr(className="my-1"),
                                    html.Label("Golden Batch Profile Comparison", className="small fw-bold"),
                                    dbc.Select(
                                        id="pred-profile-select",
                                        options=[
                                            {"label": "Profile 1: Economic Profile", "value": "economic"},
                                            {"label": "Profile 2: Maximum Moisture Profile (4.77%)", "value": "max_moisture"},
                                        ],
                                        value="economic",
                                        size="sm",
                                    ),
                                ],
                            ),
                            sys_tag="Configuration",
                        ),
                    ),
                    dbc.Col(
                        xl=8,
                        children=section_card(
                            "2. Sensor Inputs & Execution",
                            "Load a real historical plant row or upload a structured spreadsheet",
                            html.Div(
                                className="d-flex flex-column gap-3",
                                children=[
                                    dbc.Tabs(
                                        id="pred-mode-tabs",
                                        active_tab="manual",
                                        children=[
                                            dbc.Tab(label="Manual Single Entry", tab_id="manual"),
                                            dbc.Tab(label="Excel / CSV Batch Upload", tab_id="batch"),
                                            dbc.Tab(label="Live SCADA Soft Sensor", tab_id="soft"),
                                        ],
                                    ),
                                    html.Div(
                                        id="pred-manual-pane",
                                        children=[
                                            html.Div(
                                                className="d-flex flex-wrap justify-content-between align-items-center gap-2 p-3 rounded-4 mb-3",
                                                style={"border": "1px solid var(--border-subtle)", "background": "var(--card-bg-soft)"},
                                                children=[
                                                    html.Div(id="pred-sample-meta", children="Select any built-in or uploaded dataset row to populate inputs.", className="small"),
                                                    html.Div(
                                                        className="d-flex flex-wrap align-items-center gap-2",
                                                        children=[
                                                            dbc.Select(
                                                                id="pred-sample-source",
                                                                options=[{"label": "Auto (Model Default)", "value": "auto"}] + get_dataset_dropdown_options(reference_mode=False),
                                                                value="auto",
                                                                size="sm",
                                                                style={"minWidth": "210px", "maxWidth": "270px"},
                                                            ),
                                                            dbc.Button("Load Real Historical Row", id="pred-load-sample-btn", size="sm", color="secondary", outline=True, className="rounded-pill px-3 fw-semibold"),
                                                        ],
                                                    ),
                                                ],
                                            ),
                                            dbc.Row(id="pred-inputs-grid", className="g-3", children=build_feature_inputs("moisture_Dataset2")),
                                            dbc.Row(
                                                className="g-3 mt-2 align-items-end",
                                                children=[
                                                    dbc.Col(
                                                        sm=6,
                                                        children=[
                                                            html.Label("Actual Lab Moisture (%) — Optional Comparison Only", className="small fw-semibold"),
                                                            dbc.Input(id="pred-actual-moisture", type="number", step="any", placeholder="Optional actual % (never sent to model)", size="sm"),
                                                        ],
                                                    ),
                                                    dbc.Col(
                                                        sm=6,
                                                        className="d-flex justify-content-sm-end",
                                                        children=dbc.Button("Predict Moisture (%)", id="pred-submit-single", className="sdp-btn-aurora px-4 py-2"),
                                                    ),
                                                ],
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        id="pred-batch-pane",
                                        style={"display": "none"},
                                        children=[
                                            dcc.Upload(
                                                id="pred-batch-upload",
                                                className="sdp-upload-box",
                                                children=html.Div(
                                                    [
                                                        html.I(className="bi bi-cloud-arrow-up fs-2 text-primary"),
                                                        html.Div("Drag & Drop or Click to Select .xlsx, .xls, or .csv", className="fw-bold mt-2"),
                                                        html.Div("Runs batch prediction, Golden Batch & IQR/Isolation Forest", className="small text-muted"),
                                                    ]
                                                ),
                                                multiple=False,
                                            ),
                                            html.Div(id="pred-batch-file-label", className="small mt-2"),
                                        ],
                                    ),
                                    html.Div(
                                        id="pred-soft-pane",
                                        style={"display": "none"},
                                        children=[
                                            html.Div(
                                                className="p-3 rounded-4 mb-3 small sdp-notice-info",
                                                children=(
                                                    f"Between-Lab SCADA Soft Sensor: Uses only continuous online plant tags "
                                                    f"(Moisture R²={soft_sensor_registry.get_status()['targets']['moisture']['metrics']['r2']}, "
                                                    f"MAE ±{soft_sensor_registry.get_status()['targets']['moisture']['metrics']['mae']}%; "
                                                    f"BD R²={soft_sensor_registry.get_status()['targets']['bd']['metrics']['r2']}; "
                                                    f"Wettability R²={soft_sensor_registry.get_status()['targets']['wettability']['metrics']['r2']}). "
                                                    "Estimates are flagged Pending QA Lab Verification and never alter certified QA predictions."
                                                ),
                                            ),
                                            html.Div(
                                                className="d-flex flex-wrap justify-content-between align-items-center gap-2 p-3 rounded-4 mb-3",
                                                style={"border": "1px solid var(--border-subtle)", "background": "var(--card-bg-soft)"},
                                                children=[
                                                    html.Div(id="soft-sample-meta", children="Populate from a real plant snapshot or type online SCADA tags (minimum 6 sensors).", className="small"),
                                                    dbc.Button("Load Sample SCADA Sensors", id="soft-load-sample-btn", size="sm", color="secondary", outline=True, className="rounded-pill px-3 fw-semibold"),
                                                ],
                                            ),
                                            dbc.Row(id="soft-inputs-grid", className="g-3", children=build_soft_sensor_inputs()),
                                            dbc.Row(
                                                className="g-3 mt-3 align-items-center",
                                                children=[
                                                    dbc.Col(
                                                        sm=7,
                                                        children=html.Div(
                                                            "Missing continuous tags are median-imputed; laboratory BD & Wettability remain untouched.",
                                                            className="small text-muted",
                                                        ),
                                                    ),
                                                    dbc.Col(
                                                        sm=5,
                                                        className="d-flex justify-content-sm-end",
                                                        children=dbc.Button("Estimate Without Lab Inputs", id="soft-submit-btn", className="sdp-btn-aurora px-4 py-2"),
                                                    ),
                                                ],
                                            ),
                                            dcc.Loading(html.Div(id="soft-result-area", className="mt-3")),
                                        ],
                                    ),
                                    dcc.Loading(html.Div(id="pred-result-area")),
                                ],
                            ),
                            sys_tag="Inference",
                        ),
                    ),
                ],
            ),
        ],
    )


def render_anomaly_page() -> html.Div:
    return html.Div(
        className="d-flex flex-column gap-4",
        children=[
            hero_banner(
                "IQR & Isolation Forest Diagnostics",
                "Sensor Anomaly Monitoring",
                "Detect single-sensor excursions with Interquartile Range bounds and isolate unusual multi-sensor combinations via Isolation Forest.",
                "/static/illustrations/industrial-sensors.jpg",
            ),
            section_card(
                "Scan Configuration",
                "Analyze historical datasets or drop an uploaded spreadsheet against baseline bounds",
                html.Div(
                    children=[
                        dbc.Row(
                            className="g-3 align-items-end",
                            children=[
                                dbc.Col(
                                    md=3,
                                    children=[
                                        html.Label("Source Dataset", className="small fw-semibold"),
                                        dbc.Select(
                                            id="anom-target-ds",
                                            options=get_dataset_dropdown_options(reference_mode=False),
                                            value="dataset2",
                                        ),
                                    ],
                                ),
                                dbc.Col(
                                    md=3,
                                    children=[
                                        html.Label("Reference Baseline", className="small fw-semibold"),
                                        dbc.Select(
                                            id="anom-ref-ds",
                                            options=get_dataset_dropdown_options(reference_mode=True),
                                            value="combined",
                                        ),
                                    ],
                                ),
                                dbc.Col(
                                    md=3,
                                    children=[
                                        html.Label("IsoForest Contamination", className="small fw-semibold"),
                                        dcc.Slider(id="anom-contamination", min=0.01, max=0.20, step=0.01, value=0.05, marks={0.01: "1%", 0.05: "5%", 0.1: "10%", 0.2: "20%"}),
                                    ],
                                ),
                                dbc.Col(
                                    md=3,
                                    className="d-flex justify-content-md-end",
                                    children=dbc.Button("Scan Selected Dataset", id="anom-scan-btn", className="sdp-btn-aurora w-100 py-2"),
                                ),
                            ],
                        ),
                        html.Hr(className="my-4"),
                        dcc.Upload(
                            id="anom-upload",
                            className="sdp-upload-box py-3",
                            children=html.Div("Or drag & drop an Excel/CSV file here to scan for anomalies", className="small fw-semibold"),
                        ),
                    ]
                ),
                sys_tag="Scanner",
            ),
            dcc.Loading(html.Div(id="anom-results-area")),
            dbc.Modal(
                id="anom-inspect-modal",
                size="lg",
                is_open=False,
                children=[
                    dbc.ModalHeader(dbc.ModalTitle(id="anom-modal-title")),
                    dbc.ModalBody(id="anom-modal-body"),
                ],
            ),
        ],
    )


def render_golden_batch_page(theme: str = "light") -> html.Div:
    dash_data = get_dashboard_summary()
    latest = dash_data.get("latest_prediction")
    if latest and latest.get("input_features"):
        init_feats = latest["input_features"]
        src_label = f"Latest Logged Prediction (#{latest['id']})"
    else:
        df, meta = load_dataset_dataframe("dataset2")
        raw = df.iloc[0].to_dict()
        init_feats = extract_canonical_row(raw)
        src_label = f"Real Historical Sample ({meta['name']} Row #1)"

    return html.Div(
        className="d-flex flex-column gap-4",
        children=[
            hero_banner(
                "Historical Operating Window Advisor",
                "Golden Batch Optimization",
                "Benchmark plant parameters against 20 documented Golden operating windows and the Economic vs. Maximum Moisture (4.77%) profiles.",
                "/static/illustrations/spray-dryer-tower.jpg",
            ),
            html.Div(
                className="p-3 rounded-4 small sdp-notice-warn fw-medium",
                children=SAFETY_DISCLAIMER,
            ),
            dbc.Row(
                className="g-4 sdp-stagger-2",
                children=[
                    dbc.Col(
                        md=6,
                        children=section_card(
                            GOLDEN_PROFILES["economic"]["name"],
                            GOLDEN_PROFILES["economic"]["subtitle"],
                            dbc.Button("Select Economic Profile", id="gb-select-economic", size="sm", className="sdp-btn-aurora px-3"),
                            sys_tag="Profile 01",
                        ),
                    ),
                    dbc.Col(
                        md=6,
                        children=section_card(
                            GOLDEN_PROFILES["max_moisture"]["name"],
                            GOLDEN_PROFILES["max_moisture"]["subtitle"],
                            html.Div(
                                className="d-flex flex-wrap justify-content-between align-items-center gap-2",
                                children=[
                                    status_badge("blue", "Target Moisture 4.77%"),
                                    dbc.Button("Select Max Moisture Profile", id="gb-select-max", size="sm", className="rounded-pill px-3 fw-semibold text-white border-0", style={"background": "linear-gradient(135deg, #B45309 0%, #D97706 100%)"}),
                                ],
                            ),
                            sys_tag="Profile 02",
                        ),
                    ),
                ],
            ),
            html.Div(
                className="p-3 rounded-4 d-flex flex-wrap align-items-center gap-2",
                style={"background": "var(--card-bg)", "border": "1px solid var(--border-glass)", "boxShadow": "var(--shadow-card)"},
                children=[
                    dbc.Select(
                        id="gb-dataset-select",
                        options=get_dataset_dropdown_options(reference_mode=False),
                        value="dataset2",
                        size="sm",
                        style={"maxWidth": "280px"},
                    ),
                    dbc.Button("Load Selected Dataset Row", id="gb-sample-custom-btn", size="sm", color="primary", outline=True, className="rounded-pill px-3 fw-semibold"),
                    dbc.Button("Load Dataset 1 Sample", id="gb-sample-ds1", size="sm", color="secondary", outline=True, className="rounded-pill px-3"),
                    dbc.Button("Load Dataset 2 Sample", id="gb-sample-ds2", size="sm", color="secondary", outline=True, className="rounded-pill px-3"),
                    dbc.Button("Load Economic Targets", id="gb-target-econ", size="sm", color="primary", outline=True, className="rounded-pill px-3"),
                    dbc.Button("Load Max Moisture Targets", id="gb-target-max", size="sm", color="warning", outline=True, className="rounded-pill px-3"),
                ],
            ),
            dcc.Store(id="gb-active-state", data={"profile_id": "economic", "features": init_feats, "label": src_label}),
            html.Div(id="gb-eval-area", children=build_golden_eval_view(init_feats, "economic", src_label)),
        ],
    )


def build_golden_eval_view(features: dict[str, Any], profile_id: str, label: str) -> html.Div:
    ev = evaluate_golden_batch(features, profile_id)
    counts = ev["counts"]
    overall = ev["overall_status"]
    overall_badge = "green" if overall == "Within Golden Window" else "orange" if overall == "Near Boundary" else "red"

    window_rows = []
    for w in ev["window_results"]:
        actual = w["actual"]
        span = max(w["max"] - w["min"], 1e-6)
        pct = 50.0 if actual is None else min(max(((actual - w["min"]) / span) * 100.0, 0.0), 100.0)
        dot_color = {"green": "#10B981", "orange": "#F59E0B", "red": "#F43F5E"}.get(w["status"], "#94A3B8")
        st_label = {"green": "In Range", "orange": "Near Limit", "red": "Out of Range"}.get(w["status"], "Unavailable")
        window_rows.append(
            html.Tr(
                [
                    html.Td([html.Div(w["name"], className="fw-semibold"), html.Div(w["tag"], className="sdp-mono", style={"fontSize": "10.5px", "color": "var(--text-muted)"})]),
                    html.Td(str(w["min"]), className="sdp-mono", style={"textAlign": "right"}),
                    html.Td(
                        html.Div(
                            style={"position": "relative", "height": "8px", "borderRadius": "999px", "background": "rgba(148,163,184,0.24)", "minWidth": "120px"},
                            children=[
                                html.Div(style={"position": "absolute", "top": 0, "bottom": 0, "left": "10%", "right": "10%", "borderRadius": "999px", "background": "linear-gradient(90deg, rgba(188,74,15,0.28), rgba(244,140,22,0.34))"}),
                                html.Span(style={"position": "absolute", "top": "-3px", "left": f"{pct:.1f}%", "transform": "translateX(-50%)", "width": "14px", "height": "14px", "borderRadius": "50%", "background": dot_color, "border": "2px solid #fff"})
                                if actual is not None
                                else None,
                            ],
                        )
                    ),
                    html.Td(str(w["max"]), className="sdp-mono", style={"textAlign": "right"}),
                    html.Td(f"{actual} {w['unit']}" if actual is not None else "—", className="sdp-mono", style={"textAlign": "right", "fontWeight": 700}),
                    html.Td(status_badge(w["status"], st_label)),
                ]
            )
        )

    prof_rows = [
        html.Tr(
            [
                html.Td(c["label"], className="fw-semibold"),
                html.Td(str(c["target"]), className="sdp-mono", style={"textAlign": "right"}),
                html.Td(str(c["actual"]) if c["actual"] is not None else "—", className="sdp-mono", style={"textAlign": "right", "fontWeight": 700}),
                html.Td(f"{c['delta']:+}" if c["delta"] is not None else "—", className="sdp-mono", style={"textAlign": "right"}),
                html.Td(c["unit"], style={"textAlign": "right"}),
            ]
        )
        for c in ev["selected_profile"]["comparisons"]
    ]

    return html.Div(
        className="d-flex flex-column gap-4",
        children=[
            section_card(
                "Window Status & Operator Advisories",
                f"Active source: {label}",
                html.Div(
                    children=[
                        dbc.Row(
                            className="g-3 mb-3",
                            children=[
                                dbc.Col(xs=6, sm=4, md=2, children=html.Div([html.Div("Overall", className="small text-muted mb-1"), status_badge(overall_badge, overall)])),
                                dbc.Col(xs=6, sm=4, md=2, children=html.Div([html.Div("Green", className="small text-success fw-semibold"), html.H4(counts["green"], className="mb-0 fw-bold")])),
                                dbc.Col(xs=6, sm=4, md=2, children=html.Div([html.Div("Near Limit", className="small text-warning fw-semibold"), html.H4(counts["orange"], className="mb-0 fw-bold")])),
                                dbc.Col(xs=6, sm=4, md=2, children=html.Div([html.Div("Out of Range", className="small text-danger fw-semibold"), html.H4(counts["red"], className="mb-0 fw-bold")])),
                                dbc.Col(xs=6, sm=4, md=2, children=html.Div([html.Div("Unavailable", className="small text-muted fw-semibold"), html.H4(counts["grey"], className="mb-0 fw-bold")])),
                            ],
                        ),
                        html.Ul([html.Li(adv, className="small mb-1") for adv in ev["advisories"]], className="mb-0"),
                    ]
                ),
            ),
            section_card(
                f"{ev['selected_profile']['name']} — Target Comparison",
                ev["selected_profile"]["subtitle"],
                html.Div(
                    className="table-responsive",
                    children=html.Table(
                        className="sdp-table",
                        children=[
                            html.Thead(html.Tr([html.Th("Parameter"), html.Th("Target", style={"textAlign": "right"}), html.Th("Actual", style={"textAlign": "right"}), html.Th("Delta", style={"textAlign": "right"}), html.Th("Unit", style={"textAlign": "right"})])),
                            html.Tbody(prof_rows),
                        ],
                    ),
                ),
            ),
            section_card(
                "20 Golden Operating Windows",
                f"Air Inlet Temp ({AIR_INLET_MEDIAN['tag']}): documented median {AIR_INLET_MEDIAN['median']} °C (actual: {ev['air_inlet_info']['actual'] or '—'} °C)",
                html.Div(
                    className="table-responsive",
                    children=html.Table(
                        className="sdp-table",
                        children=[
                            html.Thead(html.Tr([html.Th("Parameter"), html.Th("Min", style={"textAlign": "right"}), html.Th("Position"), html.Th("Max", style={"textAlign": "right"}), html.Th("Actual", style={"textAlign": "right"}), html.Th("Status")])),
                            html.Tbody(window_rows),
                        ],
                    ),
                ),
            ),
        ],
    )


def build_drift_chart(drift_res: dict[str, Any], selected_key: str | None = None, theme: str = "light") -> tuple[dict[str, Any], str]:
    """Build an interactive EWMA control chart for a monitored spray-dryer sensor."""
    series_map = drift_res.get("series", {})
    sensors = drift_res.get("sensors", [])
    key = selected_key if selected_key in series_map else (sensors[0]["key"] if sensors else next(iter(series_map), None))
    if not key or key not in series_map:
        empty_fig = go.Figure()
        empty_fig.update_layout(**plotly_layout_theme(theme, 300))
        return empty_fig.to_plotly_json(), "No continuous sensor trace available."

    sdata = series_map[key]
    meta_row = next((s for s in sensors if s["key"] == key), None)
    status = meta_row["status"] if meta_row else "Stable"
    ewma_color = "#F43F5E" if status == "Critical Drift" else "#F59E0B" if status == "Early Warning" else ("#BC4A0F" if theme == "light" else "#F48C16")
    raw_color = "rgba(188,74,15,0.34)" if theme == "light" else "rgba(250,175,51,0.42)"

    x_vals = list(range(1, len(sdata["ewma"]) + 1))
    fig = go.Figure()

    gmin, gmax = sdata.get("golden_min"), sdata.get("golden_max")
    if gmin is not None and gmax is not None:
        fig.add_hrect(
            y0=gmin,
            y1=gmax,
            fillcolor="rgba(244,140,22,0.08)" if theme == "dark" else "rgba(188,74,15,0.07)",
            line_width=0,
            annotation_text="Golden Window",
            annotation_position="top left",
            annotation_font_size=10,
        )

    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=sdata["raw"],
            mode="lines+markers",
            name="Raw SCADA",
            line={"color": raw_color, "width": 1.3},
            marker={"size": 4, "color": raw_color},
            hovertext=sdata.get("timestamps"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=sdata["ewma"],
            mode="lines",
            name="EWMA Trend",
            line={"color": ewma_color, "width": 3},
            hovertext=sdata.get("timestamps"),
        )
    )
    fig.add_hline(y=sdata["ucl"], line_dash="dash", line_color="#F43F5E", annotation_text="UCL (+2.2σ)", annotation_position="top right", annotation_font_size=10)
    fig.add_hline(y=sdata["baseline_mean"], line_dash="dot", line_color="#64748B", annotation_text="Baseline", annotation_position="bottom left", annotation_font_size=10)
    fig.add_hline(y=sdata["lcl"], line_dash="dash", line_color="#F43F5E", annotation_text="LCL (-2.2σ)", annotation_position="bottom right", annotation_font_size=10)

    layout = plotly_layout_theme(theme, 320)
    layout["xaxis_title"] = "Recent Sequence Index"
    layout["yaxis_title"] = f"{sdata['label']} ({sdata['unit']})" if sdata.get("unit") else sdata["label"]
    fig.update_layout(**layout)

    hint = meta_row["diagnostic_hint"] if meta_row else "Inspect local control loop."
    return fig.to_plotly_json(), f"{sdata['label']} ({sdata['tag']}) — {status}: {hint}"


def build_drift_view(drift_res: dict[str, Any], theme: str = "light", selected_key: str | None = None) -> html.Div:
    """Render EWMA drift summary KPIs, control chart, and ranked diagnostics table."""
    summary = drift_res["summary"]
    sensors = drift_res["sensors"]
    chosen_key = selected_key if selected_key in drift_res.get("series", {}) else (sensors[0]["key"] if sensors else None)
    fig_json, hint_text = build_drift_chart(drift_res, chosen_key, theme)

    health = summary["overall_health"]
    alert_color = "danger" if summary["critical_count"] > 0 else "warning" if summary["early_warning_count"] > 0 else "success"
    select_opts = [{"label": f"[{s['status']}] {s['label']} ({s['tag']}) · Z={s['ewma_z']:+.2f}", "value": s["key"]} for s in sensors]

    table_rows = []
    for s in sensors:
        badge_kind = "red" if s["status"] == "Critical Drift" else "orange" if s["status"] == "Early Warning" else "green"
        golden_str = f"{s['golden_min']}–{s['golden_max']}" if s["golden_min"] is not None else "—"
        table_rows.append(
            html.Tr(
                [
                    html.Td([html.Div(s["label"], className="fw-semibold"), html.Div(s["tag"], className="sdp-mono", style={"fontSize": "10.5px", "color": "var(--text-muted)"})]),
                    html.Td(status_badge(badge_kind, s["status"])),
                    html.Td(f"{s['latest_raw']} → {s['latest_ewma']} {s['unit']}".strip(), className="sdp-mono", style={"textAlign": "right"}),
                    html.Td(f"{s['ewma_z']:+.2f}σ", className="sdp-mono fw-bold", style={"textAlign": "right"}),
                    html.Td(f"{s['slope_per_10']:+.3f} ({s['trend_direction']})", className="sdp-mono", style={"textAlign": "right"}),
                    html.Td(golden_str, className="sdp-mono", style={"textAlign": "right"}),
                    html.Td(s["diagnostic_hint"], className="small", style={"minWidth": "220px"}),
                ]
            )
        )

    return html.Div(
        className="d-flex flex-column gap-4",
        children=[
            dbc.Alert(
                f"{health} · Scanned last {drift_res['window_size']} readings of {drift_res['source']} against {drift_res['reference']} (EWMA λ={drift_res['ewma_lambda']}). Advisory only—verify field instruments before adjustment.",
                color=alert_color,
                className="small mb-0 rounded-4 fw-medium",
            ),
            dbc.Row(
                className="g-3",
                children=[
                    dbc.Col(sm=6, lg=3, children=kpi_card("Monitored Sensors", str(summary["monitored_sensors"]), "Continuous SCADA tags", "bi-cpu", "indigo")),
                    dbc.Col(sm=6, lg=3, children=kpi_card("Critical Drift", str(summary["critical_count"]), "|EWMA Z| ≥ 2.2 or Golden breach", "bi-exclamation-octagon", "red")),
                    dbc.Col(sm=6, lg=3, children=kpi_card("Early Warning", str(summary["early_warning_count"]), "|EWMA Z| ≥ 1.25 or slope trend", "bi-activity", "orange")),
                    dbc.Col(sm=6, lg=3, children=kpi_card("Process Stable", str(summary["stable_count"]), "Within EWMA control band", "bi-check-circle", "green")),
                ],
            ),
            section_card(
                "EWMA Control Trajectory & Golden Operating Band",
                "Inspect rolling weighted mean relative to UCL/LCL (±2.2σ) and Golden Batch limits",
                html.Div(
                    className="d-flex flex-column gap-3",
                    children=[
                        dbc.Row(
                            className="g-3 align-items-center",
                            children=[
                                dbc.Col(
                                    md=5,
                                    children=[
                                        html.Label("Select Monitored Sensor Trace", className="small fw-semibold mb-1"),
                                        dbc.Select(id="drift-sensor-select", options=select_opts, value=chosen_key, size="sm"),
                                    ],
                                ),
                                dbc.Col(
                                    md=7,
                                    children=html.Div(
                                        id="drift-sensor-hint",
                                        children=hint_text,
                                        className="p-3 rounded-4 small fw-medium",
                                        style={"background": "var(--card-bg-soft)", "border": "1px solid var(--border-subtle)"},
                                    ),
                                ),
                            ],
                        ),
                        dcc.Graph(id="drift-ewma-graph", figure=fig_json, config={"displayModeBar": False}),
                    ],
                ),
                sys_tag="EWMA SPC",
            ),
            section_card(
                "Ranked Sensor Drift Diagnostics & SDP1 Maintenance Hints",
                "Ordered from highest drift urgency to steady sensors",
                html.Div(
                    className="table-responsive",
                    children=html.Table(
                        className="sdp-table",
                        children=[
                            html.Thead(
                                html.Tr(
                                    [
                                        html.Th("Sensor Parameter"),
                                        html.Th("Drift State"),
                                        html.Th("Raw → EWMA", style={"textAlign": "right"}),
                                        html.Th("EWMA Z", style={"textAlign": "right"}),
                                        html.Th("Slope / 10 pts", style={"textAlign": "right"}),
                                        html.Th("Golden Window", style={"textAlign": "right"}),
                                        html.Th("Suggested Equipment Check"),
                                    ]
                                )
                            ),
                            html.Tbody(table_rows),
                        ],
                    ),
                ),
                sys_tag="Preventive",
            ),
        ],
    )


def render_drift_page(theme: str = "light") -> html.Div:
    """Render Early Sensor Drift Warning workspace with EWMA SPC configuration and results."""
    initial_res = analyze_sensor_drift("dataset2", "combined", window_size=40, ewma_lambda=0.22)
    return html.Div(
        className="d-flex flex-column gap-4",
        children=[
            dcc.Store(id="drift-res-store", data=initial_res),
            hero_banner(
                "EWMA Statistical Process Control · SDP1 Preventive Diagnostics",
                "Early Sensor Drift Warning",
                "Detect slow cyclone vacuum fouling, heater decay, or pump drift hours before hard alarms fire or moisture specs fail.",
                "/static/illustrations/industrial-sensors.jpg",
            ),
            section_card(
                "Drift Monitor Configuration",
                "Configure rolling horizon and EWMA smoothing factor (λ), or upload recent SCADA logs",
                html.Div(
                    children=[
                        dbc.Row(
                            className="g-3 align-items-end",
                            children=[
                                dbc.Col(
                                    md=3,
                                    children=[
                                        html.Label("Target Sequence", className="small fw-semibold"),
                                        dbc.Select(
                                            id="drift-target-ds",
                                            options=get_dataset_dropdown_options(reference_mode=False),
                                            value="dataset2",
                                        ),
                                    ],
                                ),
                                dbc.Col(
                                    md=3,
                                    children=[
                                        html.Label("Reference Baseline", className="small fw-semibold"),
                                        dbc.Select(
                                            id="drift-ref-ds",
                                            options=get_dataset_dropdown_options(reference_mode=True),
                                            value="combined",
                                        ),
                                    ],
                                ),
                                dbc.Col(
                                    md=2,
                                    children=[
                                        html.Label("Rolling Window (pts)", className="small fw-semibold"),
                                        dcc.Slider(id="drift-window-slider", min=20, max=120, step=10, value=40, marks={20: "20", 40: "40", 80: "80", 120: "120"}),
                                    ],
                                ),
                                dbc.Col(
                                    md=2,
                                    children=[
                                        html.Label("EWMA λ", className="small fw-semibold"),
                                        dcc.Slider(id="drift-lambda-slider", min=0.10, max=0.40, step=0.02, value=0.22, marks={0.1: "0.10", 0.22: "0.22", 0.4: "0.40"}),
                                    ],
                                ),
                                dbc.Col(
                                    md=2,
                                    className="d-flex justify-content-md-end",
                                    children=dbc.Button("Run Drift Scan", id="drift-scan-btn", className="sdp-btn-aurora w-100 py-2"),
                                ),
                            ],
                        ),
                        html.Hr(className="my-4"),
                        dcc.Upload(
                            id="drift-upload",
                            className="sdp-upload-box py-3",
                            children=html.Div("Or drag & drop an Excel/CSV shift log here for Early Drift SPC analysis", className="small fw-semibold"),
                        ),
                    ]
                ),
                sys_tag="Monitor",
            ),
            dcc.Loading(html.Div(id="drift-results-area", children=build_drift_view(initial_res, theme))),
        ],
    )


def build_live_inspector_content() -> list[Any]:
    """Build real-time telemetry pulse cards for the collapsible right inspector drawer."""
    dash_data = get_dashboard_summary()
    latest_pred = dash_data.get("latest_prediction")
    latest_anom = dash_data.get("latest_anomaly_run")
    all_ds = list_all_datasets()
    uploaded = [d for d in all_ds if d["is_uploaded"]]

    drift = analyze_sensor_drift("dataset2", "combined", window_size=40, ewma_lambda=0.22)
    d_sum = drift["summary"]
    top_alerts = [s for s in drift["sensors"] if s["status"] != "Stable"][:3]

    pred_val = f"{latest_pred['predicted_moisture']:.3f}%" if latest_pred else "No run yet"
    pred_sub = (
        f"{latest_pred['model_id'].replace('moisture_', '')} · {latest_pred.get('golden_status') or 'Evaluated'}"
        if latest_pred
        else "Run Moisture Prediction"
    )
    anom_val = f"{latest_anom['anomaly_percentage']}% flagged" if latest_anom else "No scan yet"
    anom_sub = (
        f"{latest_anom['anomalous_records']:,} of {latest_anom['total_records']:,} records"
        if latest_anom
        else "Open Anomalies to scan"
    )

    alert_nodes = [
        html.Div(
            className="p-2 rounded-3 mb-2",
            style={"background": "var(--card-bg-soft)", "border": "1px solid var(--border-subtle)"},
            children=[
                html.Div(
                    className="d-flex justify-content-between align-items-center gap-2",
                    children=[
                        html.Span(s["label"], className="fw-semibold", style={"fontSize": "12px"}),
                        status_badge("red" if s["status"] == "Critical Drift" else "orange", f"Z={s['ewma_z']:+.1f}"),
                    ],
                ),
                html.Div(s["diagnostic_hint"], style={"fontSize": "11px", "color": "var(--text-muted)", "marginTop": "4px"}),
            ],
        )
        for s in top_alerts
    ] or [html.Div("All 21 continuous SCADA tags sit inside EWMA bounds.", className="small text-muted")]

    return [
        micro_metric_cell("Latest Moisture", pred_val, pred_sub, "indigo", "bi-droplet-fill"),
        micro_metric_cell(
            "Latest Anomaly Scan",
            anom_val,
            anom_sub,
            "orange" if latest_anom and latest_anom["anomalous_records"] > 0 else "green",
            "bi-shield-exclamation",
        ),
        html.Div(
            className="p-3 rounded-4",
            style={"border": "1px solid var(--border-subtle)", "background": "var(--card-bg-soft)"},
            children=[
                html.Div(
                    className="d-flex justify-content-between align-items-center mb-2",
                    children=[
                        html.Span("Top EWMA Drift Signals", className="fw-bold", style={"fontSize": "12.5px"}),
                        status_badge("red" if d_sum["critical_count"] > 0 else "green", f"{d_sum['critical_count']} Crit · {d_sum['early_warning_count']} Warn"),
                    ],
                ),
                *alert_nodes,
            ],
        ),
        html.Div(
            className="p-3 rounded-4",
            style={"border": "1px solid var(--border-subtle)", "background": "var(--card-bg-soft)"},
            children=[
                html.Div("Registered Datasets", className="fw-bold mb-2", style={"fontSize": "12.5px"}),
                html.Div(f"{len(uploaded)} uploaded · 3 historical sources ready across studio.", style={"fontSize": "11.5px", "color": "var(--text-muted)"}),
                html.Div(
                    className="d-flex flex-wrap gap-1 mt-2",
                    children=[
                        status_badge("cyan" if d["is_uploaded"] else "indigo", d["filename"][:20] + ("…" if len(d["filename"]) > 20 else ""))
                        for d in all_ds[:5]
                    ],
                ),
            ],
        ),
        html.Div(
            className="d-flex flex-column gap-2 mt-1",
            children=[
                dbc.Button([html.I(className="bi bi-stars me-2"), "Open Predict Workspace"], id={"type": "cmd-jump", "page": "predict", "idx": "insp-pred"}, size="sm", className="sdp-btn-aurora w-100"),
                dbc.Button([html.I(className="bi bi-soundwave me-2"), "Inspect Early Drift"], id={"type": "cmd-jump", "page": "drift", "idx": "insp-drift"}, size="sm", color="secondary", outline=True, className="rounded-pill w-100 fw-semibold"),
                dbc.Button([html.I(className="bi bi-clock-history me-2"), "View Prediction History"], id={"type": "cmd-jump", "page": "history", "idx": "insp-hist"}, size="sm", color="secondary", outline=True, className="rounded-pill w-100 fw-semibold"),
            ],
        ),
    ]
