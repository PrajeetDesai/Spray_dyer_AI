"""Pure Python Plotly Dash application — Sticky Wide Topbar, Multi-Pane Instant Navigation, Zero Auth."""

from __future__ import annotations

import base64
import threading
import uuid
from typing import Any

import dash
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Input, Output, State, ctx, dcc, html, no_update

from ..anomaly_service import invalidate_anomaly_cache, run_anomaly_detection
from ..config import CANONICAL_PARAMETERS, MODEL_SPECS, STATIC_DIR, TARGET_COLUMN
from ..db import list_prediction_history, save_anomaly_run, save_prediction_records
from ..drift_service import analyze_sensor_drift, invalidate_drift_cache
from ..golden_batch import GOLDEN_PROFILES, evaluate_golden_batch
from ..ml_service import (
    extract_actual_moisture,
    extract_canonical_row,
    extract_timestamp,
    get_dataset_dropdown_options,
    list_all_datasets,
    load_dataset_dataframe,
    model_registry,
    parse_uploaded_tabular_file,
    register_uploaded_dataset,
)
from ..soft_sensor_service import soft_sensor_registry
from .components import NAV_ITEMS, kpi_card, plotly_layout_theme, section_card, status_badge
from .pages_core import (
    build_drift_chart,
    build_drift_view,
    build_feature_inputs,
    build_golden_eval_view,
    build_live_inspector_content,
    build_soft_sensor_inputs,
    render_anomaly_page,
    render_dashboard,
    render_drift_page,
    render_golden_batch_page,
    render_prediction_page,
)
from .pages_extra import (
    build_history_table,
    build_registered_datasets_strip,
    render_data_upload_page,
    render_history_page,
    render_model_performance_page,
    render_user_guide_page,
)

PAGE_IDS = [item["id"] for item in NAV_ITEMS]

_PAGE_LOCK = threading.RLock()
_PAGE_CACHE: dict[tuple[str, str], Any] = {}


def invalidate_page_cache(pages: list[str] | None = None) -> None:
    """Drop cached rendered Dash components when underlying DB or model assets change."""
    with _PAGE_LOCK:
        if not pages:
            _PAGE_CACHE.clear()
        else:
            for k in [key for key in _PAGE_CACHE if key[0] in pages]:
                _PAGE_CACHE.pop(k, None)


def _sync_uploaded_dataset(filename: str, raw_bytes: bytes, exclude_page: str | None = None) -> tuple[dict[str, Any], list[str]]:
    """Persist an uploaded dataset and mark dependent UI pages stale so dropdowns refresh."""
    reg = register_uploaded_dataset(filename, raw_bytes, created_by="operator_session")
    invalidate_anomaly_cache(reg["dataset_id"])
    invalidate_drift_cache(reg["dataset_id"])
    stale = [p for p in PAGE_IDS if p not in ("guide", exclude_page)]
    invalidate_page_cache(stale)
    return reg, stale


def get_cached_page(page_id: str, theme: str = "light") -> Any:
    """Return cached Dash component tree for (page_id, theme) to guarantee instant tab switches."""
    t = "dark" if theme == "dark" else "light"
    key = (page_id, t)
    with _PAGE_LOCK:
        if key in _PAGE_CACHE:
            return _PAGE_CACHE[key]

    if page_id == "predict":
        rendered = render_prediction_page()
    elif page_id == "anomaly":
        rendered = render_anomaly_page()
    elif page_id == "drift":
        rendered = render_drift_page(t)
    elif page_id == "golden-batch":
        rendered = render_golden_batch_page(t)
    elif page_id == "performance":
        rendered = render_model_performance_page(t)
    elif page_id == "upload":
        rendered = render_data_upload_page()
    elif page_id == "history":
        rendered = render_history_page()
    elif page_id == "guide":
        rendered = render_user_guide_page(t)
    else:
        rendered = render_dashboard(t)

    with _PAGE_LOCK:
        _PAGE_CACHE[key] = rendered
    return rendered


def warm_dash_pages() -> None:
    """Pre-render all light/dark Dash pages in background startup thread."""
    for t in ("light", "dark"):
        for pid in PAGE_IDS:
            get_cached_page(pid, t)


def _build_anomaly_table_page(records: list[dict[str, Any]], offset: int = 0, limit: int = 10) -> html.Div:
    total = len(records)
    page_items = records[offset : offset + limit]
    anom_rows = [
        html.Tr(
            [
                html.Td(str(r["row_index"]), className="fw-bold sdp-mono"),
                html.Td(r["timestamp"], className="sdp-mono"),
                html.Td(status_badge("orange" if r["iqr_anomaly"] else "green", "Warning" if r["iqr_anomaly"] else "Normal")),
                html.Td(status_badge("red" if r["iforest_anomaly"] else "green", "Anomaly" if r["iforest_anomaly"] else "Normal")),
                html.Td(str(r["iforest_score"]), className="sdp-mono", style={"textAlign": "right"}),
                html.Td(", ".join(f"{fp['label']} ({fp['value']})" for fp in r["flagged_parameters"]) or "Multivariate combination"),
            ]
        )
        for r in page_items
    ]
    cur_page = (offset // limit) + 1 if total > 0 else 1
    total_pages = max((total + limit - 1) // limit, 1)
    return html.Div(
        [
            html.Div(
                className="table-responsive",
                children=html.Table(
                    className="sdp-table",
                    children=[
                        html.Thead(html.Tr([html.Th("Row"), html.Th("Timestamp"), html.Th("IQR"), html.Th("IsoForest"), html.Th("Score", style={"textAlign": "right"}), html.Th("Affected Parameters")])),
                        html.Tbody(anom_rows if anom_rows else [html.Tr([html.Td("No flagged anomalies.", colSpan=6, className="text-center py-3 text-muted")])]),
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
                            dbc.Button("Prev", id="anom-prev-btn", size="sm", color="secondary", outline=True, className="sdp-btn-pill-soft", disabled=offset == 0),
                            dbc.Button("Next", id="anom-next-btn", size="sm", color="secondary", outline=True, className="sdp-btn-pill-soft", disabled=(offset + limit) >= total),
                        ],
                    ),
                ],
            ),
        ]
    )


def create_dash_app() -> dash.Dash:
    css_file = STATIC_DIR / "dash_theme.css"
    css_ver = int(css_file.stat().st_mtime) if css_file.exists() else 1
    app = dash.Dash(
        __name__,
        requests_pathname_prefix="/",
        routes_pathname_prefix="/",
        external_stylesheets=[
            dbc.themes.BOOTSTRAP,
            "https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css",
            f"/static/dash_theme.css?v={css_ver}",
        ],
        suppress_callback_exceptions=True,
        title="Spray Dryer AI | SDP1 Analytics Studio",
    )

    app.index_string = """<!DOCTYPE html>
<html lang="en" data-theme="light">
  <head>
    {%metas%}
    <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
    <meta name="theme-color" content="#BC4A0F" />
    <meta name="apple-mobile-web-app-capable" content="yes" />
    <meta name="apple-mobile-web-app-title" content="Spray Dryer AI" />
    <title>{%title%}</title>
    <link rel="manifest" href="/manifest.webmanifest" />
    <link rel="icon" type="image/svg+xml" href="/static/icons/spray-dryer-logo.svg?v=4" />
    <link rel="apple-touch-icon" href="/static/icons/icon-192.png" />
    {%css%}
  </head>
  <body>
    {%app_entry%}
    <footer>
      {%config%}
      {%scripts%}
      {%renderer%}
      <script>
        if ('serviceWorker' in navigator) {
          window.addEventListener('load', function() {
            navigator.serviceWorker.register('/sw.js').catch(function(){});
          });
        }
        document.addEventListener('keydown', function(e) {
          if ((e.ctrlKey || e.metaKey) && e.key && e.key.toLowerCase() === 'k') {
            e.preventDefault();
            var btn = document.getElementById('cmd-open-btn');
            if (btn) btn.click();
          }
        });
      </script>
    </footer>
  </body>
</html>"""

    def serve_layout() -> html.Div:
        top_nav_pills = [
            html.Button(
                [
                    html.I(className=f"bi {item['icon']}"),
                    html.Span(item["short"]),
                ],
                id={"type": "nav-btn", "page": item["id"]},
                title=item["label"],
                className="sdp-pill-nav-btn active" if item["id"] == "dashboard" else "sdp-pill-nav-btn",
            )
            for item in NAV_ITEMS
        ]

        panes = [
            html.Div(
                id=f"pane-{pid}",
                className="sdp-pane-active" if pid == "dashboard" else "sdp-pane-hidden",
                children=get_cached_page("dashboard", "light") if pid == "dashboard" else None,
            )
            for pid in PAGE_IDS
        ]

        return html.Div(
            id="sdp-root",
            className="sdp-shell",
            children=[
                dcc.Store(id="store-page", data="dashboard"),
                dcc.Store(id="store-theme-cloud", storage_type="local", data="light"),
                dcc.Store(id="store-rendered-sig", data={"dashboard": "light:0"}),
                dcc.Store(id="store-stale-pages", data={"ver": 0, "stale": []}),
                dcc.Store(id="store-hydrate-req", data=None),
                dcc.Store(id="store-inspector-open", data=False),
                # GPU-composited Background Artwork & Scrim (Zero left sidebar)
                html.Div(className="sdp-bg-layer"),
                html.Div(className="sdp-bg-scrim"),
                # Fixed 3-Island Floating Split Header (Option 2 + Option 3 + Option 4)
                html.Header(
                    className="sdp-topnav-wrap",
                    children=html.Nav(
                        className="sdp-header-islands",
                        children=[
                            # Island 1: Unique Spray Dryer AI Logo + App Brand
                            html.Div(
                                className="sdp-island sdp-island-brand",
                                children=html.Div(
                                    className="sdp-brand-pill",
                                    children=[
                                        html.Img(
                                            src="/static/icons/spray-dryer-logo.svg?v=4",
                                            alt="Spray Dryer AI Logo",
                                            className="sdp-brand-logo",
                                        ),
                                        html.Div(
                                            children=[
                                                html.Div("Spray Dryer AI", className="sdp-display sdp-brand-title", style={"fontSize": "15.5px", "fontWeight": 800, "lineHeight": 1.1, "whiteSpace": "nowrap"}),
                                                html.Div("SDP1 Workbench", className="d-none d-xl-block", style={"fontSize": "11px", "color": "var(--text-muted)"}),
                                            ]
                                        ),
                                    ],
                                ),
                            ),
                            # Island 2: Center Segmented Crystal Navigation Rail
                            html.Div(
                                className="sdp-island sdp-island-nav",
                                children=html.Div(top_nav_pills, className="sdp-pill-rail"),
                            ),
                            # Island 3: Command Search (Ctrl+K), Live Ready, Inspector Drawer & Theme
                            html.Div(
                                className="sdp-island sdp-island-tools",
                                children=[
                                    html.Button(
                                        [
                                            html.I(className="bi bi-search"),
                                            html.Span("Search", className="d-none d-xl-inline"),
                                            html.Span("Ctrl K", className="sdp-kbd d-none d-xxl-inline"),
                                        ],
                                        id="cmd-open-btn",
                                        className="sdp-util-btn",
                                        title="Quick Command Palette (Ctrl+K)",
                                    ),
                                    html.Div(
                                        className="d-none d-xxl-inline-flex align-items-center gap-2 px-3 py-1 rounded-pill",
                                        style={"background": "rgba(188,74,15,0.12)", "border": "1px solid rgba(244,140,22,0.30)", "fontSize": "11.5px", "fontWeight": 700, "color": "var(--accent-indigo)"},
                                        children=[
                                            html.Span(className="sdp-pulse-dot", style={"background": "var(--accent-indigo)"}),
                                            html.Span("3/3 Ready"),
                                        ],
                                    ),
                                    html.Button(
                                        [html.I(className="bi bi-layout-sidebar-inset-reverse"), html.Span("Pulse", className="d-none d-lg-inline")],
                                        id="inspector-toggle-btn",
                                        className="sdp-util-btn",
                                        title="Toggle Live Telemetry Inspector",
                                    ),
                                    html.Button(
                                        id="theme-toggle-btn",
                                        className="sdp-util-btn",
                                        children="Night",
                                    ),
                                ],
                            ),
                        ],
                    ),
                ),
                # Collapsible Right-Side Live Telemetry Inspector Drawer (Option 4)
                html.Aside(
                    id="inspector-drawer",
                    className="sdp-inspector-drawer",
                    children=[
                        html.Div(
                            className="sdp-card-header",
                            children=[
                                html.Div(
                                    [
                                        html.Div("LIVE PULSE", className="sdp-eyebrow-pill mb-1"),
                                        html.Div("Telemetry Inspector", className="sdp-display fw-bold", style={"fontSize": "15px"}),
                                    ]
                                ),
                                html.Button(
                                    html.I(className="bi bi-x-lg"),
                                    id="inspector-close-btn",
                                    className="sdp-util-btn",
                                    style={"padding": "5px 9px"},
                                    title="Close Inspector",
                                ),
                            ],
                        ),
                        html.Div(id="inspector-body", className="sdp-inspector-body", children=build_live_inspector_content()),
                    ],
                ),
                # Global Ctrl+K Command Palette Modal (Option 4)
                dbc.Modal(
                    id="cmd-palette-modal",
                    is_open=False,
                    size="lg",
                    className="sdp-cmd-modal",
                    children=[
                        html.Div(
                            className="p-3",
                            style={"borderBottom": "1px solid var(--border-subtle)"},
                            children=dbc.InputGroup(
                                [
                                    dbc.InputGroupText(html.I(className="bi bi-search"), className="bg-transparent border-0"),
                                    dbc.Input(
                                        id="cmd-search-input",
                                        placeholder="Jump to workspace, dataset, or SDP1 sensor tag (e.g. Drift, 364DPTB, BD, Upload)...",
                                        autofocus=True,
                                        className="border-0 shadow-none bg-transparent",
                                    ),
                                ]
                            ),
                        ),
                        html.Div(
                            id="cmd-results",
                            className="p-3",
                            style={"maxHeight": "380px", "overflowY": "auto"},
                        ),
                    ],
                ),
                # Full-Width Expanded Workspace with Instant Keep-Alive Panes
                html.Main(id="workspace-panes", className="sdp-workspace", children=panes),
            ],
        )

    app.layout = serve_layout

    # Apply theme on <html> and button label
    app.clientside_callback(
        """
        function(theme) {
            var mode = theme === 'dark' ? 'dark' : 'light';
            document.documentElement.setAttribute('data-theme', mode);
            return mode === 'light' ? 'Night' : 'Light';
        }
        """,
        Output("theme-toggle-btn", "children"),
        Input("store-theme-cloud", "data"),
    )

    @app.callback(
        Output("store-theme-cloud", "data"),
        Input("theme-toggle-btn", "n_clicks"),
        State("store-theme-cloud", "data"),
        prevent_initial_call=True,
    )
    def toggle_theme(n1: int | None, current: str) -> str:
        return "dark" if (current or "light") == "light" else "light"

    # Invalidate client-side rendered sig whenever data mutations mark specific panes stale
    app.clientside_callback(
        """
        function(staleInfo) {
            if (!staleInfo || !staleInfo.stale) {
                return window.dash_clientside.no_update;
            }
            window._sdpClientSig = window._sdpClientSig || {};
            if (window._sdpLastStaleVer !== staleInfo.ver) {
                for (var i = 0; i < staleInfo.stale.length; i++) {
                    delete window._sdpClientSig[staleInfo.stale[i]];
                }
                window._sdpLastStaleVer = staleInfo.ver;
            }
            return window.dash_clientside.no_update;
        }
        """,
        Output("store-rendered-sig", "data"),
        Input("store-stale-pages", "data"),
        prevent_initial_call=True,
    )

    # Zero-latency Client-Side Tab Switch + Conditional Lazy Hydration
    app.clientside_callback(
        """
        function(navClicks, jumpClicks, cmdClicks, theme, curPage, renderedSig, staleInfo) {
            var ctx = window.dash_clientside.callback_context;
            var triggered = (ctx && ctx.triggered) ? ctx.triggered : [];
            var targetPage = curPage || 'dashboard';
            var mode = theme === 'dark' ? 'dark' : 'light';
            var staleObj = staleInfo || {ver: 0, stale: []};

            window._sdpClientSig = window._sdpClientSig || Object.assign({}, renderedSig || {});

            if (triggered.length > 0) {
                var propId = triggered[0].prop_id || '';
                var val = triggered[0].value;
                if (propId.indexOf('n_clicks') !== -1) {
                    if (!val) {
                        var noUpd = [];
                        for (var k = 0; k < 12; k++) { noUpd.push(window.dash_clientside.no_update); }
                        return noUpd;
                    }
                    try {
                        var parsed = JSON.parse(propId.split('.')[0]);
                        if (parsed && parsed.page) {
                            targetPage = parsed.page;
                        }
                    } catch (e) {}
                }
            }

            var navOrder = ['dashboard', 'predict', 'anomaly', 'drift', 'golden-batch', 'performance', 'upload', 'history', 'guide'];
            var navClasses = navOrder.map(function(p) {
                return p === targetPage ? 'sdp-pill-nav-btn active' : 'sdp-pill-nav-btn';
            });
            var paneClasses = navOrder.map(function(p) {
                return p === targetPage ? 'sdp-pane-active' : 'sdp-pane-hidden';
            });

            var desiredSig = mode + ':' + (staleObj.ver || 0);
            var existingSig = window._sdpClientSig[targetPage];
            var existingTheme = existingSig ? existingSig.split(':')[0] : null;
            var needHydrate = (!existingSig || existingTheme !== mode);

            var hydratePayload = window.dash_clientside.no_update;
            if (needHydrate) {
                window._sdpClientSig[targetPage] = desiredSig;
                hydratePayload = {page: targetPage, theme: mode, sig: desiredSig, ts: Date.now()};
            }

            if (targetPage !== curPage && window.scrollY > 40) {
                window.scrollTo({top: 0, behavior: 'instant'});
            }

            return [targetPage, navClasses].concat(paneClasses).concat([hydratePayload]);
        }
        """,
        Output("store-page", "data"),
        Output({"type": "nav-btn", "page": ALL}, "className"),
        *[Output(f"pane-{pid}", "className") for pid in PAGE_IDS],
        Output("store-hydrate-req", "data"),
        Input({"type": "nav-btn", "page": ALL}, "n_clicks"),
        Input({"type": "nav-jump", "page": ALL}, "n_clicks"),
        Input({"type": "cmd-jump", "page": ALL, "idx": ALL}, "n_clicks"),
        Input("store-theme-cloud", "data"),
        State("store-page", "data"),
        State("store-rendered-sig", "data"),
        State("store-stale-pages", "data"),
    )

    # Instant Clientside Inspector Drawer Animation
    app.clientside_callback(
        """
        function(isOpen) {
            return isOpen ? 'sdp-inspector-drawer open' : 'sdp-inspector-drawer';
        }
        """,
        Output("inspector-drawer", "className"),
        Input("store-inspector-open", "data"),
    )

    @app.callback(
        Output("store-inspector-open", "data"),
        Input("inspector-toggle-btn", "n_clicks"),
        Input("inspector-close-btn", "n_clicks"),
        Input({"type": "cmd-jump", "page": ALL, "idx": ALL}, "n_clicks"),
        State("store-inspector-open", "data"),
        prevent_initial_call=True,
    )
    def toggle_inspector(n_top, n_close, cmd_clicks, cur_open):
        trig = ctx.triggered_id
        trig_val = ctx.triggered[0].get("value") if ctx.triggered else None
        if trig == "inspector-close-btn":
            return False
        if isinstance(trig, dict):
            if str(trig.get("idx", "")).startswith("insp-") and trig_val:
                return False
            return no_update
        return not bool(cur_open) if trig_val else no_update

    @app.callback(
        Output("inspector-body", "children"),
        Input("store-inspector-open", "data"),
        Input("store-stale-pages", "data"),
        prevent_initial_call=True,
    )
    def refresh_inspector_body(is_open, stale_data):
        if ctx.triggered_id == "store-inspector-open" and not is_open:
            return no_update
        return build_live_inspector_content()

    @app.callback(
        Output("cmd-palette-modal", "is_open"),
        Output("cmd-search-input", "value"),
        Input("cmd-open-btn", "n_clicks"),
        Input({"type": "cmd-jump", "page": ALL, "idx": ALL}, "n_clicks"),
        State("cmd-palette-modal", "is_open"),
        prevent_initial_call=True,
    )
    def handle_cmd_modal(n_top, cmd_clicks, is_open):
        trig = ctx.triggered_id
        trig_val = ctx.triggered[0].get("value") if ctx.triggered else None
        if isinstance(trig, dict):
            if trig_val:
                return False, ""
            return no_update, no_update
        return (not bool(is_open), "") if trig_val else (no_update, no_update)

    @app.callback(
        Output("cmd-results", "children"),
        Input("cmd-search-input", "value"),
        Input("cmd-palette-modal", "is_open"),
    )
    def update_cmd_results(query: str | None, is_open: bool):
        q = (query or "").strip().lower()
        entries: list[tuple[str, str, str, str, str]] = []
        # 1. Workspaces
        for item in NAV_ITEMS:
            entries.append(("Workspace", item["label"], item["short"], item["id"], item["icon"]))
        # 2. Quick Actions
        entries.extend(
            [
                ("Quick Action", "Live SCADA Soft Sensor (Between-Lab Estimator)", "Predict", "predict", "bi-droplet-half"),
                ("Quick Action", "Run EWMA Early Sensor Drift Diagnostics", "Drift AI", "drift", "bi-soundwave"),
                ("Quick Action", "Scan Dataset for IQR + Isolation Forest Anomalies", "Anomalies", "anomaly", "bi-shield-exclamation"),
                ("Quick Action", "Compare Economic & Max Moisture (4.77%) Profiles", "Golden", "golden-batch", "bi-award"),
            ]
        )
        # 3. Registered Datasets
        for d in list_all_datasets():
            tag_lbl = f"{d['records']:,} rows" + (" · Uploaded" if d["is_uploaded"] else " · Built-in")
            entries.append(("Dataset", d["name"], tag_lbl, "anomaly", "bi-database"))
        # 4. Canonical SDP1 Parameters
        for p in CANONICAL_PARAMETERS:
            entries.append(("Sensor / Tag", f"{p['label']} ({p['tag']})", p["unit"] or p["category"], "upload", "bi-cpu"))

        filtered = [
            e for e in entries if not q or q in e[1].lower() or q in e[0].lower() or q in e[2].lower()
        ][:14]
        if not filtered:
            return html.Div("No matching workspaces, datasets, or SDP1 sensor tags.", className="small text-muted py-3 text-center")

        return html.Div(
            className="d-flex flex-column gap-1",
            children=[
                html.Button(
                    className="sdp-cmd-item",
                    id={"type": "cmd-jump", "page": page_id, "idx": f"cmd-{idx}"},
                    children=[
                        html.Div(
                            className="d-flex align-items-center gap-2",
                            children=[
                                html.I(className=f"bi {icon_cls}", style={"color": "var(--accent-indigo)"}),
                                html.Span(title_txt, className="fw-semibold"),
                            ],
                        ),
                        html.Div(
                            className="d-flex align-items-center gap-2",
                            children=[
                                status_badge("cyan" if kind == "Dataset" else "indigo" if kind == "Workspace" else "grey", kind),
                                html.Span(sub_txt, className="sdp-mono", style={"fontSize": "11px", "color": "var(--text-muted)"}),
                            ],
                        ),
                    ],
                )
                for idx, (kind, title_txt, sub_txt, page_id, icon_cls) in enumerate(filtered)
            ],
        )

    @app.callback(
        *[Output(f"pane-{pid}", "children") for pid in PAGE_IDS],
        Input("store-hydrate-req", "data"),
        prevent_initial_call=True,
    )
    def hydrate_pane(req: dict[str, Any] | None):
        if not req or not req.get("page"):
            return [no_update] * len(PAGE_IDS)
        target = req["page"]
        theme = req.get("theme", "light")
        content = get_cached_page(target, theme)
        return [content if pid == target else no_update for pid in PAGE_IDS]

    # Live URL in User Guide
    app.clientside_callback(
        """
        function(page, paneChildren) {
            if (page === 'guide' && paneChildren) {
                return 'Active Application URL: ' + window.location.origin;
            }
            return window.dash_clientside.no_update;
        }
        """,
        Output("guide-live-url", "children"),
        Input("store-page", "data"),
        Input("pane-guide", "children"),
    )

    # Prediction Page callbacks
    @app.callback(
        Output("pred-manual-pane", "style"),
        Output("pred-batch-pane", "style"),
        Output("pred-soft-pane", "style"),
        Output("pred-result-area", "style"),
        Input("pred-mode-tabs", "active_tab"),
        prevent_initial_call=True,
    )
    def switch_pred_tab(tab: str):
        if tab == "batch":
            return {"display": "none"}, {"display": "block"}, {"display": "none"}, {"display": "block"}
        if tab == "soft":
            return {"display": "none"}, {"display": "none"}, {"display": "block"}, {"display": "none"}
        return {"display": "block"}, {"display": "none"}, {"display": "none"}, {"display": "block"}

    @app.callback(
        Output("pred-inputs-grid", "children"),
        Output("pred-lab-warning", "children"),
        Output("pred-tpl-xlsx", "href"),
        Output("pred-tpl-csv", "href"),
        Output("pred-sample-meta", "children"),
        Output("pred-actual-moisture", "value"),
        Input("pred-model-select", "value"),
        Input("pred-load-sample-btn", "n_clicks"),
        State("pred-sample-source", "value"),
        prevent_initial_call=True,
    )
    def update_prediction_inputs(model_id: str, n_sample: int | None, sample_source: str | None):
        spec = MODEL_SPECS[model_id]
        lab_msg = (
            f"Lab Dependency: {spec['filename']} requires BD and Wettability values."
            if spec["requires_wettability"]
            else f"Lab Dependency: {spec['filename']} requires BD (Wettability optional)."
        )
        lab_msg += " Missing lab measurements are never fabricated; Moisture (%) is never an input."
        xlsx_href = f"/api/template?model_id={model_id}&file_format=xlsx"
        csv_href = f"/api/template?model_id={model_id}&file_format=csv"

        vals: dict[str, Any] = {}
        meta_text = "Select any built-in or uploaded dataset row to populate inputs."
        actual_val = None

        if ctx.triggered_id == "pred-load-sample-btn" and n_sample:
            ds_id = spec["dataset_id"] if not sample_source or sample_source == "auto" else sample_source
            df, ds_meta = load_dataset_dataframe(ds_id)
            idx = (n_sample * 17) % len(df)
            raw = df.iloc[idx].where(pd.notna(df.iloc[idx]), None).to_dict()
            vals = extract_canonical_row(raw)
            actual_val = extract_actual_moisture(raw)
            ts = extract_timestamp(raw)
            meta_text = f"Loaded row #{idx + 1} from {ds_meta['name']} ({ts})"

        return build_feature_inputs(model_id, vals), lab_msg, xlsx_href, csv_href, meta_text, actual_val

    @app.callback(
        Output("pred-result-area", "children"),
        Output("store-stale-pages", "data", allow_duplicate=True),
        Output("pred-sample-source", "options"),
        Input("pred-submit-single", "n_clicks"),
        Input("pred-batch-upload", "contents"),
        State("pred-batch-upload", "filename"),
        State("pred-model-select", "value"),
        State("pred-profile-select", "value"),
        State({"type": "pred-feat", "key": ALL}, "value"),
        State({"type": "pred-feat", "key": ALL}, "id"),
        State("pred-actual-moisture", "value"),
        State("store-stale-pages", "data"),
        prevent_initial_call=True,
    )
    def run_prediction(n_single, batch_contents, batch_filename, model_id, profile_id, feat_vals, feat_ids, actual_moisture, stale_state):
        trig = ctx.triggered_id
        actor = "operator_session"
        cur_ver = int((stale_state or {}).get("ver", 0))

        if trig == "pred-submit-single":
            row: dict[str, Any] = {}
            for val, fid in zip(feat_vals, feat_ids):
                if val is not None and str(val).strip() != "":
                    row[fid["key"]] = float(val)
            if actual_moisture is not None and str(actual_moisture).strip() != "":
                row[TARGET_COLUMN] = float(actual_moisture)
            try:
                res = model_registry.predict_rows(model_id, [row])
                p = res["predictions"][0]
                golden = evaluate_golden_batch(p["canonical_features"], profile_id)
                anom = run_anomaly_detection([row], reference_dataset="combined")["all_records_preview"][0]
                batch_id = f"SINGLE-{uuid.uuid4().hex[:8].upper()}"
                save_prediction_records(
                    [
                        {
                            "batch_id": batch_id,
                            "source_type": "manual",
                            "filename": None,
                            "model_id": res["model_id"],
                            "model_origin": res["model_origin"],
                            "record_timestamp": p["timestamp"],
                            "predicted_moisture": p["predicted_moisture"],
                            "actual_moisture": p["actual_moisture"],
                            "prediction_error": p["prediction_error"],
                            "abs_error": p["abs_error"],
                            "golden_status": golden["overall_status"],
                            "anomaly_flag": bool(anom["is_anomaly"]),
                            "input_features": p["canonical_features"],
                            "created_by": actor,
                        }
                    ]
                )
                invalidate_page_cache(["dashboard", "history"])
                conf = p.get("confidence", {})
                ci_half = conf.get("ci_95_half", 0.0)
                ci_low = conf.get("ci_lower", p["predicted_moisture"])
                ci_high = conf.get("ci_upper", p["predicted_moisture"])
                conf_level = conf.get("level", "High")
                oob_list = conf.get("out_of_bounds_features") or []
                conf_tone = "green" if conf_level == "High" else "indigo" if conf_level == "Moderate" else "red"

                oob_banner = (
                    dbc.Alert(
                        "Extrapolation Warning — out of 1st–99th historical training bounds: " + ", ".join(oob_list),
                        color="warning",
                        className="mt-2 mb-0 small rounded-4",
                    )
                    if oob_list
                    else None
                )

                return (
                    html.Div(
                        [
                            dbc.Row(
                                className="g-3 mt-2",
                                children=[
                                    dbc.Col(sm=6, lg=True, children=kpi_card("Predicted Moisture", f"{p['predicted_moisture']:.3f}%", f"±{ci_half:.3f}% (95% CI) · {res['model_name']}", "bi-droplet-fill", "indigo")),
                                    dbc.Col(sm=6, lg=True, children=kpi_card("95% CI Confidence", conf_level, f"{ci_low:.3f}% to {ci_high:.3f}% (200 trees)", "bi-shield-shaded", conf_tone)),
                                    dbc.Col(sm=6, lg=True, children=kpi_card("Actual vs Error", f"{p['actual_moisture']:.3f}%" if p["actual_moisture"] is not None else "N/A", f"Error: {p['prediction_error']:+.3f}%" if p["prediction_error"] is not None else "—", "bi-bullseye", "cyan")),
                                    dbc.Col(sm=6, lg=True, children=kpi_card("Golden Batch", golden["overall_status"], f"{golden['counts']['green']}G · {golden['counts']['orange']}O · {golden['counts']['red']}R", "bi-award", "green" if golden["overall_status"] == "Within Golden Window" else "orange")),
                                    dbc.Col(sm=6, lg=True, children=kpi_card("Anomaly Check", "Anomaly" if anom["is_anomaly"] else "Normal", f"{len(anom['flagged_parameters'])} IQR flags", "bi-shield-check", "orange" if anom["is_anomaly"] else "green")),
                                ],
                            ),
                            oob_banner,
                        ]
                    ),
                    {"ver": cur_ver + 1, "stale": ["dashboard", "history"]},
                    no_update,
                )
            except Exception as exc:
                return dbc.Alert(str(exc), color="danger", className="mt-2 small rounded-4"), no_update, no_update

        if trig == "pred-batch-upload" and batch_contents:
            try:
                _, b64 = batch_contents.split(",", 1)
                raw_bytes = base64.b64decode(b64)
                rows = parse_uploaded_tabular_file(batch_filename or "upload.xlsx", raw_bytes)
                res = model_registry.predict_rows(model_id, rows)
                reg, stale = _sync_uploaded_dataset(batch_filename or "upload.xlsx", raw_bytes, exclude_page="predict")
                batch_id = f"BATCH-{uuid.uuid4().hex[:8].upper()}"
                db_rows = []
                for p in res["predictions"]:
                    g = evaluate_golden_batch(p["canonical_features"], profile_id)
                    db_rows.append(
                        {
                            "batch_id": batch_id,
                            "source_type": "batch_upload",
                            "filename": batch_filename,
                            "model_id": res["model_id"],
                            "model_origin": res["model_origin"],
                            "record_timestamp": p["timestamp"],
                            "predicted_moisture": p["predicted_moisture"],
                            "actual_moisture": p["actual_moisture"],
                            "prediction_error": p["prediction_error"],
                            "abs_error": p["abs_error"],
                            "golden_status": g["overall_status"],
                            "anomaly_flag": False,
                            "input_features": p["canonical_features"],
                            "created_by": actor,
                        }
                    )
                save_prediction_records(db_rows)
                m = res["batch_metrics"]
                avg_ci = round(sum(p["confidence"]["ci_95_half"] for p in res["predictions"]) / max(len(res["predictions"]), 1), 3)
                msg = f"Batch {batch_id} ({batch_filename}): predicted {len(db_rows)} rows · Avg ±95% CI = ±{avg_ci:.3f}%."
                if m:
                    msg += f" R²={m['r2']}, MAE={m['mae']}%, RMSE={m['rmse']}%."
                msg += f" Dataset '{reg['filename']}' is now selectable in Anomalies, Drift AI, Golden & Models."
                sample_opts = [{"label": "Auto (Model Default)", "value": "auto"}] + get_dataset_dropdown_options(reference_mode=False)
                return dbc.Alert(msg, color="success", className="mt-2 small rounded-4"), {"ver": cur_ver + 1, "stale": stale}, sample_opts
            except Exception as exc:
                return dbc.Alert(str(exc), color="danger", className="mt-2 small rounded-4"), no_update, no_update

        return no_update, no_update, no_update

    # Between-Lab SCADA Soft Sensor callbacks
    @app.callback(
        Output("soft-inputs-grid", "children"),
        Output("soft-sample-meta", "children"),
        Input("soft-load-sample-btn", "n_clicks"),
        State("pred-sample-source", "value"),
        prevent_initial_call=True,
    )
    def load_soft_sensor_sample(n_clicks: int | None, sample_source: str | None):
        if not n_clicks:
            return no_update, no_update
        ds_id = "dataset2" if not sample_source or sample_source == "auto" else sample_source
        df, ds_meta = load_dataset_dataframe(ds_id)
        idx = (n_clicks * 29) % len(df)
        raw = df.iloc[idx].where(pd.notna(df.iloc[idx]), None).to_dict()
        vals = extract_canonical_row(raw)
        ts = extract_timestamp(raw)
        return build_soft_sensor_inputs(vals), f"Loaded SCADA snapshot row #{idx + 1} from {ds_meta['name']} ({ts}) — Lab BD & Wettability omitted."

    @app.callback(
        Output("soft-result-area", "children"),
        Input("soft-submit-btn", "n_clicks"),
        State({"type": "soft-feat", "key": ALL}, "value"),
        State({"type": "soft-feat", "key": ALL}, "id"),
        State("pred-profile-select", "value"),
        prevent_initial_call=True,
    )
    def run_soft_sensor_estimate(n_clicks, feat_vals, feat_ids, profile_id):
        if not n_clicks:
            return no_update
        row = {}
        for val, fid in zip(feat_vals, feat_ids):
            if val is not None and str(val).strip() != "":
                row[fid["key"]] = float(val)
        try:
            res = soft_sensor_registry.predict_between_labs(row, profile_id=profile_id or "economic")
            est = res["estimates"]
            g = res["golden_batch_process_only"]
            imputed_msg = (
                html.Div(f"Median-imputed missing SCADA tags ({len(res['imputed_sensors'])}): {', '.join(res['imputed_sensors'][:6])}", className="small text-muted mt-2")
                if res.get("imputed_sensors")
                else None
            )
            return html.Div(
                [
                    dbc.Alert(res["disclaimer"], color="warning", className="mb-3 small rounded-4 fw-medium"),
                    dbc.Row(
                        className="g-3",
                        children=[
                            dbc.Col(sm=6, lg=3, children=kpi_card("Est. Moisture (No Lab)", f"{est['moisture']['value']:.3f}%", f"±{est['moisture']['ci_95_half']:.3f}% (95% CI) · R²={est['moisture']['holdout_r2']}", "bi-droplet-half", "cyan")),
                            dbc.Col(sm=6, lg=3, children=kpi_card("Est. Bulk Density", f"{est['bd']['value']:.4f}", f"±{est['bd']['ci_95_half']:.4f} g/ml · R²={est['bd']['holdout_r2']}", "bi-box", "indigo")),
                            dbc.Col(sm=6, lg=3, children=kpi_card("Est. Wettability", f"{est['wettability']['value']:.2f}s", f"±{est['wettability']['ci_95_half']:.2f}s · R²={est['wettability']['holdout_r2']}", "bi-hourglass-split", "blue")),
                            dbc.Col(sm=6, lg=3, children=kpi_card("Process Golden Check", g["overall_status"], f"{res['provided_sensor_count']}/{res['total_process_sensors']} SCADA tags active", "bi-award", "green" if g["overall_status"] == "Within Golden Window" else "orange")),
                        ],
                    ),
                    imputed_msg,
                ]
            )
        except Exception as exc:
            return dbc.Alert(str(exc), color="danger", className="small rounded-4")

    # Anomaly Detection callbacks
    @app.callback(
        Output("anom-results-area", "children"),
        Output("store-stale-pages", "data", allow_duplicate=True),
        Output("anom-target-ds", "options"),
        Output("anom-target-ds", "value"),
        Output("anom-ref-ds", "options"),
        Input("anom-scan-btn", "n_clicks"),
        Input("anom-upload", "contents"),
        State("anom-upload", "filename"),
        State("anom-target-ds", "value"),
        State("anom-ref-ds", "value"),
        State("anom-contamination", "value"),
        State("store-theme-cloud", "data"),
        State("store-stale-pages", "data"),
        prevent_initial_call=True,
    )
    def run_anomaly_scan(n_scan, up_contents, up_name, target_ds, ref_ds, contamination, theme, stale_state):
        trig = ctx.triggered_id
        actor = "operator_session"
        cur_ver = int((stale_state or {}).get("ver", 0))
        target_opts = no_update
        target_val = no_update
        ref_opts = no_update
        stale_pages = ["dashboard"]
        try:
            if trig == "anom-upload" and up_contents:
                _, b64 = up_contents.split(",", 1)
                raw_bytes = base64.b64decode(b64)
                rows = parse_uploaded_tabular_file(up_name or "upload.xlsx", raw_bytes)
                reg, stale_pages = _sync_uploaded_dataset(up_name or "upload.xlsx", raw_bytes, exclude_page="anomaly")
                target_opts = get_dataset_dropdown_options(reference_mode=False)
                target_val = reg["dataset_id"]
                ref_opts = get_dataset_dropdown_options(reference_mode=True)
                run_name = f"Upload Scan ({up_name})"
                src_type = "upload"
            else:
                df, meta = load_dataset_dataframe(target_ds)
                rows = df.where(pd.notna(df), None).to_dict(orient="records")
                run_name = f"Dataset Scan ({meta['name']})"
                src_type = "uploaded_dataset" if meta.get("is_uploaded") else "historical_dataset"

            res = run_anomaly_detection(rows, reference_dataset=ref_ds, contamination=float(contamination or 0.05))
            s = res["summary"]
            save_anomaly_run(
                {
                    "run_name": run_name,
                    "source_type": src_type,
                    "reference_dataset": res["reference_source"],
                    "total_records": s["total_records"],
                    "normal_records": s["normal_records"],
                    "anomalous_records": s["anomalous_records"],
                    "anomaly_percentage": s["anomaly_percentage"],
                    "iqr_anomalies": s["iqr_anomalies"],
                    "iforest_anomalies": s["iforest_anomalies"],
                    "affected_parameters": res["affected_parameters"][:10],
                    "created_by": actor,
                }
            )
            invalidate_page_cache(["dashboard"])

            t = theme or "light"
            fig_tl = go.Figure()
            fig_tl.add_trace(
                go.Scatter(
                    x=[p["row_index"] for p in res["timeline"]],
                    y=[p["iforest_score"] for p in res["timeline"]],
                    mode="lines",
                    name="IsoForest Score",
                    line={"color": "#BC4A0F" if t == "light" else "#F48C16", "width": 2.2},
                    fill="tozeroy",
                    fillcolor="rgba(188, 74, 15, 0.12)" if t == "light" else "rgba(244, 140, 22, 0.14)",
                )
            )
            fig_tl.add_hline(y=0, line_dash="dash", line_color="#F43F5E")
            fig_tl.update_layout(**plotly_layout_theme(t, 285), yaxis_title="Decision Score")

            fig_bar = go.Figure()
            aff = list(reversed(res["affected_parameters"][:8]))
            fig_bar.add_trace(go.Bar(y=[a["label"] for a in aff], x=[a["count"] for a in aff], orientation="h", marker_color="#F59E0B" if t == "light" else "#FBBF24"))
            bar_layout = plotly_layout_theme(t, 285)
            bar_layout["margin"] = {"l": 215, "r": 16, "t": 20, "b": 30}
            fig_bar.update_layout(**bar_layout)

            compact_flagged = [
                {
                    "row_index": r["row_index"],
                    "timestamp": r["timestamp"],
                    "iqr_anomaly": r["iqr_anomaly"],
                    "iforest_anomaly": r["iforest_anomaly"],
                    "iforest_score": r["iforest_score"],
                    "flagged_parameters": r["flagged_parameters"],
                }
                for r in res["anomalous_records"]
            ]

            view = html.Div(
                className="d-flex flex-column gap-4",
                children=[
                    dbc.Alert(res["disclaimer"], color="warning", className="small mb-0 rounded-4"),
                    dbc.Row(
                        className="g-3",
                        children=[
                            dbc.Col(sm=6, lg=4, children=kpi_card("Total Records", f"{s['total_records']:,}", res["reference_source"], "bi-search", "indigo")),
                            dbc.Col(sm=6, lg=4, children=kpi_card("Normal Records", f"{s['normal_records']:,}", "No flags", "bi-check-circle", "green")),
                            dbc.Col(sm=6, lg=4, children=kpi_card("Anomalous Records", f"{s['anomalous_records']:,}", f"{s['anomaly_percentage']}% of records", "bi-exclamation-triangle", "red")),
                            dbc.Col(sm=6, lg=4, children=kpi_card("Anomaly Percentage", f"{s['anomaly_percentage']}%", "Combined IQR + IsoForest", "bi-percent", "orange")),
                            dbc.Col(sm=6, lg=4, children=kpi_card("IQR Anomalies", f"{s['iqr_anomalies']:,}", "Univariate bounds", "bi-sliders", "blue")),
                            dbc.Col(sm=6, lg=4, children=kpi_card("Isolation Forest", f"{s['iforest_anomalies']:,}", "Multivariate combinations", "bi-diagram-3", "cyan")),
                        ],
                    ),
                    dbc.Row(
                        className="g-4",
                        children=[
                            dbc.Col(xl=7, children=section_card("Isolation Forest Decision Timeline", "Scores below 0 indicate multivariate isolation", dcc.Graph(figure=fig_tl.to_plotly_json(), config={"displayModeBar": False}))),
                            dbc.Col(xl=5, children=section_card("Most Affected Sensors (IQR)", "Out-of-range reading count", dcc.Graph(figure=fig_bar.to_plotly_json(), config={"displayModeBar": False}))),
                        ],
                    ),
                    section_card(
                        "Flagged Anomalous Readings (10 per page)",
                        f"{len(compact_flagged):,} flagged records total",
                        html.Div(
                            [
                                dcc.Store(id="anom-flagged-store", data=compact_flagged),
                                dcc.Store(id="anom-offset-store", data=0),
                                html.Div(id="anom-table-wrap", children=_build_anomaly_table_page(compact_flagged, 0, 10)),
                            ]
                        ),
                    ),
                ],
            )
            return view, {"ver": cur_ver + 1, "stale": stale_pages}, target_opts, target_val, ref_opts
        except Exception as exc:
            return dbc.Alert(str(exc), color="danger", className="small rounded-4"), no_update, no_update, no_update, no_update

    @app.callback(
        Output("anom-offset-store", "data"),
        Output("anom-table-wrap", "children"),
        Input("anom-prev-btn", "n_clicks"),
        Input("anom-next-btn", "n_clicks"),
        State("anom-offset-store", "data"),
        State("anom-flagged-store", "data"),
        prevent_initial_call=True,
    )
    def paginate_anomaly_table(n_prev, n_next, cur_offset, records):
        trig = ctx.triggered_id
        limit = 10
        offset = int(cur_offset or 0)
        recs = records or []
        if trig == "anom-prev-btn":
            offset = max(offset - limit, 0)
        elif trig == "anom-next-btn" and (offset + limit) < len(recs):
            offset = offset + limit
        return offset, _build_anomaly_table_page(recs, offset, limit)

    # Early Sensor Drift Warning callbacks
    @app.callback(
        Output("drift-res-store", "data"),
        Output("drift-results-area", "children"),
        Output("drift-target-ds", "options"),
        Output("drift-target-ds", "value"),
        Output("drift-ref-ds", "options"),
        Output("store-stale-pages", "data", allow_duplicate=True),
        Input("drift-scan-btn", "n_clicks"),
        Input("drift-upload", "contents"),
        State("drift-upload", "filename"),
        State("drift-target-ds", "value"),
        State("drift-ref-ds", "value"),
        State("drift-window-slider", "value"),
        State("drift-lambda-slider", "value"),
        State("store-theme-cloud", "data"),
        State("store-stale-pages", "data"),
        prevent_initial_call=True,
    )
    def run_drift_scan(n_scan, up_contents, up_name, target_ds, ref_ds, window_size, ewma_lambda, theme, stale_state):
        trig = ctx.triggered_id
        cur_ver = int((stale_state or {}).get("ver", 0))
        try:
            if trig == "drift-upload" and up_contents:
                _, b64 = up_contents.split(",", 1)
                raw_bytes = base64.b64decode(b64)
                rows = parse_uploaded_tabular_file(up_name or "drift_log.xlsx", raw_bytes)
                reg, stale_pages = _sync_uploaded_dataset(up_name or "drift_log.xlsx", raw_bytes, exclude_page="drift")
                drift_res = analyze_sensor_drift(
                    reference_dataset=ref_ds or "combined",
                    window_size=int(window_size or 40),
                    ewma_lambda=float(ewma_lambda or 0.22),
                    raw_rows=rows,
                    source_label=f"Upload ({up_name})",
                )
                return (
                    drift_res,
                    build_drift_view(drift_res, theme or "light"),
                    get_dataset_dropdown_options(reference_mode=False),
                    reg["dataset_id"],
                    get_dataset_dropdown_options(reference_mode=True),
                    {"ver": cur_ver + 1, "stale": stale_pages},
                )
            else:
                drift_res = analyze_sensor_drift(
                    dataset_id=target_ds or "dataset2",
                    reference_dataset=ref_ds or "combined",
                    window_size=int(window_size or 40),
                    ewma_lambda=float(ewma_lambda or 0.22),
                )
                return drift_res, build_drift_view(drift_res, theme or "light"), no_update, no_update, no_update, no_update
        except Exception as exc:
            return no_update, dbc.Alert(str(exc), color="danger", className="small rounded-4"), no_update, no_update, no_update, no_update

    @app.callback(
        Output("drift-ewma-graph", "figure"),
        Output("drift-sensor-hint", "children"),
        Input("drift-sensor-select", "value"),
        State("drift-res-store", "data"),
        State("store-theme-cloud", "data"),
        prevent_initial_call=True,
    )
    def switch_drift_chart(sensor_key, drift_res, theme):
        if not drift_res:
            return no_update, no_update
        return build_drift_chart(drift_res, sensor_key, theme or "light")

    # Golden Batch callbacks
    @app.callback(
        Output("gb-active-state", "data"),
        Output("gb-eval-area", "children"),
        Input("gb-select-economic", "n_clicks"),
        Input("gb-select-max", "n_clicks"),
        Input("gb-sample-ds1", "n_clicks"),
        Input("gb-sample-ds2", "n_clicks"),
        Input("gb-target-econ", "n_clicks"),
        Input("gb-target-max", "n_clicks"),
        Input("gb-sample-custom-btn", "n_clicks"),
        State("gb-dataset-select", "value"),
        State("gb-active-state", "data"),
        prevent_initial_call=True,
    )
    def update_golden_batch(n1, n2, n3, n4, n5, n6, n_custom, custom_ds, state_data):
        trig = ctx.triggered_id
        feats = dict(state_data.get("features", {}))
        prof = state_data.get("profile_id", "economic")
        label = state_data.get("label", "Current Reading")

        if trig == "gb-select-economic":
            prof = "economic"
        elif trig == "gb-select-max":
            prof = "max_moisture"
        elif trig == "gb-sample-custom-btn":
            ds_id = custom_ds or "dataset2"
            df, meta = load_dataset_dataframe(ds_id)
            idx = ((n_custom or 1) * 13) % len(df)
            feats = extract_canonical_row(df.iloc[idx].to_dict())
            label = f"Selected Sample ({meta['name']} Row #{idx + 1})"
        elif trig == "gb-sample-ds1":
            df, meta = load_dataset_dataframe("dataset1")
            idx = ((n3 or 1) * 19) % len(df)
            feats = extract_canonical_row(df.iloc[idx].to_dict())
            label = f"Real Historical Sample ({meta['name']} Row #{idx + 1})"
        elif trig == "gb-sample-ds2":
            df, meta = load_dataset_dataframe("dataset2")
            idx = ((n4 or 1) * 23) % len(df)
            feats = extract_canonical_row(df.iloc[idx].to_dict())
            label = f"Real Historical Sample ({meta['name']} Row #{idx + 1})"
        elif trig == "gb-target-econ":
            prof = "economic"
            feats = {k: v["value"] for k, v in GOLDEN_PROFILES["economic"]["targets"].items()}
            label = f"{GOLDEN_PROFILES['economic']['name']} Targets"
        elif trig == "gb-target-max":
            prof = "max_moisture"
            feats = {k: v["value"] for k, v in GOLDEN_PROFILES["max_moisture"]["targets"].items()}
            label = f"{GOLDEN_PROFILES['max_moisture']['name']} Targets"

        return {"profile_id": prof, "features": feats, "label": label}, build_golden_eval_view(feats, prof, label)

    # Model Performance callbacks
    @app.callback(
        Output("pane-performance", "children", allow_duplicate=True),
        Input({"type": "perf-select-model", "model_id": ALL}, "n_clicks"),
        State("store-theme-cloud", "data"),
        prevent_initial_call=True,
    )
    def switch_perf_model(clicks, theme):
        trig = ctx.triggered_id
        if isinstance(trig, dict) and any(c for c in clicks if c):
            return render_model_performance_page(theme or "light", trig["model_id"])
        return no_update

    @app.callback(
        Output("perf-train-status", "children"),
        Output("store-stale-pages", "data", allow_duplicate=True),
        Input("perf-train-btn", "n_clicks"),
        State("perf-train-model-id", "value"),
        State("perf-train-ds", "value"),
        State("store-stale-pages", "data"),
        prevent_initial_call=True,
    )
    def train_model_from_dash(n_clicks, model_id, train_ds, stale_state):
        cur_ver = int((stale_state or {}).get("ver", 0))
        try:
            df, meta = load_dataset_dataframe(train_ds or "combined")
            res = model_registry.train_model_from_dataframe(model_id, df)
            m = res["test_metrics"]
            invalidate_page_cache(["dashboard", "performance"])
            return (
                html.Span(f"Trained {model_id} on {meta['name']}: R²={m['r2']}, MAE={m['mae']}%, RMSE={m['rmse']}%.", className="text-success fw-semibold"),
                {"ver": cur_ver + 1, "stale": ["dashboard", "performance"]},
            )
        except Exception as exc:
            return html.Span(str(exc), className="text-danger"), no_update

    # Data Upload callbacks
    @app.callback(
        Output("up-tpl-xlsx", "href"),
        Output("up-tpl-csv", "href"),
        Input("up-model-id", "value"),
        prevent_initial_call=True,
    )
    def sync_upload_templates(model_id: str):
        return f"/api/template?model_id={model_id}&file_format=xlsx", f"/api/template?model_id={model_id}&file_format=csv"

    @app.callback(
        Output("up-result-area", "children"),
        Output("store-stale-pages", "data", allow_duplicate=True),
        Output("up-dataset-strip", "children"),
        Input("up-file-upload", "contents"),
        State("up-file-upload", "filename"),
        State("up-model-id", "value"),
        State("up-profile-id", "value"),
        State("store-stale-pages", "data"),
        prevent_initial_call=True,
    )
    def handle_upload_pipeline(contents, filename, model_id, profile_id, stale_state):
        if not contents:
            return no_update, no_update, no_update
        cur_ver = int((stale_state or {}).get("ver", 0))
        try:
            _, b64 = contents.split(",", 1)
            raw_bytes = base64.b64decode(b64)
            rows = parse_uploaded_tabular_file(filename or "upload.xlsx", raw_bytes)
            res = model_registry.predict_rows(model_id, rows)
            reg, stale = _sync_uploaded_dataset(filename or "upload.xlsx", raw_bytes, exclude_page="upload")
            actor = "operator_session"
            batch_id = f"BATCH-{uuid.uuid4().hex[:8].upper()}"
            db_rows = []
            for p in res["predictions"]:
                g = evaluate_golden_batch(p["canonical_features"], profile_id)
                db_rows.append(
                    {
                        "batch_id": batch_id,
                        "source_type": "batch_upload",
                        "filename": filename,
                        "model_id": res["model_id"],
                        "model_origin": res["model_origin"],
                        "record_timestamp": p["timestamp"],
                        "predicted_moisture": p["predicted_moisture"],
                        "actual_moisture": p["actual_moisture"],
                        "prediction_error": p["prediction_error"],
                        "abs_error": p["abs_error"],
                        "golden_status": g["overall_status"],
                        "anomaly_flag": False,
                        "input_features": p["canonical_features"],
                        "created_by": actor,
                    }
                )
            save_prediction_records(db_rows)
            return (
                dbc.Alert(
                    [
                        html.Div(
                            f"Processed {filename}: saved {len(db_rows)} predictions (Batch {batch_id}). "
                            f"Registered '{reg['filename']}' — now selectable in Anomalies, Drift AI, Golden, Predict & Models.",
                            className="fw-bold",
                        ),
                        html.A("Export Results (.xlsx)", href="/api/history/export?file_format=xlsx", className="btn btn-sm btn-dark mt-2 rounded-pill px-3"),
                    ],
                    color="success",
                    className="small rounded-4",
                ),
                {"ver": cur_ver + 1, "stale": stale},
                build_registered_datasets_strip(),
            )
        except Exception as exc:
            return dbc.Alert(str(exc), color="danger", className="small rounded-4"), no_update, no_update

    @app.callback(
        Output("up-param-tbody", "children"),
        Input("up-param-search", "value"),
        prevent_initial_call=True,
    )
    def filter_upload_params(query: str):
        q = (query or "").strip().lower()
        return [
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
            if not q or q in p["label"].lower() or q in p["tag"].lower() or q in p["dataset2_col"].lower()
        ]

    # Prediction History callbacks
    @app.callback(
        Output("hist-offset", "data"),
        Output("hist-table-wrap", "children"),
        Input("hist-filter-btn", "n_clicks"),
        Input("hist-model-filter", "value"),
        Input("hist-prev-btn", "n_clicks"),
        Input("hist-next-btn", "n_clicks"),
        State("hist-search", "value"),
        State("hist-offset", "data"),
        prevent_initial_call=True,
    )
    def update_history(n_flt, model_flt, n_prev, n_next, search, cur_offset):
        trig = ctx.triggered_id
        limit = 10
        offset = int(cur_offset or 0)
        if trig in ("hist-filter-btn", "hist-model-filter"):
            offset = 0
        elif trig == "hist-prev-btn":
            offset = max(offset - limit, 0)
        elif trig == "hist-next-btn":
            offset = offset + limit
        effective_model = None if not model_flt or model_flt == "all" else model_flt
        items, total = list_prediction_history(limit=limit, offset=offset, model_id=effective_model, search=search or None)
        return offset, build_history_table(items, total, offset, limit)

    # User Guide Progress & Search
    @app.callback(
        Output("guide-progress-badge", "children"),
        Output("guide-progress-bar", "value"),
        Input("guide-reviewed-checks", "value"),
    )
    def update_guide_progress(vals):
        cnt = len(vals or [])
        pct = round((cnt / 7) * 100)
        return f"{cnt}/7 Sections Reviewed ({pct}%)", pct

    @app.callback(
        Output("guide-accordion", "active_item"),
        Input("guide-search", "value"),
        prevent_initial_call=True,
    )
    def expand_matching_guide(q: str):
        if not q or not q.strip():
            return ["sec-A", "sec-B", "sec-D"]
        ql = q.strip().lower()
        items = []
        if any(k in ql for k in ["start", "overview", "moisture", "golden", "anomaly", "drift", "soft", "confidence", "ewma"]):
            items.append("sec-A")
        if any(k in ql for k in ["web", "browser", "chrome", "edge", "step", "template", "upload", "soft", "drift"]):
            items.append("sec-B")
        if any(k in ql for k in ["android", "pwa", "install", "home", "phone"]):
            items.append("sec-C")
        if any(k in ql for k in ["iphone", "safari", "ios", "share"]):
            items.append("sec-D")
        if any(k in ql for k in ["mae", "rmse", "r2", "iqr", "isolation", "economic", "profile", "error", "confidence", "ci", "ewma", "drift", "soft"]):
            items.append("sec-E")
        if any(k in ql for k in ["fail", "missing", "invalid", "error", "slow", "trouble"]):
            items.append("sec-F")
        if any(k in ql for k in ["faq", "bd", "wettability", "question"]):
            items.append("sec-G")
        return items or ["sec-A", "sec-B", "sec-C", "sec-D", "sec-E", "sec-F", "sec-G"]

    return app
