"""Reusable UI components, Plotly chart helpers, and top navigation metadata for Spray Dryer AI."""

from __future__ import annotations

from typing import Any

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import html

NAV_ITEMS = [
    {"id": "dashboard", "label": "Dashboard", "short": "Home", "icon": "bi-grid-1x2-fill"},
    {"id": "predict", "label": "Moisture Prediction", "short": "Predict", "icon": "bi-stars"},
    {"id": "anomaly", "label": "Anomaly Detection", "short": "Anomalies", "icon": "bi-shield-exclamation"},
    {"id": "drift", "label": "Early Sensor Drift", "short": "Drift AI", "icon": "bi-soundwave"},
    {"id": "golden-batch", "label": "Golden Batch", "short": "Golden", "icon": "bi-award-fill"},
    {"id": "performance", "label": "Model Performance", "short": "Models", "icon": "bi-speedometer2"},
    {"id": "upload", "label": "Data Upload", "short": "Upload", "icon": "bi-cloud-arrow-up-fill"},
    {"id": "history", "label": "Prediction History", "short": "History", "icon": "bi-clock-history"},
    {"id": "guide", "label": "User Guide", "short": "Guide", "icon": "bi-book-half"},
]


def plotly_layout_theme(theme: str = "light", height: int = 290) -> dict[str, Any]:
    is_dark = theme == "dark"
    axis_tick = "#E7D8C9" if is_dark else "#3F3530"
    title_col = "#FFFFFF" if is_dark else "#1C1917"
    spike_col = "rgba(244, 140, 22, 0.55)" if is_dark else "rgba(188, 74, 15, 0.45)"
    return {
        "template": "plotly_dark" if is_dark else "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {
            "color": title_col,
            "family": "Inter, Plus Jakarta Sans, sans-serif",
            "size": 12,
        },
        "height": height,
        "margin": {"l": 48, "r": 18, "t": 28, "b": 40},
        "xaxis": {
            "gridcolor": "rgba(255,255,255,0.08)" if is_dark else "rgba(28,25,23,0.07)",
            "tickfont": {"color": axis_tick},
            "title": {"font": {"color": title_col}},
            "spikecolor": spike_col,
            "spikethickness": 1.2,
            "zeroline": False,
        },
        "yaxis": {
            "gridcolor": "rgba(255,255,255,0.08)" if is_dark else "rgba(28,25,23,0.07)",
            "tickfont": {"color": axis_tick},
            "title": {"font": {"color": title_col}},
            "spikecolor": spike_col,
            "spikethickness": 1.2,
            "zeroline": False,
        },
        "hovermode": "x unified",
        "hoverlabel": {
            "bgcolor": "#1C1715" if is_dark else "#FFFFFF",
            "bordercolor": "#F48C16" if is_dark else "#BC4A0F",
            "font": {
                "color": "#FFFFFF" if is_dark else "#1C1917",
                "family": "Inter, Plus Jakarta Sans, sans-serif",
                "size": 12.5,
            },
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "font": {"color": title_col},
        },
    }


def moisture_arc_gauge(value: float | None, theme: str = "light") -> dict[str, Any]:
    val = float(value) if value is not None else 3.5
    bar_color = "#FFF7ED" if 3.0 <= val <= 4.0 else "#FDE68A" if val <= 4.77 else "#FCA5A5"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=val,
            number={"suffix": "%", "font": {"size": 30, "family": "Plus Jakarta Sans, sans-serif", "color": "#FFFFFF"}},
            gauge={
                "axis": {"range": [2.0, 5.5], "tickwidth": 1, "tickcolor": "rgba(255,255,255,0.55)", "tickfont": {"color": "rgba(255,255,255,0.78)", "size": 10}},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "rgba(255,255,255,0.14)",
                "borderwidth": 0,
                "steps": [
                    {"range": [2.0, 3.0], "color": "rgba(250, 175, 51, 0.28)"},
                    {"range": [3.0, 4.0], "color": "rgba(255, 247, 237, 0.36)"},
                    {"range": [4.0, 5.5], "color": "rgba(185, 28, 28, 0.44)"},
                ],
                "threshold": {"line": {"color": "#FFFFFF", "width": 2.5}, "thickness": 0.8, "value": 4.77},
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=175,
        margin={"l": 16, "r": 16, "t": 14, "b": 6},
    )
    return fig.to_plotly_json()


def status_badge(status: str, label: str) -> html.Span:
    cls_map = {
        "green": "sdp-badge sdp-badge-green",
        "orange": "sdp-badge sdp-badge-orange",
        "red": "sdp-badge sdp-badge-red",
        "blue": "sdp-badge sdp-badge-blue",
        "cyan": "sdp-badge sdp-badge-cyan",
        "indigo": "sdp-badge sdp-badge-indigo",
        "grey": "sdp-badge sdp-badge-grey",
    }
    return html.Span(label, className=cls_map.get(status, "sdp-badge sdp-badge-grey"))


def micro_metric_cell(label: str, value: str, sub: str, accent: str = "green", icon_cls: str = "bi-activity") -> html.Div:
    tone_map = {
        "green": ("#10B981", "rgba(16, 185, 129, 0.14)"),
        "orange": ("#F59E0B", "rgba(245, 158, 11, 0.14)"),
        "red": ("#F43F5E", "rgba(244, 63, 94, 0.14)"),
        "indigo": ("var(--accent-indigo)", "rgba(188, 74, 15, 0.13)"),
        "blue": ("var(--accent-blue)", "rgba(218, 103, 12, 0.14)"),
    }
    fg, bg = tone_map.get(accent, tone_map["indigo"])
    return html.Div(
        className="sdp-stat-tile h-100 d-flex flex-column justify-content-between",
        children=[
            html.Div(
                className="d-flex justify-content-between align-items-center gap-2",
                children=[
                    html.Span(label, style={"fontSize": "11.5px", "fontWeight": 600, "color": "var(--text-muted)"}),
                    html.Div(
                        html.I(className=f"bi {icon_cls}", style={"fontSize": "14px", "color": fg}),
                        style={
                            "width": "28px",
                            "height": "28px",
                            "borderRadius": "10px",
                            "background": bg,
                            "display": "flex",
                            "alignItems": "center",
                            "justifyContent": "center",
                            "flexShrink": 0,
                        },
                    ),
                ],
            ),
            html.Div(value, className="sdp-display mt-2", style={"fontSize": "23px", "fontWeight": 800, "lineHeight": 1.15}),
            html.Div(sub, style={"fontSize": "11.5px", "color": "var(--text-muted)", "marginTop": "6px"}),
        ],
    )


def kpi_card(title: str, value: str, subtitle: str, icon_cls: str, accent: str = "blue") -> html.Div:
    palette = {
        "blue": ("var(--accent-blue)", "rgba(218, 103, 12, 0.14)"),
        "cyan": ("var(--accent-cyan)", "rgba(244, 140, 22, 0.15)"),
        "indigo": ("var(--accent-indigo)", "rgba(188, 74, 15, 0.13)"),
        "green": ("#10B981", "rgba(16, 185, 129, 0.14)"),
        "orange": ("#F59E0B", "rgba(245, 158, 11, 0.14)"),
        "red": ("#F43F5E", "rgba(244, 63, 94, 0.14)"),
        "navy": ("#64748B", "rgba(100, 116, 139, 0.14)"),
    }
    fg, bg = palette.get(accent, palette["indigo"])
    return html.Div(
        className="sdp-kpi-card h-100 d-flex flex-column justify-content-between",
        children=[
            html.Div(
                className="d-flex justify-content-between align-items-start gap-2",
                children=[
                    html.Div(
                        style={"minWidth": 0},
                        children=[
                            html.Div(title, style={"fontSize": "12px", "fontWeight": 600, "color": "var(--text-muted)"}),
                            html.Div(
                                value,
                                className="sdp-display",
                                style={"fontSize": "19px", "fontWeight": 800, "marginTop": "6px", "lineHeight": 1.2, "wordBreak": "normal", "overflowWrap": "normal"},
                            ),
                        ],
                    ),
                    html.Div(
                        html.I(className=f"bi {icon_cls}", style={"fontSize": "17px", "color": fg}),
                        className="sdp-icon-bubble",
                        style={"background": bg},
                    ),
                ],
            ),
            html.Div(
                subtitle,
                style={"fontSize": "11.5px", "color": "var(--text-muted)", "marginTop": "12px", "paddingTop": "10px", "borderTop": "1px solid var(--border-subtle)"},
            ),
        ],
    )


def section_card(title: str, subtitle: str | None, body: Any, action: Any = None, sys_tag: str | None = None) -> html.Div:
    return html.Div(
        className="sdp-glass-card h-100",
        children=[
            html.Div(
                className="sdp-card-header",
                children=[
                    html.Div(
                        [
                            html.Div(sys_tag, className="sdp-eyebrow-pill mb-2") if sys_tag else None,
                            html.Div(title, className="sdp-display", style={"fontSize": "16.5px", "fontWeight": 700}),
                            html.Div(subtitle, style={"fontSize": "12.5px", "color": "var(--text-muted)", "marginTop": "2px"}) if subtitle else None,
                        ]
                    ),
                    html.Div(action) if action else None,
                ],
            ),
            html.Div(body, className="sdp-card-body"),
        ],
    )


def hero_banner(eyebrow: str, title: str, desc: str, img_src: str, actions: Any = None) -> html.Div:
    return html.Div(
        className="sdp-hero-banner sdp-stagger-1",
        children=[
            dbc.Row(
                className="align-items-center g-4",
                children=[
                    dbc.Col(
                        lg=9,
                        children=[
                            html.Div(eyebrow, className="sdp-eyebrow-pill mb-2"),
                            html.H2(title, className="sdp-display", style={"fontWeight": 800, "fontSize": "26px", "margin": "4px 0 8px 0"}),
                            html.P(desc, style={"fontSize": "13.5px", "color": "var(--text-secondary)", "maxWidth": "760px", "marginBottom": "12px"}),
                            html.Div(actions, className="d-flex flex-wrap gap-2") if actions else None,
                        ],
                    ),
                    dbc.Col(
                        lg=3,
                        className="d-flex justify-content-lg-end justify-content-center",
                        children=[
                            html.Div(
                                className="sdp-media-frame",
                                children=[
                                    html.Img(
                                        src=img_src,
                                        alt=title,
                                        style={"width": "100%", "maxWidth": "220px", "height": "116px", "objectFit": "cover", "borderRadius": "10px"},
                                    )
                                ],
                            )
                        ],
                    ),
                ],
            )
        ],
    )
