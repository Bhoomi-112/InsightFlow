import base64
import io
import sys
from pathlib import Path
from datetime import datetime

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
from dash import Input, Output, State, callback, dcc, html

sys.path.insert(0, str(Path(__file__).parent))

from modules.preprocessing import clean_zomato, general_clean
from modules.visualizations import (
    bar_plot, box_plot, corr_heatmap, hist_plot,
    missing_heatmap, pie_plot, scatter_plot, _fig_to_html,
)
from utils.fetch_data import load_zomato_data

# ─── APP INIT ───
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap",
    ],
    suppress_callback_exceptions=True,
    title="InsightFlow",
)
server = app.server

# ─── HELPERS ───

def MetricCard(value, label, color="#1e293b", border_color="#667eea"):
    return html.Div([
        html.Div(value, className="metric-value", style={"color": color}),
        html.Div(label, className="metric-label"),
    ], className="metric-card", style={"borderTopColor": border_color})


def Card(children, title=None):
    header = [html.Div(title, className="card-title-custom")] if title else []
    return html.Div(header + children if isinstance(children, list) else header + [children],
                    className="card-custom")


def StatBadge(label, value):
    return html.Span([
        html.Strong(f"{value} "),
        html.Span(label, style={"color": "#64748b"})
    ], className="stat-badge")


def Section(title, children):
    return html.Div([
        html.Div(title, style={
            "fontSize": "16px", "fontWeight": "700", "color": "#1e293b",
            "marginBottom": "16px", "letterSpacing": "-0.2px"
        }),
        children,
        html.Hr(style={"margin": "28px 0 0 0", "borderColor": "#e2e8f0"}),
    ])


# ─── LAYOUT ───
app.layout = html.Div([
    # Header
    html.Header([
        html.Div([
            html.H1("\u2728 InsightFlow"),
            html.P("Exploratory Data Analysis \u2014 upload your own or explore the Zomato dataset"),
        ], className="app-header-inner"),
    ], className="app-header"),

    dbc.Container([
        dbc.Row([
            # Sidebar
            dbc.Col([
                html.Div([
                    html.Div([
                        html.Div("Navigate", className="sidebar-label"),
                        dcc.RadioItems(
                            id="mode-selector",
                            options=[
                                {"label": html.Span([html.Span("\U0001f4c1", className="mode-icon"), "Upload Your Data"]), "value": "upload"},
                                {"label": html.Span([html.Span("\U0001f372", className="mode-icon"), "Zomato Explorer"]), "value": "zomato"},
                            ],
                            value="upload",
                            labelStyle={"display": "flex", "alignItems": "center",
                                       "padding": "10px 14px", "marginBottom": "6px",
                                       "borderRadius": "10px", "cursor": "pointer",
                                       "fontSize": "14px", "fontWeight": "500",
                                       "color": "#64748b", "border": "1.5px solid transparent",
                                       "transition": "all 0.2s", "background": "transparent"},
                            inputStyle={"marginRight": "10px", "accentColor": "#667eea",
                                       "width": "16px", "height": "16px"},
                        ),
                    ], className="sidebar-section"),

                    html.Div(id="sidebar-info", className="sidebar-section"),

                    html.Div([
                        html.Div("About", className="sidebar-label"),
                        html.P(
                            "Built with Dash, Plotly, Pandas & NumPy. "
                            "Upload any CSV/Excel for instant EDA, or explore "
                            "real Zomato data (8,600+ Indian restaurants).",
                            style={"fontSize": "12px", "color": "#94a3b8", "lineHeight": "1.6", "margin": "0"},
                        ),
                    ], className="sidebar-section", style={"marginTop": "auto"}),
                ], className="sidebar"),
            ], width=2, style={"paddingRight": "0"}),

            # Main
            dbc.Col([
                html.Div(id="main-content", style={"padding": "24px 8px 40px 24px"}),
            ], width=10),
        ]),
    ], fluid=True, style={"padding": "0", "maxWidth": "100%"}),

    dcc.Store(id="df-store"),
    dcc.Store(id="zomato-store"),
])


# ═══════════════════════════════════════════
# CALLBACKS
# ═══════════════════════════════════════════

@callback(
    Output("sidebar-info", "children"),
    Input("mode-selector", "value"),
)
def sidebar_info(mode):
    if mode == "upload":
        return html.Div([
            html.Div("Supported Files", className="sidebar-label"),
            html.P("CSV, Excel (.xlsx, .xls)",
                   style={"fontSize": "13px", "fontWeight": "500", "margin": "0"}),
        ])
    return html.Div([
        html.Div("Active Dataset", className="sidebar-label"),
        html.P("Zomato Indian Restaurants",
               style={"fontSize": "13px", "fontWeight": "500", "margin": "0"}),
        html.P("8,652 restaurants \u00b7 43 cities",
               style={"fontSize": "12px", "color": "#94a3b8", "margin": "4px 0 0 0"}),
    ])


@callback(
    Output("main-content", "children"),
    Input("mode-selector", "value"),
)
def switch_mode(mode):
    if mode == "upload":
        return upload_layout()
    return zomato_layout()


# ═══════════════════════════════════════════
# UPLOAD
# ═══════════════════════════════════════════

def upload_layout():
    return html.Div([
        Section("Import Data", html.Div([
            dcc.Upload(
                id="upload-data",
                children=html.Div([
                    html.Div("\U0001f4c4", className="upload-zone-icon"),
                    html.Div("Drop your file here or click to browse", className="upload-zone-text"),
                    html.Div("Supports CSV, Excel \u2022 up to 50MB", className="upload-zone-hint"),
                ], className="upload-zone"),
                style={"cursor": "pointer"},
            ),
        ])),
        html.Div(id="upload-output"),
    ])


@callback(
    Output("upload-output", "children"),
    Input("upload-data", "contents"),
    State("upload-data", "filename"),
)
def handle_upload(contents, filename):
    if contents is None:
        return html.Div()

    try:
        ct, cs = contents.split(",")
        decoded = base64.b64decode(cs)
        ext = Path(filename).suffix.lower()

        if ext == ".csv":
            df = pd.read_csv(io.StringIO(decoded.decode("utf-8", errors="replace")))
        else:
            df = pd.read_excel(io.BytesIO(decoded))

        df = general_clean(df)
        return upload_dashboard(df)
    except Exception as e:
        return Card([html.Div(f"\u26a0 Error: {e}", style={"color": "#ef4444"})], title="Upload Failed")


def upload_dashboard(df):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    missing = int(df.isnull().sum().sum())
    has_missing = missing > 0

    children = []

    # Metrics
    children.append(Section("Overview", dbc.Row([
        dbc.Col(MetricCard(f"{df.shape[0]:,}", "Rows"), md=3),
        dbc.Col(MetricCard(f"{df.shape[1]}", "Columns"), md=3),
        dbc.Col(MetricCard(f"{len(num_cols)}", "Numeric", border_color="#10b981"), md=3),
        dbc.Col(MetricCard(
            f"{missing:,}" if has_missing else "0",
            "Missing Values",
            color="#ef4444" if has_missing else "#10b981",
            border_color="#ef4444" if has_missing else "#10b981",
        ), md=3),
    ])))

    # Preview
    children.append(Section("Data Preview", Card(
        dash.dash_table.DataTable(
            columns=[{"name": c, "id": c} for c in df.columns],
            data=df.head(100).to_dict("records"),
            page_size=8,
            style_table={"overflowX": "auto"},
            style_cell={"fontFamily": "Inter, sans-serif", "fontSize": "13px",
                       "padding": "9px 14px", "minWidth": "100px"},
            style_header={"background": "linear-gradient(135deg, #667eea, #764ba2)", "color": "white",
                         "fontWeight": "600", "fontSize": "12px"},
            style_data_conditional=[{"if": {"row_index": "odd"}, "backgroundColor": "#f8f9ff"}],
        )
    )))

    # Summary
    stats_df = df.describe(include="all").reset_index()
    children.append(Section("Summary Statistics", Card(
        dash.dash_table.DataTable(
            columns=[{"name": c.replace("_", " ").title(), "id": c} for c in stats_df.columns],
            data=stats_df.to_dict("records"),
            page_size=10,
            style_table={"overflowX": "auto"},
            style_cell={"fontFamily": "Inter, sans-serif", "fontSize": "13px", "padding": "8px 12px"},
            style_header={"background": "linear-gradient(135deg, #667eea, #764ba2)", "color": "white", "fontWeight": "600"},
        )
    )))

    # Missing
    if has_missing:
        children.append(Section("Missing Values", Card(
            dcc.Graph(figure=missing_heatmap(df), config={"displayModeBar": False})
        )))

    # Numeric
    if num_cols:
        children.append(Section("Numeric Analysis", Card([
            dbc.Row([
                dbc.Col([
                    html.Label("Column:", style={"fontSize": "12px", "fontWeight": "600", "color": "#64748b", "marginBottom": "4px"}),
                    dcc.Dropdown(id="num-col", options=[{"label": c, "value": c} for c in num_cols],
                                value=num_cols[0], clearable=False),
                ], md=3),
            ], className="mb-3"),
            dbc.Row([
                dbc.Col(dcc.Graph(id="hist-plot", config={"displayModeBar": False}), md=6),
                dbc.Col(dcc.Graph(id="box-plot", config={"displayModeBar": False}), md=6),
            ]),
        ])))

    # Categorical
    if cat_cols:
        children.append(Section("Categorical Analysis", Card([
            dbc.Row([
                dbc.Col([
                    html.Label("Column:", style={"fontSize": "12px", "fontWeight": "600", "color": "#64748b", "marginBottom": "4px"}),
                    dcc.Dropdown(id="cat-col", options=[{"label": c, "value": c} for c in cat_cols],
                                value=cat_cols[0], clearable=False),
                ], md=3),
            ], className="mb-3"),
            dbc.Row([
                dbc.Col(dcc.Graph(id="bar-plot", config={"displayModeBar": False}), md=6),
                dbc.Col(dcc.Graph(id="pie-plot", config={"displayModeBar": False}), md=6),
            ]),
        ])))

    # Correlation
    if len(num_cols) >= 2:
        children.append(Section("Correlation", Card(
            dcc.Graph(figure=corr_heatmap(df), config={"displayModeBar": False})
        )))

    # Export
    children.append(Section("Export", Card([
        html.Div([
            html.Button("\U0001f4e5 Generate HTML Report", id="upload-report-btn", className="btn-custom"),
            html.Div(id="upload-report-msg", style={"marginTop": "10px", "fontSize": "13px"}),
            dcc.Download(id="download-report"),
        ]),
    ])))

    return html.Div(children)


# ─── Upload callbacks ───

def _read_upload(contents, filename):
    if not contents:
        return None
    ct, cs = contents.split(",")
    d = base64.b64decode(cs)
    ext = Path(filename).suffix.lower()
    return pd.read_csv(io.StringIO(d.decode("utf-8", errors="replace"))) if ext == ".csv" else pd.read_excel(io.BytesIO(d))


@callback(Output("hist-plot", "figure"), Input("num-col", "value"),
          State("upload-data", "contents"), State("upload-data", "filename"))
def upd_hist(col, c, f):
    df = _read_upload(c, f)
    return hist_plot(df, col) if col is not None and df is not None else hist_plot(pd.DataFrame(), "x")


@callback(Output("box-plot", "figure"), Input("num-col", "value"),
          State("upload-data", "contents"), State("upload-data", "filename"))
def upd_box(col, c, f):
    df = _read_upload(c, f)
    return box_plot(df, col) if col is not None and df is not None else box_plot(pd.DataFrame(), "x")


@callback(Output("bar-plot", "figure"), Input("cat-col", "value"),
          State("upload-data", "contents"), State("upload-data", "filename"))
def upd_bar(col, c, f):
    df = _read_upload(c, f)
    return bar_plot(df, col) if col is not None and df is not None else bar_plot(pd.DataFrame(), "x")


@callback(Output("pie-plot", "figure"), Input("cat-col", "value"),
          State("upload-data", "contents"), State("upload-data", "filename"))
def upd_pie(col, c, f):
    df = _read_upload(c, f)
    return pie_plot(df, col) if col is not None and df is not None else pie_plot(pd.DataFrame(), "x")


@callback(
    Output("download-report", "data"),
    Output("upload-report-msg", "children"),
    Input("upload-report-btn", "n_clicks"),
    State("upload-data", "contents"),
    State("upload-data", "filename"),
    prevent_initial_call=True,
)
def gen_upload_report(n, contents, filename):
    df = _read_upload(contents, filename)
    if df is None:
        return dash.no_update, html.Span("\u26a0 No data loaded", style={"color": "#ef4444"})
    df = general_clean(df)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

    plots = ""
    if num_cols:
        plots += _fig_to_html(hist_plot(df, num_cols[0]))
    if cat_cols:
        plots += _fig_to_html(bar_plot(df, cat_cols[0]))
    if len(num_cols) >= 2:
        plots += _fig_to_html(corr_heatmap(df))
    if df.isnull().sum().sum():
        plots += _fig_to_html(missing_heatmap(df))

    html_out = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>EDA Report</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
    body {{ font-family: 'Inter', Arial, sans-serif; max-width: 1000px; margin: 20px auto; padding: 20px; background: #f5f6fa; }}
    h1 {{ color: #667eea; font-weight: 700; }}
    .card {{ background: white; border-radius: 12px; padding: 24px; margin: 20px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
    .m {{ display: inline-block; margin: 8px; padding: 16px 24px; background: #f1f3ff; border-radius: 12px; text-align: center; min-width: 140px; }}
    .m .v {{ font-size: 26px; font-weight: 800; color: #667eea; }}
    .m .l {{ font-size: 10px; text-transform: uppercase; color: #94a3b8; letter-spacing: 1px; }}
</style></head>
<body>
    <h1>EDA Report</h1>
    <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &middot; {df.shape[0]:,} rows &times; {df.shape[1]} cols</p>
    <hr/>
    <div class="card">
        <div class="m"><div class="v">{df.shape[0]:,}</div><div class="l">Rows</div></div>
        <div class="m"><div class="v">{df.shape[1]}</div><div class="l">Cols</div></div>
        <div class="m"><div class="v">{len(num_cols)}</div><div class="l">Numeric</div></div>
        <div class="m"><div class="v">{len(cat_cols)}</div><div class="l">Categorical</div></div>
        <div class="m"><div class="v">{int(df.isnull().sum().sum())}</div><div class="l">Missing</div></div>
    </div>
    {plots}
</body></html>"""
    return dict(content=html_out, filename="eda_report.html"), html.Span("\u2705 Report ready \u2014 check downloads", style={"color": "#10b981", "fontWeight": "500"})


# ═══════════════════════════════════════════
# ZOMATO
# ═══════════════════════════════════════════

def zomato_layout():
    return html.Div([
        html.Div(id="zomato-loading", children=[
            html.Div([
                html.Div("\u23f3", style={"fontSize": "40px", "marginBottom": "12px"}),
                html.Div("Loading Zomato dataset...", style={"fontWeight": "500", "color": "#94a3b8"}),
            ], style={"textAlign": "center", "padding": "60px"}),
        ]),
        html.Div(id="zomato-content"),
    ])


@app.callback(
    Output("zomato-loading", "children"),
    Output("zomato-content", "children"),
    Input("mode-selector", "value"),
)
def load_zomato(mode):
    if mode != "zomato":
        return html.Div(), html.Div()
    try:
        df = load_zomato_data()
        df = clean_zomato(df)
        return html.Div(), zomato_dashboard(df)
    except Exception as e:
        return html.Div(), Card([html.Div(f"\u26a0 Failed to load data: {e}", style={"color": "#ef4444"})])


def zomato_dashboard(df):
    cities = sorted(df["city"].unique())

    return html.Div([
        Section("Filters", Card(
            dbc.Row([
                dbc.Col([
                    dcc.Dropdown(
                        id="city-filter",
                        options=[{"label": "All Cities", "value": "ALL"}] +
                                [{"label": c, "value": c} for c in cities],
                        value="ALL", clearable=False,
                    ),
                ], md=4),
            ]),
        )),

        html.Div(id="zomato-metrics"),

        Section("Analysis",
            Card([
                dcc.Tabs(id="zomato-tabs", value="ratings", children=[
                    dcc.Tab(label="Ratings", value="ratings"),
                    dcc.Tab(label="Cost", value="cost"),
                    dcc.Tab(label="Cuisines", value="cuisines"),
                    dcc.Tab(label="Online & Booking", value="online"),
                    dcc.Tab(label="Top Restaurants", value="top"),
                    dcc.Tab(label="Cities", value="cities"),
                    dcc.Tab(label="Cross Analysis", value="cross"),
                ]),
                html.Div(id="tab-content", style={"padding": "20px 0 0 0"}),
            ])
        ),

        Section("Export", Card([
            html.Button("\U0001f4e5 Download Zomato Report", id="zomato-report-btn",
                       className="btn-custom btn-download"),
            html.Div(id="zomato-report-msg", style={"marginTop": "10px", "fontSize": "13px"}),
            dcc.Download(id="download-zomato-report"),
        ])),
    ])


@callback(
    Output("zomato-metrics", "children"),
    Input("city-filter", "value"),
)
def update_metrics(city):
    df = _filtered(city)
    return Section("Overview", dbc.Row([
        dbc.Col(MetricCard(f"{df.shape[0]:,}", "Restaurants"), md=3),
        dbc.Col(MetricCard(f"{df['rating'].mean():.2f}", "Avg Rating", border_color="#10b981"), md=3),
        dbc.Col(MetricCard(f"\u20b9{df['avg_cost'].mean():.0f}", "Avg Cost (2 ppl)", border_color="#f59e0b"), md=3),
        dbc.Col(MetricCard(f"{df['votes'].sum():,}", "Total Votes", border_color="#8b5cf6"), md=3),
    ]))


@callback(
    Output("tab-content", "children"),
    Input("zomato-tabs", "value"),
    Input("city-filter", "value"),
)
def render_tab(tab, city):
    df = _filtered(city)
    builders = {
        "ratings": ratings_tab, "cost": cost_tab, "cuisines": cuisines_tab,
        "online": online_tab, "top": top_tab, "cities": cities_tab, "cross": cross_tab,
    }
    return builders.get(tab, lambda _: html.Div())(df)


def _filtered(city):
    df = load_zomato_data()
    df = clean_zomato(df)
    if city and city != "ALL":
        df = df[df["city"] == city]
    return df


# ─── TAB BUILDERS ───

def ratings_tab(df):
    return [
        dcc.Graph(figure=hist_plot(df, "rating", bins=30, title="Rating Distribution"),
                 config={"displayModeBar": False}),
        html.Div([
            StatBadge("Mean", f"{df['rating'].mean():.2f}"),
            StatBadge("Median", f"{df['rating'].median():.2f}"),
            StatBadge("Std Dev", f"{df['rating'].std():.2f}"),
            StatBadge("Min", f"{df['rating'].min():.2f}"),
            StatBadge("Max", f"{df['rating'].max():.2f}"),
        ], className="stat-row"),
        dcc.Graph(figure=bar_plot(df, "rating_text", title="Rating Text Breakdown"),
                 config={"displayModeBar": False}),
    ]


def cost_tab(df):
    return [
        dcc.Graph(figure=hist_plot(df, "avg_cost", bins=50, title="Cost Distribution"),
                 config={"displayModeBar": False}),
        html.Div([
            StatBadge("Mean", f"\u20b9{df['avg_cost'].mean():.0f}"),
            StatBadge("Median", f"\u20b9{df['avg_cost'].median():.0f}"),
            StatBadge("Std Dev", f"\u20b9{df['avg_cost'].std():.0f}"),
        ], className="stat-row"),
        dcc.Graph(figure=bar_plot(df, "price_range", title="Price Range Distribution"),
                 config={"displayModeBar": False}),
    ]


def cuisines_tab(df):
    all_c = df["cuisines"].dropna().str.split(", ").explode().str.strip()
    top_c = all_c.value_counts().head(15).reset_index()
    top_c.columns = ["cuisine", "count"]
    fig = px.bar(top_c, y="cuisine", x="count", orientation="h",
                 template="plotly_white", color="count",
                 color_continuous_scale="Viridis", title="Top 15 Cuisines")
    fig.update_layout(height=480, margin=dict(l=20, r=20, t=50, b=20))
    fig.update_yaxes(autorange="reversed")

    df2 = df.copy()
    df2["cuisine_count"] = df2["cuisines"].dropna().str.split(", ").apply(len)
    fig2 = hist_plot(df2, "cuisine_count", bins=15, title="Cuisines per Restaurant")

    return [dcc.Graph(figure=fig, config={"displayModeBar": False}),
            dcc.Graph(figure=fig2, config={"displayModeBar": False})]


def online_tab(df):
    return [
        dbc.Row([
            dbc.Col([
                dcc.Graph(figure=bar_plot(df, "has_online_delivery", title="Online Delivery"),
                         config={"displayModeBar": False}),
                html.Div([
                    StatBadge("Yes", f"{df['has_online_delivery'].value_counts(normalize=True).get(True, 0)*100:.1f}%"),
                    StatBadge("No", f"{df['has_online_delivery'].value_counts(normalize=True).get(False, 0)*100:.1f}%"),
                ], className="stat-row"),
            ], md=6),
            dbc.Col(dcc.Graph(figure=box_plot(df, "avg_cost", color_col="has_online_delivery",
                                             title="Cost: Online vs Not"),
                             config={"displayModeBar": False}), md=6),
        ]),
        dbc.Row([
            dbc.Col(dcc.Graph(figure=bar_plot(df, "has_table_booking", title="Table Booking"),
                             config={"displayModeBar": False}), md=6),
            dbc.Col(dcc.Graph(figure=box_plot(df, "avg_cost", color_col="has_table_booking",
                                             title="Cost: Booking vs Not"),
                             config={"displayModeBar": False}), md=6),
        ]),
    ]


def top_tab(df):
    top_r = df[df["votes"] >= 100].sort_values("rating", ascending=False).head(20)
    if top_r.empty:
        return [html.Div("No data for current filter.", style={"color": "#94a3b8", "padding": "20px"})]
    fig = px.bar(top_r, y="name", x="rating", orientation="h",
                 template="plotly_white", color="rating",
                 color_continuous_scale="Viridis", title="Top 20 Rated (100+ votes)")
    fig.update_layout(height=480, margin=dict(l=20, r=20, t=50, b=20))
    fig.update_yaxes(autorange="reversed")

    top_v = df.sort_values("votes", ascending=False).head(20)
    fig2 = px.bar(top_v, y="name", x="votes", orientation="h",
                  template="plotly_white", color="votes",
                  color_continuous_scale="Magma", title="Top 20 Most Voted")
    fig2.update_layout(height=480, margin=dict(l=20, r=20, t=50, b=20))
    fig2.update_yaxes(autorange="reversed")

    return [dcc.Graph(figure=fig, config={"displayModeBar": False}),
            dcc.Graph(figure=fig2, config={"displayModeBar": False})]


def cities_tab(df):
    cc = df["city"].value_counts().head(15).reset_index()
    cc.columns = ["city", "count"]
    fig = px.bar(cc, y="city", x="count", orientation="h",
                 template="plotly_white", color="count",
                 color_continuous_scale="Blues", title="Top Cities by Count")
    fig.update_layout(height=440, margin=dict(l=20, r=20, t=50, b=20))
    fig.update_yaxes(autorange="reversed")

    ac = df.groupby("city")["avg_cost"].mean().sort_values(ascending=False).head(15).reset_index()
    fig2 = px.bar(ac, y="city", x="avg_cost", orientation="h",
                  template="plotly_white", color="avg_cost",
                  color_continuous_scale="Tealgrn", title="Most Expensive Cities")
    fig2.update_layout(height=440, margin=dict(l=20, r=20, t=50, b=20))
    fig2.update_yaxes(autorange="reversed")

    ar = df.groupby("city")["rating"].mean().sort_values(ascending=False).head(15).reset_index()
    fig3 = px.bar(ar, y="city", x="rating", orientation="h",
                  template="plotly_white", color="rating",
                  color_continuous_scale="Greens", title="Highest Rated Cities")
    fig3.update_layout(height=440, margin=dict(l=20, r=20, t=50, b=20))
    fig3.update_yaxes(autorange="reversed")

    return [
        dbc.Row([dbc.Col(dcc.Graph(figure=fig, config={"displayModeBar": False}), md=6),
                 dbc.Col(dcc.Graph(figure=fig2, config={"displayModeBar": False}), md=6)]),
        dbc.Row(dbc.Col(dcc.Graph(figure=fig3, config={"displayModeBar": False}), md=6)),
    ]


def cross_tab(df):
    corr_cols = ["rating", "avg_cost", "votes", "price_range"]
    corr_df = df[corr_cols].dropna()
    all_c = df["cuisines"].dropna().str.split(", ").explode().str.strip()
    top_cuisine = all_c.value_counts().index[0] if len(all_c) else "N/A"

    return [
        dbc.Row([
            dbc.Col(dcc.Graph(figure=scatter_plot(df, "avg_cost", "rating", title="Rating vs Cost"),
                             config={"displayModeBar": False}), md=6),
            dbc.Col(dcc.Graph(figure=scatter_plot(df, "votes", "rating", title="Rating vs Votes"),
                             config={"displayModeBar": False}), md=6),
        ]),
        dbc.Row(dbc.Col(dcc.Graph(figure=corr_heatmap(corr_df), config={"displayModeBar": False}), md=8)),
        html.Ul([
            html.Li(f"Average Rating: {df['rating'].mean():.2f} / 5"),
            html.Li(f"Average Cost for Two: \u20b9{df['avg_cost'].mean():.0f}"),
            html.Li(f"Online Delivery: {df['has_online_delivery'].value_counts(normalize=True).get(True, 0)*100:.1f}%"),
            html.Li(f"Table Booking: {df['has_table_booking'].value_counts(normalize=True).get(True, 0)*100:.1f}%"),
            html.Li(f"Rating-Cost Correlation: {df[['rating', 'avg_cost']].corr().iloc[0,1]:.3f}"),
            html.Li(f"Rating-Votes Correlation: {df[['rating', 'votes']].corr().iloc[0,1]:.3f}"),
            html.Li(f"Most Popular Cuisine: {top_cuisine}"),
        ], className="insights-list"),
    ]


@callback(
    Output("download-zomato-report", "data"),
    Output("zomato-report-msg", "children"),
    Input("zomato-report-btn", "n_clicks"),
    State("city-filter", "value"),
    prevent_initial_call=True,
)
def gen_zomato_report(n, city):
    df = _filtered(city)
    plots = ""
    plots += _fig_to_html(hist_plot(df, "rating", bins=30))
    plots += _fig_to_html(hist_plot(df, "avg_cost", bins=50))

    all_c = df["cuisines"].dropna().str.split(", ").explode().str.strip()
    top_c = all_c.value_counts().head(15).reset_index()
    top_c.columns = ["cuisine", "count"]
    figc = px.bar(top_c, y="cuisine", x="count", orientation="h",
                  template="plotly_white", color="count",
                  color_continuous_scale="Viridis")
    figc.update_layout(height=400, margin=dict(l=20, r=20, t=20, b=20))
    figc.update_yaxes(autorange="reversed")
    plots += _fig_to_html(figc)

    plots += _fig_to_html(corr_heatmap(df[["rating", "avg_cost", "votes", "price_range"]].dropna()))

    ht = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Zomato EDA Report</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
    body {{ font-family: 'Inter', Arial, sans-serif; max-width: 1000px; margin: 20px auto; padding: 20px; background: #f5f6fa; }}
    h1 {{ color: #E23744; font-weight: 700; }}
    .card {{ background: white; border-radius: 12px; padding: 24px; margin: 20px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
    .m {{ display: inline-block; margin: 8px; padding: 16px 24px; background: #fff0f0; border-radius: 12px; text-align: center; min-width: 140px; }}
    .m .v {{ font-size: 26px; font-weight: 800; color: #E23744; }}
    .m .l {{ font-size: 10px; text-transform: uppercase; color: #94a3b8; letter-spacing: 1px; }}
</style></head>
<body>
    <h1>Zomato EDA Report</h1>
    <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &middot; {df.shape[0]:,} restaurants</p>
    <p>City filter: {city if city and city != 'ALL' else 'All Cities'}</p>
    <hr/>
    <div class="card">
        <div class="m"><div class="v">{df.shape[0]:,}</div><div class="l">Restaurants</div></div>
        <div class="m"><div class="v">{df['rating'].mean():.2f}</div><div class="l">Avg Rating</div></div>
        <div class="m"><div class="v">\u20b9{df['avg_cost'].mean():.0f}</div><div class="l">Avg Cost</div></div>
        <div class="m"><div class="v">{df['votes'].sum():,}</div><div class="l">Total Votes</div></div>
    </div>
    {plots}
</body></html>"""
    return dict(content=ht, filename="zomato_eda_report.html"), html.Span("\u2705 Report ready", style={"color": "#10b981", "fontWeight": "500"})


# ─── RUN ───
if __name__ == "__main__":
    app.run(debug=True, port=8050)
