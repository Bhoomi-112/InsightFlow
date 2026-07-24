import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

COLORS = px.colors.qualitative.Plotly
TEMPLATE = "plotly_white"
PX_KWARGS = dict(template=TEMPLATE, color_discrete_sequence=COLORS)


def _style_layout(fig, title=None, height=400):
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, weight=600), x=0.5),
        height=height,
        margin=dict(l=40, r=20, t=50, b=40),
        font=dict(family="Inter, sans-serif"),
        hovermode="closest",
    )
    return fig


def hist_plot(df, col, title=None, bins=30, color=None):
    fig = px.histogram(df, x=col, nbins=bins, color=color, marginal="rug", **PX_KWARGS)
    return _style_layout(fig, title or f"Distribution of {col}")


def bar_plot(df, col, title=None, top_n=20, orient="v"):
    counts = df[col].value_counts().head(top_n).reset_index()
    counts.columns = [col, "count"]
    if orient == "h":
        fig = px.bar(counts, y=col, x="count", orientation="h", **PX_KWARGS)
    else:
        fig = px.bar(counts, x=col, y="count", **PX_KWARGS)
    fig.update_xaxes(tickangle=-45)
    return _style_layout(fig, title or f"Top {top_n} in {col}", height=450)


def corr_heatmap(df, title="Correlation Heatmap"):
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        fig = go.Figure()
        fig.add_annotation(text="Not enough numeric columns", showarrow=False)
        return _style_layout(fig, title)
    corr = numeric_df.corr()
    fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                    color_continuous_scale="RdBu_r", zmin=-1, zmax=1, **PX_KWARGS)
    return _style_layout(fig, title, height=500)


def box_plot(df, col, title=None, color_col=None):
    fig = px.box(df, y=col, color=color_col, **PX_KWARGS)
    return _style_layout(fig, title or f"Boxplot of {col}")


def scatter_plot(df, x, y, color=None, size=None, title=None):
    fig = px.scatter(df, x=x, y=y, color=color, size=size, opacity=0.6, **PX_KWARGS)
    return _style_layout(fig, title or f"{x} vs {y}")


def pie_plot(df, col, title=None, top_n=8):
    counts = df[col].value_counts().head(top_n).reset_index()
    counts.columns = [col, "count"]
    others = df[col].value_counts().iloc[top_n:].sum()
    if others > 0:
        counts = pd.concat([
            counts,
            pd.DataFrame({col: ["Others"], "count": [others]})], ignore_index=True)
    fig = px.pie(counts, names=col, values="count", **PX_KWARGS)
    return _style_layout(fig, title or f"Distribution of {col}")


def missing_heatmap(df, title="Missing Values"):
    isna = df.isnull().astype(int).T
    fig = px.imshow(isna, aspect="auto",
                    color_continuous_scale=["#f0f2f6", "#EF553B"],
                    labels=dict(x="Row", y="Column", color="Missing"), **PX_KWARGS)
    return _style_layout(fig, title, height=300 + len(df.columns) * 12)


def _fig_to_html(fig):
    return fig.to_html(full_html=False, include_plotlyjs="cdn")
