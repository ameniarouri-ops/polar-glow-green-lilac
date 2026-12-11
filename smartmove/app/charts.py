"""Plotly figures. Every series comes from a dataframe the caller already loaded."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from constants import ACTIVITY_COLORS, ACTIVITY_ORDER, ACTIVITY_SHORT, model_label


def _layout(fig: go.Figure, theme: str, height: int = 360) -> go.Figure:
    dark = theme != "light"
    text = "#E6F1FF" if dark else "#10233A"
    muted = "#8FA3B8" if dark else "#5C6E84"
    grid = "rgba(143,163,184,0.16)" if dark else "rgba(16,35,58,0.08)"
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "IBM Plex Sans, Segoe UI, sans-serif", "color": text, "size": 12},
        margin={"l": 8, "r": 8, "t": 28, "b": 8},
        legend={
            "orientation": "h",
            "y": 1.14,
            "x": 0,
            "font": {"size": 12, "color": muted},
        },
        hoverlabel={
            "bgcolor": "#0D1B2A" if dark else "#10233A",
            "bordercolor": "rgba(45,212,191,0.45)",
            "font": {"color": "#E6F1FF", "family": "IBM Plex Sans, sans-serif"},
        },
    )
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, tickfont={"color": muted}, title_font={"color": muted})
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, tickfont={"color": muted}, title_font={"color": muted})
    return fig


def performance_snapshot(metrics: pd.DataFrame, theme: str, best_key: str) -> go.Figure:
    fig = go.Figure()
    x = [model_label(key) for key in metrics["model"]]
    colors = ["#2DD4BF" if key == best_key else "#3B82F6" for key in metrics["model"]]
    fig.add_bar(
        name="Accuracy",
        x=x,
        y=metrics["accuracy"] * 100,
        marker_color=colors,
        hovertemplate="%{x}<br>Accuracy %{y:.2f}%<extra></extra>",
    )
    fig.add_bar(
        name="Macro F1",
        x=x,
        y=metrics["f1_macro"] * 100,
        marker_color="#22D3EE",
        opacity=0.85,
        hovertemplate="%{x}<br>Macro F1 %{y:.2f}%<extra></extra>",
    )
    fig.update_layout(barmode="group", yaxis_title="Percent")
    return _layout(fig, theme, 340)


def metric_bars(
    metrics: pd.DataFrame,
    column: str,
    theme: str,
    best_key: str,
    title: str,
    *,
    as_percent: bool = False,
) -> go.Figure:
    values = metrics[column] * (100 if as_percent else 1)
    suffix = "%" if as_percent else " s"
    fig = go.Figure()
    fig.add_bar(
        x=[model_label(key) for key in metrics["model"]],
        y=values,
        marker_color=["#2DD4BF" if key == best_key else "#3B82F6" for key in metrics["model"]],
        hovertemplate="%{x}<br>%{y:.2f}" + suffix + "<extra></extra>",
    )
    fig.update_layout(
        title={"text": title, "font": {"size": 14}},
        yaxis_title="Percent" if as_percent else "Seconds",
    )
    return _layout(fig, theme, 320)


def validation_glance(metrics: pd.DataFrame, cv: pd.DataFrame, theme: str) -> go.Figure:
    merged = metrics.merge(cv[["model", "cv_f1_macro"]], on="model", how="inner")
    x = [model_label(key) for key in merged["model"]]
    fig = go.Figure()
    fig.add_bar(
        name="Grouped CV macro F1",
        x=x,
        y=merged["cv_f1_macro"] * 100,
        marker_color="#3B82F6",
        hovertemplate="%{x}<br>CV macro F1 %{y:.2f}%<extra></extra>",
    )
    fig.add_bar(
        name="Official test macro F1",
        x=x,
        y=merged["f1_macro"] * 100,
        marker_color="#2DD4BF",
        hovertemplate="%{x}<br>Test macro F1 %{y:.2f}%<extra></extra>",
    )
    fig.update_layout(barmode="group", yaxis_title="Percent")
    return _layout(fig, theme, 340)


def activity_coverage(train_counts: pd.DataFrame, test_counts: pd.DataFrame, theme: str) -> go.Figure:
    order = ACTIVITY_ORDER
    train_map = dict(zip(train_counts["activity"], train_counts["windows"]))
    test_map = dict(zip(test_counts["activity"], test_counts["windows"]))
    x = [ACTIVITY_SHORT[name] for name in order]
    fig = go.Figure()
    fig.add_bar(
        name="Training",
        x=x,
        y=[train_map.get(name, 0) for name in order],
        marker_color="#3B82F6",
        hovertemplate="%{x}<br>Training %{y}<extra></extra>",
    )
    fig.add_bar(
        name="Official test",
        x=x,
        y=[test_map.get(name, 0) for name in order],
        marker_color="#2DD4BF",
        hovertemplate="%{x}<br>Test %{y}<extra></extra>",
    )
    fig.update_layout(barmode="group", yaxis_title="Windows")
    return _layout(fig, theme, 340)


def confusion_heatmap(matrix: pd.DataFrame, theme: str, normalized: bool = False) -> go.Figure:
    values = matrix.to_numpy(dtype=float)
    if normalized:
        totals = values.sum(axis=1, keepdims=True)
        totals[totals == 0] = 1
        values = values / totals
        text = [[f"{cell:.0%}" for cell in row] for row in values]
        colorbar_title = "Row share"
        hover = "True %{y}<br>Predicted %{x}<br>%{text}<extra></extra>"
    else:
        text = [[str(int(cell)) for cell in row] for row in values]
        colorbar_title = "Windows"
        hover = "True %{y}<br>Predicted %{x}<br>%{text} windows<extra></extra>"
    labels = [ACTIVITY_SHORT.get(name, name) for name in matrix.index]
    fig = go.Figure(
        data=go.Heatmap(
            z=values,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            hovertemplate=hover,
            colorscale=[[0, "#10263A"], [1, "#2DD4BF"]],
            colorbar={"title": colorbar_title},
        )
    )
    fig.update_layout(xaxis_title="Predicted", yaxis_title="True")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, theme, 420)


def per_class_f1_heatmap(table: pd.DataFrame, theme: str) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=table.to_numpy(dtype=float) * 100,
            x=[ACTIVITY_SHORT.get(name, name) for name in table.columns],
            y=list(table.index),
            text=[[f"{cell * 100:.1f}" for cell in row] for row in table.to_numpy(dtype=float)],
            texttemplate="%{text}",
            colorscale=[[0, "#10263A"], [1, "#22D3EE"]],
            colorbar={"title": "F1 %"},
            hovertemplate="%{y}<br>%{x}<br>F1 %{z:.2f}%<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, theme, 380)


def feature_histogram(values: pd.Series, activities: pd.Series, theme: str) -> go.Figure:
    fig = go.Figure()
    for activity in ACTIVITY_ORDER:
        mask = activities == activity
        fig.add_histogram(
            x=values[mask],
            name=ACTIVITY_SHORT[activity],
            marker_color=ACTIVITY_COLORS[activity],
            opacity=0.72,
            nbinsx=30,
        )
    fig.update_layout(barmode="overlay", xaxis_title=str(values.name), yaxis_title="Windows")
    return _layout(fig, theme, 360)


def correlation_heatmap(frame: pd.DataFrame, theme: str) -> go.Figure:
    corr = frame.corr(numeric_only=True)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.to_numpy(),
            x=list(corr.columns),
            y=list(corr.index),
            zmin=-1,
            zmax=1,
            colorscale=[[0, "#3B82F6"], [0.5, "#0D1B2A"], [1, "#2DD4BF"]],
            colorbar={"title": "r"},
            hovertemplate="%{y} vs %{x}<br>r=%{z:.2f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, theme, 420)


def importance_bars(frame: pd.DataFrame, theme: str) -> go.Figure:
    plot = frame.iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=plot["importance_mean"],
            y=plot["feature"],
            orientation="h",
            marker_color="#2DD4BF",
            error_x={"type": "data", "array": plot["importance_std"], "color": "#8FA3B8"},
            hovertemplate="%{y}<br>Mean drop %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Mean macro-F1 drop when shuffled", yaxis_title="")
    return _layout(fig, theme, 520)


def coefficient_bars(names: list[str], magnitudes: np.ndarray, theme: str) -> go.Figure:
    order = np.argsort(magnitudes)[-15:]
    fig = go.Figure(
        go.Bar(
            x=magnitudes[order],
            y=[names[i] for i in order],
            orientation="h",
            marker_color="#3B82F6",
            hovertemplate="%{y}<br>Mean |coefficient| %{x:.3f}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Mean absolute coefficient (standardized features)", yaxis_title="")
    return _layout(fig, theme, 480)


def selection_bars(frame: pd.DataFrame, theme: str) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=frame["features"].astype(str),
            y=frame["f1_macro"] * 100,
            marker_color=["#2DD4BF" if int(n) == 561 else "#3B82F6" for n in frame["features"]],
            hovertemplate="%{x} features<br>CV macro F1 %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Features kept by SelectKBest", yaxis_title="Grouped CV macro F1 (%)")
    return _layout(fig, theme, 320)


def distribution_bars(counts: pd.Series, theme: str, title: str) -> go.Figure:
    order = [name for name in ACTIVITY_ORDER if name in counts.index]
    fig = go.Figure(
        go.Bar(
            x=[ACTIVITY_SHORT[name] for name in order],
            y=[int(counts[name]) for name in order],
            marker_color=[ACTIVITY_COLORS[name] for name in order],
            hovertemplate="%{x}<br>%{y} windows<extra></extra>",
        )
    )
    fig.update_layout(title={"text": title, "font": {"size": 14}}, yaxis_title="Windows")
    return _layout(fig, theme, 320)


def decision_chart(labels: list[str], scores: list[float], theme: str) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=[ACTIVITY_SHORT[name] for name in labels],
            y=scores,
            marker_color=[ACTIVITY_COLORS[name] for name in labels],
            hovertemplate="%{x}<br>Decision score %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": "Uncalibrated decision scores", "font": {"size": 14}},
        yaxis_title="Decision function",
    )
    return _layout(fig, theme, 300)


def subject_errors(frame: pd.DataFrame, theme: str) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=frame["subject"].astype(str),
            y=frame["error_rate"] * 100,
            marker_color="#F59E0B",
            customdata=np.stack([frame["errors"], frame["windows"]], axis=1),
            hovertemplate="Subject %{x}<br>Error rate %{y:.1f}%<br>%{customdata[0]} / %{customdata[1]} windows<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Test subject id", yaxis_title="Error rate (%)")
    return _layout(fig, theme, 320)


def pair_bars(pairs: pd.DataFrame, theme: str) -> go.Figure:
    plot = pairs.iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=plot["windows"],
            y=plot["pair"],
            orientation="h",
            marker_color="#22D3EE",
            hovertemplate="%{y}<br>%{x} windows<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Official test windows", yaxis_title="")
    return _layout(fig, theme, 360)
