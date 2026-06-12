"""
QuantLens - Market Research Engine
Computes time-based analytics and produces Plotly visualizations.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

PLOTLY_TEMPLATE = "plotly_dark"
PRIMARY_COLOR   = "#00D4FF"
ACCENT_COLOR    = "#FF6B35"
GREEN           = "#00C853"
RED             = "#FF1744"
NEUTRAL         = "#9E9E9E"


# ─── Return Aggregations ─────────────────────────────────────────────────────

def compute_hourly_returns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["hour"] = d["datetime"].dt.hour
    hourly = d.groupby("hour")["return_1"].agg(
        avg_return="mean",
        median_return="median",
        std_return="std",
        count="count",
    ).reset_index()
    return hourly


def compute_daily_returns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["date"] = d["datetime"].dt.date
    daily = d.groupby("date")["close"].agg(
        open=lambda x: x.iloc[0],
        close=lambda x: x.iloc[-1],
        high="max",
        low="min",
        volume="sum" if False else lambda x: x.sum(),
    )
    daily["daily_return"] = daily["close"].pct_change()
    return daily.reset_index()


def compute_monthly_returns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    # Strip timezone before converting to Period to avoid UserWarning
    dt_naive = d["datetime"].dt.tz_localize(None) if d["datetime"].dt.tz is None else d["datetime"].dt.tz_convert(None)
    d["month"] = dt_naive.dt.to_period("M")
    monthly = d.groupby("month")["close"].agg(
        open=lambda x: x.iloc[0],
        close=lambda x: x.iloc[-1],
    ).reset_index()
    monthly["monthly_return"] = monthly["close"].pct_change()
    monthly["month_str"] = monthly["month"].astype(str)
    return monthly


def compute_hourly_volatility(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["hour"] = d["datetime"].dt.hour
    vol = d.groupby("hour")["return_1"].std().reset_index()
    vol.columns = ["hour", "volatility"]
    return vol


def compute_hourly_volume(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["hour"] = d["datetime"].dt.hour
    vol = d.groupby("hour")["volume"].agg(
        avg_volume="mean",
        total_volume="sum",
        count="count",
    ).reset_index()
    return vol


def compute_weekday_stats(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    d["weekday"] = d["datetime"].dt.dayofweek
    stats = d.groupby("weekday").agg(
        avg_return=("return_1", "mean"),
        volatility=("return_1", "std"),
        avg_volume=("volume", "mean"),
        count=("return_1", "count"),
    ).reset_index()
    stats["day_name"] = stats["weekday"].apply(lambda x: day_names[x])
    return stats


# ─── Research Questions ───────────────────────────────────────────────────────

def research_summary(df: pd.DataFrame) -> dict:
    """Answer the standard research questions for a contract."""
    hourly_ret  = compute_hourly_returns(df)
    hourly_vol  = compute_hourly_volatility(df)
    hourly_vol2 = compute_hourly_volume(df)
    weekday     = compute_weekday_stats(df)

    if hourly_ret.empty:
        return {}

    best_hour_ret  = int(hourly_ret.loc[hourly_ret["avg_return"].idxmax(), "hour"])
    best_hour_vol  = int(hourly_vol.loc[hourly_vol["volatility"].idxmax(), "hour"])
    best_hour_vol2 = int(hourly_vol2.loc[hourly_vol2["avg_volume"].idxmax(), "hour"])
    best_weekday   = weekday.loc[weekday["avg_return"].idxmax(), "day_name"] if not weekday.empty else "N/A"
    most_volatile_day = weekday.loc[weekday["volatility"].idxmax(), "day_name"] if not weekday.empty else "N/A"

    return {
        "best_return_hour":      best_hour_ret,
        "highest_vol_hour":      best_hour_vol,
        "highest_volume_hour":   best_hour_vol2,
        "best_weekday":          best_weekday,
        "most_volatile_weekday": most_volatile_day,
    }


# ─── Plotly Figures ──────────────────────────────────────────────────────────

def fig_price_history(df: pd.DataFrame, contract: str) -> go.Figure:
    """
    3-panel chart:
      Row 1 — Candlestick (OHLC price only, no overlays)
      Row 2 — SMA 20 indicator panel (amber line + distance-from-price fill)
      Row 3 — Volume histogram (gradient bars, own axis)
    """
    # Down-sample for render performance on large datasets
    step = max(1, len(df) // 3000)
    sdf  = df.iloc[::step].copy()

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.58, 0.22, 0.20],
        vertical_spacing=0.025,
        subplot_titles=("", "SMA 20", "Volume"),
    )

    # ── Panel 1: Candlestick ─────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=sdf["datetime"],
        open=sdf["open"], high=sdf["high"],
        low=sdf["low"],   close=sdf["close"],
        name="OHLC Price",
        increasing=dict(line=dict(color=GREEN, width=1), fillcolor=GREEN),
        decreasing=dict(line=dict(color=RED,   width=1), fillcolor=RED),
        whiskerwidth=0.3,
    ), row=1, col=1)

    # ── Panel 2: SMA 20 ──────────────────────────────────────────────────────
    SMA_COLOR = "#FFD740"   # amber — visually distinct from price

    if "SMA_20" in sdf.columns:
        sma = sdf["SMA_20"].bfill()

        # Shade area between price and SMA
        close = sdf["close"]
        above = np.where(close >= sma, sma, close)
        below = np.where(close <  sma, sma, close)

        fig.add_trace(go.Scatter(
            x=sdf["datetime"], y=sma,
            mode="lines",
            name="SMA 20",
            line=dict(color=SMA_COLOR, width=2),
            showlegend=True,
        ), row=2, col=1)

        # Highlight when price is above SMA (bullish zone)
        fig.add_trace(go.Scatter(
            x=pd.concat([sdf["datetime"], sdf["datetime"][::-1]]),
            y=pd.concat([close, sma[::-1]]),
            fill="toself",
            fillcolor="rgba(0,200,83,0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Price vs SMA",
            showlegend=False,
            hoverinfo="skip",
        ), row=2, col=1)

        # Overlay close price lightly on SMA panel for context
        fig.add_trace(go.Scatter(
            x=sdf["datetime"], y=sdf["close"],
            mode="lines",
            name="Close",
            line=dict(color="rgba(200,208,221,0.35)", width=1, dash="dot"),
            showlegend=False,
        ), row=2, col=1)

    # ── Panel 3: Volume ──────────────────────────────────────────────────────
    VOL_COLOR_UP   = "rgba(0,200,83,0.7)"
    VOL_COLOR_DOWN = "rgba(255,23,68,0.7)"
    vol_colors = [
        VOL_COLOR_UP if c >= o else VOL_COLOR_DOWN
        for c, o in zip(sdf["close"], sdf["open"])
    ]

    fig.add_trace(go.Bar(
        x=sdf["datetime"],
        y=sdf["volume"],
        name="Volume",
        marker_color=vol_colors,
        marker_line_width=0,
    ), row=3, col=1)

    # Volume MA overlay on volume panel
    if "volume_ma" in sdf.columns:
        fig.add_trace(go.Scatter(
            x=sdf["datetime"], y=sdf["volume_ma"],
            mode="lines",
            name="Vol MA 20",
            line=dict(color="#AB47BC", width=1.5, dash="dash"),
        ), row=3, col=1)

    # ── Layout ───────────────────────────────────────────────────────────────
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=dict(
            text=f"<b>{contract}</b>  ·  Price · SMA 20 · Volume",
            font=dict(size=15, color="#e8edf5"),
        ),
        xaxis_rangeslider_visible=False,
        height=620,
        margin=dict(t=50, b=20, l=60, r=20),
        showlegend=True,
        legend=dict(orientation="h", y=1.04, x=0, font=dict(size=11)),
        hovermode="x unified",
        plot_bgcolor="#0a0e1a",
        paper_bgcolor="#0a0e1a",
    )

    # Y-axis labels per panel
    fig.update_yaxes(title_text="Price",   title_font=dict(color="#8892a4"), row=1, col=1,
                     gridcolor="#1e2740", zerolinecolor="#1e2740")
    fig.update_yaxes(title_text="SMA 20",  title_font=dict(color=SMA_COLOR), row=2, col=1,
                     gridcolor="#1e2740", zerolinecolor="#1e2740")
    fig.update_yaxes(title_text="Volume",  title_font=dict(color="#AB47BC"), row=3, col=1,
                     gridcolor="#1e2740", zerolinecolor="#1e2740")
    fig.update_xaxes(gridcolor="#1e2740", showticklabels=False, row=1, col=1)
    fig.update_xaxes(gridcolor="#1e2740", showticklabels=False, row=2, col=1)
    fig.update_xaxes(gridcolor="#1e2740", row=3, col=1)
    return fig


def fig_return_distribution(df: pd.DataFrame, contract: str) -> go.Figure:
    ret = df["return_1"].dropna() * 100

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=ret, nbinsx=120, name="10-min Returns",
        marker_color=PRIMARY_COLOR, opacity=0.75,
    ))

    mu, sigma = ret.mean(), ret.std()
    x_range = np.linspace(ret.quantile(0.001), ret.quantile(0.999), 300)
    gaussian = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_range - mu) / sigma) ** 2)
    gaussian_scaled = gaussian * len(ret) * (ret.max() - ret.min()) / 120
    fig.add_trace(go.Scatter(
        x=x_range, y=gaussian_scaled,
        mode="lines", name="Normal Fit",
        line=dict(color=ACCENT_COLOR, width=2, dash="dash"),
    ))

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{contract} — Return Distribution (10-min)",
        xaxis_title="Return (%)",
        yaxis_title="Frequency",
        height=380,
        margin=dict(t=40, b=20, l=20, r=20),
    )
    return fig


def fig_hourly_return_heatmap(df: pd.DataFrame, contract: str) -> go.Figure:
    d = df.copy()
    d["hour"]    = d["datetime"].dt.hour
    d["weekday"] = d["datetime"].dt.dayofweek
    pivot = d.pivot_table(
        values="return_1", index="weekday", columns="hour",
        aggfunc="mean",
    )
    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    y_labels   = [day_labels[i] for i in pivot.index]

    fig = go.Figure(go.Heatmap(
        z=pivot.values * 100,
        x=[f"{h:02d}:00" for h in pivot.columns],
        y=y_labels,
        colorscale="RdYlGn",
        zmid=0,
        colorbar=dict(title="Avg Ret (%)"),
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{contract} — Avg Hourly Return Heatmap",
        xaxis_title="Hour (UTC)",
        yaxis_title="Weekday",
        height=320,
        margin=dict(t=40, b=20, l=60, r=20),
    )
    return fig


def fig_hourly_volatility_heatmap(df: pd.DataFrame, contract: str) -> go.Figure:
    d = df.copy()
    d["hour"]    = d["datetime"].dt.hour
    d["weekday"] = d["datetime"].dt.dayofweek
    pivot = d.pivot_table(
        values="return_1", index="weekday", columns="hour",
        aggfunc="std",
    )
    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    y_labels   = [day_labels[i] for i in pivot.index]

    fig = go.Figure(go.Heatmap(
        z=pivot.values * 100,
        x=[f"{h:02d}:00" for h in pivot.columns],
        y=y_labels,
        colorscale="Viridis",
        colorbar=dict(title="Volatility (%)"),
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{contract} — Hourly Volatility Heatmap",
        xaxis_title="Hour (UTC)",
        yaxis_title="Weekday",
        height=320,
        margin=dict(t=40, b=20, l=60, r=20),
    )
    return fig


def fig_weekday_performance(df: pd.DataFrame, contract: str) -> go.Figure:
    stats = compute_weekday_stats(df)

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Avg Return by Weekday", "Volatility by Weekday"))

    bar_colors = [GREEN if v >= 0 else RED for v in stats["avg_return"]]
    fig.add_trace(go.Bar(
        x=stats["day_name"],
        y=stats["avg_return"] * 100,
        name="Avg Return (%)",
        marker_color=bar_colors,
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=stats["day_name"],
        y=stats["volatility"] * 100,
        name="Volatility (%)",
        marker_color=PRIMARY_COLOR,
    ), row=1, col=2)

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{contract} — Weekday Performance",
        height=380,
        showlegend=False,
        margin=dict(t=50, b=20, l=20, r=20),
    )
    return fig


def fig_volume_by_hour(df: pd.DataFrame, contract: str) -> go.Figure:
    hourly_vol = compute_hourly_volume(df)

    fig = go.Figure(go.Bar(
        x=hourly_vol["hour"].apply(lambda h: f"{h:02d}:00"),
        y=hourly_vol["avg_volume"],
        marker_color=PRIMARY_COLOR,
        name="Avg Volume",
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{contract} — Average Volume by Hour (UTC)",
        xaxis_title="Hour",
        yaxis_title="Avg Volume",
        height=340,
        margin=dict(t=40, b=20, l=20, r=20),
    )
    return fig


def fig_monthly_returns(df: pd.DataFrame, contract: str) -> go.Figure:
    monthly = compute_monthly_returns(df)
    monthly = monthly.dropna(subset=["monthly_return"])

    colors = [GREEN if v >= 0 else RED for v in monthly["monthly_return"]]
    fig = go.Figure(go.Bar(
        x=monthly["month_str"],
        y=monthly["monthly_return"] * 100,
        marker_color=colors,
        name="Monthly Return (%)",
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{contract} — Monthly Returns (%)",
        xaxis_title="Month",
        yaxis_title="Return (%)",
        height=360,
        margin=dict(t=40, b=20, l=20, r=20),
        xaxis_tickangle=-45,
    )
    return fig
