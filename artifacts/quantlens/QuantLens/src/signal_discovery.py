"""
QuantLens - Signal Discovery Engine
Hypothesis-testing framework for quantitative signal evaluation.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from typing import List, Dict, Optional

PLOTLY_TEMPLATE = "plotly_dark"
PRIMARY_COLOR   = "#00D4FF"
ACCENT_COLOR    = "#FF6B35"
GREEN           = "#00C853"
RED             = "#FF1744"

HORIZONS = [3, 6]  # forward candles to evaluate


# ─── Signal Definitions ──────────────────────────────────────────────────────

def _signal_rsi_oversold(df: pd.DataFrame) -> pd.Series:
    return df["RSI"] < 30

def _signal_rsi_overbought(df: pd.DataFrame) -> pd.Series:
    return df["RSI"] > 70

def _signal_ema_bullish(df: pd.DataFrame) -> pd.Series:
    return df["EMA_10"] > df["EMA_20"]

def _signal_ema_bearish(df: pd.DataFrame) -> pd.Series:
    return df["EMA_10"] < df["EMA_20"]

def _signal_high_volume(df: pd.DataFrame) -> pd.Series:
    return df["volume"] > 2 * df["volume_ma"]

SIGNAL_REGISTRY: Dict[str, callable] = {
    "RSI < 30 (Oversold)":      _signal_rsi_oversold,
    "RSI > 70 (Overbought)":    _signal_rsi_overbought,
    "EMA10 > EMA20 (Bull Trend)": _signal_ema_bullish,
    "EMA10 < EMA20 (Bear Trend)": _signal_ema_bearish,
    "Volume > 2× Avg":          _signal_high_volume,
}


# ─── Signal Evaluation ────────────────────────────────────────────────────────

def evaluate_signal(
    df: pd.DataFrame,
    signal_func: callable,
    horizons: List[int] = HORIZONS,
) -> Dict:
    """
    Evaluate one signal: count occurrences, compute win rates and return stats
    for each forward horizon.
    """
    df = df.copy()
    mask = signal_func(df)

    result = {
        "occurrences": int(mask.sum()),
        "occurrence_rate_pct": round(100 * mask.mean(), 2),
    }

    for h in horizons:
        fwd_col = f"fwd_ret_{h}"
        df[fwd_col] = df["close"].shift(-h) / df["close"] - 1

        hits = df.loc[mask, fwd_col].dropna()
        if len(hits) == 0:
            result[f"win_rate_{h}c"]    = np.nan
            result[f"avg_ret_{h}c"]     = np.nan
            result[f"median_ret_{h}c"]  = np.nan
            result[f"std_ret_{h}c"]     = np.nan
            continue

        result[f"win_rate_{h}c"]   = round(100 * (hits > 0).mean(), 2)
        result[f"avg_ret_{h}c"]    = round(hits.mean() * 100, 4)
        result[f"median_ret_{h}c"] = round(hits.median() * 100, 4)
        result[f"std_ret_{h}c"]    = round(hits.std() * 100, 4)

    return result


def evaluate_all_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluate every registered signal on the DataFrame.
    Returns a ranked summary table.
    """
    rows = []
    for name, func in SIGNAL_REGISTRY.items():
        try:
            stats = evaluate_signal(df, func)
            stats["signal"] = name
            rows.append(stats)
        except Exception as e:
            print(f"[signal_discovery] Failed signal '{name}': {e}")

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    cols = ["signal", "occurrences", "occurrence_rate_pct"] + [
        c for c in result.columns
        if c not in ("signal", "occurrences", "occurrence_rate_pct")
    ]
    result = result[cols]

    primary_horizon = HORIZONS[0]
    sort_col = f"avg_ret_{primary_horizon}c"
    if sort_col in result.columns:
        result = result.sort_values(sort_col, ascending=False)

    result.reset_index(drop=True, inplace=True)
    return result


# ─── Signal Charts ────────────────────────────────────────────────────────────

def fig_signal_win_rates(signal_table: pd.DataFrame, contract: str) -> go.Figure:
    if signal_table.empty:
        return go.Figure()

    h_cols = [c for c in signal_table.columns if c.startswith("win_rate_")]
    if not h_cols:
        return go.Figure()

    fig = go.Figure()
    colors = [PRIMARY_COLOR, ACCENT_COLOR]
    for idx, col in enumerate(h_cols):
        label = col.replace("win_rate_", "").replace("c", " candles")
        fig.add_trace(go.Bar(
            x=signal_table["signal"],
            y=signal_table[col],
            name=f"Win Rate {label}",
            marker_color=colors[idx % len(colors)],
            opacity=0.85,
        ))

    fig.add_hline(y=50, line_dash="dash", line_color="gray",
                  annotation_text="50% (breakeven)")

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{contract} — Signal Win Rates",
        xaxis_title="Signal",
        yaxis_title="Win Rate (%)",
        barmode="group",
        height=400,
        margin=dict(t=40, b=100, l=20, r=20),
        xaxis_tickangle=-30,
        legend=dict(orientation="h", y=1.02),
    )
    return fig


def fig_signal_avg_returns(signal_table: pd.DataFrame, contract: str) -> go.Figure:
    if signal_table.empty:
        return go.Figure()

    h_cols = [c for c in signal_table.columns if c.startswith("avg_ret_")]
    if not h_cols:
        return go.Figure()

    fig = go.Figure()
    colors = [PRIMARY_COLOR, ACCENT_COLOR]
    for idx, col in enumerate(h_cols):
        label = col.replace("avg_ret_", "").replace("c", " candles")
        fig.add_trace(go.Bar(
            x=signal_table["signal"],
            y=signal_table[col],
            name=f"Avg Ret {label}",
            marker_color=colors[idx % len(colors)],
            opacity=0.85,
        ))

    fig.add_hline(y=0, line_dash="solid", line_color="gray")

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{contract} — Signal Average Future Returns (%)",
        xaxis_title="Signal",
        yaxis_title="Avg Return (%)",
        barmode="group",
        height=400,
        margin=dict(t=40, b=100, l=20, r=20),
        xaxis_tickangle=-30,
        legend=dict(orientation="h", y=1.02),
    )
    return fig


def fig_signal_occurrences(signal_table: pd.DataFrame, contract: str) -> go.Figure:
    if signal_table.empty:
        return go.Figure()

    fig = go.Figure(go.Bar(
        x=signal_table["signal"],
        y=signal_table["occurrences"],
        marker_color=PRIMARY_COLOR,
        opacity=0.85,
        text=signal_table["occurrence_rate_pct"].apply(lambda x: f"{x:.1f}%"),
        textposition="outside",
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{contract} — Signal Occurrence Counts",
        xaxis_title="Signal",
        yaxis_title="Occurrences",
        height=380,
        margin=dict(t=40, b=100, l=20, r=20),
        xaxis_tickangle=-30,
    )
    return fig


def fig_rsi_distribution(df: pd.DataFrame, contract: str) -> go.Figure:
    rsi = df["RSI"].dropna()
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=rsi, nbinsx=70,
        marker_color=PRIMARY_COLOR, opacity=0.75, name="RSI",
    ))
    fig.add_vline(x=30, line_dash="dash", line_color="green",
                  annotation_text="Oversold (30)")
    fig.add_vline(x=70, line_dash="dash", line_color="red",
                  annotation_text="Overbought (70)")
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{contract} — RSI Distribution",
        xaxis_title="RSI",
        yaxis_title="Frequency",
        height=360,
        margin=dict(t=40, b=20, l=20, r=20),
    )
    return fig
