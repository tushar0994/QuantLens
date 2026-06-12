"""
QuantLens — Backtesting Engine (Module 5)
Vectorized rule-based strategy backtester for futures OHLCV data.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dataclasses import dataclass, field
from typing import Optional

PLOTLY_TEMPLATE = "plotly_dark"
GREEN  = "#00C853"
RED    = "#FF1744"
CYAN   = "#00D4FF"
ORANGE = "#FF6B35"


# ─── Strategy Config ──────────────────────────────────────────────────────────

@dataclass
class StrategyConfig:
    initial_capital: float = 100_000.0
    transaction_cost_pct: float = 0.0005   # 0.05% per trade
    rsi_buy_threshold: float  = 30.0
    rsi_sell_threshold: float = 70.0
    use_ema_filter: bool = False
    ema_fast: int = 10
    ema_slow: int = 20
    position_size_pct: float = 1.0         # fraction of capital deployed per trade


# ─── Signal Generation ────────────────────────────────────────────────────────

def generate_signals(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """
    Generate long-only entry/exit signals based on RSI thresholds
    and optionally an EMA trend filter.

    Returns df with added columns:
        signal  : 1 = buy, -1 = sell, 0 = hold
        position: 1 = in trade, 0 = flat
    """
    df = df.copy()

    rsi_col = "RSI"
    if rsi_col not in df.columns or df[rsi_col].isna().all():
        raise ValueError("RSI feature not found. Run feature_engineering first.")

    buy_signal  = df[rsi_col] < cfg.rsi_buy_threshold
    sell_signal = df[rsi_col] > cfg.rsi_sell_threshold

    if cfg.use_ema_filter:
        fast_col = f"EMA_{cfg.ema_fast}"
        slow_col = f"EMA_{cfg.ema_slow}"
        if fast_col in df.columns and slow_col in df.columns:
            buy_signal  = buy_signal  & (df[fast_col] > df[slow_col])
            sell_signal = sell_signal & (df[fast_col] < df[slow_col])

    df["raw_buy"]  = buy_signal.astype(int)
    df["raw_sell"] = sell_signal.astype(int)

    # Vectorized position tracking
    position = np.zeros(len(df), dtype=int)
    in_trade = False
    for i in range(len(df)):
        if not in_trade and df["raw_buy"].iat[i]:
            in_trade = True
        elif in_trade and df["raw_sell"].iat[i]:
            in_trade = False
        position[i] = 1 if in_trade else 0

    df["position"] = position
    df["signal"]   = df["position"].diff().fillna(0).astype(int)
    df.drop(columns=["raw_buy", "raw_sell"], inplace=True)
    return df


# ─── Portfolio Simulation ─────────────────────────────────────────────────────

def run_backtest(df: pd.DataFrame, cfg: StrategyConfig) -> dict:
    """
    Simulate a long-only portfolio.

    Returns:
        A dict with:
            'equity_curve' : pd.Series indexed by datetime
            'drawdown'     : pd.Series indexed by datetime
            'trades'       : pd.DataFrame of individual trades
            'metrics'      : dict of performance statistics
    """
    df = generate_signals(df, cfg)

    capital    = cfg.initial_capital
    position_on = False
    entry_price = 0.0
    entry_time  = None
    entry_capital = 0.0

    equity_vals = np.full(len(df), capital)
    trades = []

    for i in range(len(df)):
        row = df.iloc[i]
        sig = row["signal"]
        price = row["close"]

        if sig == 1 and not position_on:
            # Enter long — deploy position_size_pct of capital
            size          = capital * cfg.position_size_pct
            entry_cost    = size * cfg.transaction_cost_pct
            entry_capital = size - entry_cost          # net notional in trade
            cash          = capital - size             # remaining uninvested cash
            capital       = cash                       # cash is now the running balance
            entry_price   = price
            position_on   = True
            entry_time    = row["datetime"]

        elif sig == -1 and position_on:
            # Exit long
            exit_price  = price
            pnl_pct     = (exit_price / entry_price) - 1
            gross_value = entry_capital * (exit_price / entry_price)
            exit_cost   = gross_value * cfg.transaction_cost_pct
            net_value   = gross_value - exit_cost
            capital    += net_value                    # add proceeds back to cash
            trades.append({
                "entry_time":  entry_time,
                "exit_time":   row["datetime"],
                "entry_price": entry_price,
                "exit_price":  exit_price,
                "pnl_pct":     pnl_pct,
                "pnl_abs":     net_value - entry_capital,
            })
            position_on = False
            entry_price = 0.0

        # Mark-to-market equity
        if position_on:
            position_mtm    = entry_capital * (price / entry_price)
            equity_vals[i]  = capital + position_mtm   # cash + current position value
        else:
            equity_vals[i]  = capital

    equity_curve = pd.Series(equity_vals, index=df["datetime"])
    peak         = equity_curve.cummax()
    drawdown     = (equity_curve - peak) / peak * 100

    trades_df = pd.DataFrame(trades)
    metrics   = _compute_metrics(equity_curve, trades_df, cfg)

    return {
        "equity_curve": equity_curve,
        "drawdown":     drawdown,
        "trades":       trades_df,
        "metrics":      metrics,
        "signals_df":   df,
    }


# ─── Performance Metrics ──────────────────────────────────────────────────────

def _compute_metrics(equity_curve: pd.Series, trades: pd.DataFrame, cfg: StrategyConfig) -> dict:
    returns = equity_curve.pct_change().dropna()
    total_ret = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1

    n_years = max((equity_curve.index[-1] - equity_curve.index[0]).days / 365.25, 1e-6)
    cagr    = (equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1 / n_years) - 1

    rf = 0.0
    # Annualise: 10-min bars → 52560 bars/year
    sharpe  = (returns.mean() - rf / 52560) / returns.std() * np.sqrt(52560) if returns.std() > 0 else 0
    neg_ret = returns[returns < 0]
    sortino = (returns.mean() - rf / 52560) / neg_ret.std() * np.sqrt(52560) if len(neg_ret) > 0 and neg_ret.std() > 0 else 0

    peak     = equity_curve.cummax()
    drawdown = (equity_curve - peak) / peak
    max_dd   = drawdown.min()

    if trades.empty:
        win_rate = profit_factor = avg_trade_ret = 0.0
        n_trades = 0
    else:
        wins    = trades[trades["pnl_pct"] > 0]
        losses  = trades[trades["pnl_pct"] <= 0]
        gross_p = wins["pnl_abs"].sum()   if len(wins)   > 0 else 0
        gross_l = losses["pnl_abs"].abs().sum() if len(losses) > 0 else 1e-9
        win_rate      = len(wins) / len(trades)
        profit_factor = gross_p / max(gross_l, 1e-9)
        avg_trade_ret = trades["pnl_pct"].mean()
        n_trades      = len(trades)

    return {
        "total_return_pct":  round(total_ret * 100, 2),
        "cagr_pct":          round(cagr * 100, 2),
        "sharpe_ratio":      round(sharpe, 3),
        "sortino_ratio":     round(sortino, 3),
        "max_drawdown_pct":  round(max_dd * 100, 2),
        "profit_factor":     round(profit_factor, 3),
        "win_rate_pct":      round(win_rate * 100, 2),
        "avg_trade_ret_pct": round(avg_trade_ret * 100, 4) if n_trades > 0 else 0,
        "n_trades":          n_trades,
        "final_capital":     round(equity_curve.iloc[-1], 2),
    }


# ─── Plotly Figures ───────────────────────────────────────────────────────────

def fig_equity_curve(result: dict, contract: str) -> go.Figure:
    equity   = result["equity_curve"]
    drawdown = result["drawdown"]
    cfg      = result.get("config")

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.03,
        subplot_titles=("Equity Curve", "Drawdown (%)"),
    )

    fig.add_trace(go.Scatter(
        x=equity.index, y=equity.values,
        mode="lines", name="Portfolio Value",
        line=dict(color=CYAN, width=2),
        fill="tozeroy", fillcolor="rgba(0,212,255,0.07)",
    ), row=1, col=1)

    fig.add_hline(
        y=equity.iloc[0], line_dash="dash", line_color="gray",
        annotation_text="Initial Capital", row=1, col=1,
    )

    fig.add_trace(go.Scatter(
        x=drawdown.index, y=drawdown.values,
        mode="lines", name="Drawdown",
        line=dict(color=RED, width=1.5),
        fill="tozeroy", fillcolor="rgba(255,23,68,0.15)",
    ), row=2, col=1)

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{contract} — Strategy Equity & Drawdown",
        height=520,
        margin=dict(t=50, b=20, l=20, r=20),
        showlegend=True,
        legend=dict(orientation="h", y=1.03),
    )
    fig.update_yaxes(title_text="Portfolio ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    return fig


def fig_trade_pnl(result: dict, contract: str) -> go.Figure:
    trades = result["trades"]
    if trades.empty:
        return go.Figure().update_layout(
            template=PLOTLY_TEMPLATE, title="No trades generated",
        )

    colors = [GREEN if v >= 0 else RED for v in trades["pnl_pct"]]
    fig = go.Figure(go.Bar(
        x=list(range(len(trades))),
        y=trades["pnl_pct"] * 100,
        marker_color=colors,
        name="Trade P&L (%)",
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{contract} — Individual Trade P&L (%)",
        xaxis_title="Trade #",
        yaxis_title="P&L (%)",
        height=340,
        margin=dict(t=40, b=20, l=20, r=20),
    )
    return fig
