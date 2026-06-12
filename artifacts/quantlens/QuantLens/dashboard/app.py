"""
QuantLens — AI-Powered Futures Market Research Platform
Bloomberg-style quantitative research terminal · 5-page dashboard
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import numpy as np

from src.data_loader         import load_all_contracts, data_quality_report
from src.feature_engineering import engineer_features
from src.market_research     import (
    research_summary,
    fig_price_history, fig_return_distribution,
    fig_hourly_return_heatmap, fig_hourly_volatility_heatmap,
    fig_weekday_performance, fig_volume_by_hour, fig_monthly_returns,
)
from src.signal_discovery    import (
    evaluate_all_signals,
    fig_signal_win_rates, fig_signal_avg_returns,
    fig_signal_occurrences, fig_rsi_distribution,
)
from src.backtester          import StrategyConfig, run_backtest, fig_equity_curve, fig_trade_pnl
from src.ml_model            import (
    train_and_evaluate, predict_latest,
    fig_confusion_matrix, fig_feature_importance,
    fig_cv_metrics, fig_probability_gauge,
)

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="QuantLens",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Dark Terminal Styling ────────────────────────────────────────────────────
st.markdown("""
<style>
  :root { --primary: #00D4FF; }
  .stApp { background-color: #0a0e1a; }
  section[data-testid="stSidebar"] { background-color: #0d1221; border-right: 1px solid #1e2740; }
  .metric-card {
    background: #111827;
    border: 1px solid #1e2740;
    border-left: 3px solid #00D4FF;
    border-radius: 6px;
    padding: 14px 18px;
    margin-bottom: 8px;
  }
  .metric-card h4 { color: #8892a4; font-size: 11px; letter-spacing: 1.2px; margin: 0 0 4px 0; text-transform: uppercase; }
  .metric-card h2 { color: #e8edf5; font-size: 26px; margin: 0; font-weight: 700; }
  .metric-card-green  { border-left-color: #00C853 !important; }
  .metric-card-red    { border-left-color: #FF1744 !important; }
  .metric-card-orange { border-left-color: #FF6B35 !important; }
  .insight-box {
    background: #111827;
    border: 1px solid #1e2740;
    border-left: 3px solid #FF6B35;
    border-radius: 6px;
    padding: 12px 16px;
    margin-bottom: 6px;
    color: #c8d0dd;
    font-size: 13px;
  }
  .section-header {
    color: #00D4FF;
    font-size: 11px;
    letter-spacing: 2px;
    text-transform: uppercase;
    border-bottom: 1px solid #1e2740;
    padding-bottom: 6px;
    margin: 20px 0 12px 0;
  }
  .prob-bullish {
    background: rgba(0,200,83,0.12);
    border: 1px solid rgba(0,200,83,0.4);
    border-radius: 8px;
    padding: 20px 24px;
    text-align: center;
  }
  .prob-bearish {
    background: rgba(255,23,68,0.12);
    border: 1px solid rgba(255,23,68,0.4);
    border-radius: 8px;
    padding: 20px 24px;
    text-align: center;
  }
  .prob-value { font-size: 52px; font-weight: 800; margin: 8px 0 4px; }
  .prob-label { font-size: 12px; letter-spacing: 2px; text-transform: uppercase; color: #8892a4; }
  .stSlider > div { padding: 0 4px; }
  div[data-testid="stDataFrame"] { border: 1px solid #1e2740; border-radius: 6px; }
  .perf-table td { font-family: monospace; }
</style>
""", unsafe_allow_html=True)


# ─── Data Loading ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading market data…")
def get_data():
    raw  = load_all_contracts()
    feat = {k: engineer_features(v) for k, v in raw.items()}
    qr   = data_quality_report(raw)
    return feat, qr


data_dict, quality_report = get_data()
CONTRACT_LIST = list(data_dict.keys())

if not CONTRACT_LIST:
    st.error("No market data could be loaded. Check that FFc1.csv and SRAc1.csv exist in data/.")
    st.stop()


# ─── Sidebar ─────────────────────────────────────────────────────────────────
PAGES = [
    "Market Overview",
    "Research Analytics",
    "Signal Discovery",
    "Strategy Lab",
    "AI Predictor",
]

with st.sidebar:
    st.markdown("## 📈 QuantLens")
    st.markdown("<small style='color:#8892a4'>Futures Market Research Terminal</small>",
                unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio("Navigation", PAGES, label_visibility="collapsed")

    st.markdown("---")
    st.markdown("<p class='section-header'>Contract</p>", unsafe_allow_html=True)
    selected_contract = st.selectbox(
        "Select Contract", CONTRACT_LIST, label_visibility="collapsed",
    )

    st.markdown("<p class='section-header'>Date Range</p>", unsafe_allow_html=True)
    df_full  = data_dict[selected_contract]
    min_date = df_full["datetime"].dt.date.min()
    max_date = df_full["datetime"].dt.date.max()

    date_range = st.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        label_visibility="collapsed",
    )
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        date_start, date_end = date_range
    else:
        date_start, date_end = min_date, max_date

    st.markdown("---")
    st.markdown("<small style='color:#8892a4'>Data: 2022–2025 · 10-min OHLCV</small>",
                unsafe_allow_html=True)


# ─── Filtered DataFrame ───────────────────────────────────────────────────────
df = df_full[
    (df_full["datetime"].dt.date >= date_start) &
    (df_full["datetime"].dt.date <= date_end)
].copy()

if df.empty:
    st.error("No data in selected date range.")
    st.stop()


# ─── Helpers ──────────────────────────────────────────────────────────────────
def kpi(col, label, value, suffix="", accent=""):
    extra = f"metric-card-{accent}" if accent else ""
    col.markdown(f"""
    <div class='metric-card {extra}'>
      <h4>{label}</h4>
      <h2>{value}{suffix}</h2>
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — Market Overview
# ═══════════════════════════════════════════════════════════════════════════════
if page == "Market Overview":
    st.markdown(f"## {selected_contract} — Market Overview")
    st.markdown(f"<small style='color:#8892a4'>{date_start} → {date_end} · {len(df):,} bars</small>",
                unsafe_allow_html=True)

    last_close  = df["close"].iloc[-1]
    first_close = df["close"].iloc[0]
    period_ret  = (last_close / first_close - 1) * 100
    vol_ann     = df["return_1"].dropna().std() * np.sqrt(52560) * 100
    total_vol   = df["volume"].sum()
    avg_atr     = df["ATR"].dropna().mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    kpi(c1, "Last Close",      f"{last_close:,.4f}")
    kpi(c2, "Period Return",   f"{period_ret:+.2f}", "%",
        "green" if period_ret >= 0 else "red")
    kpi(c3, "Ann. Volatility", f"{vol_ann:.1f}", "%")
    kpi(c4, "Avg ATR",         f"{avg_atr:.4f}")
    kpi(c5, "Total Volume",    f"{total_vol:,.0f}")

    st.markdown("<p class='section-header'>Price History</p>", unsafe_allow_html=True)
    st.plotly_chart(fig_price_history(df, selected_contract), width="stretch")

    st.markdown("<p class='section-header'>Data Quality Report</p>", unsafe_allow_html=True)
    st.dataframe(quality_report, width="stretch", hide_index=True)

    st.markdown("<p class='section-header'>Monthly Returns</p>", unsafe_allow_html=True)
    st.plotly_chart(fig_monthly_returns(df, selected_contract), width="stretch")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — Research Analytics
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Research Analytics":
    st.markdown(f"## {selected_contract} — Research Analytics")
    st.markdown(f"<small style='color:#8892a4'>{date_start} → {date_end} · {len(df):,} bars</small>",
                unsafe_allow_html=True)

    insights = research_summary(df)
    if insights:
        st.markdown("<p class='section-header'>Research Insights</p>", unsafe_allow_html=True)
        i1, i2 = st.columns(2)
        with i1:
            st.markdown(f"<div class='insight-box'>⏰ <b>Highest Avg Return Hour:</b> {insights['best_return_hour']:02d}:00 UTC</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='insight-box'>📊 <b>Highest Volatility Hour:</b> {insights['highest_vol_hour']:02d}:00 UTC</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='insight-box'>📦 <b>Highest Volume Hour:</b> {insights['highest_volume_hour']:02d}:00 UTC</div>", unsafe_allow_html=True)
        with i2:
            st.markdown(f"<div class='insight-box'>📅 <b>Best Performing Weekday:</b> {insights['best_weekday']}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='insight-box'>⚡ <b>Most Volatile Weekday:</b> {insights['most_volatile_weekday']}</div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("<p class='section-header'>Return Distribution</p>", unsafe_allow_html=True)
        st.plotly_chart(fig_return_distribution(df, selected_contract), width="stretch")
    with col_b:
        st.markdown("<p class='section-header'>Volume by Hour</p>", unsafe_allow_html=True)
        st.plotly_chart(fig_volume_by_hour(df, selected_contract), width="stretch")

    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("<p class='section-header'>Hourly Return Heatmap</p>", unsafe_allow_html=True)
        st.plotly_chart(fig_hourly_return_heatmap(df, selected_contract), width="stretch")
    with col_d:
        st.markdown("<p class='section-header'>Hourly Volatility Heatmap</p>", unsafe_allow_html=True)
        st.plotly_chart(fig_hourly_volatility_heatmap(df, selected_contract), width="stretch")

    st.markdown("<p class='section-header'>Weekday Performance</p>", unsafe_allow_html=True)
    st.plotly_chart(fig_weekday_performance(df, selected_contract), width="stretch")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — Signal Discovery
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Signal Discovery":
    st.markdown(f"## {selected_contract} — Signal Discovery")
    st.markdown(f"<small style='color:#8892a4'>{date_start} → {date_end} · {len(df):,} bars</small>",
                unsafe_allow_html=True)

    @st.cache_data(show_spinner="Evaluating signals…")
    def run_signals(contract: str, start, end):
        fdf = data_dict[contract]
        fdf = fdf[(fdf["datetime"].dt.date >= start) & (fdf["datetime"].dt.date <= end)]
        return evaluate_all_signals(fdf)

    signal_table = run_signals(selected_contract, date_start, date_end)

    if signal_table.empty:
        st.warning("No signal data available.")
    else:
        st.markdown("<p class='section-header'>Ranked Signal Table</p>", unsafe_allow_html=True)
        st.dataframe(
            signal_table.style.format({c: "{:.2f}" for c in signal_table.select_dtypes("float").columns}),
            width="stretch", hide_index=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("<p class='section-header'>Win Rates by Horizon</p>", unsafe_allow_html=True)
            st.plotly_chart(fig_signal_win_rates(signal_table, selected_contract), width="stretch")
        with col_b:
            st.markdown("<p class='section-header'>Avg Future Returns</p>", unsafe_allow_html=True)
            st.plotly_chart(fig_signal_avg_returns(signal_table, selected_contract), width="stretch")

        col_c, col_d = st.columns(2)
        with col_c:
            st.markdown("<p class='section-header'>Signal Occurrences</p>", unsafe_allow_html=True)
            st.plotly_chart(fig_signal_occurrences(signal_table, selected_contract), width="stretch")
        with col_d:
            st.markdown("<p class='section-header'>RSI Distribution</p>", unsafe_allow_html=True)
            st.plotly_chart(fig_rsi_distribution(df, selected_contract), width="stretch")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — Strategy Lab
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Strategy Lab":
    st.markdown(f"## {selected_contract} — Strategy Lab")
    st.markdown(f"<small style='color:#8892a4'>Configure and backtest rule-based strategies · Long-only · {len(df):,} bars</small>",
                unsafe_allow_html=True)

    # ── Strategy Controls ─────────────────────────────────────────────────────
    st.markdown("<p class='section-header'>Strategy Configuration</p>", unsafe_allow_html=True)
    ctrl1, ctrl2, ctrl3 = st.columns(3)

    with ctrl1:
        st.markdown("**RSI Thresholds**")
        rsi_buy  = st.slider("RSI Buy (entry when RSI <)",  10, 45, 30, step=1,
                             help="Enter long when RSI drops below this level")
        rsi_sell = st.slider("RSI Sell (exit when RSI >)",  55, 90, 70, step=1,
                             help="Exit long when RSI rises above this level")

    with ctrl2:
        st.markdown("**Moving Average Filter**")
        use_ema = st.checkbox("Enable EMA Trend Filter",
                              help="Only take trades in the direction of the EMA trend")
        ema_fast = st.slider("Fast EMA period", 5, 20, 10, step=1, disabled=not use_ema)
        ema_slow = st.slider("Slow EMA period", 15, 50, 20, step=1, disabled=not use_ema)

    with ctrl3:
        st.markdown("**Execution Parameters**")
        capital  = st.number_input("Initial Capital ($)", 1000, 10_000_000, 100_000, step=10_000)
        tx_cost  = st.slider("Transaction Cost (bps)", 0, 20, 5, step=1,
                             help="Round-trip cost in basis points") / 10_000

    if rsi_buy >= rsi_sell:
        st.error("RSI Buy threshold must be below RSI Sell threshold.")
        st.stop()

    cfg = StrategyConfig(
        initial_capital=float(capital),
        transaction_cost_pct=float(tx_cost),
        rsi_buy_threshold=float(rsi_buy),
        rsi_sell_threshold=float(rsi_sell),
        use_ema_filter=bool(use_ema),
        ema_fast=int(ema_fast),
        ema_slow=int(ema_slow),
    )

    # ── Run Backtest ──────────────────────────────────────────────────────────
    @st.cache_data(show_spinner="Running backtest…")
    def cached_backtest(contract, start, end, rsi_b, rsi_s, use_e, ef, es, cap, tc):
        fdf = data_dict[contract]
        fdf = fdf[(fdf["datetime"].dt.date >= start) & (fdf["datetime"].dt.date <= end)].copy()
        cfg_ = StrategyConfig(
            initial_capital=cap,
            transaction_cost_pct=tc,
            rsi_buy_threshold=rsi_b,
            rsi_sell_threshold=rsi_s,
            use_ema_filter=use_e,
            ema_fast=ef,
            ema_slow=es,
        )
        return run_backtest(fdf, cfg_)

    result = cached_backtest(
        selected_contract, date_start, date_end,
        rsi_buy, rsi_sell, use_ema, ema_fast, ema_slow,
        float(capital), float(tx_cost),
    )
    m = result["metrics"]

    # ── Performance Metrics ───────────────────────────────────────────────────
    st.markdown("<p class='section-header'>Performance Metrics</p>", unsafe_allow_html=True)
    p1, p2, p3, p4 = st.columns(4)
    p5, p6, p7, p8 = st.columns(4)

    kpi(p1, "Total Return",     f"{m['total_return_pct']:+.2f}", "%",
        "green" if m["total_return_pct"] >= 0 else "red")
    kpi(p2, "CAGR",             f"{m['cagr_pct']:+.2f}", "%",
        "green" if m["cagr_pct"] >= 0 else "red")
    kpi(p3, "Sharpe Ratio",     f"{m['sharpe_ratio']:.3f}",
        accent="green" if m["sharpe_ratio"] >= 1 else "orange" if m["sharpe_ratio"] >= 0 else "red")
    kpi(p4, "Sortino Ratio",    f"{m['sortino_ratio']:.3f}")
    kpi(p5, "Max Drawdown",     f"{m['max_drawdown_pct']:.2f}", "%", "red")
    kpi(p6, "Profit Factor",    f"{m['profit_factor']:.3f}",
        accent="green" if m["profit_factor"] >= 1 else "red")
    kpi(p7, "Win Rate",         f"{m['win_rate_pct']:.1f}", "%",
        "green" if m["win_rate_pct"] >= 50 else "orange")
    kpi(p8, "# Trades",         f"{m['n_trades']}")

    # ── Equity & Drawdown ─────────────────────────────────────────────────────
    st.markdown("<p class='section-header'>Equity Curve & Drawdown</p>", unsafe_allow_html=True)
    st.plotly_chart(fig_equity_curve(result, selected_contract), width="stretch")

    # ── Trade Statistics ──────────────────────────────────────────────────────
    col_t, col_p = st.columns(2)
    with col_t:
        st.markdown("<p class='section-header'>Individual Trade P&L</p>", unsafe_allow_html=True)
        st.plotly_chart(fig_trade_pnl(result, selected_contract), width="stretch")

    with col_p:
        st.markdown("<p class='section-header'>Trade Log</p>", unsafe_allow_html=True)
        trades = result["trades"]
        if trades.empty:
            st.info("No trades generated with current parameters. Try widening the RSI thresholds.")
        else:
            display_trades = trades.copy()
            for col in ["entry_time", "exit_time"]:
                if col in display_trades.columns:
                    display_trades[col] = pd.to_datetime(display_trades[col]).dt.strftime("%Y-%m-%d %H:%M")
            for col in ["entry_price", "exit_price"]:
                display_trades[col] = display_trades[col].apply(lambda x: f"{x:.4f}")
            display_trades["pnl_pct"] = display_trades["pnl_pct"].apply(lambda x: f"{x*100:+.3f}%")
            display_trades["pnl_abs"] = display_trades["pnl_abs"].apply(lambda x: f"${x:+,.2f}")
            st.dataframe(display_trades, width="stretch", hide_index=True, height=340)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 5 — AI Predictor
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "AI Predictor":
    st.markdown(f"## {selected_contract} — AI Predictor")
    st.markdown(
        "<small style='color:#8892a4'>Machine learning direction forecasting · "
        "Logistic Regression + Random Forest · Time-Series Cross-Validation</small>",
        unsafe_allow_html=True,
    )

    if len(df) < 1000:
        st.warning("Need at least 1,000 bars to train models. Widen the date range.")
        st.stop()

    @st.cache_data(show_spinner="Training models (this takes ~30 seconds)…")
    def train_models(contract: str, start, end):
        fdf = data_dict[contract]
        fdf = fdf[(fdf["datetime"].dt.date >= start) & (fdf["datetime"].dt.date <= end)].copy()
        return train_and_evaluate(fdf)

    with st.spinner("Training Logistic Regression & Random Forest on time-series splits…"):
        try:
            ml_results = train_models(selected_contract, date_start, date_end)
        except Exception as e:
            st.error(f"Model training failed: {e}")
            st.stop()

    # ── Live Prediction ───────────────────────────────────────────────────────
    st.markdown("<p class='section-header'>Live Directional Forecast (Next 3 Candles)</p>",
                unsafe_allow_html=True)

    pred_cols = st.columns(len(ml_results))
    for idx, (model_name, res) in enumerate(ml_results.items()):
        pipe = res["pipeline"]
        try:
            pred = predict_latest(pipe, df)
            prob_up   = pred["prob_up"]
            prob_down = pred["prob_down"]
            direction = pred["direction"]
            bull_color = "#00C853" if direction == "BULLISH" else "#FF1744"
            bear_color = "#FF1744" if direction == "BULLISH" else "#00C853"

            with pred_cols[idx]:
                st.markdown(f"**{model_name}**")
                st.plotly_chart(
                    fig_probability_gauge(prob_up, selected_contract),
                    width="stretch",
                )
                c_bull, c_bear = st.columns(2)
                c_bull.markdown(
                    f"<div class='prob-bullish'>"
                    f"<div class='prob-label'>Bullish</div>"
                    f"<div class='prob-value' style='color:{bull_color}'>{prob_up:.1f}%</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                c_bear.markdown(
                    f"<div class='prob-bearish'>"
                    f"<div class='prob-label'>Bearish</div>"
                    f"<div class='prob-value' style='color:{bear_color}'>{prob_down:.1f}%</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        except Exception as e:
            pred_cols[idx].warning(f"{model_name}: prediction error — {e}")

    # ── CV Performance ────────────────────────────────────────────────────────
    st.markdown("<p class='section-header'>Cross-Validation Performance</p>", unsafe_allow_html=True)

    model_tabs = st.tabs(list(ml_results.keys()))
    for tab, (model_name, res) in zip(model_tabs, ml_results.items()):
        with tab:
            mean_m = res["mean_metrics"]

            m1, m2, m3, m4, m5 = st.columns(5)
            kpi(m1, "Accuracy",  f"{mean_m['accuracy']:.3f}",  accent="green" if mean_m["accuracy"] >= 0.55 else "orange")
            kpi(m2, "Precision", f"{mean_m['precision']:.3f}")
            kpi(m3, "Recall",    f"{mean_m['recall']:.3f}")
            kpi(m4, "F1 Score",  f"{mean_m['f1']:.3f}")
            kpi(m5, "ROC AUC",   f"{mean_m['roc_auc']:.3f}", accent="green" if mean_m["roc_auc"] >= 0.55 else "orange")

            col_cv, col_cm = st.columns(2)
            with col_cv:
                st.markdown("<p class='section-header'>Metrics Across Folds</p>", unsafe_allow_html=True)
                st.plotly_chart(fig_cv_metrics(res["cv_metrics"], model_name), width="stretch")
            with col_cm:
                st.markdown("<p class='section-header'>Confusion Matrix (Last Fold)</p>", unsafe_allow_html=True)
                if res["confusion_matrix"] is not None:
                    st.plotly_chart(fig_confusion_matrix(res["confusion_matrix"], model_name), width="stretch")

            st.markdown("<p class='section-header'>Feature Importance</p>", unsafe_allow_html=True)
            if res["feature_importances"]:
                st.plotly_chart(fig_feature_importance(res["feature_importances"], model_name), width="stretch")
            else:
                st.info("Feature importances not available for this model.")
