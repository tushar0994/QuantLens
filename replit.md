# QuantLens

AI-Powered Futures Market Research Platform — a Bloomberg-style quantitative research terminal for professional analysis of futures OHLCV data.

## Run & Operate

- Workflow: `artifacts/quantlens: web` — runs Streamlit dashboard on port 23229
- `pnpm --filter @workspace/api-server run dev` — run the API server (port 5000, not used by dashboard)
- Required env: `DATABASE_URL` — Postgres connection string (API server only)

## Stack

- **Dashboard**: Python 3.11 · Streamlit · Plotly (dark terminal theme)
- **ML**: scikit-learn (Logistic Regression, Random Forest, TimeSeriesSplit)
- **Data**: pandas, numpy, scipy
- **Workspace**: pnpm workspaces, Node.js 24, TypeScript 5.9

## Where things live

- `artifacts/quantlens/QuantLens/` — Python project root
  - `data/`          — FFc1.csv, SRAc1.csv (10-min OHLCV, 2019–2026)
  - `src/`           — Python modules
    - `data_loader.py`        — CSV ingestion, 2022–2025 filter, QA report
    - `feature_engineering.py`— Candle, returns, SMA/EMA, ATR, RSI, MACD, BBands
    - `market_research.py`    — Hourly/daily/monthly analytics + Plotly figures
    - `signal_discovery.py`   — Hypothesis-testing framework, ranked signal table
    - `backtester.py`         — Vectorized long-only backtester, equity/drawdown curves
    - `ml_model.py`           — LR + RF with TimeSeriesSplit, live prediction, feature importance
  - `dashboard/app.py` — 5-page Streamlit dashboard

## Product — 5 Pages

1. **Market Overview** — KPIs, candlestick+volume chart, data quality report, monthly returns
2. **Research Analytics** — Heatmaps (hourly return/vol), weekday performance, return distribution
3. **Signal Discovery** — 5 signals evaluated (RSI oversold/overbought, EMA cross, high volume), ranked by future returns over 3 and 6 candles
4. **Strategy Lab** — Configure RSI thresholds, EMA filter, capital & transaction costs; run backtest; view equity curve, drawdown, 8 performance metrics, trade log
5. **AI Predictor** — Train LR + RF with TimeSeriesSplit; show live bullish/bearish probabilities via gauge chart; CV metrics per fold, confusion matrix, feature importances

Filters: contract selector (FFc1, SRAc1) + date range picker — all charts update instantly.

## Architecture decisions

- All data filtered to 2022-01-01 → 2025-12-31; `Last` column renamed to `Close`
- CSV header `#RIC` — `comment="#"` is NOT used in pd.read_csv (header line starts with `#`)
- Streamlit caches both data loading and signal evaluation (`@st.cache_data`) for fast reruns
- Feature engineering runs once at startup; no re-computation on filter changes
- ML uses TimeSeriesSplit (n_splits=5) — no future data leaks into training folds
- Backtester is vectorized; equity simulation loop is kept simple for correctness

## User preferences

_Populate as you build._

## Gotchas

- Do NOT add `comment="#"` to pd.read_csv for these CSVs — the header row starts with `#RIC`
- Run streamlit from `artifacts/quantlens/QuantLens/` working directory for correct relative imports
- The workflow uses an absolute `cd` path to ensure correct CWD for Streamlit
- ML training is cached per (contract, date_start, date_end) — clear Streamlit cache to retrain
