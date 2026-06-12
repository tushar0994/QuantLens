"""
QuantLens - Feature Engineering Module
Creates professional quantitative features from OHLCV data.
"""

import pandas as pd
import numpy as np


# ─── Candle Structure ────────────────────────────────────────────────────────

def add_candle_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["candle_body"]  = (df["close"] - df["open"]).abs()
    df["candle_range"] = df["high"] - df["low"]
    df["upper_wick"]   = df["high"]  - df[["open", "close"]].max(axis=1)
    df["lower_wick"]   = df[["open", "close"]].min(axis=1) - df["low"]
    return df


# ─── Returns ─────────────────────────────────────────────────────────────────

def add_return_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for n in (1, 3, 5, 10):
        df[f"return_{n}"] = df["close"].pct_change(n)
    return df


# ─── Trend Indicators ────────────────────────────────────────────────────────

def add_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for w in (5, 10, 20):
        df[f"SMA_{w}"] = df["close"].rolling(w).mean()
    for w in (10, 20):
        df[f"EMA_{w}"] = df["close"].ewm(span=w, adjust=False).mean()
    return df


# ─── Volatility ──────────────────────────────────────────────────────────────

def add_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rolling_std_10"] = df["close"].pct_change().rolling(10).std()
    df["rolling_std_20"] = df["close"].pct_change().rolling(20).std()

    # ATR (Average True Range)
    high_low   = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close  = (df["low"]  - df["close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = true_range.rolling(14).mean()
    return df


# ─── Volume ──────────────────────────────────────────────────────────────────

def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["volume_ma"]     = df["volume"].rolling(20).mean()
    df["volume_ratio"]  = df["volume"] / df["volume_ma"].replace(0, np.nan)
    df["volume_change"] = df["volume"].pct_change()
    return df


# ─── Technical Indicators ────────────────────────────────────────────────────

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta  = series.diff()
    gain   = delta.clip(lower=0).rolling(period).mean()
    loss   = (-delta.clip(upper=0)).rolling(period).mean()
    rs     = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # RSI
    df["RSI"] = _rsi(df["close"], 14)

    # MACD
    ema12       = df["close"].ewm(span=12, adjust=False).mean()
    ema26       = df["close"].ewm(span=26, adjust=False).mean()
    df["MACD"]        = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_hist"]   = df["MACD"] - df["MACD_signal"]

    # Bollinger Bands (20-period, ±2σ)
    sma20         = df["close"].rolling(20).mean()
    std20         = df["close"].rolling(20).std()
    df["BB_mid"]  = sma20
    df["BB_upper"] = sma20 + 2 * std20
    df["BB_lower"] = sma20 - 2 * std20
    df["BB_width"] = (df["BB_upper"] - df["BB_lower"]) / df["BB_mid"]
    df["BB_pct"]   = (df["close"] - df["BB_lower"]) / (df["BB_upper"] - df["BB_lower"])

    return df


# ─── Master pipeline ─────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the full feature engineering pipeline to a contract DataFrame."""
    df = add_candle_features(df)
    df = add_return_features(df)
    df = add_trend_features(df)
    df = add_volatility_features(df)
    df = add_volume_features(df)
    df = add_technical_indicators(df)
    return df
