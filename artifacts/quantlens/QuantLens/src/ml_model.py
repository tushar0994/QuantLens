"""
QuantLens — Machine Learning Module (Module 6)
Direction prediction using Logistic Regression and Random Forest
with strict time-series cross-validation to prevent data leakage.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
from typing import Tuple, Dict, Any

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
from sklearn.pipeline import Pipeline

PLOTLY_TEMPLATE = "plotly_dark"
CYAN   = "#00D4FF"
ORANGE = "#FF6B35"
GREEN  = "#00C853"
RED    = "#FF1744"

# Forward horizon for the target (candles ahead)
FORWARD_HORIZON = 3

# Features used for modelling
FEATURE_COLS = [
    "return_1", "return_3", "return_5", "return_10",
    "candle_body", "candle_range", "upper_wick", "lower_wick",
    "SMA_5", "SMA_10", "SMA_20",
    "EMA_10", "EMA_20",
    "rolling_std_10", "rolling_std_20",
    "ATR",
    "volume_ratio", "volume_change",
    "RSI",
    "MACD", "MACD_signal", "MACD_hist",
    "BB_width", "BB_pct",
]


# ─── Label Engineering ────────────────────────────────────────────────────────

def build_target(df: pd.DataFrame, horizon: int = FORWARD_HORIZON) -> pd.Series:
    """Binary target: 1 if close price is higher `horizon` bars ahead, else 0."""
    future_close = df["close"].shift(-horizon)
    return (future_close > df["close"]).astype(int)


def prepare_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extract feature matrix X and target vector y, dropping NaN rows.
    No look-ahead — target uses shift(-horizon) which is fine as long as
    we never include future data in X.
    """
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].copy()
    y = build_target(df)

    valid = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid]
    y = y.loc[valid]
    return X, y


# ─── Model Definitions ────────────────────────────────────────────────────────

def _build_pipelines() -> Dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
                solver="lbfgs",
            )),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  RandomForestClassifier(
                n_estimators=100,
                max_depth=8,
                min_samples_leaf=50,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
    }


# ─── Training & Evaluation ────────────────────────────────────────────────────

def train_and_evaluate(
    df: pd.DataFrame,
    n_splits: int = 5,
) -> Dict[str, Any]:
    """
    Train both models using TimeSeriesSplit and evaluate on held-out folds.

    Returns a dict keyed by model name with:
        'cv_metrics'       : list of per-fold metric dicts
        'mean_metrics'     : averaged metrics across folds
        'pipeline'         : fitted pipeline (last fold)
        'confusion_matrix' : np.ndarray
        'feature_names'    : list[str]
        'feature_importances': dict (Random Forest only)
        'y_pred_proba'     : np.ndarray of last-fold probabilities
        'y_test_last'      : np.ndarray of last-fold true labels
    """
    X, y = prepare_dataset(df)
    if len(X) < 500:
        raise ValueError("Insufficient data for model training (need ≥500 rows).")

    tscv     = TimeSeriesSplit(n_splits=n_splits)
    pipelines = _build_pipelines()
    results: Dict[str, Any] = {}

    for model_name, pipe in pipelines.items():
        cv_metrics = []
        conf_mat   = None
        proba_last = None
        y_test_last = None

        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_proba = pipe.predict_proba(X_test)[:, 1]

            fold_metrics = {
                "fold":       fold + 1,
                "accuracy":   round(accuracy_score(y_test, y_pred), 4),
                "precision":  round(precision_score(y_test, y_pred, zero_division=0), 4),
                "recall":     round(recall_score(y_test, y_pred, zero_division=0), 4),
                "f1":         round(f1_score(y_test, y_pred, zero_division=0), 4),
                "roc_auc":    round(roc_auc_score(y_test, y_proba), 4),
            }
            cv_metrics.append(fold_metrics)

            # Keep last fold for detailed analysis
            conf_mat    = confusion_matrix(y_test, y_pred)
            proba_last  = y_proba
            y_test_last = y_test.values

        metrics_df = pd.DataFrame(cv_metrics)
        mean_metrics = {
            col: round(metrics_df[col].mean(), 4)
            for col in ["accuracy", "precision", "recall", "f1", "roc_auc"]
        }

        # Feature importances (RF only, LR uses coefficients)
        feat_imp = {}
        model_step = pipe.named_steps["model"]
        feat_names = X.columns.tolist()
        if hasattr(model_step, "feature_importances_"):
            feat_imp = dict(zip(feat_names, model_step.feature_importances_))
        elif hasattr(model_step, "coef_"):
            feat_imp = dict(zip(feat_names, np.abs(model_step.coef_[0])))

        results[model_name] = {
            "cv_metrics":          cv_metrics,
            "mean_metrics":        mean_metrics,
            "pipeline":            pipe,
            "confusion_matrix":    conf_mat,
            "feature_names":       feat_names,
            "feature_importances": feat_imp,
            "y_pred_proba":        proba_last,
            "y_test_last":         y_test_last,
        }

    return results


# ─── Live Prediction ──────────────────────────────────────────────────────────

def predict_latest(pipe: Pipeline, df: pd.DataFrame) -> Dict[str, float]:
    """
    Make a single prediction on the latest complete row.
    Returns {'prob_up': float, 'prob_down': float, 'direction': str}.
    """
    available = [c for c in FEATURE_COLS if c in df.columns]
    row = df[available].iloc[-1:].copy()

    if row.isna().any(axis=1).iloc[0]:
        row = row.fillna(0)

    proba = pipe.predict_proba(row)[0]
    prob_up   = float(proba[1])
    prob_down = float(proba[0])
    direction = "BULLISH" if prob_up >= 0.5 else "BEARISH"
    return {
        "prob_up":   round(prob_up * 100, 1),
        "prob_down": round(prob_down * 100, 1),
        "direction": direction,
    }


# ─── Plotly Figures ───────────────────────────────────────────────────────────

def fig_confusion_matrix(cm: np.ndarray, model_name: str) -> go.Figure:
    labels = ["Down (0)", "Up (1)"]
    fig = go.Figure(go.Heatmap(
        z=cm,
        x=labels, y=labels,
        colorscale="Blues",
        text=cm.astype(str),
        texttemplate="%{text}",
        textfont={"size": 16},
        showscale=False,
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{model_name} — Confusion Matrix (Last Fold)",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        height=320,
        margin=dict(t=40, b=40, l=60, r=20),
    )
    return fig


def fig_feature_importance(feat_imp: dict, model_name: str, top_n: int = 15) -> go.Figure:
    if not feat_imp:
        return go.Figure()
    sorted_items = sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)[:top_n]
    names  = [i[0] for i in reversed(sorted_items)]
    values = [i[1] for i in reversed(sorted_items)]

    fig = go.Figure(go.Bar(
        x=values, y=names,
        orientation="h",
        marker_color=CYAN,
        opacity=0.85,
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{model_name} — Feature Importance (Top {top_n})",
        xaxis_title="Importance",
        height=420,
        margin=dict(t=40, b=20, l=150, r=20),
    )
    return fig


def fig_cv_metrics(cv_metrics: list, model_name: str) -> go.Figure:
    df = pd.DataFrame(cv_metrics)
    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    colors = [CYAN, ORANGE, GREEN, "#AB47BC", "#FFD740"]

    fig = go.Figure()
    for col, color in zip(metric_cols, colors):
        fig.add_trace(go.Scatter(
            x=df["fold"], y=df[col],
            mode="lines+markers",
            name=col.upper(),
            line=dict(color=color, width=2),
            marker=dict(size=7),
        ))

    fig.add_hline(y=0.5, line_dash="dash", line_color="gray",
                  annotation_text="0.50 baseline")

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{model_name} — CV Metrics Across Folds",
        xaxis_title="Fold",
        yaxis_title="Score",
        height=340,
        margin=dict(t=40, b=20, l=20, r=20),
        legend=dict(orientation="h", y=1.02),
        yaxis=dict(range=[0, 1.05]),
    )
    return fig


def fig_probability_gauge(prob_up: float, contract: str) -> go.Figure:
    prob_down = 100 - prob_up
    color = GREEN if prob_up >= 50 else RED
    label = "BULLISH" if prob_up >= 50 else "BEARISH"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob_up,
        title={"text": f"{contract} · {label}", "font": {"size": 18, "color": color}},
        number={"suffix": "% ↑", "font": {"size": 36, "color": color}},
        delta={"reference": 50, "increasing": {"color": GREEN}, "decreasing": {"color": RED}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#8892a4"},
            "bar":  {"color": color, "thickness": 0.3},
            "bgcolor": "#111827",
            "bordercolor": "#1e2740",
            "steps": [
                {"range": [0, 40],   "color": "rgba(255,23,68,0.15)"},
                {"range": [40, 60],  "color": "rgba(158,158,158,0.1)"},
                {"range": [60, 100], "color": "rgba(0,200,83,0.15)"},
            ],
            "threshold": {
                "line": {"color": "white", "width": 3},
                "thickness": 0.75,
                "value": 50,
            },
        },
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=320,
        margin=dict(t=60, b=20, l=20, r=20),
        paper_bgcolor="#0a0e1a",
    )
    return fig
