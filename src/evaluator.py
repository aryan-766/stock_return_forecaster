"""
evaluator.py
Regression + Classification metrics for stock return forecasting.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, roc_auc_score, confusion_matrix,
)


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "MAE":          round(mean_absolute_error(y_true, y_pred), 6),
        "RMSE":         round(np.sqrt(mean_squared_error(y_true, y_pred)), 6),
        "R2":           round(r2_score(y_true, y_pred), 4),
        "Direction Acc":round(((y_true * y_pred) > 0).mean(), 4),
    }


def compare_regression(fitted: dict, X_test, y_test) -> pd.DataFrame:
    rows = []
    for name, pipe in fitted.items():
        y_pred = pipe.predict(X_test)
        m = regression_metrics(y_test.values, y_pred)
        m["Model"] = name
        rows.append(m)
    return pd.DataFrame(rows).set_index("Model").sort_values("RMSE")


def clf_metrics(y_true, y_pred, y_prob=None) -> dict:
    m = {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "F1":       round(f1_score(y_true, y_pred, zero_division=0), 4),
    }
    if y_prob is not None:
        m["AUC"] = round(roc_auc_score(y_true, y_prob), 4)
    return m


def compare_classification(fitted: dict, X_test, y_test) -> pd.DataFrame:
    rows = []
    for name, pipe in fitted.items():
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None
        m = clf_metrics(y_test.values, y_pred, y_prob)
        m["Model"] = name
        rows.append(m)
    return pd.DataFrame(rows).set_index("Model").sort_values("AUC", ascending=False)


def plot_predictions(y_true, y_pred, model_name="Model", dates=None, save_path=None):
    fig, axes = plt.subplots(2, 1, figsize=(14, 7))
    x = dates if dates is not None else range(len(y_true))

    axes[0].plot(x, y_true.values,  label="Actual", lw=1.2, alpha=0.8)
    axes[0].plot(x, y_pred,          label="Predicted", lw=1.2, alpha=0.8, ls="--")
    axes[0].set_title(f"{model_name} — Predicted vs Actual Return")
    axes[0].legend(); axes[0].set_ylabel("Return")

    residuals = y_true.values - y_pred
    axes[1].plot(x, residuals, lw=0.8, alpha=0.7, color="crimson")
    axes[1].axhline(0, color="black", lw=0.8, ls="--")
    axes[1].set_title("Residuals over time"); axes[1].set_ylabel("Error")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig


def plot_backtest(close_prices, y_true_clf, y_pred_clf, model_name="Strategy", save_path=None):
    """Simulate a long/flat backtest based on classifier signal."""
    signal = pd.Series(y_pred_clf, index=y_true_clf.index)
    daily_ret = close_prices.pct_change()
    # Align indices
    daily_ret = daily_ret.reindex(signal.index)
    strategy_ret = daily_ret * signal
    cumulative_market   = (1 + daily_ret).cumprod()
    cumulative_strategy = (1 + strategy_ret).cumprod()

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(cumulative_market.index,   cumulative_market,   label="Buy & Hold", lw=1.5)
    ax.plot(cumulative_strategy.index, cumulative_strategy, label=f"{model_name} Strategy", lw=1.5, ls="--")
    ax.set_title("Cumulative Return: Strategy vs Buy & Hold")
    ax.legend(); ax.set_ylabel("Growth of $1")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig