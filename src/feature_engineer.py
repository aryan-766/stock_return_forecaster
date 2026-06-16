"""
feature_engineer.py
Technical indicators (RSI, MACD, Bollinger Bands, ATR) + lag features.
Target engineering: future return (regression) + direction (classification).
"""
import pandas as pd
import numpy as np


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]
    vol   = df["Volume"]

    # ── Returns ──────────────────────────────────────────────────────────────
    for lag in [1, 2, 3, 5, 10, 20]:
        df[f"ret_{lag}d"] = close.pct_change(lag)

    # ── Moving averages ───────────────────────────────────────────────────────
    for w in [5, 10, 20, 50]:
        df[f"ma_{w}"] = close.rolling(w).mean()
        df[f"ma_ratio_{w}"] = close / df[f"ma_{w}"]

    # ── RSI ───────────────────────────────────────────────────────────────────
    def _rsi(series, period=14):
        delta = series.diff()
        gain  = delta.clip(lower=0).rolling(period).mean()
        loss  = (-delta.clip(upper=0)).rolling(period).mean()
        rs    = gain / (loss + 1e-9)
        return 100 - 100 / (1 + rs)

    df["rsi_14"] = _rsi(close, 14)
    df["rsi_28"] = _rsi(close, 28)

    # ── MACD ──────────────────────────────────────────────────────────────────
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["bb_upper"] = ma20 + 2 * std20
    df["bb_lower"] = ma20 - 2 * std20
    df["bb_width"]  = (df["bb_upper"] - df["bb_lower"]) / (ma20 + 1e-9)
    df["bb_pct"]    = (close - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-9)

    # ── ATR (volatility) ──────────────────────────────────────────────────────
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    df["atr_pct"] = df["atr_14"] / (close + 1e-9)

    # ── Volume features ───────────────────────────────────────────────────────
    df["vol_ma_20"]    = vol.rolling(20).mean()
    df["vol_ratio"]    = vol / (df["vol_ma_20"] + 1e-9)
    df["price_volume"] = close * vol

    # ── High-Low spread ───────────────────────────────────────────────────────
    df["hl_spread"] = (high - low) / (close + 1e-9)

    return df


def add_targets(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    df = df.copy()
    future_ret = df["Close"].shift(-horizon) / df["Close"] - 1
    df["target_reg"]  = future_ret                               # regression
    df["target_clf"]  = (future_ret > 0).astype(int)            # classification (up/down)
    df["target_clf3"] = pd.cut(
        future_ret,
        bins=[-np.inf, -0.02, 0.02, np.inf],
        labels=[0, 1, 2],                                        # down / flat / up
    ).astype(float)
    return df


def get_feature_cols(df: pd.DataFrame) -> list:
    exclude = {"Open", "High", "Low", "Close", "Volume",
               "target_reg", "target_clf", "target_clf3"}
    return [c for c in df.columns if c not in exclude]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna().reset_index(drop=True)