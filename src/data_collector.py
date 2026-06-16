"""
data_collector.py
Collects OHLCV stock data via yfinance.
Falls back to a synthetic dataset if yfinance is unavailable or network is blocked.
"""
import pandas as pd
import numpy as np
import os


def collect(ticker: str = "AAPL", period: str = "5y", save_dir: str = "data/raw") -> pd.DataFrame:
    """Download historical OHLCV data for a ticker. Returns DataFrame."""
    os.makedirs(save_dir, exist_ok=True)
    cache = os.path.join(save_dir, f"{ticker}_{period}.csv")

    if os.path.exists(cache):
        print(f"[collector] Loading cached {cache}")
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    try:
        import yfinance as yf
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        if df.empty:
            raise ValueError("Empty data from yfinance")
        df.to_csv(cache)
        print(f"[collector] Downloaded {len(df)} rows for {ticker}")
        return df
    except Exception as e:
        print(f"[collector] yfinance failed ({e}). Using synthetic data.")
        return _synthetic_ohlcv(n=1260)   # 5 years ≈ 1260 trading days


def _synthetic_ohlcv(n: int = 1260, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n)
    close = 150 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, size=n)))
    high  = close * (1 + rng.uniform(0, 0.02, size=n))
    low   = close * (1 - rng.uniform(0, 0.02, size=n))
    open_ = low + rng.uniform(0, 1, size=n) * (high - low)
    vol   = (rng.lognormal(14, 0.5, size=n)).astype(int)
    df = pd.DataFrame({
        "Open": open_, "High": high, "Low": low,
        "Close": close, "Volume": vol,
    }, index=dates)
    df.index.name = "Date"
    return df