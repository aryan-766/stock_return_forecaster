"""
app.py  —  Stock Return Forecaster · Streamlit Frontend
Run:  streamlit run app.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split

from src.data_collector import collect
from src.feature_engineer import add_technical_indicators, add_targets, get_feature_cols, clean
from src.trainer import train_regression, train_classification, ts_cv_score
from src.evaluator import (compare_regression, compare_classification,
                        plot_predictions, plot_backtest)

st.set_page_config(page_title="Stock Forecaster", page_icon="📈", layout="wide")

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("📈 Stock Forecaster")
ticker   = st.sidebar.text_input("Ticker symbol", "AAPL").upper()
period   = st.sidebar.selectbox("Historical period", ["1y", "2y", "5y"], index=2)
horizon  = st.sidebar.slider("Forecast horizon (days)", 1, 20, 5)
test_pct = st.sidebar.slider("Test split %", 10, 30, 20) / 100
mode     = st.sidebar.radio("Task", ["Regression (return %)", "Classification (up/down)"])

reg_models = st.sidebar.multiselect(
    "Regression models",
    ["SGD Regressor (GD)", "Ridge", "GBM Regressor", "XGBoost Regressor", "RandomForest Reg", "Stacking Reg"],
    default=["Ridge", "GBM Regressor", "XGBoost Regressor", "Stacking Reg"],
)
clf_models = st.sidebar.multiselect(
    "Classification models",
    ["Logistic (GD)", "GBM Classifier", "XGBoost Clf", "RandomForest Clf", "Voting Clf", "Stacking Clf"],
    default=["Logistic (GD)", "XGBoost Clf", "Stacking Clf"],
)
run_btn = st.sidebar.button("🚀  Run pipeline", use_container_width=True)

# ── Main ───────────────────────────────────────────────────────────────────────
st.title(f"📈 Stock Return Forecaster — {ticker}")
st.markdown("Data collection → technical features → GBM / XGBoost / Stacking → backtesting")
st.markdown("---")

tabs = st.tabs(["📥 Data & EDA", "⚙️ Features", "🤖 Training", "📊 Evaluation", "💹 Backtest"])

# Load data (always run so EDA tab works)
@st.cache_data(show_spinner="Fetching data…")
def get_data(ticker, period, horizon):
    df_raw = collect(ticker=ticker, period=period)
    df_feat = add_technical_indicators(df_raw)
    df_feat = add_targets(df_feat, horizon=horizon)
    df_feat = clean(df_feat)
    return df_raw, df_feat

df_raw, df_feat = get_data(ticker, period, horizon)
feat_cols = get_feature_cols(df_feat)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 – Data & EDA
# ─────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    st.header(f"OHLCV Data — {ticker}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trading days", f"{len(df_raw):,}")
    c2.metric("Date range", f"{df_raw.index[0].date()} → {df_raw.index[-1].date()}")
    c3.metric("Latest close", f"${df_raw['Close'].iloc[-1]:.2f}")
    c4.metric("52w high", f"${df_raw['Close'].rolling(252).max().iloc[-1]:.2f}")

    # Candlestick chart using plotly
    fig = go.Figure(data=[go.Candlestick(
        x=df_raw.index[-252:],
        open=df_raw["Open"].iloc[-252:],
        high=df_raw["High"].iloc[-252:],
        low=df_raw["Low"].iloc[-252:],
        close=df_raw["Close"].iloc[-252:],
        name="OHLC",
    )])
    fig.add_trace(go.Bar(x=df_raw.index[-252:], y=df_raw["Volume"].iloc[-252:],
                          name="Volume", yaxis="y2", opacity=0.3))
    fig.update_layout(
        title=f"{ticker} — Last 252 trading days",
        yaxis_title="Price ($)", xaxis_rangeslider_visible=False,
        yaxis2=dict(overlaying="y", side="right", showgrid=False),
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Return distribution")
    rets = df_raw["Close"].pct_change().dropna()
    fig2, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(rets, bins=60, edgecolor="white", color="steelblue")
    axes[0].set_title("Daily return distribution"); axes[0].set_xlabel("Return")
    axes[1].plot(rets.index, rets.rolling(20).std() * np.sqrt(252) * 100, lw=1)
    axes[1].set_title("Rolling 20d annualised volatility (%)"); axes[1].set_xlabel("Date")
    plt.tight_layout()
    st.pyplot(fig2)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 – Features
# ─────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.header("Technical Indicators")
    c1, c2 = st.columns(2)
    c1.metric("Total features", len(feat_cols))
    c2.metric("Dataset rows (after clean)", len(df_feat))

    # RSI
    fig3, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    axes[0].plot(df_feat.index[-300:], df_feat["Close"].iloc[-300:], lw=1)
    axes[0].set_title(f"{ticker} Close + Bollinger Bands")
    axes[0].fill_between(df_feat.index[-300:],
                          df_feat["bb_lower"].iloc[-300:],
                          df_feat["bb_upper"].iloc[-300:], alpha=0.1, color="orange")

    axes[1].plot(df_feat.index[-300:], df_feat["rsi_14"].iloc[-300:], lw=1, color="purple")
    axes[1].axhline(70, color="red", lw=0.8, ls="--"); axes[1].axhline(30, color="green", lw=0.8, ls="--")
    axes[1].set_title("RSI-14"); axes[1].set_ylim(0, 100)

    axes[2].bar(df_feat.index[-300:], df_feat["macd_hist"].iloc[-300:],
                color=["green" if v >= 0 else "red" for v in df_feat["macd_hist"].iloc[-300:]])
    axes[2].plot(df_feat.index[-300:], df_feat["macd"].iloc[-300:], lw=1, label="MACD")
    axes[2].plot(df_feat.index[-300:], df_feat["macd_signal"].iloc[-300:], lw=1, label="Signal")
    axes[2].legend(fontsize=8); axes[2].set_title("MACD")
    plt.tight_layout()
    st.pyplot(fig3)

    st.subheader("Target distribution")
    fig4, axes = plt.subplots(1, 2, figsize=(12, 4))
    df_feat["target_reg"].hist(bins=50, ax=axes[0], edgecolor="white", color="steelblue")
    axes[0].set_title(f"{horizon}d forward return (regression target)")
    df_feat["target_clf"].value_counts().plot.bar(ax=axes[1], color=["green", "tomato"])
    axes[1].set_title("Direction (classification target): 0=Down, 1=Up")
    axes[1].set_xticklabels(["Up", "Down"], rotation=0)
    plt.tight_layout()
    st.pyplot(fig4)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 – Training
# ─────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.header("Model Training — Time Series CV")
    if run_btn:
        X = df_feat[feat_cols].values
        y_reg = df_feat["target_reg"].values
        y_clf = df_feat["target_clf"].values
        split = int(len(X) * (1 - test_pct))
        X_train, X_test = X[:split], X[split:]
        yr_train, yr_test = y_reg[:split], y_reg[split:]
        yc_train, yc_test = y_clf[:split], y_clf[split:]

        dates_test = df_feat.index[split:]

        with st.spinner("Training regression models…"):
            reg_fitted = train_regression(X_train, yr_train, selection=reg_models)
        with st.spinner("Training classification models…"):
            clf_fitted = train_classification(X_train, yc_train, selection=clf_models)

        st.session_state.update({
            "reg_fitted": reg_fitted, "clf_fitted": clf_fitted,
            "X_test": X_test, "yr_test": yr_test, "yc_test": yc_test,
            "X_train": X_train, "yr_train": yr_train, "yc_train": yc_train,
            "dates_test": dates_test,
            "close_test": df_feat["Close"].iloc[split:],
        })
        st.success("✅  Training complete!")

        st.subheader("Time-Series CV Scores")
        cv_rows = []
        for name, pipe in {**reg_fitted}.items():
            mu, std = ts_cv_score(pipe, X_train, yr_train, scoring="neg_root_mean_squared_error")
            cv_rows.append({"Model": name, "Task": "Regression", "RMSE (CV)": round(mu, 6), "Std": round(std, 6)})
        for name, pipe in {**clf_fitted}.items():
            mu, std = ts_cv_score(pipe, X_train, yc_train, scoring="roc_auc")
            cv_rows.append({"Model": name, "Task": "Classification", "AUC (CV)": round(mu, 4), "Std": round(std, 4)})
        st.dataframe(pd.DataFrame(cv_rows).set_index("Model"), use_container_width=True)
    else:
        st.info("👈  Click **Run pipeline** in the sidebar.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 – Evaluation
# ─────────────────────────────────────────────────────────────────────────────
with tabs[3]:
    st.header("Test Set Evaluation")
    if "reg_fitted" in st.session_state:
        reg_f = st.session_state["reg_fitted"]
        clf_f = st.session_state["clf_fitted"]
        X_test = st.session_state["X_test"]
        yr_test = pd.Series(st.session_state["yr_test"], index=st.session_state["dates_test"])
        yc_test = pd.Series(st.session_state["yc_test"], index=st.session_state["dates_test"])

        if mode == "Regression (return %)":
            st.subheader("Regression metrics")
            reg_df = compare_regression(reg_f, X_test, yr_test)
            st.dataframe(reg_df.style.highlight_min(subset=["RMSE"], color="#d4f1e4"), use_container_width=True)

            sel = st.selectbox("Plot predictions for", list(reg_f.keys()))
            y_pred = reg_f[sel].predict(X_test)
            fig_p = plot_predictions(yr_test, y_pred, model_name=sel, dates=yr_test.index)
            st.pyplot(fig_p)
        else:
            st.subheader("Classification metrics")
            clf_df = compare_classification(clf_f, X_test, yc_test)
            st.dataframe(clf_df.style.highlight_max(subset=["AUC"], color="#d4f1e4"), use_container_width=True)
    else:
        st.info("Run training first (Tab 3).")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 – Backtest
# ─────────────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.header("💹 Strategy Backtest")
    if "clf_fitted" in st.session_state:
        clf_f  = st.session_state["clf_fitted"]
        X_test = st.session_state["X_test"]
        yc_test = pd.Series(st.session_state["yc_test"], index=st.session_state["dates_test"])
        close_test = st.session_state["close_test"]

        sel_clf = st.selectbox("Classifier for backtest", list(clf_f.keys()))
        y_pred_clf = clf_f[sel_clf].predict(X_test)

        fig_bt = plot_backtest(close_test, yc_test, y_pred_clf, model_name=sel_clf)
        st.pyplot(fig_bt)

        # Performance stats
        signal = pd.Series(y_pred_clf, index=yc_test.index)
        daily_ret = close_test.pct_change().reindex(signal.index)
        strat_ret = daily_ret * signal
        total_ret   = (1 + strat_ret).prod() - 1
        bh_ret      = (1 + daily_ret).prod() - 1
        sharpe      = strat_ret.mean() / (strat_ret.std() + 1e-9) * np.sqrt(252)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Strategy return", f"{total_ret*100:.1f}%")
        c2.metric("Buy & Hold return", f"{bh_ret*100:.1f}%")
        c3.metric("Sharpe ratio", f"{sharpe:.2f}")
        c4.metric("Win rate", f"{(strat_ret > 0).mean()*100:.1f}%")

        st.caption("⚠️  This is a simplified backtest for educational purposes. It ignores transaction costs, slippage, and look-ahead bias from the training split.")
    else:
        st.info("Run training first (Tab 3).")