"""
trainer.py
Regression + classification models for stock return forecasting.
Gradient descent, XGBoost, GBM, stacking ensemble.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso, SGDRegressor, LogisticRegression
from sklearn.ensemble import (
    GradientBoostingRegressor, GradientBoostingClassifier,
    RandomForestRegressor, RandomForestClassifier,
    StackingRegressor, StackingClassifier,
    VotingClassifier, BaggingRegressor,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from xgboost import XGBRegressor, XGBClassifier
import warnings
warnings.filterwarnings("ignore")

TS_CV = TimeSeriesSplit(n_splits=5)   # time-series safe CV


# ── Regression ─────────────────────────────────────────────────────────────────

def reg_pipelines():
    scaler = StandardScaler()
    return {
        "SGD Regressor (GD)": Pipeline([
            ("scale", StandardScaler()),
            ("model", SGDRegressor(loss="squared_error", penalty="l2", alpha=1e-4,
                                   max_iter=300, random_state=42)),
        ]),
        "Ridge": Pipeline([
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "GBM Regressor": Pipeline([
            ("scale", StandardScaler()),
            ("model", GradientBoostingRegressor(
                n_estimators=300, learning_rate=0.05, max_depth=4,
                subsample=0.8, random_state=42)),
        ]),
        "XGBoost Regressor": Pipeline([
            ("scale", StandardScaler()),
            ("model", XGBRegressor(
                n_estimators=400, learning_rate=0.05, max_depth=4,
                subsample=0.8, colsample_bytree=0.7, random_state=42, verbosity=0)),
        ]),
        "RandomForest Reg": Pipeline([
            ("scale", StandardScaler()),
            ("model", RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1)),
        ]),
        "Stacking Reg": Pipeline([
            ("scale", StandardScaler()),
            ("model", StackingRegressor(
                estimators=[
                    ("gbm", GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42)),
                    ("xgb", XGBRegressor(n_estimators=300, learning_rate=0.05, random_state=42, verbosity=0)),
                    ("rf",  RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)),
                ],
                final_estimator=Ridge(alpha=1.0),
                cv=5,
            )),
        ]),
    }


# ── Classification ─────────────────────────────────────────────────────────────

def clf_pipelines():
    return {
        "Logistic (GD)": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(solver="saga", C=1.0, max_iter=500, random_state=42)),
        ]),
        "GBM Classifier": Pipeline([
            ("scale", StandardScaler()),
            ("model", GradientBoostingClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=4,
                subsample=0.8, random_state=42)),
        ]),
        "XGBoost Clf": Pipeline([
            ("scale", StandardScaler()),
            ("model", XGBClassifier(
                n_estimators=400, learning_rate=0.05, max_depth=4,
                subsample=0.8, colsample_bytree=0.7,
                random_state=42, verbosity=0, eval_metric="logloss")),
        ]),
        "RandomForest Clf": Pipeline([
            ("scale", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1)),
        ]),
        "Voting Clf": Pipeline([
            ("scale", StandardScaler()),
            ("model", VotingClassifier(
                estimators=[
                    ("gbm", GradientBoostingClassifier(n_estimators=200, random_state=42)),
                    ("xgb", XGBClassifier(n_estimators=300, random_state=42, verbosity=0, eval_metric="logloss")),
                    ("rf",  RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)),
                ],
                voting="soft",
            )),
        ]),
        "Stacking Clf": Pipeline([
            ("scale", StandardScaler()),
            ("model", StackingClassifier(
                estimators=[
                    ("gbm", GradientBoostingClassifier(n_estimators=200, random_state=42)),
                    ("xgb", XGBClassifier(n_estimators=300, random_state=42, verbosity=0, eval_metric="logloss")),
                ],
                final_estimator=LogisticRegression(C=1.0, max_iter=500),
                cv=5,
            )),
        ]),
    }


def train_regression(X_train, y_train, selection=None):
    pipes = reg_pipelines()
    if selection:
        pipes = {k: v for k, v in pipes.items() if k in selection}
    fitted = {}
    for name, pipe in pipes.items():
        print(f"  [REG] {name}...", end=" ", flush=True)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        print("done")
    return fitted


def train_classification(X_train, y_train, selection=None):
    pipes = clf_pipelines()
    if selection:
        pipes = {k: v for k, v in pipes.items() if k in selection}
    fitted = {}
    for name, pipe in pipes.items():
        print(f"  [CLF] {name}...", end=" ", flush=True)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        print("done")
    return fitted


def ts_cv_score(pipe, X, y, scoring="neg_root_mean_squared_error"):
    scores = cross_val_score(pipe, X, y, cv=TS_CV, scoring=scoring, n_jobs=-1)
    if "neg_" in scoring:
        scores = -scores
    return scores.mean(), scores.std()