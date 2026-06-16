"""
tuner.py
Time-series aware hyperparameter tuning with GridSearchCV, RandomizedSearchCV, Optuna.
Uses TimeSeriesSplit to prevent data leakage.
"""
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor, XGBClassifier
from sklearn.ensemble import GradientBoostingRegressor
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

TS_CV = TimeSeriesSplit(n_splits=5)


def grid_search_xgb_reg(X_train, y_train):
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("model", XGBRegressor(random_state=42, verbosity=0)),
    ])
    param_grid = {
        "model__n_estimators":   [200, 400],
        "model__max_depth":      [3, 4, 5],
        "model__learning_rate":  [0.03, 0.05, 0.1],
        "model__subsample":      [0.7, 0.9],
    }
    gs = GridSearchCV(pipe, param_grid, cv=TS_CV,
                      scoring="neg_root_mean_squared_error", n_jobs=-1, verbose=1)
    gs.fit(X_train, y_train)
    print(f"[grid_search_xgb_reg] Best RMSE: {-gs.best_score_:.6f}")
    print(f"[grid_search_xgb_reg] Params: {gs.best_params_}")
    return gs


def random_search_gbm_reg(X_train, y_train, n_iter=20):
    from scipy.stats import randint, uniform
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("model", GradientBoostingRegressor(random_state=42)),
    ])
    param_dist = {
        "model__n_estimators":  randint(100, 500),
        "model__max_depth":     randint(2, 7),
        "model__learning_rate": uniform(0.01, 0.2),
        "model__subsample":     uniform(0.5, 0.5),
        "model__min_samples_leaf": randint(5, 30),
    }
    rs = RandomizedSearchCV(pipe, param_dist, n_iter=n_iter, cv=TS_CV,
                             scoring="neg_root_mean_squared_error",
                             n_jobs=-1, random_state=42, verbose=1)
    rs.fit(X_train, y_train)
    print(f"[random_search_gbm] Best RMSE: {-rs.best_score_:.6f}")
    return rs


def optuna_xgb_clf(X_train, y_train, n_trials=40):
    from sklearn.model_selection import cross_val_score

    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 100, 500),
            "max_depth":        trial.suggest_int("max_depth", 3, 7),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 5, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 5),
        }
        pipe = Pipeline([
            ("scale", StandardScaler()),
            ("model", XGBClassifier(**params, random_state=42, verbosity=0, eval_metric="logloss")),
        ])
        return cross_val_score(pipe, X_train, y_train, cv=TS_CV,
                               scoring="roc_auc", n_jobs=-1).mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"[optuna_clf] Best AUC: {study.best_value:.4f}")
    best_pipe = Pipeline([
        ("scale", StandardScaler()),
        ("model", XGBClassifier(**study.best_params, random_state=42, verbosity=0, eval_metric="logloss")),
    ])
    best_pipe.fit(X_train, y_train)
    return best_pipe, study