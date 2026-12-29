"""
Model zoo, hyperparameter tuning and evaluation for the predictive tasks.

All methods of a task share the same features and splits. The tasks are
  T1        probability that a stop is visited out of planned order
  T2        arrival time, promised window among the inputs
  T2_blind  arrival time without the window inputs
and, for the proposed time windows, a spread model that predicts the typical
size of the T2 error of each stop.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import optuna
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

METHODS = ["linear", "random_forest", "xgboost", "lightgbm", "mlp"]
N_JOBS = int(os.environ.get("N_JOBS", 4))   # threads per model


def is_classification(task: str) -> bool:
    return task == "T1"


def get_model(method: str, task: str, params: dict, seed: int):
    clf = is_classification(task)
    if method == "linear":
        base = (LogisticRegression(max_iter=2000, random_state=seed, **params) if clf
                else Ridge(random_state=seed, **params))
        return Pipeline([("scaler", StandardScaler()), ("model", base)])
    if method == "random_forest":
        cls = RandomForestClassifier if clf else RandomForestRegressor
        return cls(random_state=seed, n_jobs=N_JOBS, **params)
    if method == "xgboost":
        cls = XGBClassifier if clf else XGBRegressor
        extra = dict(eval_metric="logloss") if clf else {}
        return cls(random_state=seed, n_jobs=N_JOBS, tree_method="hist", **extra, **params)
    if method == "lightgbm":
        cls = LGBMClassifier if clf else LGBMRegressor
        return cls(random_state=seed, n_jobs=N_JOBS, verbosity=-1, **params)
    if method == "mlp":
        if clf:
            base = MLPClassifier(random_state=seed, max_iter=500, early_stopping=True, **params)
            return Pipeline([("scaler", StandardScaler()), ("model", base)])
        # arrival times are O(100) minutes, so the target is standardised too
        inner = MLPRegressor(random_state=seed, max_iter=500, early_stopping=True, **params)
        pipe = Pipeline([("scaler", StandardScaler()), ("model", inner)])
        return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())
    raise ValueError(method)


def suggest_params(method: str, task: str, trial: optuna.Trial) -> dict:
    clf = is_classification(task)
    if method == "linear":
        if clf:
            return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True),
                    "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if method == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 350, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 14),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50, log=True),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
    if method == "xgboost":
        p = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 700, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        }
        if not clf:
            p["objective"] = trial.suggest_categorical(
                "objective", ["reg:squarederror", "reg:absoluteerror"])
        return p
    if method == "lightgbm":
        p = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 700, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 15, 200),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        }
        if not clf:
            p["objective"] = trial.suggest_categorical("objective", ["regression", "mae"])
        return p
    if method == "mlp":
        return {
            "n_layers": trial.suggest_int("n_layers", 1, 3),
            "width": trial.suggest_categorical("width", [32, 64, 128]),
            "alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        }
    raise ValueError(method)


def finalize_params(method: str, raw_params: dict) -> dict:
    """Turn Optuna's raw parameters into estimator keyword arguments."""
    p = dict(raw_params)
    if method == "mlp":
        p["hidden_layer_sizes"] = tuple([p.pop("width")] * p.pop("n_layers"))
    return p


def predict(model, X, task: str) -> np.ndarray:
    if is_classification(task):
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def fit_predict(method: str, task: str, params_raw: dict, seed: int, X_fit, y_fit, *X_pred):
    model = get_model(method, task, finalize_params(method, params_raw), seed)
    model.fit(X_fit, y_fit)
    return [predict(model, X, task) for X in X_pred]


def classification_metrics(y_true, p, threshold: float = 0.5) -> dict:
    return {"auroc": roc_auc_score(y_true, p), "auprc": average_precision_score(y_true, p),
            "brier": brier_score_loss(y_true, p), "f1": f1_score(y_true, p >= threshold)}


def regression_metrics(y_true, p) -> dict:
    return {"mae": mean_absolute_error(y_true, p),
            "rmse": float(np.sqrt(mean_squared_error(y_true, p))),
            "r2": r2_score(y_true, p)}


def tune(method: str, task: str, X_train, y_train, X_val, y_val,
         n_trials: int = 30, seed: int = 0) -> tuple[dict, float]:
    """Optuna TPE search on the validation split (AUROC for T1, MAE else)."""
    clf = is_classification(task)

    def objective(trial):
        params = suggest_params(method, task, trial)
        pred = fit_predict(method, task, params, seed, X_train, y_train, X_val)[0]
        return roc_auc_score(y_val, pred) if clf else -mean_absolute_error(y_val, pred)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, float(study.best_value)


# --------------------------------------------------------------------------
# Spread model: predicted |T2 error| per stop
# --------------------------------------------------------------------------
SPREAD_FLOOR = 5.0  # minutes


def spread_features(X, pred: np.ndarray, window_mid: np.ndarray):
    """The T2 inputs plus the T2 prediction and its offset from the window."""
    return X.assign(pred=pred, pred_minus_mid=pred - window_mid)


def oof_predictions(method: str, params_raw: dict, task: str, X, y, groups,
                    seed: int, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold predictions, folds split by week, so that the spread model
    learns from honest errors."""
    out = np.zeros(len(y))
    for fit_idx, hold_idx in GroupKFold(n_splits).split(X, y, groups):
        out[hold_idx] = fit_predict(method, task, params_raw, seed,
                                    X.iloc[fit_idx], y[fit_idx], X.iloc[hold_idx])[0]
    return out


def suggest_spread(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 700, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 40),
    }


def fit_spread(params: dict, seed: int, X_fit, abs_resid_fit, *X_pred):
    model = XGBRegressor(random_state=seed, n_jobs=N_JOBS, tree_method="hist",
                         objective="reg:absoluteerror", **params)
    model.fit(X_fit, abs_resid_fit)
    return [np.maximum(model.predict(X), SPREAD_FLOOR) for X in X_pred]


def tune_spread(X_train, abs_resid_train, X_val, abs_resid_val, n_trials: int = 20,
                seed: int = 0) -> tuple[dict, float]:
    def objective(trial):
        params = suggest_spread(trial)
        pred = fit_spread(params, seed, X_train, abs_resid_train, X_val)[0]
        return -mean_absolute_error(abs_resid_val, pred)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, float(study.best_value)
