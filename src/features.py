"""
Feature definitions for the predictive tasks.

  T1        classification: will the stop be visited out of planned order?
  T2        regression: when will the driver arrive? The promised window is an
            input, because it is assigned before the route starts and drivers
            time their arrivals to it.
  T2_blind  T2 without the window features (the earlier design), kept only to
            show what ignoring the promise does to the evaluation.

Every feature is known before the route is driven. Nothing derived from the
realized route (IndexA, DistanceA, on_time, ...) or from the arrival calendar
(Week ID, Day of Week of the stop) is used; the route date is taken from the
route's first arrival (see data_pipeline.py). The history features only
aggregate routes run in earlier weeks.
"""
from __future__ import annotations

import pandas as pd

CATEGORICAL = ["Country", "route_day"]

BASE_NUMERIC = [
    "rel_pos_planned", "DistanceP", "n_stops", "route_week", "Depot", "Delivery",
    "addr_visit_seq", "addr_hist_reorder_rate", "addr_hist_ontime_rate",
    "driver_visit_seq", "driver_hist_reorder_rate", "driver_addr_visit_seq",
]

WINDOW_NUMERIC = ["window_width", "window_mid"]

TASK_FEATURES = {
    "T1": BASE_NUMERIC + WINDOW_NUMERIC,
    "T2": BASE_NUMERIC + WINDOW_NUMERIC,
    "T2_blind": BASE_NUMERIC,
}

# feature groups for the ablation study
ADDR_HISTORY_FEATURES = ["addr_hist_reorder_rate", "addr_hist_ontime_rate", "addr_visit_seq"]
DRIVER_HISTORY_FEATURES = ["driver_hist_reorder_rate", "driver_visit_seq", "driver_addr_visit_seq"]
ALL_HISTORY_FEATURES = ADDR_HISTORY_FEATURES + DRIVER_HISTORY_FEATURES


def encode(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    X = df[numeric_cols].astype(float).copy()
    for c in CATEGORICAL:
        X = pd.concat([X, pd.get_dummies(df[c], prefix=c, dtype=float)], axis=1)
    return X


def build_xy(stop: pd.DataFrame, task: str, drop_features: list[str] | None = None):
    """Returns (X, y) for task in {'T1', 'T2', 'T2_blind'}. For T2 the target is
    the arrival time in minutes from the route's earliest window opening."""
    cols = TASK_FEATURES[task]
    if drop_features:
        cols = [c for c in cols if c not in drop_features]
    y = (stop["reordered"].astype(int).to_numpy() if task == "T1"
         else stop["Arrived Time"].astype(float).to_numpy())
    return encode(stop, cols), y


def impute_fit(X_train: pd.DataFrame) -> dict:
    """Medians from the training split only."""
    return X_train.median(numeric_only=True).to_dict()


def impute_apply(X: pd.DataFrame, medians: dict) -> pd.DataFrame:
    return X.fillna(medians)
