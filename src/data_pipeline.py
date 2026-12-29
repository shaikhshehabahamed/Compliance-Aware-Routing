"""
Data pipeline for the compliance-aware routing project.

Source data: "Last-mile delivery route deviations dataset: planned vs. actual
routes" (Konovalenko, Hvattum & Iversen; Mendeley Data DOI
10.17632/kkwgfvmtxn.1; CC BY 4.0). Country codes are 0 = Norway and
1 = Denmark (see the accompanying data article in Data in Brief, 2026).

Facts about the raw file that the pipeline depends on:
  - A route is identified by "Route ID". "Week ID" and "Day of Week" are
    recorded per stop and describe the calendar week and day of the ACTUAL
    arrival, so a round that runs past midnight on Sunday carries two week
    numbers. Each route has a single driver and a single country, and IndexP
    is unique within a Route ID, also across a week boundary.
  - Because "Day of Week" (and, at week boundaries, "Week ID") is only known
    once the stop has been visited, neither is used as a per-stop feature.
    Both are replaced by the values of the route's first arrival, which fixes
    the date on which the round was run.
  - Times are minutes from the route's earliest timestamp, which is the
    earliest window opening (the minimum over all time columns is 0 for every
    route), so the time origin is known at planning time.
  - IndexP / IndexA (planned / actual sequence position) are treated as
    ordinal ranks, which is robust to gaps in the exported numbering.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "routes_performance.csv"
PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

ROUTE_KEY = ["Route ID"]

REQUIRED_COLUMNS = [
    "Route ID", "Driver ID", "Stop ID", "Address ID", "Week ID", "Country",
    "Day of Week", "IndexP", "IndexA", "Arrived Time", "Earliest Time",
    "Latest Time", "DistanceP", "DistanceA", "Depot", "Delivery",
]

ANOMALY_HORIZON_MIN = 2880  # 48 hours


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Raw file is missing expected columns: {missing}")
    n_before = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    if len(df) != n_before:
        print(f"[load_raw] dropped {n_before - len(df)} rows with missing values")
    for c in ["Route ID", "Driver ID", "Stop ID", "Address ID", "Week ID",
              "Country", "IndexP", "IndexA", "Depot", "Delivery"]:
        df[c] = df[c].astype(int)
    return df.reset_index(drop=True)


def add_route_date(df: pd.DataFrame) -> pd.DataFrame:
    """route_week / route_day = week and weekday of the route's first arrival."""
    first = df.loc[df.groupby(ROUTE_KEY)["Arrived Time"].idxmin(),
                   ROUTE_KEY + ["Week ID", "Day of Week"]]
    first = first.rename(columns={"Week ID": "route_week", "Day of Week": "route_day"})
    return df.merge(first, on=ROUTE_KEY, how="left", validate="many_to_one")


def clean_anomalous_routes(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop whole routes with a promised window wider than 48 h or an arrival
    more than 48 h after route start; these are not same- or next-day local
    delivery rounds and are most likely export artifacts."""
    width = (df["Latest Time"] - df["Earliest Time"]).clip(lower=0)
    bad = (width > ANOMALY_HORIZON_MIN) | (df["Arrived Time"] > ANOMALY_HORIZON_MIN)
    bad_routes = df.loc[bad, "Route ID"].unique()
    n_before = df["Route ID"].nunique()
    out = df[~df["Route ID"].isin(bad_routes)].reset_index(drop=True)
    report = {
        "rule": f"drop route if any stop has (Latest-Earliest)>{ANOMALY_HORIZON_MIN}min "
                f"or Arrived Time>{ANOMALY_HORIZON_MIN}min",
        "n_routes_before": int(n_before),
        "n_routes_dropped": int(len(bad_routes)),
        "pct_routes_dropped": round(100 * len(bad_routes) / n_before, 3),
        "n_rows_dropped": int(len(df) - len(out)),
    }
    print(f"[clean_anomalous_routes] dropped {report['n_routes_dropped']} / {n_before} "
          f"routes ({report['pct_routes_dropped']}%), {report['n_rows_dropped']} rows")
    return out, report


def build_route_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(ROUTE_KEY, sort=False)
    route = g.agg(
        driver_id=("Driver ID", "first"),
        country=("Country", "first"),
        route_week=("route_week", "first"),
        route_day=("route_day", "first"),
        n_stops=("Stop ID", "size"),
        n_depot_rows=("Depot", "sum"),
        n_delivery_rows=("Delivery", "sum"),
        planned_total_distance=("DistanceP", "sum"),
        actual_total_distance=("DistanceA", "sum"),
    ).reset_index()
    route["is_single_loop"] = route["n_depot_rows"] <= 2  # used by the resequencing study
    return route


def _prior_week_totals(stop: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    """For every row, the number of rows and the sum of `cols` over all rows with
    the same `keys` whose route was run in a STRICTLY EARLIER week. Nothing from
    the current week, let alone the current route, can enter."""
    g = stop.groupby(keys + ["route_week"], sort=True)
    agg = g[cols].sum()
    agg["_n"] = g.size()
    prior = agg.groupby(level=list(range(len(keys)))).cumsum() - agg
    out = prior.reindex(pd.MultiIndex.from_frame(stop[keys + ["route_week"]]))
    out.index = stop.index
    return out


def add_history_features(stop: pd.DataFrame) -> pd.DataFrame:
    stop = stop.copy()
    addr = _prior_week_totals(stop, ["Address ID"], ["reordered", "on_time"])
    drv = _prior_week_totals(stop, ["Driver ID"], ["reordered"])
    pair = _prior_week_totals(stop, ["Driver ID", "Address ID"], ["reordered"])

    def rate(t: pd.DataFrame, col: str) -> np.ndarray:
        return np.where(t["_n"] > 0, t[col] / t["_n"].clip(lower=1), np.nan)

    stop["addr_visit_seq"] = addr["_n"].to_numpy()
    stop["addr_hist_reorder_rate"] = rate(addr, "reordered")
    stop["addr_hist_ontime_rate"] = rate(addr, "on_time")
    stop["driver_visit_seq"] = drv["_n"].to_numpy()
    stop["driver_hist_reorder_rate"] = rate(drv, "reordered")
    stop["driver_addr_visit_seq"] = pair["_n"].to_numpy()
    # rows with no history stay NaN and are imputed with TRAINING medians later
    return stop


def build_stop_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per stop visit with targets and planning-time features."""
    df = df.copy()
    g = df.groupby(ROUTE_KEY)
    df["rankP"] = g["IndexP"].rank(method="first").astype(int) - 1
    df["rankA"] = g["IndexA"].rank(method="first").astype(int) - 1
    df["n_stops"] = g["Stop ID"].transform("size")
    df["rel_pos_planned"] = df["rankP"] / (df["n_stops"] - 1).clip(lower=1)

    # targets
    df["reordered"] = (df["rankP"] != df["rankA"]).astype(int)
    df["window_width"] = (df["Latest Time"] - df["Earliest Time"]).clip(lower=0)
    df["window_mid"] = (df["Earliest Time"] + df["Latest Time"]) / 2.0
    df["on_time"] = ((df["Arrived Time"] >= df["Earliest Time"]) &
                     (df["Arrived Time"] <= df["Latest Time"])).astype(int)
    df["late"] = (df["Arrived Time"] > df["Latest Time"]).astype(int)
    df["early"] = (df["Arrived Time"] < df["Earliest Time"]).astype(int)

    df = add_history_features(df)
    return df.sort_values(ROUTE_KEY + ["rankP"]).reset_index(drop=True)


def temporal_split(route: pd.DataFrame, train_frac: float = 0.60, val_frac: float = 0.20):
    """Chronological split by route week: train on the earliest weeks, tune and
    calibrate on the next, evaluate on the latest."""
    weeks = np.sort(route["route_week"].unique())
    n = len(weeks)
    n_train = max(1, int(round(n * train_frac)))
    n_val = max(1, int(round(n * val_frac)))
    parts = {"train": weeks[:n_train], "val": weeks[n_train:n_train + n_val],
             "test": weeks[n_train + n_val:]}
    split = np.select([route["route_week"].isin(w) for w in parts.values()],
                      list(parts), default="unassigned")
    out = route[ROUTE_KEY].copy()
    out["split"] = split
    return out, {f"{k}_weeks": v.tolist() for k, v in parts.items()}


def run(save: bool = True):
    df = load_raw()
    n_rows_raw = len(df)
    df = add_route_date(df)
    df, cleaning_report = clean_anomalous_routes(df)
    route = build_route_table(df)
    stop = build_stop_table(df)
    split, week_info = temporal_split(route)
    route = route.merge(split, on=ROUTE_KEY, how="left")
    stop = stop.merge(split, on=ROUTE_KEY, how="left")

    delivery = stop[stop["Delivery"] == 1]
    n_deliv = delivery.groupby(ROUTE_KEY).size()
    test_routes = route.loc[route["split"] == "test", "Route ID"]
    summary = {
        "cleaning_report": cleaning_report,
        "n_rows_raw": int(n_rows_raw),
        "n_rows": int(len(stop)),
        "n_routes": int(len(route)),
        "n_drivers": int(stop["Driver ID"].nunique()),
        "n_addresses": int(stop["Address ID"].nunique()),
        "n_weeks": int(route["route_week"].nunique()),
        "n_countries": int(stop["Country"].nunique()),
        "route_size_mean": float(route["n_stops"].mean()),
        "route_size_median": float(route["n_stops"].median()),
        "reorder_rate_mean": float(stop["reordered"].mean()),
        "pct_routes_perfect_compliance": float(
            (stop.groupby(ROUTE_KEY)["reordered"].sum() == 0).mean() * 100),
        "on_time_rate": float(delivery["on_time"].mean()),
        "late_rate": float(delivery["late"].mean()),
        "early_rate": float(delivery["early"].mean()),
        "split_route_counts": route["split"].value_counts().to_dict(),
        "test_routes_with_lt2_delivery_stops": int(
            (n_deliv.reindex(test_routes.to_numpy(), fill_value=0) < 2).sum()),
        "week_info": week_info,
    }

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        route.to_parquet(PROCESSED_DIR / "route_table.parquet", index=False)
        stop.to_parquet(PROCESSED_DIR / "stop_table.parquet", index=False)
        with open(PROCESSED_DIR / "pipeline_summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)
    return route, stop, summary


if __name__ == "__main__":
    route, stop, summary = run()
    print(json.dumps(summary, indent=2, default=str))
