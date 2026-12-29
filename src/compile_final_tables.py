"""
Collects the result files into the paper's tables (CSV, results/tables).
Run last, after the other scripts have finished on full settings.

    python compile_final_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
TABLES = ROOT / "results" / "tables"
PROCESSED = ROOT / "data" / "processed"

METHODS = {"linear": "Logistic / ridge", "random_forest": "Random forest", "xgboost": "XGBoost",
           "lightgbm": "LightGBM", "mlp": "MLP", "gru": "BiGRU sequence model"}


def load(name: str) -> dict:
    with open(METRICS / f"{name}.json") as f:
        return json.load(f)


def dataset_summary() -> pd.DataFrame:
    with open(PROCESSED / "pipeline_summary.json") as f:
        s = json.load(f)
    e = load("timewindow_evaluation")
    split = s["split_route_counts"]
    rows = [("Routes", s["n_routes"]), ("Routes train / val / test",
             f"{split['train']} / {split['val']} / {split['test']}"),
            ("Stop-level rows", s["n_rows"]), ("Drivers", s["n_drivers"]), ("Addresses", s["n_addresses"]),
            ("Weeks", s["n_weeks"]), ("Mean route size", s["route_size_mean"]),
            ("Stop-level reorder rate", s["reorder_rate_mean"]),
            ("Routes driven exactly as planned (%)", s["pct_routes_perfect_compliance"]),
            ("Deliveries on time", s["on_time_rate"]), ("Deliveries early", s["early_rate"]),
            ("Deliveries late", s["late_rate"]),
            ("Test routes with fewer than two delivery stops", s["test_routes_with_lt2_delivery_stops"]),
            ("Reallocated test routes", e["n_routes"]), ("Reallocated test delivery stops", e["n_stops"])]
    return pd.DataFrame(rows, columns=["statistic", "value"])


def edge_jumps() -> pd.DataFrame:
    t = load("timing_analysis")
    rows = []
    for part in ("edges_all", "edges_test"):
        for h, res in t[part].items():
            if not h.startswith("h"):
                continue
            for edge, v in res.items():
                rows.append({"stops": part.split("_")[1], "bandwidth_min": int(h[1:]), "edge": edge,
                             "log_jump": v["jump"], "ci_low": v["ci"][0], "ci_high": v["ci"][1],
                             "n": v["n_in_window"]})
    return pd.DataFrame(rows)


def model_comparison() -> pd.DataFrame:
    d, m = load("deviation_modeling_results"), load("model_comparison")
    rows = []
    for method, label in METHODS.items():
        row = {"method": label}
        for task in ("T1", "T2"):
            if method in d[task]["test_summary"]:
                summ = d[task]["test_summary"][method]
                for k in ("auroc", "f1", "mae", "r2"):
                    if f"{k}_mean" in summ:
                        row[f"{task}_{k}"] = summ[f"{k}_mean"]
                        row[f"{task}_{k}_seed_sd"] = summ[f"{k}_std"]
            row[f"{task}_carried_forward"] = d[task]["best_method"] == method
            cmp = m[task]["methods"].get(method, {})
            if "diff_ci" in cmp:
                row[f"{task}_diff_vs_best"] = cmp["diff_vs_best"]
                row[f"{task}_diff_ci_low"], row[f"{task}_diff_ci_high"] = cmp["diff_ci"]
        rl = m["route_level"]["methods"].get(method)
        if rl:
            row["route_degree_mae"], row["route_over_auroc"] = rl["degree_mae"], rl["over_auroc"]
        if method == "gru":
            gru = pd.DataFrame(load("sequence_baseline")["gru"]).mean()
            row["T1_auroc"], row["T1_f1"] = gru["stop_auroc"], gru.get("stop_f1")
        rows.append(row)
    return pd.DataFrame(rows)


def ablation() -> pd.DataFrame:
    a = load("ablation_features_results")
    rows = []
    for task in ("T1", "T2"):
        for variant, v in a[task]["variants"].items():
            ci = v.get("diff_ci", [None, None])
            rows.append({"task": task, "variant": variant, "metric": a[task]["metric"], "value": v["value"],
                         "diff_vs_full": v.get("diff_vs_full"), "ci_low": ci[0], "ci_high": ci[1]})
    return pd.DataFrame(rows)


def on_time_rates() -> pd.DataFrame:
    e = load("timewindow_evaluation")
    strategies = sorted({k.split("|")[0] for k in e["rates"]})
    rows = []
    for s in strategies:
        row = {"strategy": s, "model_expected": e["expected_rates"].get(s)}
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            row[f"lambda_{lam}"] = e["rates"][f"{s}|{lam}"]
            row[f"lambda_{lam}_ci_low"], row[f"lambda_{lam}_ci_high"] = e["rates_ci"][f"{s}|{lam}"]
        rows.append(row)
    return pd.DataFrame(rows)


def paired_differences() -> pd.DataFrame:
    e = load("timewindow_evaluation")
    rows = []
    for key, v in e["differences"].items():
        pair, lam = key.split("|")
        a, b = pair.split("-")
        rows.append({"a": a, "b": b, "lambda": float(lam), "diff": v["diff"],
                     "route_ci_low": v["ci_route"][0], "route_ci_high": v["ci_route"][1],
                     "driver_ci_low": v["ci_driver"][0], "driver_ci_high": v["ci_driver"][1],
                     "p_holm": v.get("p_holm")})
    return pd.DataFrame(rows)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    tables = {"table1_dataset_summary": dataset_summary(), "table2_window_edge_jumps": edge_jumps(),
              "table3_model_comparison": model_comparison(), "table4_feature_ablation": ablation(),
              "table5_on_time_rates": on_time_rates(), "table6_paired_differences": paired_differences()}
    for name, df in tables.items():
        df.to_csv(TABLES / f"{name}.csv", index=False)
        print(f"{name}: {len(df)} rows")


if __name__ == "__main__":
    main()
