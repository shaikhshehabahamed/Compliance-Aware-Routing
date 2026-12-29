"""
Route-level comparison of the predictive methods on the test weeks.

Each method of run_deviation_modeling.py is refitted with its tuned
parameters over the 10 seeds; the seed-averaged test predictions are compared
with the chosen method by resampling whole test routes (95% bootstrap
intervals for the difference in AUROC for T1 and in MAE for T2). The
sequence network (run_sequence_baseline.py) is included. Route-level
deviation (share of reordered stops per route, and whether it exceeds the
training median) is scored for every T1 method, with the stop probabilities
averaged per route, and the sequence network is compared with the chosen
method on it.

Refitted methods are kept under results/cache, so an interrupted run resumes.

Outputs: results/metrics/model_comparison.json,
         results/predictions/method_predictions.parquet

    python run_model_comparison.py [--smoke]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import deviation_models as dm
from run_deviation_modeling import load_splits, prep_task

ROOT = Path(__file__).resolve().parents[1]
RESULTS_METRICS = ROOT / "results" / "metrics"
RESULTS_PRED = ROOT / "results" / "predictions"
N_BOOT_AUC = 2000
N_BOOT = 10_000


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def boot_auc_diff(y, a, b, codes, n_routes, n_boot, rng):
    out = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, n_routes, n_routes), minlength=n_routes)[codes]
        keep = w > 0
        out[i] = (roc_auc_score(y[keep], a[keep], sample_weight=w[keep])
                  - roc_auc_score(y[keep], b[keep], sample_weight=w[keep]))
    return out


def boot_mean_diff(err_a, err_b, codes, n_routes, n_boot, rng):
    sa = np.bincount(codes, err_a, minlength=n_routes)
    sb = np.bincount(codes, err_b, minlength=n_routes)
    n = np.bincount(codes, minlength=n_routes)
    out = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, n_routes, n_routes), minlength=n_routes)
        out[i] = w @ (sa - sb) / (w @ n)
    return out


def refit(task: str, method: str, params: dict, data: dict, test: pd.DataFrame, tau: float,
          seeds: list[int], path: Path) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Seed-averaged test predictions of one method and, for T1, its route-level
    deviation scores per seed: (MAE of the reordered share, AUROC above tau)."""
    if path.exists():
        saved = np.load(path)
        if saved["tau"] == tau and len(saved["pred"]) == len(test):
            return saved["pred"], [tuple(r) for r in saved["routes"]]
    share = test.groupby("Route ID", sort=True)["reordered"].mean()
    total, routes = np.zeros(len(test)), []
    for seed in seeds:
        pred = dm.fit_predict(method, task, params, seed, data["X_trainval"],
                              data["y_trainval"], data["X_test"])[0]
        total += pred / len(seeds)
        if task == "T1":
            degree = pd.Series(pred).groupby(test["Route ID"].to_numpy(), sort=True).mean()
            assert np.array_equal(degree.index, share.index)
            routes.append((float(np.abs(share.to_numpy() - degree.to_numpy()).mean()),
                           float(roc_auc_score(share > tau, degree))))
    np.savez(path, pred=total, routes=np.array(routes).reshape(-1, 2), tau=tau)
    return total, routes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache", type=Path, default=ROOT / "results" / "cache")
    args = ap.parse_args()
    suffix = "_smoke" if args.smoke else ""
    t0 = time.time()
    log = lambda m: print(f"{time.time() - t0:6.0f}s  {m}", flush=True)

    with open(RESULTS_METRICS / f"deviation_modeling_results{suffix}.json") as f:
        res = json.load(f)
    stop, train, val, test = load_splits()
    seeds = [0] if args.smoke else list(range(10))
    preds = test[["Route ID", "rankP"]].copy()
    with open(RESULTS_METRICS / f"sequence_baseline{suffix}.json") as f:
        base = json.load(f)
    tau = base["tau"]
    share = test.groupby("Route ID", sort=True)["reordered"].mean()
    over = (share > tau).astype(int)
    route_seed = {}
    cache = args.cache / ("comparison_smoke" if args.smoke else "comparison")
    cache.mkdir(parents=True, exist_ok=True)
    for task in ("T1", "T2"):
        data = prep_task(task, train, val, test)
        for method, info in res[task]["tuning_summary"].items():
            p, routes = refit(task, method, info["best_params"], data, test, tau, seeds,
                              cache / f"{task}_{method}.npz")
            if task == "T1":
                route_seed[method] = routes
            preds[f"{task}|{method}"] = p
            log(f"{task} {method} refitted")
    gru = pd.read_parquet(RESULTS_PRED / f"gru_stops{suffix}.parquet")
    preds = preds.merge(gru, on=["Route ID", "rankP"], how="left", validate="one_to_one")
    assert preds["gru"].notna().all()
    preds = preds.rename(columns={"gru": "T1|gru"})
    preds.to_parquet(RESULTS_PRED / f"method_predictions{suffix}.parquet", index=False)

    codes, uniq = pd.factorize(test["Route ID"])
    n_routes = len(uniq)
    rng = np.random.default_rng(0)
    n_auc = 100 if args.smoke else N_BOOT_AUC
    out = {}
    y1 = test["reordered"].to_numpy()
    y2 = test["Arrived Time"].to_numpy()
    for task in ("T1", "T2"):
        best = res[task]["best_method"]
        ref = preds[f"{task}|{best}"].to_numpy()
        rows = {}
        for col in [c for c in preds.columns if c.startswith(task + "|")]:
            method = col.split("|")[1]
            p = preds[col].to_numpy()
            if task == "T1":
                row = {"auroc": float(roc_auc_score(y1, p)),
                       "f1": float(2 * ((p >= .5) & (y1 == 1)).sum() / ((p >= .5).sum() + y1.sum()))}
                if method != best:
                    d = boot_auc_diff(y1, p, ref, codes, n_routes, n_auc, rng)
                    row["diff_vs_best"] = row["auroc"] - float(roc_auc_score(y1, ref))
                    row["diff_ci"] = ci(d)
            else:
                err = np.abs(y2 - p)
                row = {"mae": float(err.mean()),
                       "r2": float(1 - ((y2 - p) ** 2).sum() / ((y2 - y2.mean()) ** 2).sum())}
                if method != best:
                    d = boot_mean_diff(err, np.abs(y2 - ref), codes, n_routes, N_BOOT, rng)
                    row["diff_vs_best"] = row["mae"] - float(np.abs(y2 - ref).mean())
                    row["diff_ci"] = ci(d)
            rows[method] = row
            log(f"{task} {method}: {row}")
        out[task] = {"best_method": best, "methods": rows}

    # route-level deviation (share of reordered stops per route)
    methods = {m: {"degree_mae": float(np.mean([r[0] for r in v])),
                   "over_auroc": float(np.mean([r[1] for r in v]))} for m, v in route_seed.items()}
    methods["gru"] = {k: float(np.mean([r[k] for r in base["gru"]])) for k in ("degree_mae", "over_auroc")}
    best = res["T1"]["best_method"]
    gr = pd.read_parquet(RESULTS_PRED / f"gru_routes{suffix}.parquet").set_index("Route ID").reindex(share.index)
    assert gr["degree"].notna().all() and np.allclose(gr["share"], share)
    ref = preds.groupby("Route ID", sort=True)[f"T1|{best}"].mean().to_numpy()
    sh = share.to_numpy()
    n = len(sh)
    d_mae = boot_mean_diff(np.abs(sh - gr["degree"].to_numpy()), np.abs(sh - ref), np.arange(n), n, N_BOOT, rng)
    d_auc = boot_auc_diff(over.to_numpy(), gr["over"].to_numpy(), ref, np.arange(n), n, n_auc, rng)
    # "ensemble" values use predictions averaged over seeds; "methods" holds means of per-seed scores
    ens = {"gru": {"degree_mae": float(np.abs(sh - gr["degree"]).mean()),
                   "over_auroc": float(roc_auc_score(over, gr["over"]))},
           best: {"degree_mae": float(np.abs(sh - ref).mean()), "over_auroc": float(roc_auc_score(over, ref))}}
    out["route_level"] = {
        "tau": tau, "n_routes": n, "methods": methods, "ensemble": ens,
        "constant_degree_mae": base["constant_degree_mae"],
        "gru_minus_best": {
            "best": best,
            "degree_mae": ens["gru"]["degree_mae"] - ens[best]["degree_mae"],
            "degree_mae_ci": ci(d_mae),
            "over_auroc": ens["gru"]["over_auroc"] - ens[best]["over_auroc"],
            "over_auroc_ci": ci(d_auc)},
    }
    log(f"route level: {out['route_level']}")
    with open(RESULTS_METRICS / f"model_comparison{suffix}.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
