"""
Ablation of the history features (earlier weeks only, see data_pipeline.py).

For T1 and T2 the chosen method keeps its tuned parameters while the address
history, the driver history, or both are removed; each variant is refitted
over the 10 seeds. Differences from the full model are reported with 95%
bootstrap intervals over test routes (seed-averaged predictions).

Refitted variants are kept under results/cache, so an interrupted run resumes.

Output: results/metrics/ablation_features_results.json
    python run_ablation_features.py [--smoke]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import deviation_models as dm
import features as feat
from run_deviation_modeling import load_splits, prep_task
from run_model_comparison import boot_auc_diff, boot_mean_diff, ci

ROOT = Path(__file__).resolve().parents[1]
RESULTS_METRICS = ROOT / "results" / "metrics"
RESULTS_PRED = ROOT / "results" / "predictions"

VARIANTS = {
    "no_address_history": feat.ADDR_HISTORY_FEATURES,
    "no_driver_history": feat.DRIVER_HISTORY_FEATURES,
    "no_history": feat.ALL_HISTORY_FEATURES,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache", type=Path, default=ROOT / "results" / "cache")
    args = ap.parse_args()
    suffix = "_smoke" if args.smoke else ""
    seeds = [0] if args.smoke else list(range(10))

    with open(RESULTS_METRICS / f"deviation_modeling_results{suffix}.json") as f:
        res = json.load(f)
    full = pd.read_parquet(RESULTS_PRED / f"method_predictions{suffix}.parquet")
    stop, train, val, test = load_splits()
    codes, uniq = pd.factorize(test["Route ID"])
    rng = np.random.default_rng(0)
    cache = args.cache / ("ablation_smoke" if args.smoke else "ablation")
    cache.mkdir(parents=True, exist_ok=True)

    out = {}
    for task in ("T1", "T2"):
        method = res[task]["best_method"]
        params = res[task]["tuning_summary"][method]["best_params"]
        y = test["reordered"].to_numpy() if task == "T1" else test["Arrived Time"].to_numpy()
        ref = full[f"{task}|{method}"].to_numpy()
        metric = (lambda p: float(roc_auc_score(y, p))) if task == "T1" else (lambda p: float(np.abs(y - p).mean()))
        rows = {"full": {"value": metric(ref)}}
        for name, drop in VARIANTS.items():
            path = cache / f"{task}_{name}.npz"
            saved = np.load(path) if path.exists() else None
            if saved is not None and str(saved["spec"]) == json.dumps([method, params, seeds]):
                p = saved["pred"]
            else:
                data = prep_task(task, train, val, test, drop_features=drop)
                p = np.zeros(len(test))
                for seed in seeds:
                    p += dm.fit_predict(method, task, params, seed, data["X_trainval"], data["y_trainval"],
                                        data["X_test"])[0] / len(seeds)
                np.savez(path, pred=p, spec=json.dumps([method, params, seeds]))
            if task == "T1":
                d = boot_auc_diff(y, p, ref, codes, len(uniq), 100 if args.smoke else 2000, rng)
            else:
                d = boot_mean_diff(np.abs(y - p), np.abs(y - ref), codes, len(uniq), 10_000, rng)
            rows[name] = {"value": metric(p), "diff_vs_full": metric(p) - metric(ref), "diff_ci": ci(d)}
            print(task, name, rows[name], flush=True)
        out[task] = {"method": method, "metric": "auroc" if task == "T1" else "mae", "variants": rows}

    with open(RESULTS_METRICS / f"ablation_features_results{suffix}.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
