"""
Part 1: tune the models on the validation weeks, evaluate them on the test
weeks over 10 seeds, and save the predictions used by the time-window
evaluation.

  T1, T2    five methods each; the method carried forward is the one with the
            best VALIDATION score
  T2_blind  the chosen T2 method without the window inputs (diagnostic)
  spread    |T2 error| model, trained on out-of-fold errors

Outputs
  results/metrics/deviation_modeling_results.json
  results/predictions/val_predictions.parquet   (models fitted on train)
  results/predictions/test_predictions.parquet  (models fitted on train+val)

Every finished unit of work is written to a cache directory and reused, so an
interrupted run resumes where it stopped. --stage runs one part only (the T1
and T2 parts are independent and can run side by side).

Usage:
    python run_deviation_modeling.py --smoke   # quick correctness check
    python run_deviation_modeling.py           # full run
    python run_deviation_modeling.py --stage T1|T2|predict [--seeds 0,1,2]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import deviation_models as dm
import features as feat

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS_METRICS = ROOT / "results" / "metrics"
RESULTS_PRED = ROOT / "results" / "predictions"

KEEP = ["Route ID", "Driver ID", "Stop ID", "route_week", "rankP", "Delivery", "Depot",
        "Arrived Time", "Earliest Time", "Latest Time", "window_width", "window_mid",
        "reordered", "on_time"]


def cached(path: Path | None, compute):
    """JSON result of compute(), reused from `path` when it exists."""
    if path is not None and path.exists():
        return json.loads(path.read_text())
    out = compute()
    if path is not None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, default=float))
        tmp.rename(path)
    return out


def load_splits():
    stop = pd.read_parquet(PROCESSED / "stop_table.parquet")
    return stop, *(stop[stop["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))


def prep_task(task: str, train, val, test, drop_features=None) -> dict:
    X_train, y_train = feat.build_xy(train, task, drop_features)
    X_val, y_val = feat.build_xy(val, task, drop_features)
    X_test, y_test = feat.build_xy(test, task, drop_features)
    X_val = X_val.reindex(columns=X_train.columns, fill_value=0.0)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)
    medians = feat.impute_fit(X_train)
    X_train, X_val, X_test = (feat.impute_apply(X, medians) for X in (X_train, X_val, X_test))
    return dict(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test,
                X_trainval=pd.concat([X_train, X_val], ignore_index=True),
                y_trainval=np.concatenate([y_train, y_val]),
                feature_names=list(X_train.columns))


def tune_and_evaluate(task: str, data: dict, methods: list[str], n_trials: int,
                      seeds: list[int], log, cache: Path | None = None) -> dict:
    clf = dm.is_classification(task)
    tuning, rows = {}, []
    for method in methods:
        def tune(method=method):
            t0 = time.time()
            params, score = dm.tune(method, task, data["X_train"], data["y_train"],
                                    data["X_val"], data["y_val"], n_trials=n_trials)
            return {"best_params": params, "best_val_score": score,
                    "tuning_seconds": round(time.time() - t0, 1)}

        tuning[method] = cached(cache and cache / f"{task}_{method}_tune.json", tune)
        params, score = tuning[method]["best_params"], tuning[method]["best_val_score"]
        log(f"[{task}] {method}: {tuning[method]['tuning_seconds']}s, "
            f"val {'AUROC' if clf else 'neg-MAE'}={score:.4f}, {params}")
        for seed in seeds:
            def evaluate(method=method, params=params, seed=seed):
                pred = dm.fit_predict(method, task, params, seed, data["X_trainval"],
                                      data["y_trainval"], data["X_test"])[0]
                m = (dm.classification_metrics if clf else dm.regression_metrics)(data["y_test"], pred)
                return {"method": method, "seed": seed, **m}

            rows.append(cached(cache and cache / f"{task}_{method}_test{seed}.json", evaluate))
        means = pd.DataFrame([r for r in rows if r["method"] == method]).mean(numeric_only=True)
        log(f"[{task}] {method}: test " + ", ".join(f"{k}={v:.4f}" for k, v in means.items() if k != "seed"))
    best = max(methods, key=lambda m: tuning[m]["best_val_score"])
    res = pd.DataFrame(rows)
    summary = res.drop(columns="seed").groupby("method").agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    return {"tuning_summary": tuning, "multiseed_results": rows,
            "test_summary": summary.to_dict(orient="index"), "best_method": best,
            "feature_names": data["feature_names"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", choices=["all", "T1", "T2", "predict"], default="all")
    ap.add_argument("--seeds", help="comma-separated subset of seeds for --stage predict")
    ap.add_argument("--cache", type=Path, default=ROOT / "results" / "cache")
    args = ap.parse_args()
    methods = ["linear", "xgboost"] if args.smoke else dm.METHODS
    n_trials, n_spread, seeds = (2, 2, [0]) if args.smoke else (30, 20, list(range(10)))
    suffix = "_smoke" if args.smoke else ""

    t_start = time.time()
    log = lambda msg: print(f"{time.time() - t_start:7.0f}s  {msg}", flush=True)
    stop, train, val, test = load_splits()
    log(f"train={len(train)} val={len(val)} test={len(test)} rows")

    cache = args.cache / ("smoke" if args.smoke else "full")
    cache.mkdir(parents=True, exist_ok=True)
    data = {t: prep_task(t, train, val, test) for t in ("T1", "T2", "T2_blind")}
    if args.stage in ("T1", "T2"):
        tune_and_evaluate(args.stage, data[args.stage], methods, n_trials, seeds, log, cache)
        return
    results = {t: tune_and_evaluate(t, data[t], methods, n_trials, seeds, log, cache) for t in ("T1", "T2")}
    m2 = results["T2"]["best_method"]
    results["T2_blind"] = tune_and_evaluate("T2_blind", data["T2_blind"], [m2], n_trials, seeds, log, cache)

    # spread model, tuned on validation errors of the train-only T2 model
    p2 = results["T2"]["tuning_summary"][m2]["best_params"]
    d2 = data["T2"]
    def tune_spread():
        oof0 = dm.oof_predictions(m2, p2, "T2", d2["X_train"], d2["y_train"], train["route_week"], 0)
        pred_val0 = dm.fit_predict(m2, "T2", p2, 0, d2["X_train"], d2["y_train"], d2["X_val"])[0]
        S_train = dm.spread_features(d2["X_train"], oof0, train["window_mid"].to_numpy())
        S_val = dm.spread_features(d2["X_val"], pred_val0, val["window_mid"].to_numpy())
        params, score = dm.tune_spread(S_train, np.abs(d2["y_train"] - oof0), S_val,
                                       np.abs(d2["y_val"] - pred_val0), n_trials=n_spread)
        return {"best_params": params, "val_mae_of_abs_error": -score}

    results["spread"] = cached(cache / "spread_tune.json", tune_spread)
    sp_params = results["spread"]["best_params"]
    log(f"[spread] val MAE of |error| = {results['spread']['val_mae_of_abs_error']:.2f}, {sp_params}")

    # predictions for the time-window evaluation
    t1m = results["T1"]["best_method"]
    p1 = results["T1"]["tuning_summary"][t1m]["best_params"]
    mb = results["T2_blind"]["best_method"]
    pb = results["T2_blind"]["tuning_summary"][mb]["best_params"]
    val_frames, test_frames = [], []
    todo = [int(x) for x in args.seeds.split(",")] if args.seeds else seeds
    for seed in todo:
        v_path, t_path = cache / f"val_seed{seed}.parquet", cache / f"test_seed{seed}.parquet"
        if v_path.exists() and t_path.exists():
            val_frames.append(pd.read_parquet(v_path))
            test_frames.append(pd.read_parquet(t_path))
            continue
        d1, db = data["T1"], data["T2_blind"]
        # stage A: fitted on train, predicts val (calibration)
        risk_v = dm.fit_predict(t1m, "T1", p1, seed, d1["X_train"], d1["y_train"], d1["X_val"])[0]
        blind_v = dm.fit_predict(mb, "T2_blind", pb, seed, db["X_train"], db["y_train"], db["X_val"])[0]
        oof = dm.oof_predictions(m2, p2, "T2", d2["X_train"], d2["y_train"], train["route_week"], seed)
        pred_v = dm.fit_predict(m2, "T2", p2, seed, d2["X_train"], d2["y_train"], d2["X_val"])[0]
        S_tr = dm.spread_features(d2["X_train"], oof, train["window_mid"].to_numpy())
        S_v = dm.spread_features(d2["X_val"], pred_v, val["window_mid"].to_numpy())
        spread_v = dm.fit_spread(sp_params, seed, S_tr, np.abs(d2["y_train"] - oof), S_v)[0]
        # stage B: fitted on train+val, predicts test
        risk_t = dm.fit_predict(t1m, "T1", p1, seed, d1["X_trainval"], d1["y_trainval"], d1["X_test"])[0]
        blind_t = dm.fit_predict(mb, "T2_blind", pb, seed, db["X_trainval"], db["y_trainval"], db["X_test"])[0]
        groups = np.concatenate([train["route_week"].to_numpy(), val["route_week"].to_numpy()])
        oof_tv = dm.oof_predictions(m2, p2, "T2", d2["X_trainval"], d2["y_trainval"], groups, seed)
        pred_t = dm.fit_predict(m2, "T2", p2, seed, d2["X_trainval"], d2["y_trainval"], d2["X_test"])[0]
        mids_tv = np.concatenate([train["window_mid"].to_numpy(), val["window_mid"].to_numpy()])
        S_tv = dm.spread_features(d2["X_trainval"], oof_tv, mids_tv)
        S_te = dm.spread_features(d2["X_test"], pred_t, test["window_mid"].to_numpy())
        spread_t = dm.fit_spread(sp_params, seed, S_tv, np.abs(d2["y_trainval"] - oof_tv), S_te)[0]
        val_frames.append(val[KEEP].assign(seed=seed, risk=risk_v, pred=pred_v,
                                           pred_blind=blind_v, spread=spread_v))
        test_frames.append(test[KEEP].assign(seed=seed, risk=risk_t, pred=pred_t,
                                             pred_blind=blind_t, spread=spread_t))
        val_frames[-1].to_parquet(v_path, index=False)
        test_frames[-1].to_parquet(t_path, index=False)
        log(f"predictions for seed {seed} done")
    if len(todo) < len(seeds):
        return

    RESULTS_METRICS.mkdir(parents=True, exist_ok=True)
    RESULTS_PRED.mkdir(parents=True, exist_ok=True)
    pd.concat(val_frames, ignore_index=True).to_parquet(RESULTS_PRED / f"val_predictions{suffix}.parquet", index=False)
    pd.concat(test_frames, ignore_index=True).to_parquet(RESULTS_PRED / f"test_predictions{suffix}.parquet", index=False)
    with open(RESULTS_METRICS / f"deviation_modeling_results{suffix}.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    log("saved results")


if __name__ == "__main__":
    main()
