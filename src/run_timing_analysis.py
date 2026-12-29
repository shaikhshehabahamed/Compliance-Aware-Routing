"""
Do drivers time their arrivals to the promised window?

1. Edge discontinuity (McCrary-type density test): the log jump in the density
   of arrivals at the window opening and at the closing, from local linear
   fits (triangular kernel, 1-min bins) on each side, with a bootstrap over
   routes. The same test at placebo points 45 to 120 min away from the edges;
   the 60 and 120 min ones fall on whole hours, as most window edges do, and so
   rule out a round-clock effect.
   Opening tests use windows opening at least one bandwidth after the time
   origin, because no arrival can precede time zero.
2. Shifted-window placebo: the share of test arrivals inside the historical
   windows moved by delta, compared with the share that the calibrated
   arrival models expect.
3. Excess clustering: observed minus model-expected share inside the
   historical windows on the reallocated test stops, with a route bootstrap.

Output: results/metrics/timing_analysis.json
    python run_timing_analysis.py [--smoke]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_timewindow_evaluation import calibrators, routes_of

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS_METRICS = ROOT / "results" / "metrics"
RESULTS_PRED = ROOT / "results" / "predictions"

BIN = 1.0
BANDWIDTHS = [15, 30, 60]
PLACEBOS = [-120, -90, -60, -45, 45, 60, 90, 120]
SHIFTS = np.arange(-240, 241, 15)


def jump(counts: np.ndarray, mids: np.ndarray, h: float) -> np.ndarray:
    """log(right limit / left limit) of the binned density at 0, for each row
    of `counts` (bootstrap replicates)."""
    w = 1 - np.abs(mids) / h                       # triangular kernel
    out = []
    for side in (mids < 0, mids > 0):
        x, ws = mids[side], w[side]
        X = np.stack([np.ones_like(x), x], 1)
        A = np.linalg.solve(X.T @ (X * ws[:, None]), X.T * ws)   # 2 x bins
        out.append(np.maximum(counts[:, side] @ A[0], 1e-9))       # value at 0
    return np.log(out[1] / out[0])


def edge_test(offset: np.ndarray, route: np.ndarray, h: float, n_boot: int, seed: int = 0) -> dict:
    edges = np.arange(-h, h + BIN, BIN)
    mids = (edges[:-1] + edges[1:]) / 2
    codes, uniq = pd.factorize(route)
    idx = np.digitize(offset, edges) - 1
    ok = (idx >= 0) & (idx < len(mids))
    per_route = np.zeros((len(uniq), len(mids)))
    np.add.at(per_route, (codes[ok], idx[ok]), 1)
    point = float(jump(per_route.sum(0, keepdims=True), mids, h)[0])
    rng = np.random.default_rng(seed)
    reps = np.empty((n_boot, len(mids)))
    for b in range(n_boot):
        reps[b] = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) @ per_route
    boots = jump(reps, mids, h)
    return {"jump": point, "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n_in_window": int(ok.sum())}


def edge_analysis(d: pd.DataFrame, n_boot: int) -> dict:
    y = d["Arrived Time"].to_numpy()
    E, L = d["Earliest Time"].to_numpy(), d["Latest Time"].to_numpy()
    route = d["Route ID"].to_numpy()
    out = {"n_stops": int(len(d))}
    for h in BANDWIDTHS:
        res = {}
        for edge, ref in (("open", E), ("close", L)):
            for shift in [0] + PLACEBOS:
                point = ref + shift
                # both sides observable, and no other window edge within reach
                keep = point >= h
                keep &= (np.abs(point - E) >= h) | ((edge == "open") & (shift == 0))
                keep &= (np.abs(point - L) >= h) | ((edge == "close") & (shift == 0))
                if keep.sum() < 100:
                    continue
                res[f"{edge}{shift:+d}"] = edge_test((y - point)[keep], route[keep], h, n_boot)
        out[f"h{h}"] = res
    return out


def shift_curve(test_all: pd.DataFrame, val_all: pd.DataFrame) -> dict:
    """Observed and model-expected share inside [E+delta, L+delta]."""
    curves = {"observed": [], "blind_model": [], "aware_model": []}
    seeds = sorted(test_all["seed"].unique())
    model = {k: np.zeros(len(SHIFTS)) for k in ("blind_model", "aware_model")}
    for seed in seeds:
        cal = calibrators(val_all[val_all["seed"] == seed])
        d = test_all[(test_all["seed"] == seed) & (test_all["Delivery"] == 1)]
        E, L = d["Earliest Time"].to_numpy(), d["Latest Time"].to_numpy()
        pred, blind = d["pred"].to_numpy(), d["pred_blind"].to_numpy()
        for i, delta in enumerate(SHIFTS):
            model["aware_model"][i] += cal["spread"].p_within(E + delta - pred, L + delta - pred,
                                                              d["spread"].to_numpy()).mean()
            model["blind_model"][i] += cal["blind"].p_within(E + delta - blind, L + delta - blind,
                                                             d["risk"].to_numpy()).mean()
    d = test_all[(test_all["seed"] == seeds[0]) & (test_all["Delivery"] == 1)]
    y, E, L = d["Arrived Time"].to_numpy(), d["Earliest Time"].to_numpy(), d["Latest Time"].to_numpy()
    curves["observed"] = [float(((y >= E + s) & (y <= L + s)).mean()) for s in SHIFTS]
    for k in model:
        curves[k] = (model[k] / len(seeds)).tolist()
    return {"shift": SHIFTS.tolist(), **curves}


def excess_clustering(test_all: pd.DataFrame, val_all: pd.DataFrame, n_boot: int) -> dict:
    """Do arrivals fall inside their historical windows more often than each
    calibrated model expects? Same stops as the reallocation evaluation
    (routes with at least two delivery stops), probabilities averaged over
    seeds, interval from a bootstrap over routes."""
    seeds = sorted(test_all["seed"].unique())
    expected = {"blind_model": 0.0, "aware_model": 0.0}
    key = None
    for seed in seeds:
        cal = calibrators(val_all[val_all["seed"] == seed])
        d, routes = routes_of(test_all[test_all["seed"] == seed])
        d = d.iloc[np.concatenate(routes)]
        this = d[["Route ID", "rankP"]].to_numpy()
        assert key is None or np.array_equal(this, key)
        key = this
        E, L = d["Earliest Time"].to_numpy(), d["Latest Time"].to_numpy()
        pred, blind = d["pred"].to_numpy(), d["pred_blind"].to_numpy()
        expected["aware_model"] += cal["spread"].p_within(E - pred, L - pred, d["spread"].to_numpy()) / len(seeds)
        expected["blind_model"] += cal["blind"].p_within(E - blind, L - blind, d["risk"].to_numpy()) / len(seeds)
    y = d["Arrived Time"].to_numpy()
    observed = ((y >= E) & (y <= L)).astype(float)
    codes, uniq = pd.factorize(d["Route ID"])
    n = np.bincount(codes)
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(n_boot)]
    out = {"n_stops": int(len(d)), "n_routes": int(len(uniq)), "observed": float(observed.mean())}
    for name, p in expected.items():
        excess = np.bincount(codes, observed - p)
        boots = [w @ excess / (w @ n) for w in draws]
        out[name] = {"expected": float(p.mean()), "excess": float((observed - p).mean()),
                     "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    return out


def width_table(d: pd.DataFrame) -> list[dict]:
    """On-time share and arrival offset from the window midpoint by width."""
    bins = [0, 60, 120, 240, 480, np.inf]
    labels = ["<=1 h", "1-2 h", "2-4 h", "4-8 h", ">8 h"]
    cut = pd.cut(d["window_width"], bins=bins, labels=labels)
    off = (d["Arrived Time"] - d["window_mid"]).abs()
    rows = []
    for lab in labels:
        m = cut == lab
        rows.append({"width": lab, "n": int(m.sum()), "on_time": float(d.loc[m, "on_time"].mean()),
                     "median_abs_offset": float(off[m].median()),
                     "median_offset_over_half_width": float((off[m] / (d.loc[m, "window_width"] / 2)).median())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    suffix = "_smoke" if args.smoke else ""
    n_boot = 200 if args.smoke else 2000

    stop = pd.read_parquet(PROCESSED / "stop_table.parquet")
    d = stop[(stop["Delivery"] == 1) & (stop["window_width"] > 0)]
    val_all = pd.read_parquet(RESULTS_PRED / f"val_predictions{suffix}.parquet")
    test_all = pd.read_parquet(RESULTS_PRED / f"test_predictions{suffix}.parquet")

    out = {"edges_all": edge_analysis(d, n_boot),
           "edges_test": edge_analysis(d[d["split"] == "test"], n_boot),
           "shift_curve": shift_curve(test_all, val_all),
           "excess": excess_clustering(test_all, val_all, n_boot),
           "by_width": width_table(d),
           "share_window_opens_at_origin": float((d["Earliest Time"] == 0).mean())}
    # T1 reorder risk versus arrival-time error (one seed)
    t = test_all[(test_all["seed"] == test_all["seed"].min()) & (test_all["Delivery"] == 1)]
    err = (t["Arrived Time"] - t["pred"]).abs()
    q = pd.qcut(t["risk"], 5, labels=False)
    s = pd.qcut(t["spread"], 5, labels=False)
    out["median_abs_error_by_risk_quintile"] = err.groupby(q).median().tolist()
    out["median_abs_error_by_spread_quintile"] = err.groupby(s).median().tolist()

    with open(RESULTS_METRICS / f"timing_analysis{suffix}.json", "w") as f:
        json.dump(out, f, indent=2)
    for h in BANDWIDTHS:
        for k, v in out["edges_all"][f"h{h}"].items():
            print(f"h={h:3d} {k:10s} jump {v['jump']:+.3f}  CI [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]  n={v['n_in_window']}")
    print(json.dumps(out["by_width"], indent=1))
    print(json.dumps(out["excess"], indent=1))
    print("risk quintiles", np.round(out["median_abs_error_by_risk_quintile"], 1),
          "spread quintiles", np.round(out["median_abs_error_by_spread_quintile"], 1))


if __name__ == "__main__":
    main()
