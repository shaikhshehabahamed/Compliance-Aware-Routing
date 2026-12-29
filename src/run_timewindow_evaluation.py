"""
Part 2: reallocate each test route's time-window budget and evaluate on the
realized arrivals.

For every strategy the chosen windows are checked against what actually
happened. Because a driver might react to a new window, the on-time indicator
is computed under a response parameter lambda: arrivals move by lambda times
the shift of the window centre,
    y'(lambda) = y + lambda * (c - m),
where m is the historical window midpoint and c the new centre. lambda = 0
replays the realized arrivals; lambda = 1 lets drivers move fully with the
window, so only the width matters.

Intervals come from a bootstrap over test routes (and over drivers), with
per-route outcomes averaged over the 10 model seeds; pairwise p-values come
from a paired sign-flip test over routes with Holm correction.

Outputs (results/metrics)
  timewindow_evaluation.json, timewindow_route_level.parquet

Each seed is checkpointed, so seeds can run in separate processes:
    python run_timewindow_evaluation.py --seeds 0,1,2   # compute and cache only
    python run_timewindow_evaluation.py                 # all seeds, then summarise

Usage:
    python run_timewindow_evaluation.py [--smoke]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import timewindow_optimizer as two

ROOT = Path(__file__).resolve().parents[1]
RESULTS_METRICS = ROOT / "results" / "metrics"
RESULTS_PRED = ROOT / "results" / "predictions"

LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
BUDGET_SCALES = [0.7, 0.85, 1.15, 1.3]
N_BOOT = 10_000
N_PERM = 100_000


def calibrators(val: pd.DataFrame) -> dict:
    """Fitted on the validation delivery stops of one seed."""
    v = val[val["Delivery"] == 1]
    res = (v["Arrived Time"] - v["pred"]).to_numpy()
    res_blind = (v["Arrived Time"] - v["pred_blind"]).to_numpy()
    return {
        "spread": two.SpreadCalibrator().fit(res, v["spread"].to_numpy()),
        "risk": two.StratumCalibrator(5).fit(res, v["risk"].to_numpy()),
        "blind": two.StratumCalibrator(5).fit(res_blind, v["risk"].to_numpy()),
    }


def routes_of(test: pd.DataFrame) -> list[np.ndarray]:
    d = test[test["Delivery"] == 1].reset_index(drop=True)
    return d, [np.asarray(ix) for ix in d.groupby("Route ID", sort=True).indices.values() if len(ix) >= 2]


def allocate(d, idx, cal, scale=1.0, with_variants=True, ga_seed=None, timing=None):
    """Widths and centres for every strategy on one route. Returns
    {name: (centre, width)} and the model's on-time probabilities."""
    g = {c: d[c].to_numpy()[idx] for c in
         ["Arrived Time", "Earliest Time", "Latest Time", "window_width", "window_mid",
          "pred", "pred_blind", "spread", "risk"]}
    n = len(idx)
    hist_w, mid, pred = g["window_width"].astype(float), g["window_mid"], g["pred"]
    budget = hist_w.sum() * scale
    levels = two.width_grid(budget)
    P = cal["spread"].matrix(g["spread"], levels)

    def timed(name, fn):
        t = time.perf_counter()
        out = fn()
        if timing is not None:
            timing.setdefault(name, []).append(time.perf_counter() - t)
        return out

    plans = {
        "recentred": (pred, hist_w * scale),
        "equal_split": (pred, two.equal_split(n, budget)),
        "proposed": (pred, timed("exact", lambda: two.solve_exact(P, levels, budget))),
    }
    expected = {name: cal["spread"].p_within(-w / 2, w / 2, g["spread"]) for name, (_, w) in plans.items()}
    if with_variants:
        P_risk = cal["risk"].matrix(g["risk"], levels)
        plans["risk_strata"] = (pred, two.solve_exact(P_risk, levels, budget))
        expected["risk_strata"] = cal["risk"].p_within(-plans["risk_strata"][1] / 2,
                                                       plans["risk_strata"][1] / 2, g["risk"])
        plans["greedy"] = (pred, timed("greedy", lambda: two.solve_greedy(P, levels, budget)))
        expected["greedy"] = cal["spread"].p_within(-plans["greedy"][1] / 2, plans["greedy"][1] / 2, g["spread"])
        plans["oracle"] = (pred, two.oracle_cover(np.abs(g["Arrived Time"] - pred), budget))
        # earlier design: window-blind arrival model + reorder-risk strata
        P_blind = cal["blind"].matrix(g["risk"], levels)
        w_blind = two.solve_exact(P_blind, levels, budget)
        plans["blind_design"] = (g["pred_blind"], w_blind)
        expected["blind_design"] = cal["blind"].p_within(-w_blind / 2, w_blind / 2, g["risk"])
        # model-based score of the historical windows, window-aware and window-blind
        E, L = g["Earliest Time"], g["Latest Time"]
        expected["status_quo"] = cal["spread"].p_within(E - pred, L - pred, g["spread"])
        expected["status_quo_blind"] = cal["blind"].p_within(E - g["pred_blind"], L - g["pred_blind"], g["risk"])
        expected["recentred_blind"] = cal["blind"].p_within(-hist_w / 2, hist_w / 2, g["risk"])
        plans["recentred_blind"] = (g["pred_blind"], hist_w)
    if ga_seed is not None:
        w_ga = timed("ga", lambda: two.solve_ga(P, levels, budget, seed=ga_seed))
        plans["ga"] = (pred, w_ga)
        expected["ga"] = cal["spread"].p_within(-w_ga / 2, w_ga / 2, g["spread"])
    plans["status_quo"] = (mid, hist_w)

    y = g["Arrived Time"]
    hits = {}
    for name, (c, w) in plans.items():
        assert name == "status_quo" or name.startswith("recentred") or w.sum() <= budget + 1e-6, (name, w.sum(), budget)
        for lam in LAMBDAS:
            yy = y + lam * (c - mid)
            hits[f"{name}|{lam}"] = float((np.abs(yy - c) <= w / 2 + 1e-9).sum())
    exp_sum = {f"{name}|expected": float(p.sum()) for name, p in expected.items()}
    widths = {f"{name}|width": float(w.sum()) for name, (_, w) in plans.items()}
    return {"n": n, "budget": budget, **hits, **exp_sum, **widths}


def bootstrap_ci(hits: np.ndarray, n: np.ndarray, rng, n_boot=N_BOOT) -> np.ndarray:
    """Bootstrap distribution of pooled rates; rows of `hits` are clusters."""
    k = len(n)
    out = np.empty((n_boot, hits.shape[1]))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, k, k), minlength=k)
        out[b] = w @ hits / (w @ n)
    return out


def sign_flip_p(d: np.ndarray, rng, n_perm=N_PERM) -> float:
    """Two-sided paired permutation test of zero mean difference over routes."""
    obs = abs(d.sum())
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0
    count = 0
    for start in range(0, n_perm, 10_000):
        m = min(10_000, n_perm - start)
        signs = rng.integers(0, 2, (m, len(nz))) * 2 - 1
        count += int((np.abs(signs @ nz) >= obs - 1e-9).sum())
    return (count + 1) / (n_perm + 1)


def holm(p: dict) -> dict:
    order = sorted(p, key=p.get)
    adj, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, p[k] * (len(order) - i)))
        adj[k] = running
    return adj


def summarise(route_df: pd.DataFrame, drivers: pd.Series, smoke: bool) -> dict:
    hit_cols = [c for c in route_df.columns if "|" in c and not c.endswith(("expected", "width"))]
    mean = route_df.groupby("Route ID")[["n"] + hit_cols].mean()  # average over seeds
    n = mean["n"].to_numpy()
    total = n.sum()
    rates = {c: float(mean[c].sum() / total) for c in hit_cols}
    # min_count: a strategy run for one seed only (the GA) is NaN, not 0, elsewhere
    per_seed = route_df.groupby("seed")[["n"] + hit_cols].sum(min_count=1)
    seed_sd = {c: float((per_seed[c] / per_seed["n"]).std()) for c in hit_cols}

    expected = [c for c in route_df.columns if c.endswith("|expected")]
    sums = route_df.groupby("seed")[["n"] + expected].sum(min_count=1)
    exp_rates = {c.split("|")[0]: float((sums[c] / sums["n"]).mean()) for c in expected}

    rng = np.random.default_rng(0)
    n_boot = 500 if smoke else N_BOOT
    boot = bootstrap_ci(mean[hit_cols].to_numpy(), n, rng, n_boot)
    drv = drivers.reindex(mean.index).to_numpy()
    by_drv = mean.assign(driver=drv).groupby("driver")[["n"] + hit_cols].sum()
    boot_drv = bootstrap_ci(by_drv[hit_cols].to_numpy(), by_drv["n"].to_numpy(), rng, n_boot)

    def interval(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    col = {c: i for i, c in enumerate(hit_cols)}
    ci = {c: interval(boot[:, col[c]]) for c in hit_cols}
    diffs = {}
    pvals = {}
    for lam in LAMBDAS:
        for a, b in [("proposed", "status_quo"), ("proposed", "recentred"), ("proposed", "equal_split"),
                     ("proposed", "risk_strata"), ("proposed", "greedy"), ("proposed", "blind_design"),
                     ("risk_strata", "equal_split"),
                     ("equal_split", "status_quo"), ("recentred", "status_quo")]:
            ka, kb = f"{a}|{lam}", f"{b}|{lam}"
            if ka not in col or kb not in col:
                continue
            key = f"{a}-{b}|{lam}"
            delta = boot[:, col[ka]] - boot[:, col[kb]]
            delta_d = boot_drv[:, col[ka]] - boot_drv[:, col[kb]]
            diffs[key] = {"diff": rates[ka] - rates[kb], "ci_route": interval(delta), "ci_driver": interval(delta_d)}
            if lam in (0.0, 1.0):
                d = (mean[ka] - mean[kb]).to_numpy()
                pvals[key] = sign_flip_p(d, rng, 2000 if smoke else N_PERM)
    for key, p in holm(pvals).items():
        diffs[key]["p_holm"] = p
    return {"n_routes": int(len(mean)), "n_stops": int(total), "rates": rates, "rates_ci": ci,
            "rates_seed_sd": seed_sd, "expected_rates": exp_rates, "differences": diffs,
            "n_test_drivers": int(len(by_drv))}


def evaluate_seed(test: pd.DataFrame, val: pd.DataFrame, seed: int, first_seed: int,
                  smoke: bool, with_ga: bool, log) -> tuple[pd.DataFrame, list[dict], dict]:
    """Every strategy on every route for one model seed, plus the budget sweep.
    The genetic algorithm and the timings are taken on the first seed only."""
    cal = calibrators(val)
    d, routes = routes_of(test)
    if smoke:
        routes = routes[:300]
    rid = d["Route ID"].to_numpy()
    rows, sens, timing = [], [], {}
    for k, idx in enumerate(routes):
        ga_seed = k if (seed == first_seed and with_ga) else None
        row = allocate(d, idx, cal, ga_seed=ga_seed, timing=timing if seed == first_seed else None)
        rows.append({"seed": int(seed), "Route ID": int(rid[idx[0]]), **row})
    log(f"seed {seed}: {len(routes)} routes done")
    for scale in BUDGET_SCALES:
        tot = {}
        for idx in routes:
            r = allocate(d, idx, cal, scale=scale, with_variants=False)
            for k2, v in r.items():
                tot[k2] = tot.get(k2, 0) + v
        sens.append({"seed": int(seed), "scale": scale, **tot})
    log(f"seed {seed}: budget sweep done")
    return pd.DataFrame(rows), sens, {k: float(np.mean(v)) for k, v in timing.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no_ga", action="store_true")
    ap.add_argument("--seeds", help="comma-separated subset of seeds to compute and cache")
    ap.add_argument("--cache", type=Path, default=ROOT / "results" / "cache")
    args = ap.parse_args()
    suffix = "_smoke" if args.smoke else ""
    t0 = time.time()
    log = lambda m: print(f"{time.time() - t0:6.0f}s  {m}", flush=True)

    val_all = pd.read_parquet(RESULTS_PRED / f"val_predictions{suffix}.parquet")
    test_all = pd.read_parquet(RESULTS_PRED / f"test_predictions{suffix}.parquet")
    seeds = sorted(test_all["seed"].unique())
    drivers = test_all.groupby("Route ID")["Driver ID"].first()

    cache = args.cache / ("eval_smoke" if args.smoke else "eval")
    cache.mkdir(parents=True, exist_ok=True)
    todo = [int(x) for x in args.seeds.split(",")] if args.seeds else seeds
    for seed in todo:
        rows_path, extra_path = cache / f"rows_seed{seed}.parquet", cache / f"extra_seed{seed}.json"
        if rows_path.exists() and extra_path.exists():
            continue
        rows, sens, timing = evaluate_seed(test_all[test_all["seed"] == seed], val_all[val_all["seed"] == seed],
                                           seed, seeds[0], args.smoke, not args.no_ga, log)
        rows.to_parquet(rows_path, index=False)
        extra_path.write_text(json.dumps({"sens": sens, "timing": timing}, default=float))
    if len(todo) < len(seeds):
        return
    route_df = pd.concat([pd.read_parquet(cache / f"rows_seed{s}.parquet") for s in seeds], ignore_index=True)
    extras = [json.loads((cache / f"extra_seed{s}.json").read_text()) for s in seeds]
    sens = [r for e in extras for r in e["sens"]]
    timing = extras[0]["timing"]
    out = summarise(route_df, drivers, args.smoke)

    sens_df = pd.DataFrame(sens).groupby("scale").mean(numeric_only=True)
    out["budget_sensitivity"] = {
        str(s): {f"{name}|{lam}": float(r[f"{name}|{lam}"] / r["n"])
                 for name in ["proposed", "equal_split", "recentred"] for lam in (0.0, 1.0)}
        for s, r in sens_df.iterrows()}
    first = route_df[route_df["seed"] == seeds[0]]
    out["budget_used"] = {name: float(first[f"{name}|width"].sum() / first["budget"].sum())
                          for name in ["proposed", "equal_split", "risk_strata", "greedy"]}
    out["seconds_per_route"] = timing

    # CP-SAT cross-check of the dynamic programme on a sample of real routes
    cal = calibrators(val_all[val_all["seed"] == seeds[0]])
    d, routes = routes_of(test_all[test_all["seed"] == seeds[0]])
    sample = np.random.default_rng(0).choice(len(routes), size=min(len(routes), 20 if args.smoke else 500), replace=False)
    mismatches = 0
    for k in sample:
        idx = routes[k]
        spread = d["spread"].to_numpy()[idx]
        budget = d["window_width"].to_numpy()[idx].sum()
        levels = two.width_grid(budget)
        P = cal["spread"].matrix(spread, levels)
        value = np.rint(P * two.SCALE)
        col = lambda w: np.rint((w - two.MIN_WIDTH) / two.WIDTH_STEP).astype(int)
        a = value[np.arange(len(idx)), col(two.solve_exact(P, levels, budget))].sum()
        b = value[np.arange(len(idx)), col(two.solve_cpsat(P, levels, budget))].sum()
        mismatches += int(a != b)
    out["cpsat_check"] = {"routes": int(len(sample)), "objective_mismatches": mismatches}

    route_df.to_parquet(RESULTS_METRICS / f"timewindow_route_level{suffix}.parquet", index=False)
    with open(RESULTS_METRICS / f"timewindow_evaluation{suffix}.json", "w") as f:
        json.dump(out, f, indent=2)
    log("saved")
    for lam in (0.0, 1.0):
        log(f"lambda={lam}: " + "  ".join(f"{k.split('|')[0]}={v * 100:.2f}"
                                           for k, v in out["rates"].items() if k.endswith(f"|{lam}")))
    log("expected: " + "  ".join(f"{k}={v * 100:.2f}" for k, v in out["expected_rates"].items()))


if __name__ == "__main__":
    main()
