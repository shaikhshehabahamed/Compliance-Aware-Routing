"""
Sequence-network baseline in the spirit of Konovalenko et al. (2026), who
predict route deviations on this data set with deep neural networks that
read the planned stop sequence together with route and driver information,
both as the degree of deviation (regression) and as whether it exceeds a
threshold (classification). Their exact architectures and metric definitions
are not reproduced; this is a bidirectional GRU on the same chronological
split and the same planning-time features as the other T1 methods, plus a
learned driver embedding.

Outputs, per stop: P(visited out of planned order); per route: share of
reordered stops, and whether that share exceeds the training median.
run_model_comparison.py compares it with the tabular methods (their stop
probabilities averaged per route) on the test weeks.

Requires jax; run after run_deviation_modeling.py.
    python run_sequence_baseline.py [--smoke]
"""
from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, roc_auc_score

import features as feat

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS_METRICS = ROOT / "results" / "metrics"
RESULTS_PRED = ROOT / "results" / "predictions"

EMB_DIM = 8


# ---------------------------------------------------------------- data
def build_sequences(stop: pd.DataFrame):
    """Pad every route to the longest one, stops in planned order."""
    stop = stop.sort_values(["Route ID", "rankP"]).reset_index(drop=True)
    X, _ = feat.build_xy(stop, "T1")
    train = (stop["split"] == "train").to_numpy()
    med = feat.impute_fit(X[train])
    X = feat.impute_apply(X, med).to_numpy(np.float32)
    mean, std = X[train].mean(0), X[train].std(0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    drivers = {d: i + 1 for i, d in enumerate(np.unique(stop.loc[train, "Driver ID"]))}
    drv = stop["Driver ID"].map(drivers).fillna(0).astype(np.int32).to_numpy()  # 0 = unseen

    codes, route_ids = pd.factorize(stop["Route ID"])
    pos = stop.groupby("Route ID").cumcount().to_numpy()
    n_routes, max_len = len(route_ids), int(pos.max()) + 1
    Xs = np.zeros((n_routes, max_len, X.shape[1]), np.float32)
    mask = np.zeros((n_routes, max_len), np.float32)
    y = np.zeros((n_routes, max_len), np.float32)
    D = np.zeros(n_routes, np.int32)
    Xs[codes, pos] = X
    mask[codes, pos] = 1.0
    y[codes, pos] = stop["reordered"].to_numpy()
    D[codes] = drv
    split = stop.groupby("Route ID", sort=False)["split"].first().to_numpy()
    length = mask.sum(1).astype(int)
    rev = np.tile(np.arange(max_len), (n_routes, 1))
    for i, n in enumerate(length):
        rev[i, :n] = np.arange(n)[::-1]
    rows = (codes, pos)
    return dict(X=Xs, mask=mask, y=y, driver=D, split=split, rev=rev, rows=rows,
                stop=stop, n_drivers=len(drivers) + 1)


# ---------------------------------------------------------------- model
def glorot(key, shape):
    return jax.random.uniform(key, shape, jnp.float32, -1, 1) * np.sqrt(6 / sum(shape))


def init_params(key, n_feat, n_drivers, hidden, layers):
    keys = iter(jax.random.split(key, 64))
    p = {"emb": 0.1 * jax.random.normal(next(keys), (n_drivers, EMB_DIM))}
    size = n_feat + EMB_DIM
    gru = []
    for _ in range(layers):
        cell = {}
        for d in ("f", "b"):
            cell[d] = {"W": glorot(next(keys), (size, 3 * hidden)),
                       "U": glorot(next(keys), (hidden, 3 * hidden)),
                       "b": jnp.zeros(3 * hidden)}
        gru.append(cell)
        size = 2 * hidden
    p["gru"] = gru
    head_in = 2 * hidden + n_feat + EMB_DIM
    p["stop"] = [glorot(next(keys), (head_in, hidden)), jnp.zeros(hidden),
                 glorot(next(keys), (hidden, 1)), jnp.zeros(1)]
    p["route"] = [glorot(next(keys), (2 * hidden + EMB_DIM + 1, hidden)), jnp.zeros(hidden),
                  glorot(next(keys), (hidden, 2)), jnp.zeros(2)]
    return p


def gru_layer(cell, x):
    """x: (batch, time, features) -> (batch, time, hidden)."""
    hidden = cell["U"].shape[0]
    gates = x @ cell["W"] + cell["b"]

    def step(h, g):
        z, r, c = jnp.split(g, 3, axis=-1)
        u = h @ cell["U"]
        uz, ur, uc = jnp.split(u, 3, axis=-1)
        z, r = jax.nn.sigmoid(z + uz), jax.nn.sigmoid(r + ur)
        cand = jnp.tanh(c + (r * h) @ cell["U"][:, 2 * hidden:])
        h = (1 - z) * h + z * cand
        return h, h

    h0 = jnp.zeros((x.shape[0], hidden))
    _, hs = jax.lax.scan(step, h0, jnp.swapaxes(gates, 0, 1))
    return jnp.swapaxes(hs, 0, 1)


def forward(p, X, mask, driver, rev, dropout, key):
    emb = p["emb"][driver]
    x0 = jnp.concatenate([X, jnp.repeat(emb[:, None, :], X.shape[1], 1)], -1)
    h = x0
    for i, cell in enumerate(p["gru"]):
        fwd = gru_layer(cell["f"], h)
        flipped = jnp.take_along_axis(h, rev[:, :, None], axis=1)
        bwd = jnp.take_along_axis(gru_layer(cell["b"], flipped), rev[:, :, None], axis=1)
        h = jnp.concatenate([fwd, bwd], -1)
        if dropout > 0:
            key, sub = jax.random.split(key)
            h = h * jax.random.bernoulli(sub, 1 - dropout, h.shape) / (1 - dropout)
    W1, b1, W2, b2 = p["stop"]
    z = jax.nn.relu(jnp.concatenate([h, x0], -1) @ W1 + b1)
    stop_logit = (z @ W2 + b2)[..., 0]
    n = mask.sum(1, keepdims=True)
    pooled = (h * mask[..., None]).sum(1) / n
    R1, c1, R2, c2 = p["route"]
    r = jax.nn.relu(jnp.concatenate([pooled, emb, jnp.log(n)], -1) @ R1 + c1)
    route = r @ R2 + c2
    return stop_logit, jax.nn.sigmoid(route[:, 0]), route[:, 1]


def bce(logit, y):
    return jnp.maximum(logit, 0) - logit * y + jnp.log1p(jnp.exp(-jnp.abs(logit)))


def loss_fn(p, batch, tau, dropout, key):
    X, mask, driver, rev, y = batch
    stop_logit, degree, over = forward(p, X, mask, driver, rev, dropout, key)
    share = (y * mask).sum(1) / mask.sum(1)
    stop_loss = (bce(stop_logit, y) * mask).sum() / mask.sum()
    return stop_loss + jnp.abs(degree - share).mean() + bce(over, (share > tau) * 1.0).mean()


@partial(jax.jit, static_argnums=(5,))
def train_step(p, opt, batch, tau, key, dropout, lr):
    grads = jax.grad(loss_fn)(p, batch, tau, dropout, key)
    m, v, t = opt
    t = t + 1
    norm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree_util.tree_leaves(grads)))
    grads = jax.tree_util.tree_map(lambda g: g * jnp.minimum(1.0, 1.0 / (norm + 1e-9)), grads)
    m = jax.tree_util.tree_map(lambda a, g: 0.9 * a + 0.1 * g, m, grads)
    v = jax.tree_util.tree_map(lambda a, g: 0.999 * a + 0.001 * g * g, v, grads)
    p = jax.tree_util.tree_map(
        lambda w, a, b: w - lr * (a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8),
        p, m, v)
    return p, (m, v, t)


@jax.jit
def predict_batch(p, X, mask, driver, rev):
    s, degree, over = forward(p, X, mask, driver, rev, 0.0, jax.random.PRNGKey(0))
    return jax.nn.sigmoid(s), degree, jax.nn.sigmoid(over)


def predict(p, data, idx, batch=512):
    out = [predict_batch(p, data["X"][b], data["mask"][b], data["driver"][b], data["rev"][b])
           for b in np.array_split(idx, max(1, len(idx) // batch))]
    return tuple(np.concatenate([np.asarray(o[k]) for o in out]) for k in range(3))


def train(data, fit_idx, cfg, seed, tau, epochs, eval_idx=None, log=None):
    key = jax.random.PRNGKey(seed)
    p = init_params(key, data["X"].shape[2], data["n_drivers"], cfg["hidden"], cfg["layers"])
    opt = (jax.tree_util.tree_map(jnp.zeros_like, p), jax.tree_util.tree_map(jnp.zeros_like, p), 0.0)
    rng = np.random.default_rng(seed)
    history = []
    bs = cfg["batch"]
    for epoch in range(epochs):
        order = rng.permutation(fit_idx)
        for s in range(0, len(order) - bs + 1, bs):
            b = order[s:s + bs]
            batch = (data["X"][b], data["mask"][b], data["driver"][b], data["rev"][b], data["y"][b])
            key, sub = jax.random.split(key)
            p, opt = train_step(p, opt, batch, tau, sub, cfg["dropout"], cfg["lr"])
        if eval_idx is not None:
            stop_p, _, _ = predict(p, data, eval_idx)
            m = data["mask"][eval_idx] > 0
            auc = roc_auc_score(data["y"][eval_idx][m], stop_p[m])
            history.append(auc)
            if log:
                log(f"  epoch {epoch + 1}: val stop AUROC {auc:.4f}")
            if len(history) > 6 and max(history[-6:]) < max(history[:-6]):
                break
    return p, history


def route_metrics(share, degree_pred, over_score, tau) -> dict:
    return {"degree_mae": float(mean_absolute_error(share, degree_pred)),
            "over_auroc": float(roc_auc_score(share > tau, over_score))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache", type=Path, default=ROOT / "results" / "cache",
                    help="finished searches and seeds are kept here, so an interrupted run resumes")
    args = ap.parse_args()
    cache = args.cache / ("gru_smoke" if args.smoke else "gru")
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"{time.time() - t0:6.0f}s  {m}", flush=True)

    stop = pd.read_parquet(PROCESSED / "stop_table.parquet")
    data = build_sequences(stop)
    split = data["split"]
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    share = (data["y"] * data["mask"]).sum(1) / data["mask"].sum(1)
    tau = float(np.median(share[idx["train"]]))
    log(f"routes {len(split)}, max length {data['X'].shape[1]}, features {data['X'].shape[2]}, tau {tau:.3f}")

    grid = [dict(hidden=64, layers=1, lr=3e-3, dropout=0.0, batch=128),
            dict(hidden=64, layers=2, lr=3e-3, dropout=0.2, batch=128),
            dict(hidden=128, layers=1, lr=1e-3, dropout=0.2, batch=128)]
    epochs = 2 if args.smoke else 40
    seeds = [0] if args.smoke else list(range(10))
    if args.smoke:
        grid = grid[:1]
    search = []
    for i, cfg in enumerate(grid):
        path = cache / f"search{i}.json"
        if path.exists():
            search.append(json.loads(path.read_text()))
        else:
            _, hist = train(data, idx["train"], cfg, 0, tau, epochs, idx["val"], log)
            search.append({"cfg": cfg, "val_auroc": float(max(hist)), "epochs": int(np.argmax(hist)) + 1})
            path.write_text(json.dumps(search[-1]))
        log(f"config {cfg}: best val AUROC {search[-1]['val_auroc']:.4f} at epoch {search[-1]['epochs']}")
    best = max(search, key=lambda r: r["val_auroc"])

    trainval = np.concatenate([idx["train"], idx["val"]])
    test = idx["test"]
    mask_t = data["mask"][test] > 0
    y_t = data["y"][test][mask_t]
    rows = []
    mean_stop = np.zeros((len(test), data["X"].shape[1]))
    mean_degree, mean_over = np.zeros(len(test)), np.zeros(len(test))
    for seed in seeds:
        path = cache / f"test_seed{seed}.npz"
        if path.exists():
            z = np.load(path)
            stop_p, degree, over = z["stop_p"], z["degree"], z["over"]
        else:
            p, _ = train(data, trainval, best["cfg"], seed, tau, best["epochs"])
            stop_p, degree, over = (np.asarray(a) for a in predict(p, data, test))
            np.savez(path, stop_p=stop_p, degree=degree, over=over)
        mean_stop += stop_p / len(seeds)
        mean_degree += degree / len(seeds)
        mean_over += over / len(seeds)
        rows.append({"seed": seed, "stop_auroc": float(roc_auc_score(y_t, stop_p[mask_t])),
                     "stop_f1": float(f1_score(y_t, stop_p[mask_t] >= 0.5)),
                     **route_metrics(share[test], degree, over, tau)})
        log(f"seed {seed}: {rows[-1]}")

    # seed-averaged test predictions, for the route-level comparison
    ids = data["stop"].groupby("Route ID", sort=False)["Route ID"].first().to_numpy()[test]
    pos = np.tile(np.arange(data["X"].shape[1]), (len(test), 1))
    RESULTS_PRED.mkdir(parents=True, exist_ok=True)
    tag = "_smoke" if args.smoke else ""
    pd.DataFrame({"Route ID": np.repeat(ids, mask_t.sum(1)), "rankP": pos[mask_t],
                  "gru": mean_stop[mask_t]}).to_parquet(RESULTS_PRED / f"gru_stops{tag}.parquet", index=False)
    pd.DataFrame({"Route ID": ids, "degree": mean_degree, "over": mean_over,
                  "share": share[test]}).to_parquet(RESULTS_PRED / f"gru_routes{tag}.parquet", index=False)

    out = {"tau": tau, "search": search, "gru": rows,
           "constant_degree_mae": float(mean_absolute_error(share[test],
                                        np.full(len(test), share[trainval].mean())))}
    suffix = "_smoke" if args.smoke else ""
    with open(RESULTS_METRICS / f"sequence_baseline{suffix}.json", "w") as f:
        json.dump(out, f, indent=2)
    log(json.dumps(pd.DataFrame(rows).mean().to_dict()))
    log(f"constant-predictor degree MAE {out['constant_degree_mae']:.4f}")


if __name__ == "__main__":
    main()
