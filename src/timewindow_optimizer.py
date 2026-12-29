"""
Time-window reallocation: calibrated on-time probabilities and allocation
of each route's existing window budget.

For a route with stops i = 1..n the budget is B = sum_i (L_i - E_i), the
minutes already promised. Each stop receives one width w_j from a 15-minute
grid, its window is centred on the predicted arrival time, and the widths may
not exceed B in total. Maximising the expected number of on-time stops is a
multiple-choice knapsack problem, solved here exactly by dynamic programming
over the grid (solve_exact), with CP-SAT (solve_cpsat), a greedy heuristic
and a genetic algorithm available for comparison.

Calibrators turn an arrival prediction into P(on time | width):
  SpreadCalibrator  residuals scaled by a predicted per-stop spread
                    (proposed)
  StratumCalibrator residuals pooled within quantile strata of a score,
                    here the T1 reorder probability (earlier design)
Both are fitted on the validation weeks only.
"""
from __future__ import annotations

import numpy as np

MIN_WIDTH = 15.0     # minutes
MAX_WIDTH = 1200.0   # minutes
WIDTH_STEP = 15.0    # grid spacing, minutes
SCALE = 10_000       # probability resolution of the integer solvers
_NEG = -(10 ** 15)


def width_grid(budget: float) -> np.ndarray:
    hi = min(MAX_WIDTH, max(MIN_WIDTH, budget))
    return np.arange(MIN_WIDTH, hi + WIDTH_STEP, WIDTH_STEP)


class SpreadCalibrator:
    """Empirical CDF of the standardised residual r / s, where r = actual minus
    predicted arrival and s is the predicted spread of the stop."""

    def fit(self, residual: np.ndarray, spread: np.ndarray) -> "SpreadCalibrator":
        self.z_ = np.sort(np.asarray(residual) / np.asarray(spread))
        return self

    def p_within(self, lower: np.ndarray, upper: np.ndarray, spread: np.ndarray) -> np.ndarray:
        """P(lower <= r <= upper) for offsets from the predicted arrival."""
        hi = np.searchsorted(self.z_, upper / spread, side="right")
        lo = np.searchsorted(self.z_, lower / spread, side="left")
        return (hi - lo) / len(self.z_)

    def matrix(self, spread: np.ndarray, levels: np.ndarray) -> np.ndarray:
        """n_stops x n_levels matrix of P(on time) for centred windows."""
        half = levels[None, :] / 2.0 / np.asarray(spread)[:, None]
        hi = np.searchsorted(self.z_, half, side="right")
        lo = np.searchsorted(self.z_, -half, side="left")
        return (hi - lo) / len(self.z_)


class StratumCalibrator:
    """Empirical CDF of the residual within quantile strata of a score."""

    def __init__(self, n_strata: int = 5):
        self.n_strata = n_strata

    def fit(self, residual: np.ndarray, score: np.ndarray) -> "StratumCalibrator":
        self.edges_ = np.quantile(score, np.linspace(0, 1, self.n_strata + 1))[1:-1]
        strata = self.stratum_of(score)
        self.resid_ = {}
        for s in range(self.n_strata):
            vals = residual[strata == s]
            self.resid_[s] = np.sort(vals if len(vals) > 5 else residual)
        return self

    def stratum_of(self, score: np.ndarray) -> np.ndarray:
        return np.digitize(score, self.edges_)

    def p_within(self, lower: np.ndarray, upper: np.ndarray, score: np.ndarray) -> np.ndarray:
        strata = self.stratum_of(score)
        out = np.empty(len(strata))
        for s in np.unique(strata):
            m = strata == s
            r = self.resid_[s]
            out[m] = (np.searchsorted(r, upper[m], side="right")
                      - np.searchsorted(r, lower[m], side="left")) / len(r)
        return out

    def matrix(self, score: np.ndarray, levels: np.ndarray) -> np.ndarray:
        strata = self.stratum_of(score)
        rows = {}
        for s in np.unique(strata):
            r = self.resid_[s]
            rows[s] = (np.searchsorted(r, levels / 2.0, side="right")
                       - np.searchsorted(r, -levels / 2.0, side="left")) / len(r)
        return np.stack([rows[s] for s in strata])


def _grid_units(levels: np.ndarray, budget: float) -> tuple[np.ndarray, int]:
    w = np.rint(levels / WIDTH_STEP).astype(np.int64)
    return w, int(np.floor(budget / WIDTH_STEP + 1e-9))


def equal_split(n: int, budget: float) -> np.ndarray:
    """Same width for every stop (largest grid level that fits), leftover grid
    steps handed to the first stops. Uses the same grid as the optimisers, so
    the exact optimum is never below it on the calibrated objective."""
    levels = width_grid(budget)
    fits = levels[levels * n <= budget + 1e-9]
    if len(fits) == 0:
        return np.full(n, budget / n)
    widths = np.full(n, fits[-1])
    extra = int((budget - fits[-1] * n + 1e-9) // WIDTH_STEP)
    bump = min(extra, n)
    widths[:bump] = np.minimum(widths[:bump] + WIDTH_STEP, levels[-1])
    return widths


def solve_exact(P: np.ndarray, levels: np.ndarray, budget: float) -> np.ndarray:
    """Exact multiple-choice knapsack by dynamic programming in grid units.
    Returns one width per stop; falls back to an equal split when even the
    minimum width for every stop exceeds the budget."""
    n, m = P.shape
    w, cap = _grid_units(levels, budget)
    if w[0] * n > cap:
        return np.full(n, budget / n)
    value = np.rint(P * SCALE).astype(np.int64)
    m = int(np.searchsorted(w, cap, side="right"))       # levels that fit at all
    f = np.full(cap + 1, _NEG, dtype=np.int64)
    f[0] = 0
    choice = np.zeros((n, cap + 1), dtype=np.int16)
    idx = np.arange(cap + 1)[None, :] - w[:m][:, None]   # predecessor capacity
    ok = idx >= 0
    idx = np.where(ok, idx, 0)
    for i in range(n):
        g = np.where(ok, f[idx] + value[i, :m][:, None], _NEG)
        choice[i] = np.argmax(g, axis=0)
        f = g[choice[i], np.arange(cap + 1)]
    c = int(np.argmax(f))
    out = np.zeros(n)
    for i in range(n - 1, -1, -1):
        j = choice[i, c]
        out[i] = levels[j]
        c -= w[j]
    return out


def solve_cpsat(P: np.ndarray, levels: np.ndarray, budget: float,
                time_limit_s: float = 10.0) -> np.ndarray:
    """Same problem solved as a constraint programme (used to verify
    solve_exact)."""
    from ortools.sat.python import cp_model

    n, m = P.shape
    w, cap = _grid_units(levels, budget)
    if w[0] * n > cap:
        return np.full(n, budget / n)
    value = np.rint(P * SCALE).astype(int)
    model = cp_model.CpModel()
    x = [[model.NewBoolVar(f"x{i}_{j}") for j in range(m)] for i in range(n)]
    for i in range(n):
        model.AddExactlyOne(x[i])
    model.Add(sum(int(w[j]) * x[i][j] for i in range(n) for j in range(m)) <= cap)
    model.Maximize(sum(int(value[i, j]) * x[i][j] for i in range(n) for j in range(m)))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_search_workers = 4
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("CP-SAT found no solution")
    return np.array([levels[next(j for j in range(m) if solver.Value(x[i][j]))] for i in range(n)])


def solve_greedy(P: np.ndarray, levels: np.ndarray, budget: float) -> np.ndarray:
    """Water-filling: start every stop at the minimum width and repeatedly give
    one grid step to the stop with the largest gain in P."""
    n, m = P.shape
    w, cap = _grid_units(levels, budget)
    if w[0] * n > cap:
        return np.full(n, budget / n)
    lvl = np.zeros(n, dtype=int)
    remaining = cap - int(w[0]) * n
    rows = np.arange(n)
    while remaining > 0:
        nxt = np.minimum(lvl + 1, m - 1)
        gain = np.where(lvl < m - 1, P[rows, nxt] - P[rows, lvl], -np.inf)
        i = int(np.argmax(gain))
        if gain[i] <= 0:
            break
        lvl[i] += 1
        remaining -= 1
    return levels[lvl]


def solve_ga(P: np.ndarray, levels: np.ndarray, budget: float, seed: int = 0,
             population_size: int = 30, generations: int = 40,
             crossover_rate: float = 0.8, mutation_rate: float = 0.1,
             tournament_size: int = 3, elitism: int = 2) -> np.ndarray:
    """Genetic algorithm with fixed, standard settings on the same grid:
    integer genes (one width level per stop), tournament selection, uniform
    crossover, random-reset mutation, elitism, and a repair step that lowers
    the gene losing the least probability per minute (Chu and Beasley, 1998)."""
    n, m = P.shape
    if levels[0] * n > budget:
        return np.full(n, budget / n)
    rng = np.random.default_rng(seed)
    idx = np.arange(n)

    def repair(ind):
        ind = ind.copy()
        total = levels[ind].sum()
        while total > budget + 1e-9:
            j = np.where(ind > 0)[0]
            freed = levels[ind[j]] - levels[ind[j] - 1]
            k = int(np.argmin((P[j, ind[j]] - P[j, ind[j] - 1]) / freed))
            ind[j[k]] -= 1
            total -= freed[k]
        return ind

    pop = np.stack([repair(rng.integers(0, m, size=n)) for _ in range(population_size)])
    fit = P[idx[None, :], pop].sum(axis=1)
    best, best_fit = pop[int(np.argmax(fit))].copy(), float(fit.max())
    for _ in range(generations):
        order = np.argsort(-fit)
        new = [pop[order[i]].copy() for i in range(elitism)]
        while len(new) < population_size:
            a = rng.integers(0, population_size, size=tournament_size)
            b = rng.integers(0, population_size, size=tournament_size)
            p1, p2 = pop[a[np.argmax(fit[a])]], pop[b[np.argmax(fit[b])]]
            child = np.where(rng.random(n) < 0.5, p1, p2) if rng.random() < crossover_rate else p1.copy()
            mut = rng.random(n) < mutation_rate
            if mut.any():
                child = child.copy()
                child[mut] = rng.integers(0, m, size=int(mut.sum()))
            new.append(repair(child))
        pop = np.stack(new)
        fit = P[idx[None, :], pop].sum(axis=1)
        if fit.max() > best_fit:
            best_fit, best = float(fit.max()), pop[int(np.argmax(fit))].copy()
    return levels[best]


def oracle_cover(abs_error: np.ndarray, budget: float) -> np.ndarray:
    """Hindsight bound for width allocation around the same predictions: each
    stop needs the smallest grid width covering its realised error, and as many
    stops as possible are covered (cheapest first), the rest get the minimum."""
    n = len(abs_error)
    levels = width_grid(budget)
    need = np.maximum(np.ceil(2 * abs_error / WIDTH_STEP - 1e-9) * WIDTH_STEP, MIN_WIDTH)
    widths = np.full(n, levels[0])
    spare = budget - widths.sum()
    if spare < 0:
        return np.full(n, budget / n)
    for i in np.argsort(need, kind="stable"):
        extra = need[i] - levels[0]
        if need[i] > levels[-1] or extra > spare + 1e-9:
            continue
        widths[i] = need[i]
        spare -= extra
    return widths
