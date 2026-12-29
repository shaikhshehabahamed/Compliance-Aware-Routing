"""
The paper figures, drawn from the saved results.

  fig_deviation    share of stops reordered per route, and weekly reorder rate

  fig_timing       arrivals around the window edges, and observed versus
                   model-expected on-time share of shifted windows
  fig_robustness   on-time rate versus driver response (lambda) and versus
                   the window budget

    python make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotting_style import (AQUA, BLUE, COLUMN_IN, INK, INK_2, ORANGE, apply_style, save)

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"
PROCESSED = ROOT / "data" / "processed"

EDGE_H, EDGE_BIN = 30, 2.0


def load(name):
    with open(METRICS / name) as f:
        return json.load(f)


def fig_deviation():
    stop = pd.read_parquet(PROCESSED / "stop_table.parquet")
    with open(PROCESSED / "pipeline_summary.json") as f:
        weeks = json.load(f)["week_info"]
    per_route = stop.groupby("Route ID")["reordered"].mean()
    weekly = stop.groupby("route_week")["reordered"].mean() * 100

    fig, (a, b) = plt.subplots(1, 2, figsize=(COLUMN_IN, 1.45), gridspec_kw={"wspace": 0.42})
    fig.subplots_adjust(left=0.12, right=0.99, top=0.87, bottom=0.25)
    bins = np.linspace(0, 1.0, 21)
    share = np.histogram(per_route, bins=bins)[0] / len(per_route) * 100
    share[0] = (per_route[per_route > 0] < bins[1]).mean() * 100 * (per_route > 0).mean()
    a.bar(bins[:-1] + 0.025, share, width=0.042, color=BLUE, linewidth=0)
    exact = (per_route == 0).mean() * 100
    a.bar([-0.045], [exact], width=0.042, color=ORANGE, linewidth=0)
    a.annotate(f"{exact:.1f}% as planned", (-0.02, exact), xytext=(0.12, exact - 1.5), fontsize=7,
               arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.6))
    a.set_xlim(-0.08, 1.02)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1])
    a.set_xticklabels(["0", ".25", ".5", ".75", "1"])
    a.set_xlabel("Share of stops reordered", labelpad=1)
    a.set_ylabel("Routes (%)", labelpad=1)
    a.set_title("(a) Per route", pad=3)

    x = weekly.index + 1
    b.plot(x, weekly.to_numpy(), color=BLUE)
    for start, label in [(weeks["val_weeks"][0] + 1, "Val."), (weeks["test_weeks"][0] + 1, "Test")]:
        b.axvline(start - 0.5, color=INK_2, lw=0.8, ls=(0, (5, 3)))
        b.text(start, 0.05, label, transform=b.get_xaxis_transform(), fontsize=7, va="bottom")
    lo, hi = np.floor(weekly.min() / 5) * 5 - 5, np.ceil(weekly.max() / 5) * 5 + 2
    b.set_ylim(lo, hi)
    b.set_xticks([1, 8, 16, 24, 32])
    b.set_xlabel("Week", labelpad=1)
    b.set_ylabel("Stops reordered (%)", labelpad=1)
    b.set_title("(b) Per week", pad=3)
    save(fig, FIGURES / "fig_deviation")


def fig_timing():
    timing = load("timing_analysis.json")
    stop = pd.read_parquet(PROCESSED / "stop_table.parquet")
    d = stop[(stop["Delivery"] == 1) & (stop["window_width"] > 0)]
    y, E, L = (d[c].to_numpy() for c in ["Arrived Time", "Earliest Time", "Latest Time"])

    fig = plt.figure(figsize=(COLUMN_IN, 3.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.74, wspace=0.12,
                          left=0.12, right=0.965, top=0.93, bottom=0.17)
    axes = [fig.add_subplot(gs[0, 0])]
    axes.append(fig.add_subplot(gs[0, 1], sharey=axes[0]))
    edges = np.arange(-EDGE_H, EDGE_H + EDGE_BIN, EDGE_BIN)
    mids = (edges[:-1] + edges[1:]) / 2
    jumps = timing["edges_all"][f"h{EDGE_H}"]
    for ax, ref, key, title, keep in [
            (axes[0], E, "open+0", "(a) Window opens", (E >= EDGE_H) & (L - E >= EDGE_H)),
            (axes[1], L, "close+0", "(b) Window closes", (L - E >= EDGE_H))]:
        counts, _ = np.histogram((y - ref)[keep], bins=edges)
        share = 100 * counts / keep.sum() / EDGE_BIN            # % of stops per minute
        ax.plot(mids, share, "o", ms=2.6, color=BLUE, mec="none")
        for side in (mids < 0, mids > 0):
            x = mids[side]
            coef = np.polyfit(x, share[side], 1, w=np.sqrt(1 - np.abs(x) / EDGE_H))
            line = np.array([0, -EDGE_H]) if x[0] < 0 else np.array([0, EDGE_H])
            ax.plot(line, np.polyval(coef, line), color=INK, lw=1.0)
        ax.axvline(0, color=INK_2, lw=0.9, ls=(0, (5, 3)))
        j = jumps[key]["jump"]
        ax.set_title(title, pad=3)
        # two lines, so that the label stays clear of the edge line in the middle
        ax.text(0.04 if key == "open+0" else 0.96, 0.96, f"log jump\n{j:+.2f}".replace("-", "\u2212"),
                transform=ax.transAxes, va="top", ha="left" if key == "open+0" else "right", fontsize=7,
                linespacing=1.05)
        ax.set_xticks([-30, -15, 0, 15, 30])
        ax.set_xlabel("Arrival minus edge (min)", labelpad=1)
    axes[0].set_ylabel("Arrivals (% per min)", labelpad=2)
    plt.setp(axes[1].get_yticklabels(), visible=False)

    ax = fig.add_subplot(gs[1, :])
    c = timing["shift_curve"]
    x = np.array(c["shift"])
    for key, label, color, ls in [("observed", "Observed", BLUE, "-"),
                                  ("aware_model", "Model given the window", AQUA, (0, (1, 1.2))),
                                  ("blind_model", "Window-blind model", ORANGE, (0, (5, 2)))]:
        ax.plot(x, 100 * np.array(c[key]), color=color, ls=ls, label=label)
    ax.axvline(0, color=INK_2, lw=0.9, ls=(0, (5, 3)))
    ax.set_xticks(np.arange(-240, 241, 60))
    ax.set_xlim(-245, 245)
    ax.set_title("(c) All windows shifted together", pad=3)
    ax.set_xlabel("Shift of the window, $\\delta$ (min)", labelpad=1)
    ax.set_ylabel("Inside window (%)", labelpad=2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=3, fontsize=7,
              handlelength=2.0, columnspacing=0.9, handletextpad=0.4)
    save(fig, FIGURES / "fig_timing")


def fig_robustness():
    ev = load("timewindow_evaluation.json")
    rates = ev["rates"]
    lam = [0.0, 0.25, 0.5, 0.75, 1.0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COLUMN_IN, 2.0), gridspec_kw={"wspace": 0.52})
    fig.subplots_adjust(left=0.12, right=0.99, top=0.9, bottom=0.36)
    series = [("proposed", "Proposed", BLUE, "-", "o"),
              ("equal_split", "Equal split", ORANGE, (0, (5, 2)), "s"),
              ("recentred", "Recentered", AQUA, (0, (1, 1.2)), "^")]
    for key, label, color, ls, mk in series:
        a.plot(lam, [100 * rates[f"{key}|{v}"] for v in lam], color=color, ls=ls, marker=mk,
               mec="white", mew=0.6, ms=4.5, label=label)
    sq = 100 * rates["status_quo|0.0"]
    a.axhline(sq, color=INK_2, lw=1.0, ls=(0, (6, 4)), label="Status quo (observed)")
    a.set_title("(a) Driver response", pad=3)
    a.set_xlabel(r"Share of window shift followed, $\lambda$", labelpad=2)
    a.set_ylabel("On-time (%)", labelpad=2)
    a.set_xticks(lam)
    a.set_xticklabels(["0", ".25", ".5", ".75", "1"])

    sens = ev["budget_sensitivity"]
    scales = sorted([float(s) for s in sens] + [1.0])

    def value(key, v, s):
        return 100 * (rates[f"{key}|{v}"] if s == 1.0 else sens[str(s)][f"{key}|{v}"])

    for key, color in [("proposed", BLUE), ("equal_split", ORANGE)]:
        b.plot(scales, [value(key, 0.0, s) for s in scales], color=color, ls="-", marker="o",
               mec="white", mew=0.6, ms=4)
        b.plot(scales, [value(key, 1.0, s) for s in scales], color=color, ls=(0, (2, 1)), marker="o",
               mfc="white", mec=color, mew=0.9, ms=4)
    b.axhline(sq, color=INK_2, lw=1.0, ls=(0, (6, 4)))
    b.set_title("(b) Window budget", pad=3)
    b.set_xlabel("Budget (\u00d7 historical)", labelpad=2)
    b.set_ylabel("On-time (%)", labelpad=1)
    b.set_xticks(scales)
    b.set_xticklabels([f"{s:g}" for s in scales])
    handles, labels = a.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles += [Line2D([], [], color=INK_2, ls="-", marker="o", ms=4, mec=INK_2),
                Line2D([], [], color=INK_2, ls=(0, (2, 1)), marker="o", ms=4, mfc="white", mec=INK_2)]
    labels += [r"$\lambda=0$ in (b)", r"$\lambda=1$ in (b)"]
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, handlelength=2.0,
               columnspacing=0.9, handletextpad=0.4, bbox_to_anchor=(0.53, -0.01))
    save(fig, FIGURES / "fig_robustness")


def main():
    apply_style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig_deviation()
    fig_timing()
    fig_robustness()
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
