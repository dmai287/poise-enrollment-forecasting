"""
Figures for the paper, built from the outputs of run_analysis.py.

Writes:
  fig2_accuracy.pdf          MAE against RMSE: census nowcast and 2025 nowcast
  fig3_tails_intervals.pdf   cumulative error, worst majors first (2025); interval coverage by size

Every series has its own colour, marker shape and direct label.

Usage:
    python make_figures.py [--outputs DIR] [--figures DIR]
"""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
_ap = argparse.ArgumentParser(description="Draw the figures from the outputs of run_analysis.py.")
_ap.add_argument("--outputs", default=str(REPO / "outputs"), help="folder written by run_analysis.py")
_ap.add_argument("--figures", default=str(REPO / "figures"), help="folder for the figure PDFs")
_args = _ap.parse_args()
OUT = Path(_args.outputs)
FIG = Path(_args.figures)
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "axes.labelsize": 9.5, "axes.titlesize": 10, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.2,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "lines.linewidth": 1.6,
})

GROUP_STYLE = {
    "Quota-based rule": dict(color=BLUE, marker="o"),
    "Learner or POISE variant": dict(color=ORANGE, marker="s"),
    "Hurdle model (H)": dict(color=AQUA, marker="D"),
}
SHORT = {
    "Published quota S_t": "Quota", "Published quota S_2025": "Quota",
    "0.95 x S_t": "0.95 × quota", "0.95 x S_2025": "0.95 × quota",
    "Lagged fill x S_t": "Lagged fill × quota", "Lagged fill x S_2025": "Lagged fill × quota",
    "Random Forest (nowcast)": "Random Forest", "Monotone XGBoost (nowcast)": "XGBoost", "Huber linear (nowcast)": "Huber",
    "P0 stack": "P0 stack", "P1 +de-bias": "P1 de-bias", "P2 +de-bias +cliff": "P2 +cliff",
    "P3 +de-bias +cliff +130% cap": "P3 +cap", "H hurdle (exact-fill classifier)": "H",
}


def group_of(name):
    if name.startswith(("Published quota", "0.95", "Lagged fill")):
        return "Quota-based rule"
    if name.startswith("H hurdle"):
        return "Hurdle model (H)"
    return "Learner or POISE variant"


def scatter_panel(ax, df, title, offsets, leaders=None):
    """offsets: label -> (dx, dy, ha) in points; leaders: label -> (x, y) label position in data units, with a leader line."""
    leaders = leaders or {}
    for g, st in GROUP_STYLE.items():
        sub = df[df["group"] == g]
        ax.scatter(sub["MAE"], sub["RMSE"], s=46, color=st["color"], marker=st["marker"], edgecolor="white",
                   linewidth=1.2, zorder=3, label=g)
    for _, r in df.iterrows():
        if r["label"] in leaders:
            ax.annotate(r["label"], (r["MAE"], r["RMSE"]), xytext=leaders[r["label"]], textcoords="data",
                        fontsize=7.8, color=INK2, ha="center", va="bottom",
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1, shrinkB=4))
        else:
            dx, dy, ha = offsets.get(r["label"], (6, 0, "left"))
            ax.annotate(r["label"], (r["MAE"], r["RMSE"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.8, color=INK2, ha=ha, va="center")
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel("Mean absolute error (students)")
    ax.set_ylabel("Root mean squared error (students)")


def build_fig2():
    c = pd.read_csv(OUT / "census_nowcast_benchmark.csv")
    keep_c = ["Published quota S_t", "0.95 x S_t", "Lagged fill x S_t", "Random Forest (nowcast)", "Monotone XGBoost (nowcast)",
              "Huber linear (nowcast)", "P0 stack", "P1 +de-bias", "P2 +de-bias +cliff", "P3 +de-bias +cliff +130% cap"]
    c = pd.concat([c[c["Model"].isin(keep_c)], pd.read_csv(OUT / "mae_models_census.csv").query("Model.str.startswith('H hurdle')", engine="python")])
    h = pd.read_csv(OUT / "holdout2025_benchmark.csv")
    h = h[h["Sample"].str.startswith("Grain-consistent") & (h["Horizon"] == "Nowcast")]
    keep_h = ["Published quota S_2025", "0.95 x S_2025", "Lagged fill x S_2025", "P0 stack", "P1 +de-bias",
              "P2 +de-bias +cliff", "P3 +de-bias +cliff +130% cap"]
    h = pd.concat([h[h["Model"].isin(keep_h)], pd.read_csv(OUT / "mae_models_holdout2025.csv").query("Model.str.startswith('H hurdle')", engine="python")])
    for d in (c, h):
        d["group"] = d["Model"].map(group_of)
        d["label"] = d["Model"].map(SHORT)

    with open(OUT / "reanalysis_summary.json", encoding="utf-8") as fh:
        summ = json.load(fh)
    n_c = summ["census"]["N"]
    n_h = summ["holdout2025"]["groups_grain_clean"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    scatter_panel(axes[0], c, f"(a) 2024 census, quota known (N = {n_c:,})",
                  {"Quota": (0, 7, "center"), "0.95 × quota": (6, -1, "left"), "Lagged fill × quota": (-6, -3, "right"),
                   "H": (-6, 0, "right")},
                  leaders={"P1 de-bias": (18.2, 48.0), "P3 +cap": (22.3, 52.8), "P2 +cliff": (26.5, 45.0),
                           "P0 stack": (22.3, 57.2), "XGBoost": (24.0, 61.2), "Random Forest": (27.6, 61.2),
                           "Huber": (27.8, 52.8)})
    axes[0].set_xlim(9.2, 30.8)
    axes[0].set_ylim(29.5, 63.5)
    scatter_panel(axes[1], h, f"(b) 2025 holdout, quota known ({n_h:,} programs)",
                  {"0.95 × quota": (0, -9, "center"), "Lagged fill × quota": (0, 7, "center")},
                  leaders={"Quota": (18.35, 42.3), "H": (18.55, 40.05), "P0 stack": (19.75, 42.3),
                           "P1 de-bias": (20.65, 41.05), "P2 +cliff": (21.35, 41.7), "P3 +cap": (21.55, 42.3)})
    axes[1].set_xlim(17.6, 22.15)
    axes[1].set_ylim(39.3, 44.2)
    axes[1].legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_accuracy.pdf")
    fig.savefig(OUT / "fig2_accuracy_preview.png", dpi=130)
    plt.close(fig)


def build_fig3():
    p = pd.read_csv(OUT / "holdout2025_group_predictions.csv")
    p = p[p["grain_clean"]]
    y = p["Commence_2025"].to_numpy(float)
    series = [("Quota", p["Published quota S_2025"], BLUE, "o"), ("POISE P1", p["P1 +de-bias"], ORANGE, "s"),
              ("Hurdle H", p["H hurdle (exact-fill classifier)"], AQUA, "D")]
    with open(OUT / "reanalysis_summary.json", encoding="utf-8") as fh:
        summ = json.load(fh)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    ax = axes[0]
    n = len(y)
    share = np.arange(1, n + 1) / n * 100
    end_offset = {"Quota": -4, "POISE P1": 0, "Hurdle H": 5}
    step = max(1, n // 12)
    for name, pred, col, mk in series:
        ae = np.sort(np.abs(y - pred.to_numpy(float)))[::-1]
        cum = np.cumsum(ae) / 1000
        ax.plot(share, cum, color=col, label=f"{name} (MAE {ae.mean():.1f})")
        ax.plot(share[::step], cum[::step], linestyle="none", marker=mk, markersize=5, color=col, markeredgecolor="white")
        ax.annotate(name, (share[-1], cum[-1]), xytext=(4, end_offset[name]), textcoords="offset points",
                    fontsize=7.8, color=INK2, va="center")
    ax.set_xlim(0, 114)
    ax.set_title("(a) 2025: cumulative absolute error, worst programs first", loc="left")
    ax.set_xlabel("Share of programs, sorted by that model's error (%)")
    ax.set_ylabel("Cumulative absolute error (thousand students)")
    ax.legend(loc="upper left", frameon=False)

    ax = axes[1]
    q = np.arange(1, 6)
    cH = summ["mae_targeted_models"]["conformal_H"]  # intervals around the hurdle forecast H
    cov = [("Census, local scale", cH["census_local"]["coverage_by_size_quintile"], BLUE, "o"),
           ("Census, constant width", cH["census_constant"]["coverage_by_size_quintile"], ORANGE, "s"),
           ("2025 holdout, local scale", cH["holdout_local"]["coverage_by_size_quintile"], AQUA, "D")]
    ax.axhline(90, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("nominal 90%", (4.95, 90.7), fontsize=7.6, color=INK2, ha="right", va="bottom")
    for name, vals, col, mk in cov:
        ax.plot(q, vals, color=col, marker=mk, markersize=6, markeredgecolor="white", label=name)
    ax.set_xticks(q, ["1\n(smallest)", "2", "3", "4", "5\n(largest)"])
    ax.set_ylim(60, 102)
    ax.set_title("(b) Coverage of 90% intervals around H, by size", loc="left")
    ax.set_xlabel("Quintile of last year's intake", labelpad=12)
    ax.set_ylabel("Empirical coverage (%)")
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_tails_intervals.pdf")
    fig.savefig(OUT / "fig3_tails_intervals_preview.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    build_fig2()
    build_fig3()
    print("Wrote", FIG / "fig2_accuracy.pdf", "and", FIG / "fig3_tails_intervals.pdf")
