# -*- coding: utf-8 -*-
"""
Vector figure generator built directly from `run_analysis.py` outputs.
Writes `fig2_v3_accuracy.pdf` and `fig3_v3_tails_intervals.pdf` directly to `manuscript/figures/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--outputs", default=str(REPO / "outputs"))
_ap.add_argument("--figures", default=str(REPO.parent / "manuscript" / "figures"))
_args = _ap.parse_args()
OUT = Path(_args.outputs)
FIG = Path(_args.figures)
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, PURPLE, AQUA = "#2a78d6", "#eb6834", "#7c4dff", "#129e6d"
INK, INK2, GRID = "#0b0b0b", "#4a4a48", "#d9d8d4"

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "mathtext.fontset": "dejavusans",
    "axes.labelsize": 9.5, "axes.titlesize": 10, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 7.8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "lines.linewidth": 1.6,
})

GROUP_STYLE = {
    "Quota-based rule": dict(color=BLUE, marker="o"),
    "Unanchored growth ML": dict(color=ORANGE, marker="s"),
    "Econometric (Tobit / Cragg)": dict(color=PURPLE, marker="^"),
    "Quota-anchored ML & Hurdle": dict(color=AQUA, marker="D"),
}


def group_of(name: str) -> str:
    if name.startswith(("Published quota", "0.95", "Lagged fill", "Tier-median")):
        return "Quota-based rule"
    if name.startswith(("Tobit", "Cragg")):
        return "Econometric (Tobit / Cragg)"
    if name.startswith(("QA-", "Jump-", "H-")):
        return "Quota-anchored ML & Hurdle"
    return "Unanchored growth ML"


SHORT = {
    "Published quota S_t": "Quota", "Published quota S_2025": "Quota",
    "0.95 x S_t": "0.95 × quota", "0.95 x S_2025": "0.95 × quota",
    "Lagged fill x S_t": "Lagged fill × S", "Lagged fill x S_2025": "Lagged fill × S",
    "G0: Growth stack": "G0 stack", "G1: G0 + empirical tier de-bias": "G1 de-bias",
    "G2: G1 + direct tuition decay": "G2 +tuition",
    "Tobit (median)": "Tobit (med.)", "Cragg two-part (EV, Duan)": "Cragg (EV)",
    "QA-Stack": "QA-Stack", "Jump-QA": "Jump-QA", "H-Hard": "H-Hard", "H-Soft": "H-Soft",
}


def scatter_panel(ax, df, title, offsets, leaders=None):
    leaders = leaders or {}
    for g, st in GROUP_STYLE.items():
        sub = df[df["group"] == g]
        if len(sub):
            ax.scatter(sub["MAE"], sub["RMSE"], s=48, color=st["color"], marker=st["marker"],
                       edgecolor="white", linewidth=1.1, zorder=3, label=g)
    for _, r in df.iterrows():
        lbl = r["label"]
        if lbl in leaders:
            ax.annotate(lbl, (r["MAE"], r["RMSE"]), xytext=leaders[lbl], textcoords="data",
                        fontsize=7.6, color=INK2, ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.55, shrinkA=2, shrinkB=4))
        else:
            dx, dy, ha = offsets.get(lbl, (6, 0, "left"))
            ax.annotate(lbl, (r["MAE"], r["RMSE"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.6, color=INK2, ha=ha, va="center")
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel("Mean absolute error (students)")
    ax.set_ylabel("Root mean squared error (students)")


def build_fig2():
    summ = json.loads((OUT / "reanalysis_summary.json").read_text(encoding="utf-8"))
    c = pd.read_csv(OUT / "census_nowcast_benchmark.csv")
    keep_c = [
        "Published quota S_t", "0.95 x S_t", "Lagged fill x S_t",
        "G0: Growth stack", "G1: G0 + empirical tier de-bias", "G2: G1 + direct tuition decay",
        "Tobit (median)", "Cragg two-part (EV, Duan)", "QA-Stack", "Jump-QA", "H-Hard", "H-Soft",
    ]
    c = c[c["Model"].isin(keep_c)].copy()

    h = pd.read_csv(OUT / "holdout2025_all_nowcast.csv")
    keep_h = [
        "Published quota S_2025", "0.95 x S_2025", "Lagged fill x S_2025",
        "G0: Growth stack", "G1: G0 + empirical tier de-bias",
        "Tobit (median)", "Cragg two-part (EV, Duan)", "QA-Stack", "Jump-QA", "H-Hard", "H-Soft",
    ]
    h = h[h["Model"].isin(keep_h)].copy()

    for d in (c, h):
        d["group"] = d["Model"].map(group_of)
        d["label"] = d["Model"].map(SHORT)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.35))
    scatter_panel(
        axes[0], c, f"(a) 2024 census, quota known (N = {summ['census']['N']:,})",
        offsets={"Quota": (0, 8, "center"), "G0 stack": (-6, 0, "right"), "Lagged fill × S": (0, -9, "center"),
                 "Cragg (EV)": (6, -1, "left")},
        leaders={"0.95 × quota": (15.8, 34.8), "Tobit (med.)": (14.5, 29.8), "QA-Stack": (15.6, 31.8),
                 "Jump-QA": (16.5, 33.2), "H-Hard": (9.8, 34.2), "H-Soft": (9.8, 30.8),
                 "G1 de-bias": (19.6, 48.0), "G2 +tuition": (25.2, 48.0)},
    )
    axes[0].set_xlim(8.5, 27.8)
    axes[0].set_ylim(26.2, 60.0)
    axes[0].legend(loc="upper left", frameon=False)

    scatter_panel(
        axes[1], h, f"(b) 2025 all-matched holdout (N = {summ['holdout2025']['N_all']:,})",
        offsets={"G0 stack": (-6, 0, "right"), "G1 de-bias": (-6, 0, "right")},
        leaders={"Quota": (20.8, 84.8), "Tobit (med.)": (22.8, 86.4), "0.95 × quota": (24.8, 76.4),
                 "Cragg (EV)": (24.6, 84.0), "Lagged fill × S": (26.6, 81.8),
                 "QA-Stack": (24.4, 78.0), "Jump-QA": (24.7, 79.6),
                 "H-Soft": (19.6, 76.4), "H-Hard": (21.9, 76.0)},
    )
    axes[1].set_xlim(18.5, 33.2)
    axes[1].set_ylim(75.0, 101.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_v3_accuracy.pdf")
    fig.savefig(OUT / "fig2_accuracy_preview.png", dpi=140)
    plt.close(fig)


def build_fig3():
    summ = json.loads((OUT / "reanalysis_summary.json").read_text(encoding="utf-8"))
    p = pd.read_csv(OUT / "holdout2025_group_predictions.csv")
    y = p["Commence_2025"].to_numpy(float)

    series = [
        ("Quota", p["Published quota S_2025"], BLUE, "o"),
        ("G0 (growth)", p["G0: Growth stack"], ORANGE, "s"),
        ("QA-Stack", p["QA-Stack"], PURPLE, "^"),
        ("H-Soft", p["H-Soft"], AQUA, "D"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
    ax = axes[0]
    n = len(y)
    share = np.arange(1, n + 1) / n * 100
    step = max(1, n // 12)
    end_off = {"G0 (growth)": 4, "QA-Stack": 7, "Quota": 0, "H-Soft": -7}
    for name, pred, col, mk in series:
        ae = np.sort(np.abs(y - pred.to_numpy(float)))[::-1]
        cum = np.cumsum(ae) / 1000.0
        ax.plot(share, cum, color=col, label=f"{name} (MAE {ae.mean():.2f})")
        ax.plot(share[::step], cum[::step], linestyle="none", marker=mk, markersize=4.8,
                color=col, markeredgecolor="white")
        ax.annotate(name, (share[-1], cum[-1]), xytext=(4, end_off[name]), textcoords="offset points",
                    fontsize=7.5, color=INK2, va="center")
    ax.set_xlim(0, 118)
    ax.set_title(f"(a) 2025 all-matched holdout (N = {n:,}): cumulative error", loc="left")
    ax.set_xlabel("Share of programs, sorted by that model's error (%)")
    ax.set_ylabel("Cumulative absolute error (thousand students)")
    ax.set_ylim(0, 115)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

    ax = axes[1]
    q = np.arange(1, 6)
    c24 = summ["census"]["conformal_HSoft"]
    c25 = summ["holdout2025"]["conformal_HSoft"]
    cov = [
        ("2024 census, cluster-valid local", c24["local_cluster"]["coverage_by_size_quintile"], BLUE, "o"),
        ("2024 census, constant width", c24["constant_program"]["coverage_by_size_quintile"], ORANGE, "s"),
        ("2025 holdout, cluster-valid local", c25["clean_local_cluster"]["coverage_by_size_quintile"], AQUA, "D"),
        ("2025 holdout, program-level local", c25["clean_local_program"]["coverage_by_size_quintile"], PURPLE, "^"),
    ]
    ax.axhline(90, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("nominal 90%", (1.06, 90.45), fontsize=7.6, color=INK2, ha="left", va="bottom")
    for name, vals, col, mk in cov:
        ax.plot(q, vals, color=col, marker=mk, markersize=5.5, markeredgecolor="white", label=name)
    ax.set_xticks(q, ["1\n(smallest)", "2", "3", "4", "5\n(largest)"])
    ax.set_ylim(55, 102)
    ax.set_title("(b) Coverage of 90% split-conformal intervals around H-Soft", loc="left")
    ax.set_xlabel("Quintile of prior-year intake", labelpad=10)
    ax.set_ylabel("Empirical coverage (%)")
    ax.legend(loc="lower left", frameon=False, fontsize=7.4)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_v3_tails_intervals.pdf")
    fig.savefig(OUT / "fig3_tails_intervals_preview.png", dpi=140)
    plt.close(fig)


def build_fig_fill_dist():
    summ = json.loads((OUT / "reanalysis_summary.json").read_text(encoding="utf-8"))
    fd = summ["robustness_r4"]["fill_dist_2023_2025"]

    bin_keys = ["<0.50", "0.50-0.80", "0.80-0.98", "0.98-<1.00", "Exact 1.00", "(1.00, 1.05]", ">1.05"]
    bin_lbls = ["<0.50", "0.50–\n0.80", "0.80–\n0.98", "0.98–\n<1.00", "Exact\n1.00", "1.00–\n1.05", ">1.05"]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.15), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel (a): Empirical fill-ratio bin shares across 2023, 2024, and 2025 grain-consistent
    ax = axes[0]
    x = np.arange(len(bin_keys))
    w = 0.26
    series = [
        (f"2023 observed (N = {fd['2023_all']['N']:,})", fd["2023_all"]["bins"], PURPLE, -w),
        (f"2024 census (N = {fd['2024_census']['N']:,})", fd["2024_census"]["bins"], BLUE, 0.0),
        (f"2025 grain-consistent (N = {fd['2025_clean']['N']:,})", fd["2025_clean"]["bins"], ORANGE, w),
    ]
    for lbl, bdict, col, dx in series:
        vals = [bdict[k] for k in bin_keys]
        bars = ax.bar(x + dx, vals, width=w * 0.92, color=col, edgecolor="white", linewidth=0.6, label=lbl, zorder=3)
        # Annotate the exact 1.00 spike cleanly without grazing adjacent bars
        v_ex = vals[4]
        x_off = -4 if dx < 0 else (4 if dx > 0 else 0)
        ha_lbl = "right" if dx < 0 else ("left" if dx > 0 else "center")
        ax.annotate(f"{v_ex:.1f}%", (x[4] + dx, v_ex), xytext=(x_off, 3), textcoords="offset points",
                    ha=ha_lbl, va="bottom", fontsize=7.0, color=col, fontweight="bold")
    ax.set_xticks(x, bin_lbls)
    ax.set_ylim(0, 73)
    ax.set_ylabel("Share of programs (%)")
    ax.set_xlabel(r"Realized fill ratio $\Phi_{i,t} = D_{i,t}/S_{i,t}$")
    ax.set_title("(a) Fill-ratio distribution across analysis samples (2023–2025)", loc="left", color=INK)
    ax.legend(loc="upper left", frameon=False, fontsize=7.6)

    # Panel (b): Tier-level shortfall-tail share (<0.70) and exact-fill share (2024 vs 2025)
    ax = axes[1]
    tiers = ["Flagship Public", "Other Public", "Private", "International"]
    tlbls = ["Flagship\nPublic", "Other\nPublic", "Private", "Inter-\nnational"]
    xt = np.arange(len(tiers))
    wt = 0.34
    ph24 = [fd["by_tier_2024"].get(t, {}).get("severe_lt70_pct", 0.0) for t in tiers]
    ph25 = [fd["by_tier_2025_clean"].get(t, {}).get("severe_lt70_pct", 0.0) for t in tiers]
    ex24 = [fd["by_tier_2024"].get(t, {}).get("exact_pct", 0.0) for t in tiers]
    ex25 = [fd["by_tier_2025_clean"].get(t, {}).get("exact_pct", 0.0) for t in tiers]

    b1 = ax.bar(xt - wt / 2, ph24, width=wt * 0.90, color=BLUE, edgecolor="white", linewidth=0.6,
                label="2024 shortfall tail ($\\Phi < 0.70$)", zorder=3)
    b2 = ax.bar(xt + wt / 2, ph25, width=wt * 0.90, color=ORANGE, edgecolor="white", linewidth=0.6,
                label="2025 shortfall tail ($\\Phi < 0.70$)", zorder=3)
    for bars, col in [(b1, BLUE), (b2, ORANGE)]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2.5),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.1, color=INK2)
    # Overlay reported exact-fill collapse as crisp markers on a shared % axis
    ax.plot(xt - wt / 2, ex24, linestyle="none", marker="D", markersize=5.2, color=AQUA,
            markeredgecolor="white", zorder=5, label="2024 reported exact fill ($\\Phi = 1$)")
    ax.plot(xt + wt / 2, ex25, linestyle="none", marker="o", markersize=5.2, color=PURPLE,
            markeredgecolor="white", zorder=5, label="2025 reported exact fill ($\\Phi = 1$)")
    ax.set_xticks(xt, tlbls)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Share of tier programs (%)")
    ax.set_xlabel("Institutional governance tier")
    ax.set_title("(b) Shortfall tail & reported exact fills by tier", loc="left", color=INK)
    ax.legend(loc="upper right", frameon=False, fontsize=7.2, ncol=1)

    fig.tight_layout()
    fig.savefig(FIG / "fig2_fill_distribution.pdf")
    fig.savefig(OUT / "fig2_fill_distribution_preview.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    build_fig_fill_dist()
    build_fig2()
    build_fig3()
    print("Wrote", FIG / "fig2_fill_distribution.pdf", ",", FIG / "fig2_v3_accuracy.pdf", "and", FIG / "fig3_v3_tails_intervals.pdf")
