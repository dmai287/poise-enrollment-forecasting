# -*- coding: utf-8 -*-
"""
Journal of Forecasting (Wiley) supplementary publication figures built strictly
from saved empirical outputs in `code_release/outputs/`.

Generates three non-redundant multi-panel vector PDFs into `manuscript_JoF/figures/`
and 300-DPI PNG previews into `code_release/outputs/`:
  1. `fig_jof_paired_forest.pdf`    -- Paired MAE differences vs published quota (broken x-axis, 95% CIs)
  2. `fig_jof_target_mechanism.pdf` -- Matched-feature TreeSHAP shift & target-clipping bound hits + MAE inset
  3. `fig_jof_loss_and_2026.pdf`    -- 2025 asymmetric loss alignment & 2026 national reconciliation
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--outputs", default=str(REPO / "outputs"))
_ap.add_argument("--figures", default=str(REPO.parent / "manuscript_JoF" / "figures"))
_args = _ap.parse_args()

OUT = Path(_args.outputs)
FIG = Path(_args.figures)
FIG.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

# Exact house palette matching code_release/make_figures.py
BLUE, ORANGE, PURPLE, AQUA = "#2a78d6", "#eb6834", "#7c4dff", "#129e6d"
INK, INK2, GRID = "#0b0b0b", "#4a4a48", "#d9d8d4"
SLATE = "#949aa0"

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.labelsize": 9.3,
    "axes.titlesize": 9.6,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.7,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "lines.linewidth": 1.5,
})


def load_json(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def _draw_break_marks(ax_left, ax_right):
    """Draw crisp single diagonal slash on each broken edge to form // across the gap."""
    d_y = 0.024
    kwargs = dict(color=INK2, clip_on=False, linewidth=1.1, zorder=6)
    ax_left.plot((1 - 0.014, 1 + 0.014), (-d_y, +d_y), transform=ax_left.transAxes, **kwargs)
    ax_right.plot((-0.055, +0.055), (-d_y, +d_y), transform=ax_right.transAxes, **kwargs)


def build_fig_paired_forest() -> list[Path]:
    """Figure A: 3-panel broken-axis forest plot of paired Delta MAE vs published quota."""
    jof = load_json("posthoc_jof_checks.json")
    summ = load_json("reanalysis_summary.json")

    model_specs = [
        ("H-Soft", "H-Soft", "H-Soft", "H-Soft", AQUA, "D"),
        ("H-Hard", "H-Hard", "H-Hard", "H-Hard", AQUA, "D"),
        ("QA-Stack", "QA-Stack", "QA-Stack", "QA-Stack", AQUA, "D"),
        ("Tobit (median)", "Tobit (median)", "Tobit (median)", "Tobit (median)", PURPLE, "^"),
        ("Censored L1 quantile", "Censored L1 quantile", "Censored L1 quantile", "Capped L1", PURPLE, "^"),
        ("Cragg two-part (EV, Duan)", "Cragg two-part (EV, Duan)", "Cragg two-part (EV, Duan)", "Cragg (EV, Duan)", PURPLE, "^"),
        ("HLM random-intercept (REML)", "HLM random-intercept (REML)", "HLM random-intercept (REML)", "HLM (REML)", PURPLE, "^"),
        ("0.95 x S_t", "0.95 x S_t", "0.95 x S_2025", "0.95 \u00d7 quota", BLUE, "o"),
        ("G0: Growth stack", "G0: Growth stack", "G0: Growth stack", "G0: Growth stack", ORANGE, "s"),
    ]

    q24_full = float(jof["paired_mae_diff_2024_full_vs_quota"]["H-Soft"]["mae_bench"])
    q24_mix = float(jof["paired_mae_diff_2024_mixed_vs_quota"]["H-Soft"]["mae_bench"])
    q25_all = float(jof["paired_mae_diff_2025_all_vs_quota"]["H-Soft"]["mae_bench"])

    panels = [
        (
            "paired_mae_diff_2024_full_vs_quota",
            0,
            f"(a) 2024 full census\n(N = {summ['census']['N']:,}; {summ['census']['universities']} campuses; Quota MAE = {q24_full:.2f})",
        ),
        (
            "paired_mae_diff_2024_mixed_vs_quota",
            1,
            f"(b) 2024 mixed-reporting\n(N = {summ['census']['mixed_reporting_N_2024']:,}; {jof['paired_mae_diff_2024_mixed_vs_quota']['H-Soft']['G']} campuses; Quota MAE = {q24_mix:.2f})",
        ),
        (
            "paired_mae_diff_2025_all_vs_quota",
            2,
            f"(c) 2025 all-matched holdout\n(N = {summ['holdout2025']['N_all']:,}; {summ['holdout2025']['unis_all']} campuses; Quota MAE = {q25_all:.2f})",
        ),
    ]

    fig = plt.figure(figsize=(12.2, 5.05))
    outer = gridspec.GridSpec(1, 3, figure=fig, wspace=0.14, left=0.125, right=0.985, top=0.86, bottom=0.22)
    y_pos = np.arange(len(model_specs))[::-1]
    labels = [m[3] for m in model_specs]

    pair_axes = []
    for p_idx, (dict_key, key_idx, title) in enumerate(panels):
        inner = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer[p_idx],
            width_ratios=[4.3, 1.15], wspace=0.06,
        )
        ax_l = fig.add_subplot(inner[0])
        ax_r = fig.add_subplot(inner[1], sharey=ax_l)
        pair_axes.append((ax_l, ax_r))

        data = jof[dict_key]

        # Background shading & reference lines on left main axis
        ax_l.axvspan(-5.5, 0.0, color=AQUA, alpha=0.055, zorder=0)
        ax_l.axvline(0.0, color=INK, linewidth=1.05, linestyle="--", zorder=2)
        ax_l.axhline(1.5, color=GRID, linewidth=0.9, linestyle=":", zorder=1)
        ax_r.axhline(1.5, color=GRID, linewidth=0.9, linestyle=":", zorder=1)

        # Light dotted guide along row 9 (G0) on left panel leading into the right break
        ax_l.plot([-5.2, 5.95], [y_pos[-1], y_pos[-1]], color=GRID, linewidth=0.8, linestyle=":", zorder=1)

        for row_idx, spec in enumerate(model_specs):
            mkey = spec[key_idx]
            col, mk = spec[4], spec[5]
            entry = data[mkey]
            diff = float(entry["diff"])
            lo = float(entry["ci_lo"])
            hi = float(entry["ci_hi"])
            sig = (hi < 0.0) or (lo > 0.0)
            y = y_pos[row_idx]
            is_outlier = (row_idx == len(model_specs) - 1)
            ax_t = ax_r if is_outlier else ax_l

            # 95% university-clustered CI whisker
            ax_t.plot([lo, hi], [y, y], color=col, linewidth=1.75, solid_capstyle="round", zorder=3)
            ax_t.plot([lo, lo], [y - 0.14, y + 0.14], color=col, linewidth=1.1, zorder=3)
            ax_t.plot([hi, hi], [y - 0.14, y + 0.14], color=col, linewidth=1.1, zorder=3)

            # Equalized visual diameter for filled vs open markers
            if sig:
                ax_t.plot(
                    diff, y, marker=mk, markersize=6.2,
                    markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.7,
                    linestyle="none", zorder=4,
                )
            else:
                ax_t.plot(
                    diff, y, marker=mk, markersize=5.8,
                    markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.3,
                    linestyle="none", zorder=4,
                )

            # Side-consistent, zero-crossing-free label placement
            txt = f"{diff:+.2f}"
            if is_outlier:
                # Center cleanly above G0 marker inside right outlier sub-panel (zero right-edge clipping)
                ax_t.annotate(
                    txt, (diff, y), xytext=(0, 8.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.6, color=INK2, fontweight="bold",
                )
            elif diff < 0.0:
                ax_t.annotate(
                    txt, (lo, y), xytext=(-4.2, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=7.5, color=INK2,
                    fontweight="bold" if sig else "normal",
                )
            else:
                ax_t.annotate(
                    txt, (hi, y), xytext=(4.2, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7.5, color=INK2,
                    fontweight="bold" if sig else "normal",
                )

        # Axis limits, ticks, spines, and break marks
        ax_l.set_xlim(-5.4, 6.0)
        ax_l.set_xticks([-4, -2, 0, 2, 4])
        ax_r.set_xlim(4.2, 18.0)
        ax_r.set_xticks([8, 12, 16])

        ax_l.set_ylim(-0.7, len(model_specs) - 0.15)
        ax_l.yaxis.grid(False)
        ax_r.yaxis.grid(False)
        ax_l.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax_r.xaxis.grid(True, color=GRID, linewidth=0.6)

        ax_r.spines["left"].set_visible(False)
        ax_r.tick_params(axis="y", left=False, labelleft=False)
        if p_idx == 0:
            ax_l.set_yticks(y_pos, labels)
        else:
            ax_l.set_yticks(y_pos)
            ax_l.tick_params(axis="y", labelleft=False)

        _draw_break_marks(ax_l, ax_r)

        # Subtle Better / Worse directional cues on left axis
        ax_l.text(
            -0.25, len(model_specs) - 0.35, "Better",
            ha="right", va="top", fontsize=7.2, color=AQUA, style="italic",
        )
        ax_l.text(
            0.25, len(model_specs) - 0.35, "Worse",
            ha="left", va="top", fontsize=7.2, color=INK2, style="italic",
        )

        ax_l.set_title(title, loc="left", color=INK, pad=8, fontsize=9.3)

    # Center x-axis label cleanly beneath each broken panel pair
    for ax_l, ax_r in pair_axes:
        x_mid = 0.5 * (ax_l.get_position().x0 + ax_r.get_position().x1)
        fig.text(x_mid, 0.135, r"$\Delta$ MAE vs published quota (students)", ha="center", va="center", fontsize=9.1, color=INK)

    # Shared legend below figure
    legend_handles = [
        mpl.lines.Line2D([0], [0], color=AQUA, marker="D", markersize=6.0, markeredgecolor="white", markeredgewidth=0.7, lw=1.6, label="Quota-anchored ML & hurdle"),
        mpl.lines.Line2D([0], [0], color=PURPLE, marker="^", markersize=6.2, markeredgecolor="white", markeredgewidth=0.7, lw=1.6, label="Econometric (Tobit, L1, Cragg, HLM)"),
        mpl.lines.Line2D([0], [0], color=BLUE, marker="o", markersize=6.0, markeredgecolor="white", markeredgewidth=0.7, lw=1.6, label="Quota scaling rule"),
        mpl.lines.Line2D([0], [0], color=ORANGE, marker="s", markersize=6.0, markeredgecolor="white", markeredgewidth=0.7, lw=1.6, label="Unanchored growth ML"),
        mpl.lines.Line2D([0], [0], color=INK2, marker="o", markersize=6.0, markerfacecolor=INK2, markeredgecolor="white", markeredgewidth=0.7, lw=0, label="Filled: 95% CI excludes 0 (p < 0.05)"),
        mpl.lines.Line2D([0], [0], color=INK2, marker="o", markersize=5.6, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=1.3, lw=0, label="Open: 95% CI crosses 0 (tie)"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3,
        frameon=False, bbox_to_anchor=(0.555, 0.015), columnspacing=1.6, handletextpad=0.5,
    )

    pdf_path = FIG / "fig_jof_paired_forest.pdf"
    png_path = OUT / "fig_jof_paired_forest_preview.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [pdf_path, png_path]


def build_fig_target_mechanism() -> list[Path]:
    """Figure B: (a) Matched 19-feature TreeSHAP shift; (b) Target-clipping bound hits + MAE bar inset."""
    shap_df = pd.read_csv(OUT / "treeshap_qa.csv")
    jof = load_json("posthoc_jof_checks.json")
    ijf = load_json("posthoc_ijf_checks.json")
    summ = load_json("reanalysis_summary.json")

    fig, axes = plt.subplots(
        1, 2, figsize=(12.2, 5.20),
        gridspec_kw={"width_ratios": [1.14, 1.0]},
    )
    fig.subplots_adjust(left=0.145, right=0.985, top=0.91, bottom=0.25, wspace=0.22)

    # --- Panel (a): 100% Horizontal stacked bar chart of TreeSHAP attribution blocks ---
    ax = axes[0]
    feature_blocks = [
        ("Quota-change mechanics", ["ln_quota_jump", "g_S_quota"], ORANGE),
        ("Pricing & selectivity (Pillar II)", ["ln_Tuition", "Cutoff_tier", "Burden"], BLUE),
        ("Campus reporting history", ["uni_exact_rate_lag", "lag_exact", "quota_same"], AQUA),
        ("Scale & prior fill", ["ln_S_curr", "ln_D_prev", "Phi_prev", "g_S_peer"], PURPLE),
        ("Charter, tier & labor trends", ["I_flagship", "I_public", "I_private", "I_intl", "Tier_MOET", "g_hist", "g_job"], SLATE),
    ]

    model_cols = [
        ("XGBoost_G19_L1_SHAP_pct", "G-19: XGBoost (L1)"),
        ("LightGBM_G19_L1_SHAP_pct", "G-19: LightGBM (L1)"),
        ("XGBoost_QA_SHAP_pct", "QA-19: XGBoost (L1)"),
        ("LightGBM_QA_SHAP_pct", "QA-19: LightGBM (L1)"),
    ]
    y_coords = np.array([3.65, 2.75, 1.10, 0.20])
    bar_h = 0.58

    lefts = np.zeros(len(model_cols))
    pillar2_centers = {}
    pillar2_vals = {}
    for blk_label, feats, col in feature_blocks:
        sub = shap_df[shap_df["Feature"].isin(feats)]
        vals = np.array([float(sub[c].sum()) for c, _ in model_cols])
        ax.barh(
            y_coords, vals, left=lefts, height=bar_h,
            color=col, edgecolor="white", linewidth=0.9, label=blk_label, zorder=3,
        )
        for idx, (l_val, w_val) in enumerate(zip(lefts, vals)):
            if blk_label.startswith("Pricing"):
                pillar2_centers[idx] = l_val + w_val / 2.0
                pillar2_vals[idx] = w_val
            if w_val >= 8.0:
                ax.text(
                    l_val + w_val / 2.0, y_coords[idx], f"{w_val:.1f}%",
                    ha="center", va="center", fontsize=7.8,
                    color="white", fontweight="bold", zorder=4,
                )
            elif w_val >= 5.5:
                ax.text(
                    l_val + w_val / 2.0, y_coords[idx], f"{w_val:.1f}%",
                    ha="center", va="center", fontsize=6.8,
                    color="white", fontweight="bold", zorder=4,
                )
        lefts += vals

    # Angled thin blue callouts highlighting the tiny Pillar II slivers on G-19 bars
    ax.annotate(
        f"Pillar II: {pillar2_vals[0]:.1f}%",
        xy=(pillar2_centers[0], y_coords[0] + bar_h / 2.0),
        xytext=(74.5, 4.30),
        ha="center", va="center", fontsize=7.6, color=BLUE, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.9, shrinkA=2, shrinkB=1),
        zorder=5,
    )
    ax.annotate(
        f"Pillar II: {pillar2_vals[1]:.1f}%",
        xy=(pillar2_centers[1], y_coords[1] - bar_h / 2.0),
        xytext=(74.5, 2.18),
        ha="center", va="center", fontsize=7.6, color=BLUE, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.9, shrinkA=2, shrinkB=1),
        zorder=5,
    )

    # Group labels with generous vertical breathing room above each group's top bar
    ax.axhline(1.94, color=GRID, linewidth=0.9, linestyle="--", zorder=1)
    ax.text(0.6, 4.18, r"Log-growth target: $\ln(D_{i,t}/D_{i,t-1})$", ha="left", va="bottom", fontsize=8.1, color=ORANGE, fontweight="bold")
    ax.text(0.6, 1.59, r"Log-fill target: $\ln(D_{i,t}/S_{i,t})$", ha="left", va="bottom", fontsize=8.1, color=AQUA, fontweight="bold")

    ax.set_yticks(y_coords, [lbl for _, lbl in model_cols])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.45, 4.68)
    ax.set_xlabel("Share of total exact TreeSHAP attribution (%)")
    ax.set_title("(a) Matched 19-feature TreeSHAP shift (2024 census, L1 loss)", loc="left", color=INK, pad=8)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)

    # --- Panel (b): Target-clipping bound hits across 2024 census & 2025 all-matched ---
    ax = axes[1]
    clip = jof["target_clip_binding"]
    c25_wide_tot = float(ijf["C_clip_2025"]["below_-2.50_pct"]) + float(ijf["C_clip_2025"]["above_1.00_pct"])

    regimes = [
        "Growth\ndefault\n[-1.2, 1.0]",
        "Growth\nwidened\n[-2.5, 2.0]",
        "Log-fill\ndefault\n[-1.5, 0.5]",
        "Log-fill\nwidened\n[-2.5, 1.0]",
    ]
    vals_2024 = [
        float(clip["2024_growth_default"]["pct_bound"]),
        float(clip["2024_growth_widened"]["pct_bound"]),
        float(clip["2024_fill_default"]["pct_bound"]),
        float(clip["2024_fill_widened"]["pct_bound"]),
    ]
    vals_2025 = [
        float(clip["2025_all_growth_default"]["pct_bound"]),
        float(clip["2025_all_growth_widened"]["pct_bound"]),
        float(clip["2025_all_fill_default"]["pct_bound"]),
        c25_wide_tot,
    ]
    x = np.arange(len(regimes))
    w = 0.36
    b24 = ax.bar(
        x - w / 2, vals_2024, width=w * 0.90, color=BLUE, edgecolor="white", linewidth=0.7,
        label=f"2024 census (N = {summ['census']['N']:,})", zorder=3,
    )
    b25 = ax.bar(
        x + w / 2, vals_2025, width=w * 0.90, color=ORANGE, edgecolor="white", linewidth=0.7,
        label=f"2025 all-matched (N = {summ['holdout2025']['N_all']:,})", zorder=3,
    )

    # Format ALL 8 bars consistently to 2 decimal places
    for bars in (b24, b25):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.0, color=INK2,
                fontweight="bold" if h >= 4.0 else "normal",
            )

    ax.set_xticks(x, regimes)
    ax.set_ylim(0, 31.2)
    ax.set_ylabel("Programs hitting target clip bounds (%)")
    ax.set_xlabel("Target transformation and clipping bounds")
    ax.set_title("(b) Target-clipping bound hits across samples", loc="left", color=INK, pad=8)
    ax.xaxis.grid(False)
    ax.legend(loc="upper right", frameon=False, fontsize=7.6)

    # Mini horizontal bar inset for 2024 matched-19 MAE ablation (loaded strictly from JSON)
    mae_g19 = float(jof["paired_mae_diff_2024_full_vs_quota"]["G-19 (L1+Huber, matched feat/loss)"]["mae_model"])
    mae_g19_w = float(summ["robustness_r4"]["g19_wide_clip"]["census_G19_wide"]["MAE"])
    mae_qa19_nm = float(summ["robustness_r4"]["qa19_nomono_check"]["census_QA19_nomono"]["MAE"])
    mae_quota = float(jof["paired_mae_diff_2024_full_vs_quota"]["H-Soft"]["mae_bench"])
    mae_diff = mae_qa19_nm - mae_g19_w

    ins = ax.inset_axes([0.48, 0.36, 0.50, 0.43])
    ins.set_facecolor("#fafbfc")
    for sp in ("top", "right"):
        ins.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ins.spines[sp].set_color(INK2)
        ins.spines[sp].set_linewidth(0.75)

    ins_y = np.array([2.0, 1.0, 0.0])
    ins_vals = [mae_g19, mae_g19_w, mae_qa19_nm]
    ins_cols = [ORANGE, "#f09b6c", AQUA]
    ins_lbls = ["G-19\ndefault", "G-19\nwidened", "QA-19\n(log-fill)"]
    ins.barh(ins_y, ins_vals, height=0.56, color=ins_cols, edgecolor="white", linewidth=0.6, zorder=3)
    ins.axvline(mae_quota, color=BLUE, linestyle="--", linewidth=1.1, zorder=4)
    ins.text(mae_quota + 0.5, 2.50, f"Quota ({mae_quota:.2f})", ha="left", va="bottom", fontsize=6.6, color=BLUE, fontweight="bold")

    ins.text(mae_g19 + 0.55, 2.0, f"{mae_g19:.2f}", ha="left", va="center", fontsize=6.8, color=INK2)
    ins.text(mae_g19_w + 0.55, 1.0, f"{mae_g19_w:.2f}", ha="left", va="center", fontsize=6.8, color=INK2)
    # Place 11.67 cleanly inside green bar and (-3.19) right of the 12.35 dashed line (zero line collision)
    ins.text(mae_qa19_nm - 0.65, 0.0, f"{mae_qa19_nm:.2f}", ha="right", va="center", fontsize=6.8, color="white", fontweight="bold", zorder=5)
    ins.text(mae_quota + 0.55, 0.0, f"({mae_diff:+.2f} vs wide)", ha="left", va="center", fontsize=6.5, color=AQUA, fontweight="bold", zorder=5)

    ins.set_yticks(ins_y, ins_lbls)
    ins.tick_params(axis="y", labelsize=6.6, length=2.2, colors=INK, pad=2)
    ins.tick_params(axis="x", labelsize=6.6, length=2.2, colors=INK2)
    ins.set_xlim(0, 30.2)
    ins.set_xticks([0, 10, 20])
    ins.set_ylim(-0.55, 2.95)
    ins.yaxis.grid(False)
    ins.xaxis.grid(True, color=GRID, linewidth=0.5)
    ins.set_title("2024 matched-19 MAE (students)", loc="left", fontsize=7.2, color=INK, fontweight="bold", pad=3)

    # Center Panel (a) 5-item legend strictly beneath Panel (a) with generous gap below x-label
    pos0 = axes[0].get_position()
    x_center_a = 0.5 * (pos0.x0 + pos0.x1)
    handles_a, labels_a = axes[0].get_legend_handles_labels()
    fig.legend(
        handles_a, labels_a, loc="lower center", bbox_to_anchor=(x_center_a, 0.01),
        ncol=2, frameon=False, fontsize=7.5, columnspacing=1.2, handletextpad=0.45,
    )

    pdf_path = FIG / "fig_jof_target_mechanism.pdf"
    png_path = OUT / "fig_jof_target_mechanism_preview.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [pdf_path, png_path]


def build_fig_loss_and_2026() -> list[Path]:
    """Figure C: (a) 2025 asymmetric loss raw vs tau-adjusted; (b) 2026 national reconciliation."""
    ijf = load_json("posthoc_ijf_checks.json")
    summ = load_json("reanalysis_summary.json")

    fig, axes = plt.subplots(
        1, 2, figsize=(11.9, 5.25),
        gridspec_kw={"width_ratios": [1.12, 1.0]},
    )
    fig.subplots_adjust(left=0.115, right=0.985, top=0.82, bottom=0.22, wspace=0.38)

    # --- Panel (a): Connected dumbbell plot of Raw vs tau-adjusted asymmetric loss in 2025 ---
    ax = axes[0]
    asym25 = ijf["D_quantile_consistent_asym"]["2025_all"]
    models_a = [
        ("Quota", "Published quota"),
        ("Capped L1", "Capped L1"),
        ("Tobit (median)", "Tobit (median)"),
        ("H-Soft", "H-Soft"),
        ("QA-Stack", "QA-Stack"),
    ]
    blocks = [
        ("short3 (over-forecast x3) tau=0.250", r"Cost ratio 3:1 ($\tau = 0.25$)", [9.2, 8.3, 7.4, 6.5, 5.6]),
        ("short2 (over-forecast x2) tau=0.333", r"Cost ratio 2:1 ($\tau = 0.33$)", [3.7, 2.8, 1.9, 1.0, 0.1]),
    ]

    all_yticks = []
    all_ylabels = []
    halo = dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none", alpha=0.95)

    for b_key, b_title, ys in blocks:
        bdata = asym25[b_key]
        q_tau = float(bdata["Quota"]["tau_adj"])

        ax.plot([q_tau, q_tau], [min(ys) - 0.38, max(ys) + 0.38], color=BLUE, linestyle="--", linewidth=1.05, zorder=1)
        ax.text(
            q_tau - 0.02, min(ys) - 0.46, f"Adj. quota {q_tau:.2f}",
            ha="center", va="top", fontsize=7.1, color=BLUE, style="italic",
        )
        ax.text(
            19.86, max(ys) + 0.42, b_title,
            ha="left", va="bottom", fontsize=8.3, color=INK, fontweight="bold",
        )

        for (m_key, m_lbl), y in zip(models_a, ys):
            raw_v = float(bdata[m_key]["raw"])
            adj_v = float(bdata[m_key]["tau_adj"])
            is_quota = (m_key == "Quota")

            ax.annotate(
                "", xy=(adj_v, y), xytext=(raw_v, y),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.32,head_width=0.16",
                    color=BLUE if is_quota else INK2,
                    lw=1.6 if is_quota else 1.15,
                    shrinkA=3.8, shrinkB=4.0,
                ),
                zorder=2,
            )

            # Refined marker sizes so QA-Stack (20.86* vs 20.93) stays cleanly separated
            ax.plot(
                raw_v, y, marker="o", markersize=5.4,
                markerfacecolor="white", markeredgecolor=ORANGE, markeredgewidth=1.45,
                linestyle="none", zorder=4,
            )
            ax.plot(
                adj_v, y, marker="D", markersize=5.2,
                markerfacecolor=BLUE if is_quota else AQUA, markeredgecolor="white", markeredgewidth=0.75,
                linestyle="none", zorder=5,
            )

            # Place 21.39 cleanly below its orange dot so visual ownership is unmistakable and zero digits cross x = 21.50
            if (b_key.startswith("short2")) and (m_key == "H-Soft"):
                ax.annotate(
                    f"{raw_v:.2f}", (raw_v, y), xytext=(-1.0, -7.0), textcoords="offset points",
                    ha="center", va="top", fontsize=7.2, color=ORANGE, bbox=halo, zorder=6,
                )
            else:
                ax.annotate(
                    f"{raw_v:.2f}", (raw_v, y), xytext=(5.0, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7.2, color=ORANGE, bbox=halo, zorder=6,
                )

            sig_star = ""
            if not is_quota:
                pval = float(bdata[m_key]["DM_tauadj_vs_tauadjquota"][1])
                if pval < 0.05:
                    sig_star = "*"
            ax.annotate(
                f"{adj_v:.2f}{sig_star}", (adj_v, y), xytext=(-5.2, 0), textcoords="offset points",
                ha="right", va="center", fontsize=7.3,
                color=BLUE if is_quota else INK, fontweight="bold" if (is_quota or sig_star) else "normal",
                bbox=halo, zorder=6,
            )

            all_yticks.append(y)
            all_ylabels.append(m_lbl)

    ax.axhline(4.65, color=GRID, linewidth=0.9, linestyle="-", zorder=1)
    ax.set_yticks(all_yticks, all_ylabels)
    ax.set_xlim(19.78, 23.72)
    ax.set_ylim(-0.85, 10.22)
    ax.set_xlabel("Mean asymmetric shortfall loss in 2025 (lower is better)")
    ax.set_title("(a) 2025 asymmetric loss: raw vs quantile-adjusted", loc="left", color=INK, pad=36)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)

    leg_a = [
        mpl.lines.Line2D([0], [0], color=ORANGE, marker="o", markersize=5.3, markerfacecolor="white", markeredgecolor=ORANGE, markeredgewidth=1.45, lw=0, label="Raw point forecast"),
        mpl.lines.Line2D([0], [0], color=AQUA, marker="D", markersize=5.1, markerfacecolor=AQUA, markeredgecolor="white", lw=0, label=r"Tier $\tau$-adjusted (* p < 0.05 vs adj. quota)"),
        mpl.lines.Line2D([0], [0], color=BLUE, marker="D", markersize=5.1, markerfacecolor=BLUE, markeredgecolor="white", linestyle="--", lw=1.05, label=r"Adj. quota benchmark (tier $\tau$-quantile)"),
    ]
    ax.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=1, frameon=False, fontsize=7.4)

    # --- Panel (b): 2026 conditional national total reconciliation ---
    ax = axes[1]
    p26 = summ["projections_2026"]
    eff_seats = float(p26["effective_seats"]) / 1000.0
    cal_lo = float(p26["within_regime_cal_90pct_CI_low"]) / 1000.0
    cal_hi = float(p26["within_regime_cal_90pct_CI_high"]) / 1000.0
    scen_lo = float(p26["macro_regime_90pct_PI_low"]) / 1000.0
    scen_hi = float(p26["macro_regime_90pct_PI_high"]) / 1000.0

    raw_hsoft = float(p26["projected_intake_HSoft"]) / 1000.0
    reg24_center = raw_hsoft * (1.0 + float(p26["agg_rel_err_2024_pct"]) / 100.0)
    reg25_center = raw_hsoft * (1.0 + float(p26["agg_rel_err_2025_pct"]) / 100.0)

    estimators = [
        ("Pooled H-Soft (raw sum)", raw_hsoft, ORANGE, "s", False),
        ("2025-only H-Soft", float(p26["projected_intake_2025only"]) / 1000.0, ORANGE, "o", False),
        ("H-Soft (equal-wt cal.)", float(ijf["E_calibration"]["equal_weight_total"]) / 1000.0, BLUE, "o", False),
        ("H-Soft (macro-ratio cal.)", float(p26["projected_intake_HSoft_calibrated"]) / 1000.0, AQUA, "D", True),
        ("Cragg-ML (interior-only)", float(summ["robustness_r4"]["cragg_ml_interior"]["proj26_CraggML"]) / 1000.0, AQUA, "D", True),
        ("Cragg two-part (EV, Duan)", float(p26["projected_intake_Cragg_EV"]) / 1000.0, PURPLE, "^", True),
        ("Tobit (exact EV)", float(p26["projected_intake_Tobit_EV"]) / 1000.0, PURPLE, "^", False),
    ]

    yb = np.arange(len(estimators))[::-1]

    # Background nested intervals
    ax.axvspan(scen_lo, scen_hi, color=PURPLE, alpha=0.09, zorder=0)
    ax.axvspan(cal_lo, cal_hi, color=AQUA, alpha=0.14, zorder=1)
    ax.axvline(eff_seats, color=INK2, linestyle=":", linewidth=1.1, zorder=2)
    ax.text(
        eff_seats - 1.3, 6.45, f"Effective seats\n{eff_seats:.1f}k (100%)",
        ha="right", va="top", fontsize=7.1, color=INK2,
    )

    # Pure regime-shift triangles cleanly above bottom spine (zero clipping) with exact totals
    for r_val, r_lbl in [
        (reg24_center, f"2024 shift\n{reg24_center:.1f}k"),
        (reg25_center, f"2025 shift\n{reg25_center:.1f}k"),
    ]:
        ax.plot(r_val, -1.16, marker="^", markersize=5.0, color=PURPLE, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        ax.text(r_val, -1.02, r_lbl, ha="center", va="bottom", fontsize=6.6, color=PURPLE, linespacing=1.12)

    # Horizontal divider + muted italic micro-labels in open left whitespace
    ax.axhline(4.5, color=GRID, linewidth=0.95, linestyle="--", zorder=1)
    ax.text(594.0, 4.62, "Uncalibrated sums", ha="left", va="bottom", fontsize=7.0, color=INK2, style="italic")
    ax.text(594.0, 4.37, "Reconciled & mean-type totals", ha="left", va="top", fontsize=7.0, color=INK2, style="italic")

    for idx, (lbl, val, col, mk, is_core) in enumerate(estimators):
        y = yb[idx]
        fill_pct = (val / eff_seats) * 100.0
        ax.plot(
            val, y, marker=mk, markersize=6.6 if is_core else 5.9,
            markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.85,
            linestyle="none", zorder=4,
        )
        val_txt = f"{val:.1f}k ({fill_pct:.1f}%)"
        if val > 650.0:
            ax.annotate(
                val_txt, (val, y), xytext=(-6.2, 0), textcoords="offset points",
                ha="right", va="center", fontsize=7.4, color=INK, fontweight="bold" if is_core else "normal",
            )
        else:
            ax.annotate(
                val_txt, (val, y), xytext=(6.2, 0), textcoords="offset points",
                ha="left", va="center", fontsize=7.4, color=INK, fontweight="bold" if is_core else "normal",
            )

    ax.set_yticks(yb, [e[0] for e in estimators])
    ax.set_xlim(592.0, 698.0)
    ax.set_ylim(-1.38, 6.68)
    ax.set_xlabel("Conditional 2026 national total (thousand students)")
    ax.set_title("(b) Conditional 2026 aggregate reconciliation (257 campuses)", loc="left", color=INK, pad=36)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)

    secax = ax.secondary_xaxis(
        "top",
        functions=(lambda k: k / eff_seats * 100.0, lambda pct: pct / 100.0 * eff_seats),
    )
    secax.set_xlabel("Seat-weighted fill rate (% of 693.2k seats)", fontsize=8.0, color=INK2, labelpad=3)
    secax.tick_params(labelsize=7.5, colors=INK2, pad=2)
    secax.spines["top"].set_color(INK2)
    secax.spines["top"].set_visible(True)

    leg_b = [
        mpatches.Patch(facecolor=AQUA, alpha=0.22, edgecolor=AQUA, linewidth=0.6, label=f"Within-regime 90% CI ({cal_lo:.1f}k to {cal_hi:.1f}k)"),
        mpatches.Patch(facecolor=PURPLE, alpha=0.14, edgecolor=PURPLE, linewidth=0.6, label=f"Two-regime scenario band ({scen_lo:.1f}k to {scen_hi:.1f}k)"),
        mpl.lines.Line2D([0], [0], color=PURPLE, marker="^", markersize=5.0, markeredgecolor="white", lw=0, label="Pure annual macro-shift centers (2024 / 2025)"),
    ]
    ax.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=1, frameon=False, fontsize=7.4)

    pdf_path = FIG / "fig_jof_loss_and_2026.pdf"
    png_path = OUT / "fig_jof_loss_and_2026_preview.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [pdf_path, png_path]


def main() -> int:
    builders = [
        ("fig_jof_paired_forest", build_fig_paired_forest),
        ("fig_jof_target_mechanism", build_fig_target_mechanism),
        ("fig_jof_loss_and_2026", build_fig_loss_and_2026),
    ]
    failures: list[str] = []
    written: list[Path] = []

    for name, fn in builders:
        try:
            paths = fn()
            for p in paths:
                if not p.exists() or p.stat().st_size == 0:
                    raise RuntimeError(f"Output file missing or empty: {p}")
            written.extend(paths)
            print(f"[OK] {name}: " + ", ".join(str(p) for p in paths))
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            print(f"[ERROR] {name} failed:", file=sys.stderr)
            traceback.print_exc()

    if failures:
        print(f"\nFailed {len(failures)} figure(s): {failures}", file=sys.stderr)
        return 1
    print(f"\nSuccessfully generated {len(written)} output files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
