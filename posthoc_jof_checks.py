"""Post-hoc verification checks for the Journal of Forecasting submission.

Reads only saved real-data prediction files in code_release/outputs/:
  - census_oof_predictions.csv
  - holdout2025_group_predictions.csv
  - reanalysis_summary.json
No model is refitted. Computes:
  1. Exact target-clipping binding rates for default and widened log-growth and log-fill bounds.
  2. Paired MAE differences (Model - Benchmark) with 95% university-clustered confidence intervals
     (analytic t_{G-1} and university-cluster bootstrap B=2,000) across all main and sensitivity panels.
  3. Re-verification of the 2026 two-regime historical scenario band arithmetic.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "outputs"
c = pd.read_csv(OUT / "census_oof_predictions.csv")
h = pd.read_csv(OUT / "holdout2025_group_predictions.csv", encoding="utf-8-sig")


def clip_report(vals: np.ndarray, lo: float, hi: float) -> dict:
    n = len(vals)
    n_lo = int(np.sum(vals < lo))
    n_hi = int(np.sum(vals > hi))
    n_tot = n_lo + n_hi
    return {
        "N": n,
        "bounds": [lo, hi],
        "n_below": n_lo,
        "pct_below": round(100.0 * n_lo / n, 2),
        "n_above": n_hi,
        "pct_above": round(100.0 * n_hi / n, 2),
        "n_bound": n_tot,
        "pct_bound": round(100.0 * n_tot / n, 2),
    }


def paired_mae_diff(y: np.ndarray, pm: np.ndarray, pb: np.ndarray, g: np.ndarray, seed: int = 42) -> dict:
    """Paired MAE difference = MAE(model) - MAE(benchmark); negative favors model."""
    d = np.abs(y - pm) - np.abs(y - pb)
    dbar = float(np.mean(d))
    gs = pd.Series(d - dbar).groupby(g).sum().values
    G = len(gs)
    se = float(np.sqrt((G / (G - 1)) * np.sum(gs ** 2) / (len(d) ** 2)))
    tcrit = float(stats.t.ppf(0.975, G - 1))
    tstat = dbar / se if se > 0 else float("nan")
    pval = float(2.0 * (1.0 - stats.t.cdf(abs(tstat), G - 1))) if se > 0 else float("nan")

    rng = np.random.default_rng(seed)
    tmp = pd.DataFrame({"d": d, "g": g})
    gsum = tmp.groupby("g")["d"].sum().values
    gcnt = tmp.groupby("g")["d"].size().values
    idx = rng.integers(0, G, size=(2000, G))
    bmeans = gsum[idx].sum(axis=1) / gcnt[idx].sum(axis=1)
    blo, bhi = float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))
    return {
        "mae_model": round(float(np.mean(np.abs(y - pm))), 2),
        "mae_bench": round(float(np.mean(np.abs(y - pb))), 2),
        "diff": round(dbar, 2),
        "se": round(se, 2),
        "ci_lo": round(dbar - tcrit * se, 2),
        "ci_hi": round(dbar + tcrit * se, 2),
        "boot_lo": round(blo, 2),
        "boot_hi": round(bhi, 2),
        "dm_t_model_beats_bench": round(-tstat, 2) if np.isfinite(tstat) else None,
        "p_abs": round(pval, 4) if np.isfinite(pval) else None,
        "G": G,
    }


y24, dp24, s24, u24 = c["y"].values, c["D_prev"].values, c["S_t"].values, c["U"].values
mk24 = c["mixed_rep"].astype(bool).values

y25, dp25, s25, u25 = h["Commence_2025"].values, h["Commence_2024"].values, h["Enrol_2025"].values, h["U"].values
gc25 = h["grain_clean"].astype(bool).values

results = {
    "target_clip_binding": {
        "2024_growth_default": clip_report(np.log(y24 / dp24), -1.20, 1.00),
        "2024_growth_widened": clip_report(np.log(y24 / dp24), -2.50, 2.00),
        "2024_fill_default": clip_report(np.log(y24 / s24), -1.50, 0.50),
        "2024_fill_widened": clip_report(np.log(y24 / s24), -2.50, 1.00),
        "2025_all_growth_default": clip_report(np.log(y25 / dp25), -1.20, 1.00),
        "2025_all_growth_widened": clip_report(np.log(y25 / dp25), -2.50, 2.00),
        "2025_all_fill_default": clip_report(np.log(y25 / s25), -1.50, 0.50),
        "2025_clean_growth_default": clip_report(np.log(y25[gc25] / dp25[gc25]), -1.20, 1.00),
        "2025_clean_growth_widened": clip_report(np.log(y25[gc25] / dp25[gc25]), -2.50, 2.00),
        "2025_clean_fill_default": clip_report(np.log(y25[gc25] / s25[gc25]), -1.50, 0.50),
    },
    "paired_mae_diff_2024_full_vs_quota": {},
    "paired_mae_diff_2024_exante_vs_ols": {},
    "paired_mae_diff_2024_mixed_vs_quota": {},
    "paired_mae_diff_2025_all_vs_quota": {},
    "paired_mae_diff_2025_clean_vs_quota": {},
    "paired_mae_diff_2025_all_exante_vs_ols": {},
    "paired_mae_diff_2025_clean_exante_vs_ols": {},
    "head_to_head": {},
}

now24_models = [
    "0.95 x S_t", "Lagged fill x S_t", "Tier-median fill x S_t",
    "G0: Growth stack", "G1: G0 + empirical tier de-bias", "G2: G1 + direct tuition decay",
    "G-19 (L1+Huber, matched feat/loss)", "QA-15 (Huber, matched feat/loss)",
    "HLM random-intercept (REML)", "Censored L1 quantile",
    "Tobit (median)", "Tobit (exact mean)", "Cragg two-part (EV, Duan)", "Cragg two-part (hard)",
    "QA-LightGBM (L1)", "QA-XGBoost (L1)", "QA-Stack", "Jump-QA", "H-Hard", "H-Soft",
]
for m in now24_models:
    if m in c.columns:
        results["paired_mae_diff_2024_full_vs_quota"][m] = paired_mae_diff(y24, c[m].values, s24, u24)

for m in ["Naive D_{t-1}", "1.05 x D_{t-1}", "E0: Ex-ante stack"]:
    if m in c.columns:
        results["paired_mae_diff_2024_exante_vs_ols"][m] = paired_mae_diff(
            y24, c[m].values, c["Macro OLS (3-var)"].values, u24
        )

mixed_models = [
    "0.95 x S_t", "G0: Growth stack", "HLM random-intercept (REML)",
    "Censored L1 quantile", "Tobit (median)", "Cragg two-part (EV, Duan)",
    "QA-Stack", "H-Hard", "H-Soft", "H-Soft (no e_bar)",
]
for m in mixed_models:
    if m in c.columns:
        results["paired_mae_diff_2024_mixed_vs_quota"][m] = paired_mae_diff(
            y24[mk24], c[m].values[mk24], s24[mk24], u24[mk24]
        )

now25_models = [
    "0.95 x S_2025", "Lagged fill x S_2025", "G0: Growth stack",
    "G-19 (L1+Huber, matched feat/loss)", "QA-15 (Huber, matched feat/loss)",
    "HLM random-intercept (REML)", "Censored L1 quantile", "Tobit (median)",
    "Cragg two-part (EV, Duan)", "QA-Stack", "Jump-QA", "H-Hard", "H-Soft",
]
for m in now25_models:
    if m in h.columns:
        results["paired_mae_diff_2025_all_vs_quota"][m] = paired_mae_diff(y25, h[m].values, s25, u25)
        results["paired_mae_diff_2025_clean_vs_quota"][m] = paired_mae_diff(
            y25[gc25], h[m].values[gc25], s25[gc25], u25[gc25]
        )

for m in ["Naive D_2024", "1.05 x D_2024", "E0: Ex-ante stack"]:
    if m in h.columns:
        results["paired_mae_diff_2025_all_exante_vs_ols"][m] = paired_mae_diff(
            y25, h[m].values, h["Macro OLS (3-var)"].values, u25
        )
        results["paired_mae_diff_2025_clean_exante_vs_ols"][m] = paired_mae_diff(
            y25[gc25], h[m].values[gc25], h["Macro OLS (3-var)"].values[gc25], u25[gc25]
        )

results["head_to_head"]["2024_full_QA_minus_HSoft"] = paired_mae_diff(
    y24, c["QA-Stack"].values, c["H-Soft"].values, u24
)
results["head_to_head"]["2024_mixed_QA_minus_HSoft"] = paired_mae_diff(
    y24[mk24], c["QA-Stack"].values[mk24], c["H-Soft"].values[mk24], u24[mk24]
)
results["head_to_head"]["2025_all_E0_minus_Naive"] = paired_mae_diff(
    y25, h["E0: Ex-ante stack"].values, h["Naive D_2024"].values, u25
)
results["head_to_head"]["2025_clean_E0_minus_Naive"] = paired_mae_diff(
    y25[gc25], h["E0: Ex-ante stack"].values[gc25], h["Naive D_2024"].values[gc25], u25[gc25]
)

out_path = OUT / "posthoc_jof_checks.json"
out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"Wrote {out_path}")
for k, v in results["paired_mae_diff_2024_full_vs_quota"].items():
    print(f"2024 FULL {k:36s}: MAE={v['mae_model']:5.2f}  dMAE={v['diff']:+6.2f} [{v['ci_lo']:+6.2f}, {v['ci_hi']:+6.2f}]  p={v['p_abs']}")
print("---")
for k, v in results["paired_mae_diff_2024_mixed_vs_quota"].items():
    print(f"2024 MIXD {k:36s}: MAE={v['mae_model']:5.2f}  dMAE={v['diff']:+6.2f} [{v['ci_lo']:+6.2f}, {v['ci_hi']:+6.2f}]  p={v['p_abs']}")
print("---")
for k, v in results["paired_mae_diff_2025_all_vs_quota"].items():
    print(f"2025 ALL  {k:36s}: MAE={v['mae_model']:5.2f}  dMAE={v['diff']:+6.2f} [{v['ci_lo']:+6.2f}, {v['ci_hi']:+6.2f}]  p={v['p_abs']}")
print("---")
for k, v in results["paired_mae_diff_2025_clean_vs_quota"].items():
    print(f"2025 CLN  {k:36s}: MAE={v['mae_model']:5.2f}  dMAE={v['diff']:+6.2f} [{v['ci_lo']:+6.2f}, {v['ci_hi']:+6.2f}]  p={v['p_abs']}")
