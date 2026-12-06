"""Post-hoc checks for the IJF revision, computed only from saved real-data predictions.

Inputs: code_release/outputs/census_oof_predictions.csv, holdout2025_group_predictions.csv
No model is refitted. DM test and asymmetric loss copy run_analysis.py exactly.
"""
import sys, json
import numpy as np, pandas as pd
from scipy import stats

OUT = sys.argv[1]
c = pd.read_csv(f"{OUT}/census_oof_predictions.csv")
h = pd.read_csv(f"{OUT}/holdout2025_group_predictions.csv", encoding="utf-8-sig")


def cluster_dm(y, pb, pm, g, squared=False):
    d = ((y - pb) ** 2 - (y - pm) ** 2) if squared else (np.abs(y - pb) - np.abs(y - pm))
    dbar = d.mean()
    gs = pd.Series(d - dbar).groupby(g).sum().values
    G = len(gs)
    var = (G / (G - 1)) * np.sum(gs ** 2) / len(d) ** 2
    t = dbar / np.sqrt(var)
    return round(float(t), 3), round(float(2 * (1 - stats.t.cdf(abs(t), G - 1))), 4), G


def cluster_dm_loss(lb, lm, g):
    d = lb - lm
    dbar = d.mean()
    gs = pd.Series(d - dbar).groupby(g).sum().values
    G = len(gs)
    var = (G / (G - 1)) * np.sum(gs ** 2) / len(d) ** 2
    t = dbar / np.sqrt(var)
    return round(float(t), 3), round(float(2 * (1 - stats.t.cdf(abs(t), G - 1))), 4)


def asym(y, p, wo, wu):
    return (wo * np.maximum(p - y, 0) + wu * np.maximum(y - p, 0)) / (0.5 * (wo + wu))


def mae(y, p):
    return round(float(np.mean(np.abs(y - p))), 2)


def rmse(y, p):
    return round(float(np.sqrt(np.mean((y - p) ** 2))), 1)


R = {}

# (A) Head-to-head QA-Stack vs H-Soft, mixed-reporting 2024 subset and full census
m = c["mixed_rep"].astype(bool).values
for lab, mk in [("mixed_2024", m), ("full_2024", np.ones(len(c), bool))]:
    y, g = c["y"].values[mk], c["U"].values[mk]
    qa, hs = c["QA-Stack"].values[mk], c["H-Soft"].values[mk]
    R[f"A_{lab}"] = {"N": int(mk.sum()), "QA_MAE": mae(y, qa), "HS_MAE": mae(y, hs), "QA_RMSE": rmse(y, qa), "HS_RMSE": rmse(y, hs),
                    "DM_abs(HS bench, QA model)": cluster_dm(y, hs, qa, g), "DM_sq": cluster_dm(y, hs, qa, g, True)}

# (B) 2025 ex-ante decomposition by grain-consistency
y25 = h["Commence_2025"].values.astype(float)
u25 = h["U"].values
gc = h["grain_clean"].astype(bool).values
naive, e0, ols = h["Naive D_2024"].values, h["E0: Ex-ante stack"].values, h["Macro OLS (3-var)"].values
for lab, mk in [("all", np.ones(len(h), bool)), ("grain_clean", gc), ("excluded", ~gc)]:
    R[f"B_exante_{lab}"] = {"N": int(mk.sum()), "G": int(len(np.unique(u25[mk]))), "naive_MAE": mae(y25[mk], naive[mk]),
                            "E0_MAE": mae(y25[mk], e0[mk]), "OLS_MAE": mae(y25[mk], ols[mk]),
                            "DM_E0_vs_naive_abs": cluster_dm(y25[mk], naive[mk], e0[mk], u25[mk]),
                            "DM_E0_vs_naive_sq": cluster_dm(y25[mk], naive[mk], e0[mk], u25[mk], True)}
# also nowcast quota vs H-Soft on excluded rows
S25 = h["Published quota S_2025"].values
R["B_nowcast_excluded"] = {"quota_MAE": mae(y25[~gc], S25[~gc]), "HSoft_MAE": mae(y25[~gc], h["H-Soft"].values[~gc]),
                           "DM": cluster_dm(y25[~gc], S25[~gc], h["H-Soft"].values[~gc], u25[~gc])}

# (C) How often does the default log-fill clip [-1.50, 0.50] bind?
for lab, yy, ss in [("2024", c["y"].values, c["S_t"].values), ("2025", y25, S25)]:
    z = np.log(yy / ss)
    R[f"C_clip_{lab}"] = {"below_-1.50_pct": round(100 * float(np.mean(z < -1.5)), 2), "above_0.50_pct": round(100 * float(np.mean(z > 0.5)), 2),
                          "above_1.00_pct": round(100 * float(np.mean(z > 1.0)), 2), "below_-2.50_pct": round(100 * float(np.mean(z < -2.5)), 2)}

# (D) Quantile-consistent asymmetric-loss benchmark (Gneiting 2011): under a w_o:w_u loss the Bayes act is the
#     tau = w_u/(w_o+w_u) quantile. Build tau-quantile forecasts by rescaling each point forecast by the tier-specific
#     tau-quantile of the realized/forecast ratio. 2024: leave-one-university-out ratios (no own-campus leakage).
#     2025: ratios from the full 2024 census OOF predictions only (strictly ex ante).
models24 = {"Quota": "S_t", "Capped L1": "Censored L1 quantile", "Tobit (median)": "Tobit (median)", "QA-Stack": "QA-Stack", "H-Soft": "H-Soft"}
models25 = {"Quota": "Published quota S_2025", "Capped L1": "Censored L1 quantile", "Tobit (median)": "Tobit (median)", "QA-Stack": "QA-Stack", "H-Soft": "H-Soft"}
tiers24, U24, y24 = c["tier"].values, c["U"].values, c["y"].values


def loo_tier_q(ratio, tau):
    out = np.empty(len(ratio))
    for t in np.unique(tiers24):
        mt = tiers24 == t
        for u in np.unique(U24[mt]):
            mu = mt & (U24 == u)
            ref = ratio[mt & (U24 != u)]
            out[mu] = np.quantile(ref, tau) if len(ref) else 1.0
    return out


losses = {"short2 (over-forecast x2)": (2, 1), "short3 (over-forecast x3)": (3, 1), "over2 (under-forecast x2)": (1, 2), "over3 (under-forecast x3)": (1, 3)}
D = {"2024": {}, "2025_all": {}}
for ln, (wo, wu) in losses.items():
    tau = wu / (wo + wu)
    rows24, rows25 = {}, {}
    base24 = asym(y24, c["S_t"].values, wo, wu)
    base25 = asym(y25, S25, wo, wu)
    for nm, col in models24.items():
        p = c[col].values.astype(float)
        pq = p * loo_tier_q(y24 / np.maximum(p, 1.0), tau)
        l24 = asym(y24, pq, wo, wu)
        rows24[nm] = {"raw": round(float(asym(y24, p, wo, wu).mean()), 2), "tau_adj": round(float(l24.mean()), 2),
                      "DM_tauadj_vs_rawquota": cluster_dm_loss(base24, l24, U24)}
        if nm == "Quota":
            qq24 = l24
        else:
            rows24[nm]["DM_tauadj_vs_tauadjquota"] = cluster_dm_loss(qq24, l24, U24)
            rows24[nm]["DM_raw_vs_tauadjquota"] = cluster_dm_loss(qq24, asym(y24, p, wo, wu), U24)
    for nm, col in models25.items():
        p24 = c[models24[nm]].values.astype(float)
        r24 = y24 / np.maximum(p24, 1.0)
        qmap = {t: np.quantile(r24[tiers24 == t], tau) for t in np.unique(tiers24)}
        p = h[col].values.astype(float)
        pq = p * np.array([qmap.get(t, np.quantile(r24, tau)) for t in h["tier"].values])
        l = asym(y25, pq, wo, wu)
        rows25[nm] = {"raw": round(float(asym(y25, p, wo, wu).mean()), 2), "tau_adj": round(float(l.mean()), 2),
                      "DM_tauadj_vs_rawquota": cluster_dm_loss(base25, l, u25)}
        if nm == "Quota":
            qq25 = l
        else:
            rows25[nm]["DM_tauadj_vs_tauadjquota"] = cluster_dm_loss(qq25, l, u25)
            rows25[nm]["DM_raw_vs_tauadjquota"] = cluster_dm_loss(qq25, asym(y25, p, wo, wu), u25)
    D["2024"][f"{ln} tau={tau:.3f}"] = rows24
    D["2025_all"][f"{ln} tau={tau:.3f}"] = rows25
R["D_quantile_consistent_asym"] = D

# (E) Pooled calibration with equal wave weights (arithmetic on reported per-wave deviations)
raw26, dev24, dev25, devpool = 665742, -0.0741, -0.0226, -0.0548
R["E_calibration"] = {"pooled": round(raw26 * (1 + devpool)), "equal_weight_dev": round((dev24 + dev25) / 2, 5),
                      "equal_weight_total": round(raw26 * (1 + (dev24 + dev25) / 2))}

# (F) Relative MAE vs quota (scale-free, Davydenko & Fildes 2013 style: ratio of MAEs and geometric-mean relative AE)
def gmrae(y, p, b):
    a, bb = np.abs(y - p), np.abs(y - b)
    ok = (a > 0) & (bb > 0)
    return round(float(np.exp(np.mean(np.log(a[ok] / bb[ok])))), 3), int(ok.sum())
F = {}
for nm in ["QA-Stack", "H-Soft", "Tobit (median)", "Censored L1 quantile", "G0: Growth stack"]:
    F[f"2024 {nm}"] = {"relMAE": round(np.mean(np.abs(y24 - c[nm])) / np.mean(np.abs(y24 - c['S_t'])), 3), "AvgRelAE_nonzero": gmrae(y24, c[nm].values, c["S_t"].values)}
    F[f"2025 {nm}"] = {"relMAE": round(np.mean(np.abs(y25 - h[nm])) / np.mean(np.abs(y25 - S25)), 3), "AvgRelAE_nonzero": gmrae(y25, h[nm].values, S25)}
R["F_relative"] = F

print(json.dumps(R, indent=1, default=str))
