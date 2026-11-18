"""
LaTeX tables for the paper, computed from the outputs of run_analysis.py. No number in these
tables is typed by hand.

Writes tab_learners.tex, tab_tiers.tex, tab_census.tex, tab_holdout.tex, tab_misses.tex and
tab_features.tex, and prints the other numbers quoted in the text.

Usage:
    python make_tables.py [--outputs DIR] [--tables DIR]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent
_ap = argparse.ArgumentParser(description="Write the LaTeX tables from the outputs of run_analysis.py.")
_ap.add_argument("--outputs", default=str(REPO / "outputs"), help="folder written by run_analysis.py")
_ap.add_argument("--tables", default=str(REPO / "tables"), help="folder for the .tex tables")
_args = _ap.parse_args()
OUT = Path(_args.outputs)
TAB = Path(_args.tables)
TAB.mkdir(parents=True, exist_ok=True)
SEED = 42


def cluster_boot_mae(abs_err, groups, B=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = np.array([abs_err[np.concatenate([idx[g] for g in rng.choice(ug, size=len(ug), replace=True)])].mean() for _ in range(B)])
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def cluster_dm(y, p_ref, p_row, groups):
    """t > 0: the row beats the reference (absolute loss, university-clustered variance)."""
    d = np.abs(y - p_ref) - np.abs(y - p_row)
    if np.allclose(d, 0):
        return np.nan, np.nan
    n, dbar = len(d), d.mean()
    gs = pd.Series(d - dbar).groupby(groups).sum().values
    G = len(gs)
    t = dbar / np.sqrt((G / (G - 1)) * np.sum(gs ** 2) / n ** 2)
    return t, 2 * (1 - stats.t.cdf(abs(t), G - 1))


def row_stats(y, p, groups, ref):
    e = y - p
    lo, hi = cluster_boot_mae(np.abs(e), groups)
    t, pv = cluster_dm(y, ref, p, groups)
    return dict(MAE=np.mean(np.abs(e)), lo=lo, hi=hi, RMSE=np.sqrt(np.mean(e ** 2)), MedAE=np.median(np.abs(e)),
                R2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), t=t, p=pv)


def fmt_p(p):
    if np.isnan(p):
        return "---"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def results_block(title, rows, y, groups, ref, ref_name):
    lines = [f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{title}}} (reference for $t$: {ref_name})}} \\\\"]
    out = {}
    for label, p in rows:
        s = row_stats(y, p, groups, ref)
        out[label] = s
        t_txt = "---" if np.isnan(s["t"]) else f"${s['t']:+.2f}$"
        lines.append(f"{label} & {s['MAE']:.2f} [{s['lo']:.1f}, {s['hi']:.1f}] & {s['RMSE']:.1f} & {s['MedAE']:.1f} & "
                     f"{s['R2']:.3f} & {t_txt} & {fmt_p(s['p'])} \\\\")
    return lines, out


def results_table(path, caption, label, blocks, note):
    head = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
            f"\\caption{{{caption}}}", f"\\label{{{label}}}",
            "\\begin{tabularx}{\\textwidth}{L c r r r r r}", "\\toprule",
            "\\textbf{Model} & \\textbf{MAE [95\\% CI]} & \\textbf{RMSE} & \\textbf{MedAE} & \\textbf{$R^2$} & \\textbf{DM $t$} & \\textbf{$p$} \\\\",
            "\\midrule"]
    body = []
    for i, b in enumerate(blocks):
        if i:
            body.append("\\midrule")
        body += b
    tail = ["\\bottomrule", f"\\multicolumn{{7}}{{@{{}}p{{\\textwidth}}@{{}}}}{{\\vspace{{1pt}}\\scriptsize {note}}}",
            "\\end{tabularx}", "\\end{table}"]
    path.write_text("\n".join(head + body + tail) + "\n", encoding="utf-8")


summ = json.loads((OUT / "reanalysis_summary.json").read_text(encoding="utf-8"))
c = pd.read_csv(OUT / "census_oof_predictions.csv")
yc, gc, Sc = c["y"].to_numpy(float), c["U"].to_numpy(), c["S_t"].to_numpy(float)
dprev = c["D_prev"].to_numpy(float)

# ---------------- Table 3: census ----------------
# Lagged fill x S_t is not stored per program in the census OOF file; its census MAE/RMSE are printed
# below from census_nowcast_benchmark.csv.
now_rows = [
    ("Published quota $S_t$", Sc),
    ("$0.95 \\times S_t$", 0.95 * Sc),
    ("Huber regression", c["Huber linear (nowcast)"].to_numpy()),
    ("Random Forest", c["Random Forest (nowcast)"].to_numpy()),
    ("Monotone XGBoost", c["Monotone XGBoost (nowcast)"].to_numpy()),
    ("P0: stack", c["P0 stack"].to_numpy()),
    ("P1: P0 + quota de-biasing", c["P1 +de-bias"].to_numpy()),
    ("P2: P1 + affordability ($\\kappa$)", c["P2 +de-bias +cliff"].to_numpy()),
    ("P3: P2 + $1.30\\,S_t$ cap", c["P3 +de-bias +cliff +130% cap"].to_numpy()),
    ("\\textbf{H: quota unless flagged}", c["H hurdle (exact-fill classifier)"].to_numpy()),
]
exa_rows = [
    ("Naive $D_{t-1}$", dprev),
    ("Macro OLS", c["Macro OLS (ex-ante)"].to_numpy()),
    ("Random Forest", c["Random Forest (ex-ante)"].to_numpy()),
    ("Monotone XGBoost", c["Monotone XGBoost (ex-ante)"].to_numpy()),
    ("E0: stack", c["E0 stack (ex-ante)"].to_numpy()),
    ("E2: E0 + affordability ($\\kappa$)", c["E2 +cliff (ex-ante)"].to_numpy()),
]
b1, census_now = results_block("Nowcast: published 2024 quota known", now_rows, yc, gc, Sc, "published quota")
b2, census_exa = results_block("Ex-ante: no 2024 quota", exa_rows, yc, gc, c["Macro OLS (ex-ante)"].to_numpy(), "macro OLS")
results_table(TAB / "tab_census.tex",
              f"Out-of-sample accuracy on the 2024 census ({len(c):,} continuing programs, {c['U'].nunique()} universities; five-fold cross-validation grouped by university).",
              "tab:census", [b1, b2],
              "\\textit{Notes:} MAE, RMSE and MedAE in students. 95\\% CIs from a university-cluster bootstrap (1,000 resamples). "
              "DM $t$: Diebold--Mariano statistic on absolute errors with university-clustered variance; $t>0$ means the row is more accurate than the reference. "
              "H predicts the published quota unless a classifier flags the program, and then uses P1 (Section~\\ref{sec:hurdle}).")

# ---------------- Table 4: 2025 holdout ----------------
h = pd.read_csv(OUT / "holdout2025_group_predictions.csv")
hc = h[h["grain_clean"]].copy()
yh, gh, Sh = hc["Commence_2025"].to_numpy(float), hc["U"].to_numpy(), hc["Published quota S_2025"].to_numpy(float)
exa25 = [("Naive $D_{2024}$", hc["Naive D_2024"]), ("$1.05\\times D_{2024}$", hc["+5% heuristic 1.05 x D_2024"]),
         ("Macro OLS", hc["Macro OLS (ex-ante)"]), ("E0: stack", hc["E0 stack (ex-ante)"]), ("E2: E0 + affordability ($\\kappa$)", hc["E2 +cliff (ex-ante)"])]
now25 = [("Published quota $S_{2025}$", hc["Published quota S_2025"]), ("$0.95\\times S_{2025}$", hc["0.95 x S_2025"]),
         ("Lagged fill $\\times S_{2025}$", hc["Lagged fill x S_2025"]), ("P0: stack", hc["P0 stack"]),
         ("P1: P0 + quota de-biasing", hc["P1 +de-bias"]), ("P2: P1 + affordability ($\\kappa$)", hc["P2 +de-bias +cliff"]),
         ("P3: P2 + $1.30\\,S_t$ cap", hc["P3 +de-bias +cliff +130% cap"]),
         ("\\textbf{H: quota unless flagged}", hc["H hurdle (exact-fill classifier)"])]
bb1, ho_exa = results_block("Ex-ante: no 2025 quota", [(a, b.to_numpy(float)) for a, b in exa25], yh, gh, hc["Macro OLS (ex-ante)"].to_numpy(float), "macro OLS")
bb2, ho_now = results_block("Nowcast: published 2025 quota known", [(a, b.to_numpy(float)) for a, b in now25], yh, gh, Sh, "published quota")
results_table(TAB / "tab_holdout.tex",
              f"Out-of-time accuracy in 2025 ({len(hc):,} grain-consistent programs at {hc['U'].nunique()} universities; models trained on 2024 only).",
              "tab:holdout", [bb1, bb2],
              "\\textit{Notes:} as Table~\\ref{tab:census}. Each 2025 outcome is counted once.")

# ---------------- Table 1: learners and weights ----------------
fw = pd.read_csv(OUT / "census_fold_weights_kappa.csv")
L = ["Random Forest", "Huber linear", "Extra-Trees", "Monotone XGBoost", "Monotone LightGBM"]
cfg = {"Random Forest": "180 trees, max depth 9, min leaf 10, 70\\% of features per split",
       "Huber linear": "Huber regression on standardized features ($\\epsilon=1.35$, $\\alpha=1$)",
       "Extra-Trees": "180 trees, max depth 10, min leaf 10, 75\\% of features per split",
       "Monotone XGBoost": "Pseudo-Huber loss (slope 0.14), 260 rounds, depth 4, $\\eta=0.03$, min child weight 15",
       "Monotone LightGBM": "Huber loss ($\\alpha=0.14$), 260 rounds, 23 leaves, depth 5, $\\eta=0.03$, min child 18"}
name = {"Huber linear": "Huber regression"}
lines = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\caption{Base learners as run, and their stacking weights (mean $\\pm$ SD across the five university-grouped folds).}",
         "\\label{tab:stacking_weights}", "\\begin{tabularx}{\\textwidth}{>{\\raggedright\\arraybackslash}p{2.9cm} L c c}", "\\toprule",
         "\\textbf{Learner} & \\textbf{Configuration} & \\textbf{Nowcast weight} & \\textbf{Ex-ante weight} \\\\", "\\midrule"]
for l_ in L:
    wn, we = fw[f"w_now_{l_}"], fw[f"w_exa_{l_}"]
    lines.append(f"{name.get(l_, l_)} & {cfg[l_]} & ${wn.mean():.2f} \\pm {wn.std(ddof=0):.2f}$ & ${we.mean():.2f} \\pm {we.std(ddof=0):.2f}$ \\\\")
lines += ["\\bottomrule", "\\end{tabularx}", "\\end{table}"]
(TAB / "tab_learners.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------- Table 2: tiers ----------------
tt = pd.read_csv(OUT / "tier_table.csv").sort_values("Tier")
lines = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\caption{Institutional tiers used by the de-biasing rule, with the assigned virtual inflation rate $v_\\tau$ and fill statistics in the 2024 census.}",
         "\\label{tab:tier_rates}", "\\begin{tabularx}{\\textwidth}{L c r c c c c}", "\\toprule",
         "\\textbf{Tier} & \\textbf{$v_\\tau$} & \\textbf{$N$} & \\textbf{Mean $\\Phi_{t-1}$} & \\textbf{Median $\\Phi_{2024}$} & \\textbf{Exact fill 2024} & \\textbf{Mean $\\Phi_{\\text{eff}}$} \\\\",
         "\\midrule"]
for _, r in tt.iterrows():
    lines.append(f"{r['Tier']} & {r['v_tau'] * 100:.0f}\\% & {int(r['N']):,} & {r['mean_lagged_fill']:.3f} & {r['median_fill_2024']:.2f} & "
                 f"{r['exact_fill_share_2024'] * 100:.1f}\\% & {r['mean_phi_eff']:.3f} \\\\")
lines += ["\\bottomrule",
          "\\multicolumn{7}{@{}p{\\textwidth}@{}}{\\vspace{1pt}\\scriptsize \\textit{Notes:} $v_\\tau$ is set by the author, not estimated. Tiers are assigned by keyword rules; Tier 5 is assigned by program name (architecture, planning, fine arts). $\\Phi_{t-1}$ is clipped to $[0.25, 1.50]$; $\\Phi_{\\text{eff}} = \\text{clip}(\\Phi_{t-1}, 0.40, 1.50)\\,(1+v_\\tau)$.}",
          "\\end{tabularx}", "\\end{table}"]
(TAB / "tab_tiers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------- Table 5: largest quota misses (anonymized) ----------------
EN = {"Kiến trúc": "Architecture", "Kỹ thuật cơ sở hạ tầng": "Infrastructure engineering", "Công tác xã hội": "Social work",
      "Truyền thông số": "Digital communication", "Công nghệ kỹ thuật cơ điện tử": "Mechatronics engineering technology",
      "Kỹ thuật xây dựng": "Civil engineering", "Logistics và Quản lý chuỗi cung ứng": "Logistics and supply chain management",
      "Công nghệ kỹ thuật môi trường": "Environmental engineering technology", "Công nghệ kỹ thuật ô tô": "Automotive engineering technology",
      "Công nghệ kỹ thuật điều khiển và tự động hóa": "Control and automation engineering technology",
      "Công nghệ kỹ thuật công trình xây dựng": "Construction engineering technology",
      "Tâm lý học giáo dục": "Educational psychology", "Truyền thông đa phương tiện": "Multimedia communication",
      "Kỹ thuật môi trường": "Environmental engineering", "Tâm lý học": "Psychology",
      "Ngôn ngữ Trung Quốc": "Chinese language", "Luật": "Law", "Kinh tế": "Economics",
      "Kỹ thuật xét nghiệm y học": "Medical laboratory technology", "Quản trị kinh doanh": "Business administration",
      "Kinh tế nông nghiệp": "Agricultural economics", "Dược học": "Pharmacy",
      "Ngôn Ngữ Nhật": "Japanese language", "Công nghệ thông tin": "Information technology"}
ITYPE_EN = {"công lập": "public", "dân lập": "private", "tư thục": "private", "quốc tế": "international",
            "public": "public", "private": "private", "international": "international"}
mm = pd.read_csv(OUT / "largest_quota_misses_2025.csv", encoding="utf-8-sig")
lines = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\caption{The ten 2025 programs where the published quota missed realized intake by most (grain-consistent sample).}",
         "\\label{tab:misses}", "\\begin{tabularx}{\\textwidth}{L l r r r r r}", "\\toprule",
         "\\textbf{Field (institution type)} & & \\textbf{Quota} & \\textbf{Intake} & \\textbf{H} & \\textbf{P1} & \\textbf{E0} \\\\", "\\midrule"]
for i, r in mm.reset_index(drop=True).iterrows():
    it_lbl = ITYPE_EN.get(str(r['itype']).strip().lower(), str(r['itype']).strip().lower())
    lines.append(f"{EN.get(r['prog'], r['prog'])} ({it_lbl}) & {chr(65 + i)} & {r['Enrol_2025']:.0f} & {r['Commence_2025']:.0f} & "
                 f"{r['H hurdle (exact-fill classifier)']:.0f} & {r['P1 +de-bias']:.0f} & {r['E0 stack (ex-ante)']:.0f} \\\\")
lines += ["\\bottomrule",
          "\\multicolumn{7}{@{}p{\\textwidth}@{}}{\\vspace{1pt}\\scriptsize \\textit{Notes:} Programs ranked by $|D_{2025}-S_{2025}|$. Letters stand in for institution names. H: hurdle forecast; P1: de-biased stack (nowcast); E0: ex-ante stack.}",
          "\\end{tabularx}", "\\end{table}"]
(TAB / "tab_misses.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------- Appendix table: features and TreeSHAP ----------------
sh = pd.read_csv(OUT / "treeshap_nowcast_boosted.csv").set_index("Feature")
F = [("ln_D_prev", "$\\ln(1+D_{i,t-1})$", "I", "Log lagged intake"),
     ("ln_S_curr", "$\\ln(1+S_{i,t})$", "I", "Log published quota, year $t$ (nowcast only)"),
     ("g_S_quota", "$g_{S,i,t}$", "I", "Quota growth $(S_{i,t}-S_{i,t-1})/\\max(S_{i,t-1},1)$; monotone $+$ (nowcast only)"),
     ("Phi_prev", "$\\Phi_{i,t-1}$", "I", "Lagged fill ratio $D_{i,t-1}/S_{i,t-1}$, clipped to $[0.25,1.50]$"),
     ("g_S_peer", "$g^{\\text{peer}}_{S,-u(i),k,r,t}$", "I", "Leave-one-institution-out peer quota growth, Eq.~\\eqref{eq:peer_quota}; monotone $-$ (nowcast only)"),
     ("ln_Tuition", "$\\ln(1+T_i)$", "II", "Log annual tuition (VND)"),
     ("Cutoff_tier", "$C_i$", "II", "Imputed selectivity tier, coded 16.5 / 21.0 / 23.0 / 25.5"),
     ("Burden", "$B_i^{\\text{unsh}}$", "II", "Tuition $\\times$ selectivity shortfall, Eq.~\\eqref{eq:unshielded_burden}; monotone $-$"),
     ("g_hist", "$g_{\\text{hist},i,t}$", "III", "Single-lag intake growth, clipped to $[-0.50,0.75]$"),
     ("g_job", "$g_{\\text{job},k,t}$", "III", "Log change in the cluster's share of job postings, Eq.~\\eqref{eq:job_share}"),
     ("alpha_k", "$\\alpha_k$", "III", "Hand-set cluster prior (nine values, 0.18--0.45)"),
     ("beta_k", "$\\beta_k$", "III", "Hand-set cluster prior (nine values, 0.08--0.28)"),
     ("I_flagship", "$\\mathbb{I}_{\\text{flagship}}$", "IV", "National flagship public university (keyword rule)"),
     ("I_public", "$\\mathbb{I}_{\\text{public}}$", "IV", "Public university"),
     ("I_private", "$\\mathbb{I}_{\\text{private}}$", "IV", "Private university"),
     ("I_intl", "$\\mathbb{I}_{\\text{intl}}$", "IV", "International or foreign-invested university"),
     ("Tier_MOET", "$\\text{Tier}_{\\text{MOET}}$", "IV", "Precision of the program-to-occupation match (1, 2 or 3)")]
lines = ["\\begin{table}[!ht]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
         "\\caption{Features of the nowcast model, with each feature's share of mean absolute TreeSHAP value in the boosted learners (\\%).}",
         "\\label{tab:app_features}", "\\begin{tabularx}{\\textwidth}{l c L r r}", "\\toprule",
         "\\textbf{Feature} & \\textbf{Pillar} & \\textbf{Definition} & \\textbf{XGBoost} & \\textbf{LightGBM} \\\\", "\\midrule"]
for key, sym, pil, d in F:
    lines.append(f"{sym} & {pil} & {d} & {sh.loc[key, 'XGBoost_meanabs_SHAP_pct']:.1f} & {sh.loc[key, 'LightGBM_meanabs_SHAP_pct']:.1f} \\\\")
lines += ["\\bottomrule",
          f"\\multicolumn{{5}}{{@{{}}p{{\\textwidth}}@{{}}}}{{\\vspace{{1pt}}\\scriptsize \\textit{{Notes:}} Exact TreeSHAP \\citep{{Lundberg2020}} on the full census for the final nowcast fit. Mean stacking weights: XGBoost {fw['w_now_Monotone XGBoost'].mean():.2f}, LightGBM {fw['w_now_Monotone LightGBM'].mean():.2f}. The ex-ante model drops the three nowcast-only features and adds the log lagged quota $\\ln(1+S_{{i,t-1}})$ (15 features).}}",
          "\\end{tabularx}", "\\end{table}"]
(TAB / "tab_features.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------- numbers quoted in the text ----------------
r = summ["mae_targeted_models"]["routing"]
print("CENSUS nowcast:", {k: (round(v['MAE'], 2), round(v['RMSE'], 1), round(v['t'], 2) if not np.isnan(v['t']) else None, round(v['p'], 3) if not np.isnan(v['p']) else None) for k, v in census_now.items()})
print("CENSUS ex-ante:", {k: (round(v['MAE'], 2), round(v['RMSE'], 1), round(v['t'], 2) if not np.isnan(v['t']) else None, round(v['p'], 3) if not np.isnan(v['p']) else None) for k, v in census_exa.items()})
print("2025 ex-ante:", {k: (round(v['MAE'], 2), round(v['RMSE'], 1), round(v['R2'], 3), round(v['t'], 2) if not np.isnan(v['t']) else None, round(v['p'], 3) if not np.isnan(v['p']) else None) for k, v in ho_exa.items()})
print("2025 nowcast:", {k: (round(v['MAE'], 2), round(v['RMSE'], 1), round(v['R2'], 3), round(v['t'], 2) if not np.isnan(v['t']) else None, round(v['p'], 3) if not np.isnan(v['p']) else None) for k, v in ho_now.items()})
print("routing:", r)
print("squared DM vs quota:", summ["mae_targeted_models"]["squared_DM_vs_quota"])
print("conformal H:", {k: (round(v['coverage'], 1), round(v['mean_width'], 1), v['coverage_by_size_quintile']) for k, v in summ["mae_targeted_models"]["conformal_H"].items()})
print("tau/lambda:", summ["mae_targeted_models"]["full_census_tau"], summ["mae_targeted_models"]["full_census_lam"], [f['tau'] for f in summ['mae_targeted_models']['folds']])
print("AUC:", summ["mae_targeted_models"]["classifier_AUC"], "exact rates:", summ["mae_targeted_models"]["exact_fill_rates"])
print("kappa:", summ["census"]["kappa_hat_full_census"], summ["census"]["kappa_hat_by_fold"])
cnb = pd.read_csv(OUT / "census_nowcast_benchmark.csv").set_index("Model")
print("lagged fill census:", cnb.loc["Lagged fill x S_t", ["MAE", "RMSE", "R2"]].to_dict() if "Lagged fill x S_t" in cnb.index else None)
print("fold XGB weights range:", round(float(fw["w_now_Monotone XGBoost"].min()), 3), "to", round(float(fw["w_now_Monotone XGBoost"].max()), 3))
_, ho_all_now = results_block("All 2025", [("Published quota $S_{2025}$", h["Published quota S_2025"].to_numpy(float)), ("H", h["H hurdle (exact-fill classifier)"].to_numpy(float)), ("P1", h["P1 +de-bias"].to_numpy(float))], h["Commence_2025"].to_numpy(float), h["U"].to_numpy(), h["Published quota S_2025"].to_numpy(float), "quota")
_, ho_all_exa = results_block("All 2025 exa", [("Naive $D_{2024}$", h["Naive D_2024"].to_numpy(float)), ("Macro OLS", h["Macro OLS (ex-ante)"].to_numpy(float)), ("E0", h["E0 stack (ex-ante)"].to_numpy(float))], h["Commence_2025"].to_numpy(float), h["U"].to_numpy(), h["Macro OLS (ex-ante)"].to_numpy(float), "macro OLS")
print(f"full {len(h)}-sample nowcast (unis={h['U'].nunique()}):", {k: (round(v['MAE'], 2), round(v['RMSE'], 1), round(v['t'], 2) if not np.isnan(v['t']) else None, round(v['p'], 3) if not np.isnan(v['p']) else None) for k, v in ho_all_now.items()})
print(f"full {len(h)}-sample ex-ante:", {k: (round(v['MAE'], 2), round(v['RMSE'], 1), round(v['t'], 2) if not np.isnan(v['t']) else None, round(v['p'], 3) if not np.isnan(v['p']) else None) for k, v in ho_all_exa.items()})
print("tail:", summ["tail_diagnostics"]["top5pct_share_abs_error"], summ["tail_diagnostics"]["census_phantom_MAE"], summ["tail_diagnostics"]["census_phantom_share_pct"])
print("oot:", pd.read_csv(OUT / "outoftime_2023_to_2024.csv")[["Model", "MAE", "RMSE"]].round(2).to_dict("records"))
print("tables written to", TAB)
