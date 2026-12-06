# -*- coding: utf-8 -*-
"""
Higher Education Enrollment Forecasting Under Published Quotas: Complete Audited Pipeline.

Single source of truth reproducing EVERY empirical number, table, robustness check,
conformal interval, attrition audit, and figure input in the manuscript on the audited
2022-2026 Vietnamese undergraduate panel (or synthetic benchmark data from
`generate_synthetic_data.py`).

Pipeline components (strict 1-to-1 alignment with manuscript equations):
  1. Normalized Dirichlet-smoothed occupational job-posting shares (K = 9 market clusters;
     shares sum identically to 1.000; Tier-3 state-regulated fields set to 0.0; no opaque priors).
  2. Bipartite track-level program linking (2022 -> 2023 -> 2024 -> 2025 -> 2026) with
     explicit linkage-mode diagnostics and exact-fill / near-fill reporting forensics.
  3. Primary 2024 census (N = 5,385 continuing programs, 298 universities; 5-fold
     university-grouped CV) comparing four principled model families:
       (a) Published quota and simple quota-scaling rules (S_t, 0.95*S_t, Lagged fill, Tier-median)
       (b) Unanchored log-growth ML (all 5 base learners, convex stack G0, empirical tier de-bias G1,
           direct tuition decay G2 without redundant ROI wrappers)
       (c) Econometric censored/two-part baselines (upper-censored Tobit MLE at ln(D/S)=0;
           Cragg two-part hurdle)
       (d) Quota-anchored log-fill ML predicting ln(D/S) (6 learners, smooth-convex QA-Stack,
           explicit quota-jump screen Jump-QA, hard hurdle H-Hard, soft hurdle H-Soft)
     plus ex-ante benchmarks (Naive D_{t-1}, true 3-predictor Macro OLS, all 5 learners, E0 stack).
  4. Mixed-reporting sensitivity check (excluding 100%-exact-fill universities with n >= 3)
     and out-of-time within-census check (train 2023 -> test 2024).
  5. Out-of-time 2025 holdout (grain-consistent and all-matched samples; models trained on 2024
     only), 2025 university attrition audit + IPW-reweighted accuracy sensitivity, tier-stratified
     error breakdowns, and flagged-program diagnostics.
  6. Single-split locally scaled conformal prediction intervals comparing standard program-level
     quantiles, university-cluster-valid hierarchical conformal quantiles (Dunn et al. 2023),
     and constant-width intervals across size quintiles (2024 CV and 2025 OOT).
  7. Unified pooled 2023-2025 retraining (strictly identical continuing-program inclusion rules;
     5-fold university-grouped CV) and prospective 2026 national projections with university-cluster
     bootstrap 90% prediction intervals.

Usage:
    python run_analysis.py --data-dir PATH [--out-dir DIR]
    python run_analysis.py --panel-xlsx FILE --census-csv FILE --jobs-xlsx FILE --crosswalk FILE [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import warnings

from itertools import product
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from scipy.optimize import linear_sum_assignment, minimize
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression, LogisticRegression, PoissonRegressor, QuantileRegressor, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.regression.mixed_linear_model as sm_mixed

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
T0 = time.time()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--data-dir", default=os.environ.get("INTAKE_DATA_DIR"),
                 help="folder holding input files (or set INTAKE_DATA_DIR)")
_ap.add_argument("--panel-xlsx", default=None)
_ap.add_argument("--census-csv", default=None)
_ap.add_argument("--jobs-xlsx", default=None)
_ap.add_argument("--crosswalk", default=None)
_ap.add_argument("--out-dir", default=os.path.join(SCRIPT_DIR, "outputs"))
ARGS = _ap.parse_args()


def _resolve(override, *rel_parts):
    if override:
        return override
    if ARGS.data_dir:
        return os.path.join(ARGS.data_dir, *rel_parts)
    return None


PANEL_XLSX = _resolve(ARGS.panel_xlsx, "UG 22-26_cleaned_v2.xlsx")
ENR_CSV = _resolve(ARGS.census_csv, "phase2_improved_model", "enriched_program_dataset_phase2.csv")
JOBS_XLSX = _resolve(ARGS.jobs_xlsx, "Job list in Vietnam.xlsx")
CROSSWALK_JSON = _resolve(ARGS.crosswalk, "crosswalk.json")
if not all([PANEL_XLSX, ENR_CSV, JOBS_XLSX, CROSSWALK_JSON]):
    _ap.error("provide --data-dir or specify --panel-xlsx, --census-csv, --jobs-xlsx, and --crosswalk")

OUT_DIR = ARGS.out_dir
os.makedirs(OUT_DIR, exist_ok=True)
with open(CROSSWALK_JSON, encoding="utf-8") as _fh:
    CW = json.load(_fh)
INTL_NAMES = [s.lower() for s in CW.get("international_name_keywords", [])]

SEED = 42
N_JOBS_BOOST = int(os.environ.get("POISE_N_JOBS_BOOST", "1"))
N_JOBS_RF = int(os.environ.get("POISE_N_JOBS_RF", "2"))
LOG_GROWTH_CLIP = (-1.20, 1.00)
LOG_FILL_CLIP = (-1.50, 0.50)
TUITION_THRESH_VND = 50e6  # Direct high-tuition threshold (50M VND/yr; no redundant ROI wrapper)
HUBER_SMOOTH_DELTA = 0.5   # Smooth-convex simplex L1 approximation (students)
CONFORMAL_SIGMA_FLOOR = 1.0  # Documented 1-student scale floor
GROWTH_LEARNERS = ["Monotone LightGBM", "Monotone XGBoost", "Random Forest", "Extra-Trees", "Huber regression"]
QA_LEARNERS = ["QA-LightGBM (L1)", "QA-LightGBM (Huber)", "QA-XGBoost (L1)", "QA-XGBoost (Huber)",
               "QA-Random Forest", "QA-Huber regression"]
TOP_PUBLIC_KEYWORDS = [
    "quốc gia", "bách khoa", "kinh tế quốc dân", "ngoại thương", "y hà nội",
    "y dược tp", "sư phạm", "cần thơ", "thái nguyên", "đà nẵng", "huế",
]


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def clean_str_code(val) -> str:
    if pd.isna(val):
        return ""
    return re.sub(r"\.0$", "", str(val).strip()).upper()


def m7_code(val) -> str:
    c = clean_str_code(val)
    digits = "".join(ch for ch in c if ch.isdigit())
    return digits[:7] if len(digits) >= 7 else c


def norm_str(s) -> str:
    if pd.isna(s):
        return ""
    return " ".join(str(s).lower().strip().split())


def norm_pt(s) -> str:
    t = norm_str(s)
    if "clc" in t or "chất lượng cao" in t:
        return "CLC"
    if "tiên tiến" in t:
        return "TT"
    if "liên kết" in t or "quốc tế" in t:
        return "LK"
    if "đại trà" in t or "chuẩn" in t or "chính quy" in t or t == "":
        return "STD"
    return t[:10]


def token_sim(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def is_near_fill(d, s):
    """Near-exact quota compliance: |D - S| <= 1 or 0.98 <= D/S <= 1.04."""
    d_arr = np.asarray(d, dtype=float)
    s_arr = np.maximum(np.asarray(s, dtype=float), 1.0)
    r = d_arr / s_arr
    return (np.abs(d_arr - s_arr) <= 1.0) | ((r >= 0.98) & (r <= 1.04))


# =============================================================================
# 1. Properly Normalized Labor-Demand Shares (Eq. 9; sums to 1.000 across K=9)
# =============================================================================
log("1. Computing normalized Dirichlet-smoothed occupational job-posting shares ...")
df_jobs = pd.read_excel(JOBS_XLSX, sheet_name="Combined_Titles")
pcols = [
    "Lightcast Occupation Postings 2022", "Lightcast Occupation Postings 2023",
    "Lightcast Occupation Postings 2024", "Lightcast Occupation Postings 2025",
    "Lightcast Occupation Postings 2026 (Jan-Jun)",
    "VNU Postings 2022", "VNU Postings 2023", "VNU Postings 2024",
    "VNU Postings 2025", "VNU Postings 2026 (YTD)",
]
for c in pcols:
    df_jobs[c] = pd.to_numeric(df_jobs[c], errors="coerce").fillna(0.0)
df_jobs["Clean_Code"] = df_jobs["Program Code"].fillna(df_jobs["Program Title"].map(CW["title_to_code"]))
df_jobs["Clean_Code"] = df_jobs["Clean_Code"].apply(lambda x: str(x).split(" / ")[0].strip() if pd.notna(x) else "UNKNOWN")
jp = df_jobs.groupby("Clean_Code")[pcols].sum().reset_index()
for yr in [2022, 2023, 2024, 2025]:
    jp[f"J_{yr}"] = jp[f"Lightcast Occupation Postings {yr}"] + jp[f"VNU Postings {yr}"]
jp["J_2026"] = 2.0 * jp["Lightcast Occupation Postings 2026 (Jan-Jun)"] + 2.0 * jp["VNU Postings 2026 (YTD)"]

cluster_codes = CW["clusters"]
K_CLUST = len(cluster_codes)
GAMMA_SMOOTH = 20.0
V_clust = {
    cname: {yr: float(jp[jp["Clean_Code"].isin(clist)][f"J_{yr}"].sum()) for yr in [2022, 2023, 2024, 2025, 2026]}
    for cname, clist in cluster_codes.items()
}
V_tot = {yr: sum(V_clust[c][yr] for c in cluster_codes) for yr in [2022, 2023, 2024, 2025, 2026]}
cluster_job = {}
for cname in cluster_codes:
    shares = {yr: (V_clust[cname][yr] + GAMMA_SMOOTH) / (V_tot[yr] + K_CLUST * GAMMA_SMOOTH)
              for yr in [2022, 2023, 2024, 2025, 2026]}
    cluster_job[cname] = {
        f"g_{a}_{b}": float(np.clip(np.log(shares[2000 + int(b)] / shares[2000 + int(a)]), -0.35, 0.45))
        for a, b in [("22", "23"), ("23", "24"), ("24", "25"), ("25", "26")]
    }
# Verify exact normalization across K_CLUST market clusters
for yr in [2022, 2023, 2024, 2025, 2026]:
    s_tot = sum((V_clust[c][yr] + GAMMA_SMOOTH) / (V_tot[yr] + K_CLUST * GAMMA_SMOOTH) for c in cluster_codes)
    assert abs(s_tot - 1.0) < 1e-12, f"Cluster shares do not sum to 1 in {yr}: {s_tot}"


def resolve_moet_cluster(moet_raw, prog_vn, period):
    """Map program to one of 9 market clusters or Tier-3 Regulated (g_job=0); no hand-set alpha/beta priors."""
    m_str = str(moet_raw).strip() if pd.notna(moet_raw) else ""
    digits = "".join(ch for ch in m_str if ch.isdigit())
    m4 = digits[:4] if len(digits) >= 4 else ""
    m2 = digits[:2] if len(digits) >= 2 else ""
    p = str(prog_vn).lower() if pd.notna(prog_vn) else ""
    gk = f"g_{period}"
    if any(k in p for k in ["vi mạch", "bán dẫn", "ic design", "robot", "tự động hóa", "cơ điện tử"]):
        return "Eng_Tech", cluster_job["Eng_Tech"][gk], 1
    if any(k in p for k in ["trí tuệ nhân tạo", "khoa học dữ liệu", "phân tích dữ liệu", "an toàn thông tin", "an ninh mạng"]):
        return "IT_Computing", cluster_job["IT_Computing"][gk], 1
    if any(k in p for k in ["logistics", "chuỗi cung ứng"]):
        return "Business", cluster_job["Business"][gk], 1
    if any(k in p for k in ["nội thất"]):
        return "Arts_Design", cluster_job["Arts_Design"][gk], 1
    if any(k in p for k in ["kiến trúc", "quy hoạch"]):
        return "Arch_Const", cluster_job["Arch_Const"][gk], 1
    if any(k in p for k in ["truyền thông", "báo chí", "quan hệ công chúng", "đa phương tiện"]):
        return "Comm_Media", cluster_job["Comm_Media"][gk], 1
    if any(k in p for k in ["tâm lý"]):
        return "SocSci_Psych", cluster_job["SocSci_Psych"][gk], 1
    if m4 == "7480" or (m2 == "74" and m4 in ["7480", "7460"]):
        return "IT_Computing", cluster_job["IT_Computing"][gk], 2
    if m4 == "7510":
        return "Eng_Tech", cluster_job["Eng_Tech"][gk], 2
    if m4 in ["7520", "7540"] or m2 == "75":
        if m4 == "7580":
            return "Arch_Const", cluster_job["Arch_Const"][gk], 2
        return "Engineering", cluster_job["Engineering"][gk], 2
    if m4 in ["7340", "7810"] or (m2 in ["73", "78"] and m4 not in ["7310", "7320", "7380"]):
        return "Business", cluster_job["Business"][gk], 2
    if m4 == "7320":
        return "Comm_Media", cluster_job["Comm_Media"][gk], 2
    if m4 == "7210":
        return "Arts_Design", cluster_job["Arts_Design"][gk], 2
    if m4 in ["7420", "7440", "7620", "7640", "7850"] or m2 in ["74", "76"]:
        return "Sci_Env", cluster_job["Sci_Env"][gk], 2
    if m4 == "7310" or m2 == "72":
        return "SocSci_Psych", cluster_job["SocSci_Psych"][gk], 2
    if m2 in ["71", "77", "86"] or m4 == "7380":
        return "Regulated", 0.0, 3
    return "Business", cluster_job["Business"][gk], 2


def charter_and_tier(uni_name, itype):
    un = str(uni_name).lower() if pd.notna(uni_name) else ""
    it = str(itype).lower() if pd.notna(itype) else "public"
    intl = 1.0 if ("international" in it or "quốc tế" in it or any(k in un for k in INTL_NAMES)) else 0.0
    priv = 1.0 if (("private" in it or "dân lập" in it or "tư thục" in it) and not intl) else 0.0
    pub = 1.0 if (not intl and not priv) else 0.0
    top = 1.0 if (pub and any(k in un for k in TOP_PUBLIC_KEYWORDS)) else 0.0
    if intl:
        tier = "International"
    elif priv:
        tier = "Private"
    elif top:
        tier = "Flagship Public"
    else:
        tier = "Other Public"
    return intl, priv, pub, top, tier


def peer_growth(df, s_now, s_prev, key=("cluster", "region"), uni="U"):
    g = df.groupby(list(key))
    tot_now, tot_prev = g[s_now].transform("sum"), g[s_prev].transform("sum")
    gu = df.groupby(list(key) + [uni])
    u_now, u_prev = gu[s_now].transform("sum"), gu[s_prev].transform("sum")
    return np.clip(((tot_now - u_now) - (tot_prev - u_prev)) / np.maximum(tot_prev - u_prev, 50.0), -0.30, 0.50)


def peer_ratio(df, s_now, d_prev, key=("cluster", "region"), uni="U"):
    g = df.groupby(list(key))
    tS, tD = g[s_now].transform("sum"), g[d_prev].transform("sum")
    gu = df.groupby(list(key) + [uni])
    oS, oD = tS - gu[s_now].transform("sum"), tD - gu[d_prev].transform("sum")
    return np.where(oD > 50, np.clip(np.log(np.maximum(oS, 1.0) / np.maximum(oD, 1.0)), -1.0, 1.5), 0.0)


def map_city_to_region(u, city, uni_region):
    if u in uni_region:
        return uni_region[u]
    c = norm_str(city)
    if any(k in c for k in ["hà nội", "hải phòng", "thái nguyên", "bắc", "nam định", "hưng yên", "vĩnh phúc", "phú thọ", "hanoi", "haiphong", "thainguyen", "bac", "namdinh", "hungyen", "phutho", "hanam", "ninhbinh", "thaibinh", "quangninh", "haiduong", "laocai", "sonla", "hoabinh", "langson", "yenbai", "tuyenquang"]):
        return "Northern Vietnam"
    if any(k in c for k in ["hồ chí minh", "cần thơ", "bình dương", "đồng nai", "long an", "tiền giang", "vĩnh long", "an giang", "kiên giang", "cà mau", "đồng tháp", "bà rịa", "hcmc", "cantho", "binhduong", "dongnai", "longan", "tiengiang", "vinhlong", "angiang", "kiengiang", "camau", "dongthap", "brvt", "tayninh", "bentre", "travinh", "soctrang", "baclieu", "haugiang", "binhphuoc"]):
        return "Southern Vietnam"
    if any(k in c for k in ["đà nẵng", "huế", "nghệ an", "thanh hóa", "quy nhơn", "bình định", "khánh hòa", "nha trang", "quảng nam", "đà lạt", "lâm đồng", "đắk lắk", "gia lai", "kon tum", "phú yên", "hà tĩnh", "danang", "hue", "tthue", "nghean", "thanhhoa", "binhdinh", "khanhhoa", "quangnam", "lamdong", "daklak", "gialai", "kontum", "phuyen", "hatinh", "quangbinh", "quangtri", "quangngai", "ninhthuan", "binhthuan"]):
        return "Central Vietnam"
    return "National / Other"


def link_years(df_curr: pd.DataFrame, df_prev: pd.DataFrame):
    """Bipartite track-level program linker across adjacent years."""
    n = len(df_curr)
    prev_Q = np.full(n, np.nan)
    prev_C = np.full(n, np.nan)
    prev_pos = np.full(n, -1, dtype=int)
    match_type = ["none"] * n
    prev_by_um7 = {k: g for k, g in df_prev.groupby(["U", "M7"])}
    prev_by_u = {k: g for k, g in df_prev.groupby("U")}

    for (u, m7), grp_c in df_curr.groupby(["U", "M7"]):
        c_locs = [df_curr.index.get_loc(idx) for idx in grp_c.index]
        if m7 != "" and (u, m7) in prev_by_um7:
            grp_p = prev_by_um7[(u, m7)]
            p_locs = [df_prev.index.get_loc(idx) for idx in grp_p.index]
            if len(c_locs) == 1 and len(p_locs) == 1:
                ci = c_locs[0]
                prev_Q[ci], prev_C[ci], prev_pos[ci], match_type[ci] = (
                    grp_p["Q_num"].iloc[0], grp_p["C_num"].iloc[0], p_locs[0], "1to1_um7"
                )
            else:
                nc, np_ = len(c_locs), len(p_locs)
                cost = np.zeros((nc, np_))
                for i, (_, rc) in enumerate(grp_c.iterrows()):
                    for j, (_, rp) in enumerate(grp_p.iterrows()):
                        s_m = 2.0 if (rc["M_exact"] == rp["M_exact"] and rc["M_exact"] != "") else 0.0
                        s_pt = 1.5 if rc["PT_cat"] == rp["PT_cat"] else 0.0
                        s_p = 3.0 * token_sim(rc["P_norm"], rp["P_norm"])
                        sc = rc["Q_num"] if pd.notna(rc["Q_num"]) and rc["Q_num"] > 0 else rc["C_num"]
                        sp = rp["Q_num"] if pd.notna(rp["Q_num"]) and rp["Q_num"] > 0 else rp["C_num"]
                        s_scale = max(0.0, 1.0 - abs(np.log(sc / sp))) if (pd.notna(sc) and pd.notna(sp) and sc > 0 and sp > 0) else 0.0
                        cost[i, j] = -(s_m + s_pt + s_p + s_scale)
                ri, cj = linear_sum_assignment(cost)
                matched_c = set()
                for r_i, c_j in zip(ri, cj):
                    ci = c_locs[r_i]
                    rp = grp_p.iloc[c_j]
                    prev_Q[ci], prev_C[ci], prev_pos[ci], match_type[ci] = (
                        rp["Q_num"], rp["C_num"], p_locs[c_j], "bipartite_um7"
                    )
                    matched_c.add(r_i)
                tot_q_c, tot_q_p, tot_c_p = (
                    grp_c["Q_num"].fillna(0).sum(), grp_p["Q_num"].fillna(0).sum(), grp_p["C_num"].fillna(0).sum()
                )
                for r_i in range(nc):
                    if r_i not in matched_c:
                        ci = c_locs[r_i]
                        best_j = int(np.argmin(cost[r_i]))
                        rp = grp_p.iloc[best_j]
                        rc = grp_c.iloc[r_i]
                        if pd.notna(rc["Q_num"]) and tot_q_c > 0 and tot_q_p > 0:
                            share = rc["Q_num"] / tot_q_c
                            prev_Q[ci] = max(1.0, tot_q_p * share)
                            prev_C[ci] = max(1.0, tot_c_p * share) if tot_c_p > 0 else np.nan
                        else:
                            prev_Q[ci], prev_C[ci] = rp["Q_num"], rp["C_num"]
                        prev_pos[ci], match_type[ci] = p_locs[best_j], "group_share_um7"
        elif u in prev_by_u:
            grp_p = prev_by_u[u]
            p_locs = [df_prev.index.get_loc(idx) for idx in grp_p.index]
            for r_i, (_, rc) in enumerate(grp_c.iterrows()):
                ci = c_locs[r_i]
                sims = [
                    token_sim(rc["P_norm"], rp["P_norm"]) + (0.5 if rc["PT_cat"] == rp["PT_cat"] else 0.0)
                    for _, rp in grp_p.iterrows()
                ]
                best_j = int(np.argmax(sims))
                if sims[best_j] >= 0.65:
                    rp = grp_p.iloc[best_j]
                    prev_Q[ci], prev_C[ci], prev_pos[ci], match_type[ci] = (
                        rp["Q_num"], rp["C_num"], p_locs[best_j], "pname_u"
                    )
    return prev_Q, prev_C, prev_pos, match_type


# =============================================================================
# 2. Features, Convex Stacking, Learners, Econometric Models, Conformal, Metrics
# =============================================================================
FEAT_NOW = [
    "ln_D_prev", "ln_S_curr", "g_S_quota", "Phi_prev", "g_S_peer",
    "ln_Tuition", "Cutoff_tier", "Burden", "g_hist", "g_job",
    "I_flagship", "I_public", "I_private", "I_intl", "Tier_MOET",
]
MONO_NOW = {"g_S_quota": 1, "g_S_peer": -1, "Burden": -1}

FEAT_EXA = [
    "ln_D_prev", "ln_S_prev", "Phi_prev", "ln_Tuition", "Cutoff_tier", "Burden",
    "g_hist", "g_job", "I_flagship", "I_public", "I_private", "I_intl", "Tier_MOET",
]
MONO_EXA = {"Burden": -1}

FEAT_QA = FEAT_NOW + ["ln_quota_jump", "lag_exact", "quota_same", "uni_exact_rate_lag"]
MONO_QA = {"g_S_peer": -1, "Burden": -1}

FEAT_RED = [
    "ln_D_prev", "ln_S_curr", "r_quota", "r_peer",
    "ln_Tuition", "Cutoff_tier", "Burden", "g_job",
    "I_flagship", "I_public", "I_private", "I_intl", "Tier_MOET",
]
MONO_RED = {"r_quota": 1, "r_peer": -1, "Burden": -1}

FEATS = {
    "now": (FEAT_NOW, MONO_NOW),
    "exa": (FEAT_EXA, MONO_EXA),
    "qa": (FEAT_QA, MONO_QA),
    "red": (FEAT_RED, MONO_RED),
}


def make_X(F: pd.DataFrame, kind: str) -> np.ndarray:
    T = F["T"].fillna(25e6).clip(lower=5e6).values.astype(float)
    C = F["C"].fillna(21.0).values.astype(float)
    d_p = F["D_prev"].clip(lower=0.0).values.astype(float)
    d_p2 = F["D_prev2"].fillna(0.0).values.astype(float)
    s_p = F["S_prev"].clip(lower=1.0).values.astype(float)
    s_c = F["S_curr"].clip(lower=1.0).values.astype(float)
    cols = {
        "ln_D_prev": np.log1p(d_p),
        "ln_S_prev": np.log1p(s_p),
        "ln_S_curr": np.log1p(s_c),
        "g_S_quota": np.clip((s_c - s_p) / s_p, -0.55, 0.85),
        "Phi_prev": np.clip(d_p / s_p, 0.25, 1.50),
        "g_S_peer": F["peer"].values.astype(float),
        "ln_Tuition": np.log1p(T),
        "Cutoff_tier": C,
        "Burden": (T / 1e8) * np.maximum(0.0, (24.5 - C) / 6.0),
        "g_hist": np.where(d_p2 > 0, np.clip((d_p - d_p2) / np.maximum(d_p2, 1.0), -0.50, 0.75), 0.0),
        "g_job": np.clip(F["g_job"].values.astype(float), -0.35, 0.45),
        "I_flagship": F["top"].values.astype(float),
        "I_public": F["pub"].values.astype(float),
        "I_private": F["priv"].values.astype(float),
        "I_intl": F["intl"].values.astype(float),
        "Tier_MOET": F["tierM"].values.astype(float),
        "ln_quota_jump": np.clip(np.log(s_c / np.maximum(d_p, 1.0)), -1.50, 2.00),
        "lag_exact": F["lag_exact"].values.astype(float) if "lag_exact" in F else np.zeros(len(F)),
        "quota_same": F["quota_same"].values.astype(float) if "quota_same" in F else np.zeros(len(F)),
        "uni_exact_rate_lag": F["uni_exact_rate_lag"].values.astype(float) if "uni_exact_rate_lag" in F else np.zeros(len(F)),
        "r_quota": np.clip(np.log(s_c / np.maximum(d_p, 1.0)), -1.50, 2.00),
        "r_peer": F["r_peer"].values.astype(float) if "r_peer" in F else np.zeros(len(F)),
    }
    return np.column_stack([cols[n] for n in FEATS[kind][0]])


def make_growth_models(kind: str):
    names, mono_map = FEATS[kind]
    mono = [mono_map.get(n, 0) for n in names]
    return [
        lgb.LGBMRegressor(objective="huber", alpha=0.14, n_estimators=260, learning_rate=0.03, max_depth=5,
                          num_leaves=23, subsample=0.8, colsample_bytree=0.8, min_child_samples=18,
                          monotone_constraints=mono, random_state=SEED, verbosity=-1, n_jobs=N_JOBS_BOOST),
        xgb.XGBRegressor(objective="reg:pseudohubererror", huber_slope=0.14, n_estimators=260, learning_rate=0.03,
                         max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=15,
                         monotone_constraints=tuple(mono), random_state=SEED, verbosity=0, n_jobs=N_JOBS_BOOST),
        RandomForestRegressor(n_estimators=180, max_depth=9, min_samples_leaf=10, max_features=0.70,
                              random_state=SEED, n_jobs=N_JOBS_RF),
        ExtraTreesRegressor(n_estimators=180, max_depth=10, min_samples_leaf=10, max_features=0.75,
                            random_state=SEED, n_jobs=N_JOBS_RF),
        make_pipeline(StandardScaler(), HuberRegressor(max_iter=500, alpha=1.0)),
    ]


def make_qa_models():
    names, mono_map = FEATS["qa"]
    mono = [mono_map.get(n, 0) for n in names]
    return [
        lgb.LGBMRegressor(objective="regression_l1", n_estimators=260, learning_rate=0.03, max_depth=4,
                          num_leaves=15, subsample=0.8, colsample_bytree=0.8, min_child_samples=25,
                          random_state=SEED, verbosity=-1, n_jobs=N_JOBS_BOOST),
        lgb.LGBMRegressor(objective="huber", alpha=0.10, n_estimators=260, learning_rate=0.03, max_depth=4,
                          num_leaves=15, subsample=0.8, colsample_bytree=0.8, min_child_samples=25,
                          monotone_constraints=mono, random_state=SEED, verbosity=-1, n_jobs=N_JOBS_BOOST),
        xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=260, learning_rate=0.03, max_depth=4,
                         subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                         monotone_constraints=tuple(mono), random_state=SEED, verbosity=0, n_jobs=N_JOBS_BOOST),
        xgb.XGBRegressor(objective="reg:pseudohubererror", huber_slope=0.10, n_estimators=260, learning_rate=0.03,
                         max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                         monotone_constraints=tuple(mono), random_state=SEED, verbosity=0, n_jobs=N_JOBS_BOOST),
        RandomForestRegressor(n_estimators=180, max_depth=9, min_samples_leaf=12, max_features=0.70,
                              random_state=SEED, n_jobs=N_JOBS_RF),
        make_pipeline(StandardScaler(), HuberRegressor(max_iter=500, alpha=1.0)),
    ]


def make_clf():
    return lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=30,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbosity=-1, n_jobs=N_JOBS_BOOST,
    )


def solve_convex_simplex(Hm: np.ndarray, y_true: np.ndarray, delta: float = HUBER_SMOOTH_DELTA) -> np.ndarray:
    """Strictly convex C^inf smoothed composite loss (0.8*Huber-L1 + 0.2*RMSE) with exact analytical gradient."""
    n, k = Hm.shape
    def obj_and_grad(w):
        e = Hm @ w - y_true
        s1 = np.sqrt(e * e + delta * delta)
        l1 = np.mean(s1)
        g1 = (Hm.T @ (e / s1)) / n
        mse = np.mean(e * e) + 1e-8
        rmse = np.sqrt(mse)
        g2 = (Hm.T @ e) / (n * rmse)
        return 0.8 * l1 + 0.2 * rmse, 0.8 * g1 + 0.2 * g2
    res = minimize(
        obj_and_grad, np.ones(k) / k, jac=True, method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(k)},
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def fit_growth_stack(kind, X, y, d_prev, d_true, grp):
    inner = np.zeros((len(y), 5))
    for itr, ival in GroupKFold(n_splits=4).split(X, y, grp):
        for j, mod in enumerate(make_growth_models(kind)):
            mod.fit(X[itr], y[itr])
            inner[ival, j] = d_prev[ival] * np.exp(np.clip(mod.predict(X[ival]), *LOG_GROWTH_CLIP))
    w = solve_convex_simplex(inner, d_true)
    models = make_growth_models(kind)
    for mod in models:
        mod.fit(X, y)
    return {"w": w, "inner": inner, "models": models}


def predict_growth_stack(st, X, d_prev):
    Hm = np.column_stack([d_prev * np.exp(np.clip(m.predict(X), *LOG_GROWTH_CLIP)) for m in st["models"]])
    return Hm @ st["w"], Hm


def fit_qa_stack(X, z, S_curr, d_true, grp):
    inner = np.zeros((len(z), 6))
    for itr, ival in GroupKFold(n_splits=4).split(X, z, grp):
        for j, mod in enumerate(make_qa_models()):
            mod.fit(X[itr], z[itr])
            inner[ival, j] = S_curr[ival] * np.exp(np.clip(mod.predict(X[ival]), *LOG_FILL_CLIP))
    w = solve_convex_simplex(inner, d_true)
    models = make_qa_models()
    for mod in models:
        mod.fit(X, z)
    return {"w": w, "inner": inner, "models": models}


def predict_qa_stack(st, X, S_curr):
    Hm = np.column_stack([S_curr * np.exp(np.clip(m.predict(X), *LOG_FILL_CLIP)) for m in st["models"]])
    return Hm @ st["w"], Hm


def fit_empirical_debias_and_tuition(d_true, S_curr, tiers, T, C, intl):
    """Out-of-fold empirical tier fill ratios and direct high-tuition decay kappa (T > 50M, C < 24, non-intl)."""
    tier_mean_fill = pd.Series(np.clip(d_true / S_curr, 0.25, 1.30)).groupby(tiers).mean().to_dict()
    m = (T > TUITION_THRESH_VND) & (C < 24.0) & (intl < 0.5) & (S_curr > 0)
    if m.sum() < 8:
        return tier_mean_fill, 0.0, int(m.sum())
    x = np.log(T[m] / TUITION_THRESH_VND)
    ylog = np.log(np.clip(d_true[m] / S_curr[m], 0.10, 1.30))
    kappa = float(max(0.0, -np.sum(x * ylog) / np.sum(x ** 2)))
    return tier_mean_fill, kappa, int(m.sum())


def apply_empirical_rule(d_ml, S_curr, phi_prev, tiers, tier_mean_fill, T, C, intl, kappa,
                         debias=True, tuition_decay=False):
    d = d_ml.copy()
    if debias:
        t_fill = np.array([tier_mean_fill.get(t, 0.90) for t in tiers])
        anchor = S_curr * np.minimum(phi_prev, t_fill)
        d = 0.60 * d + 0.40 * anchor
    if tuition_decay and kappa > 0:
        m = (T > TUITION_THRESH_VND) & (C < 24.0) & (intl < 0.5)
        excess = np.maximum(0.0, np.log(np.maximum(T, 1.0) / TUITION_THRESH_VND))
        d = np.where(m, d * np.exp(-kappa * excess), d)
    return np.maximum(d, 0.0)


def fit_predict_tobit(Xtr, ztr, Xte, Ste, c_thresh=0.0):
    """Upper-censored Tobit MLE at z = c_thresh (default 0.0; statutory tolerance ln(1.03)=0.02956)
    with small L2 regularization (lambda=1.0).
    Returns:
      - exact headcount conditional expectation E[S * exp(min(Z*, c)) | x]
        = S * [exp(c)*Phi((mu-c)/sig) + exp(mu + 0.5*sig^2) * Phi((c - mu - sig^2)/sig)]
      - censored median S * exp(min(mu, c)).
    """
    scaler = StandardScaler().fit(Xtr)
    Xs_tr = np.column_stack([np.ones(len(Xtr)), scaler.transform(Xtr)])
    Xs_te = np.column_stack([np.ones(len(Xte)), scaler.transform(Xte)])
    z_c = np.minimum(ztr, c_thresh)
    unc = ztr < c_thresh
    cen = ~unc
    b0 = np.linalg.lstsq(Xs_tr, z_c, rcond=None)[0]
    s0 = max(0.1, float(np.std(z_c - Xs_tr @ b0)))
    theta0 = np.append(b0, np.log(s0))

    def nll(theta):
        b, log_s = theta[:-1], theta[-1]
        sig = np.exp(np.clip(log_s, -4.0, 2.0))
        mu = Xs_tr @ b
        ll_u = np.sum(-0.5 * ((z_c[unc] - mu[unc]) / sig) ** 2 - np.log(sig))
        ll_c = np.sum(stats.norm.logcdf(np.clip((mu[cen] - c_thresh) / sig, -12.0, 12.0)))
        return -(ll_u + ll_c) + 0.5 * np.sum(b[1:] ** 2)

    res = minimize(nll, theta0, method="BFGS", options={"maxiter": 200})
    b_hat = res.x[:-1]
    sig_hat = np.exp(np.clip(res.x[-1], -4.0, 2.0))
    mu_te = Xs_te @ b_hat
    p_cen = np.exp(c_thresh) * stats.norm.cdf((mu_te - c_thresh) / sig_hat)
    e_unc = np.exp(np.clip(mu_te + 0.5 * sig_hat ** 2, -5.0, 2.0)) * stats.norm.cdf((c_thresh - mu_te - sig_hat ** 2) / sig_hat)
    exact_ev = Ste * np.clip(p_cen + e_unc, np.exp(-1.50), np.exp(c_thresh))
    med_pred = Ste * np.exp(np.clip(np.minimum(mu_te, c_thresh), -1.50, c_thresh))
    return exact_ev, med_pred


def fit_predict_cragg(Xtr, ytr, Str, ztr, Xte, Ste):
    """Cragg-style regularized lognormal two-part hurdle:
       Logistic Pr(D >= S | x) + Ridge E[ln(D/S) | D < S, x] with Duan (1983) nonparametric smearing.
    """
    bind = (ytr >= Str).astype(int)
    p1 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500)).fit(Xtr, bind)
    prob = p1.predict_proba(Xte)[:, 1]
    under = ytr < Str
    p2 = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xtr[under], ztr[under])
    res_u = np.clip(ztr[under] - p2.predict(Xtr[under]), -1.50, 1.50)
    smear = float(np.clip(np.mean(np.exp(res_u)), 0.85, 1.35))
    z_u = np.clip(p2.predict(Xte), -1.50, 0.0)
    ev = prob * Ste + (1.0 - prob) * Ste * np.minimum(1.0, smear * np.exp(z_u))
    hard = np.where(prob > 0.5, Ste, Ste * np.exp(z_u))
    return ev, hard


def fit_predict_hlm(Xtr, ztr, grp_tr, Xte, Ste, grp_te=None):
    """Canonical Hierarchical Linear Model (REML random-intercept mixed model by university) on Z_{i,t}.
    Drops exact/near-collinear columns via SVD/QR rank filtering and fits via Powell->BFGS so REML
    converges cleanly to the true interior variance optimum rather than a collinear L-BFGS boundary.
    If grp_te is supplied, adds empirical-Bayes random-intercept BLUPs (u_hat_g) for returning universities."""
    scaler = StandardScaler().fit(Xtr)
    Xs_tr = scaler.transform(Xtr)
    Xs_te = scaler.transform(Xte)
    keep = np.where(np.std(Xs_tr, axis=0) > 1e-6)[0]
    # Remove any linear combination collinear with the intercept (e.g., exhaustive charter dummies I_pub + I_priv + I_intl = 1)
    selected = []
    basis = np.ones((len(Xtr), 1), dtype=float)
    for j in keep:
        col = Xs_tr[:, j:j+1]
        coef, *_ = np.linalg.lstsq(basis, col, rcond=None)
        resid = col - basis @ coef
        if np.linalg.norm(resid) / max(np.linalg.norm(col), 1e-9) > 1e-4:
            selected.append(j)
            basis = np.hstack([basis, col])
    exog_tr = np.column_stack([np.ones(len(Xtr)), Xs_tr[:, selected]])
    exog_te = np.column_stack([np.ones(len(Xte)), Xs_te[:, selected]])
    icc = float("nan")
    try:
        md = sm_mixed.MixedLM(endog=np.minimum(ztr, 0.0), exog=exog_tr, groups=grp_tr)
        mdf = md.fit(reml=True, method=["powell", "bfgs"], maxiter=200, disp=False)
        fe = np.asarray(mdf.fe_params, dtype=float)
        var_u = float(np.asarray(mdf.cov_re).ravel()[0])
        var_e = float(mdf.scale)
        icc = var_u / max(var_u + var_e, 1e-9)
        z_hat = exog_te @ fe
        if grp_te is not None:
            re_map = {k: float(np.asarray(v).ravel()[0]) for k, v in mdf.random_effects.items()}
            z_hat = z_hat + np.array([re_map.get(g, 0.0) for g in grp_te], dtype=float)
    except Exception:
        reg = Ridge(alpha=10.0).fit(Xs_tr[:, selected], np.minimum(ztr, 0.0))
        z_hat = reg.predict(Xs_te[:, selected])
    return Ste * np.exp(np.clip(np.minimum(z_hat, 0.0), -1.50, 0.0)), icc


def fit_predict_clad_l1(Xtr, ztr, Xte, Ste, c_thresh=0.0):
    """Censored L1 (median quantile) regression on Z_{i,t} <= c_thresh."""
    scaler = StandardScaler().fit(Xtr)
    Xs_tr = scaler.transform(Xtr)
    Xs_te = scaler.transform(Xte)
    qr = QuantileRegressor(quantile=0.5, alpha=0.005, solver="highs").fit(Xs_tr, np.minimum(ztr, c_thresh))
    z_hat = np.clip(np.minimum(qr.predict(Xs_te), c_thresh), -1.50, c_thresh)
    return Ste * np.exp(z_hat)


def fit_predict_powell_clad(Xtr, ztr, Xte, Ste, c_thresh=0.0, max_iter=15):
    """Iterative Powell (1984) / Buchinsky (1994) CLAD trimming observations with latent pred >= c_thresh."""
    scaler = StandardScaler().fit(Xtr)
    Xs_tr = scaler.transform(Xtr)
    Xs_te = scaler.transform(Xte)
    z_c = np.minimum(ztr, c_thresh)
    active = np.ones(len(z_c), dtype=bool)
    qr = None
    for _ in range(max_iter):
        qr = QuantileRegressor(quantile=0.5, alpha=0.005, solver="highs").fit(Xs_tr[active], z_c[active])
        new_active = qr.predict(Xs_tr) < c_thresh - 1e-6
        if new_active.sum() < max(50, Xtr.shape[1] * 3) or np.array_equal(new_active, active):
            break
        active = new_active
    z_hat = np.clip(np.minimum(qr.predict(Xs_te), c_thresh), -1.50, c_thresh)
    return Ste * np.exp(z_hat)


def asym_loss_arr(y, p, w_overpred=1.0, w_underpred=1.0):
    over = np.maximum(p - y, 0.0)
    under = np.maximum(y - p, 0.0)
    return (w_overpred * over + w_underpred * under) / (0.5 * (w_overpred + w_underpred))


def cluster_dm_loss(loss_bench, loss_model, groups):
    d = loss_bench - loss_model
    if np.allclose(d, 0.0):
        return float("nan"), float("nan")
    N_n = float(len(d))
    dbar = float(np.mean(d))
    gs = pd.Series(d - dbar).groupby(groups).sum().values
    G = len(gs)
    if G < 2:
        return float("nan"), float("nan")
    var = (G / (G - 1)) * np.sum(gs ** 2) / (N_n ** 2)
    if var <= 0:
        return float("nan"), float("nan")
    t = dbar / np.sqrt(var)
    return float(t), float(2.0 * (1.0 - stats.t.cdf(abs(t), G - 1)))


def model_confidence_set(loss_dict: dict[str, np.ndarray], groups: np.ndarray, alpha: float = 0.10, B: int = 1000, seed: int = SEED):
    """Hansen, Lunde, & Nason (2011) Model Confidence Set via university-cluster bootstrap (range statistic T_R)."""
    names = list(loss_dict.keys())
    L = np.column_stack([loss_dict[nm] for nm in names])
    # Aggregate losses to university cluster sums/weights so bootstrap preserves university dependence cleanly
    ug, inv = np.unique(groups, return_inverse=True)
    G = len(ug)
    n = len(groups)
    # Cluster-level average loss contribution (G x M)
    C_loss = np.zeros((G, len(names)), dtype=float)
    for g in range(G):
        C_loss[g] = L[inv == g].sum(axis=0)
    C_cnt = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, G, size=(B, G))
    # Bootstrapped sample means (B x M)
    boot_means = np.empty((B, len(names)), dtype=float)
    for b in range(B):
        idx = boot_idx[b]
        boot_means[b] = C_loss[idx].sum(axis=0) / C_cnt[idx].sum()
    obs_means = L.mean(axis=0)
    active = list(range(len(names)))
    mcs_pvals = {}
    p_running = 0.0
    while len(active) > 1:
        k = len(active)
        sub_obs = obs_means[active]
        sub_boot = boot_means[:, active]
        # Pairwise loss differentials d_ij = L_i - L_j
        d_obs = sub_obs[:, None] - sub_obs[None, :]
        d_boot = sub_boot[:, :, None] - sub_boot[:, None, :]
        d_var = np.var(d_boot, axis=0, ddof=1)
        d_se = np.sqrt(np.maximum(d_var, 1e-12))
        t_obs = d_obs / d_se
        np.fill_diagonal(t_obs, 0.0)
        T_R_obs = float(np.max(np.abs(t_obs)))
        t_boot = np.abs(d_boot - d_obs[None, :, :]) / d_se[None, :, :]
        for i in range(k):
            t_boot[:, i, i] = 0.0
        T_R_boot = np.max(t_boot, axis=(1, 2))
        pval = float(np.mean(T_R_boot >= T_R_obs))
        p_running = max(p_running, pval)
        # Elimination rule: model with largest max_j t_ij (worst performer)
        worst_pos = int(np.argmax(np.max(t_obs, axis=1)))
        worst_idx = active.pop(worst_pos)
        mcs_pvals[names[worst_idx]] = round(p_running, 4)
    mcs_pvals[names[active[0]]] = 1.0
    in_mcs = [nm for nm in names if mcs_pvals[nm] >= alpha]
    return {"alpha": alpha, "in_mcs": in_mcs, "mcs_pvals": mcs_pvals}


def make_matched_models(n_feat: int, loss_family: str):
    """Matched learner suites for controlled 2x2 factorial target-vs-feature-vs-loss ablation (no target-specific monotonicity)."""
    if loss_family == "l1_huber":
        return [
            lgb.LGBMRegressor(objective="regression_l1", n_estimators=260, learning_rate=0.03, max_depth=4,
                              num_leaves=15, subsample=0.8, colsample_bytree=0.8, min_child_samples=25,
                              random_state=SEED, verbosity=-1, n_jobs=N_JOBS_BOOST),
            lgb.LGBMRegressor(objective="huber", alpha=0.10, n_estimators=260, learning_rate=0.03, max_depth=4,
                              num_leaves=15, subsample=0.8, colsample_bytree=0.8, min_child_samples=25,
                              random_state=SEED, verbosity=-1, n_jobs=N_JOBS_BOOST),
            xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=260, learning_rate=0.03, max_depth=4,
                             subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                             random_state=SEED, verbosity=0, n_jobs=N_JOBS_BOOST),
            xgb.XGBRegressor(objective="reg:pseudohubererror", huber_slope=0.10, n_estimators=260, learning_rate=0.03,
                             max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                             random_state=SEED, verbosity=0, n_jobs=N_JOBS_BOOST),
            RandomForestRegressor(n_estimators=180, max_depth=9, min_samples_leaf=12, max_features=0.70,
                                  random_state=SEED, n_jobs=N_JOBS_RF),
            make_pipeline(StandardScaler(), HuberRegressor(max_iter=500, alpha=1.0)),
        ]
    return [
        lgb.LGBMRegressor(objective="huber", alpha=0.14, n_estimators=260, learning_rate=0.03, max_depth=5,
                          num_leaves=23, subsample=0.8, colsample_bytree=0.8, min_child_samples=18,
                          random_state=SEED, verbosity=-1, n_jobs=N_JOBS_BOOST),
        xgb.XGBRegressor(objective="reg:pseudohubererror", huber_slope=0.14, n_estimators=260, learning_rate=0.03,
                         max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=15,
                         random_state=SEED, verbosity=0, n_jobs=N_JOBS_BOOST),
        RandomForestRegressor(n_estimators=180, max_depth=9, min_samples_leaf=10, max_features=0.70,
                              random_state=SEED, n_jobs=N_JOBS_RF),
        ExtraTreesRegressor(n_estimators=180, max_depth=10, min_samples_leaf=10, max_features=0.75,
                            random_state=SEED, n_jobs=N_JOBS_RF),
        make_pipeline(StandardScaler(), HuberRegressor(max_iter=500, alpha=1.0)),
    ]


def fit_generic_stack(X, target, anchor, d_true, grp, clip_bounds, loss_family):
    mods0 = make_matched_models(X.shape[1], loss_family)
    inner = np.zeros((len(target), len(mods0)))
    for itr, ival in GroupKFold(n_splits=4).split(X, target, grp):
        for j, mod in enumerate(make_matched_models(X.shape[1], loss_family)):
            mod.fit(X[itr], target[itr])
            inner[ival, j] = anchor[ival] * np.exp(np.clip(mod.predict(X[ival]), *clip_bounds))
    w = solve_convex_simplex(inner, d_true)
    models = make_matched_models(X.shape[1], loss_family)
    for mod in models:
        mod.fit(X, target)
    return {"w": w, "inner": inner, "models": models, "clip": clip_bounds}


def predict_generic_stack(st, X, anchor):
    Hm = np.column_stack([anchor * np.exp(np.clip(m.predict(X), *st["clip"])) for m in st["models"]])
    return Hm @ st["w"], Hm


def bh_fdr(pvals):
    """Benjamini-Hochberg FDR-adjusted q-values preserving NaN positions."""
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranks = np.arange(1, m + 1)
    adj = pv[order] * m / ranks
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m)
    out[order] = adj
    q[ok] = out
    return q


def fit_hurdle_and_jump(Xtr, dtr, Str, ln_jump_tr, grp_tr, qa_inner, near_thresh=None):
    """Fit exact-fill (or near-fill D >= near_thresh*S) LightGBM classifier and tune tau, tau_s, theta on inner folds."""
    ex = (dtr >= near_thresh * Str).astype(int) if near_thresh is not None else (dtr == Str).astype(int)
    p_in = np.zeros(len(ex))
    for itr, ival in GroupKFold(n_splits=4).split(Xtr, ex, grp_tr):
        p_in[ival] = make_clf().fit(Xtr[itr], ex[itr]).predict_proba(Xtr[ival])[:, 1]
    taus_hard = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
    taus_soft = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.85, 1.00]
    thetas = [0.20, 0.35, 0.50, 0.70, 1.00, 1.30]
    tau_h = min(taus_hard, key=lambda t: np.mean(np.abs(dtr - np.where(p_in > t, Str, qa_inner))))
    tau_s = min(taus_soft, key=lambda ts: np.mean(np.abs(
        dtr - (np.clip(p_in / ts, 0.0, 1.0) * Str + (1.0 - np.clip(p_in / ts, 0.0, 1.0)) * qa_inner)
    )))
    theta = min(thetas, key=lambda th: np.mean(np.abs(dtr - np.where(ln_jump_tr > th, qa_inner, Str))))
    clf = make_clf().fit(Xtr, ex)
    auc_in = float(roc_auc_score(ex, p_in)) if 0 < ex.mean() < 1 else float("nan")
    return {"clf": clf, "tau_hard": tau_h, "tau_soft": tau_s, "theta_jump": theta,
            "p_inner": p_in, "auc_inner": auc_in}


def predict_hurdle_and_jump(hm, X, S_curr, ln_jump, qa_pred):
    p = hm["clf"].predict_proba(X)[:, 1]
    alpha = np.clip(p / hm["tau_soft"], 0.0, 1.0)
    return {
        "Jump-QA": np.where(ln_jump > hm["theta_jump"], qa_pred, S_curr),
        "H-Hard": np.where(p > hm["tau_hard"], S_curr, qa_pred),
        "H-Soft": alpha * S_curr + (1.0 - alpha) * qa_pred,
    }, p


def scale_feats(d_pred, d_prev, S_curr, phi_prev, spread):
    return np.column_stack([
        np.log1p(np.maximum(d_pred, 0.0)),
        np.log1p(np.maximum(d_prev, 0.0)),
        np.log1p(np.maximum(S_curr, 0.0)),
        np.abs(phi_prev - 1.0),
        np.log1p(np.maximum(spread, 0.0)),
    ])


def weighted_quantile(values, weights, q):
    """Upper weighted quantile: smallest v such that sum_{i: v_i <= v} w_i >= q."""
    order = np.argsort(values)
    v_sorted = np.asarray(values)[order]
    w_sorted = np.asarray(weights)[order]
    cdf = np.cumsum(w_sorted)
    idx = int(np.searchsorted(cdf, q, side="left"))
    return float(v_sorted[min(idx, len(v_sorted) - 1)])


def fit_single_split_conformal(d_fit, y_fit, Z_fit, d_cal, y_cal, Z_cal, grp_cal, alpha=0.10):
    """Single-split conformal calibration (NO double-splitting):
       - Scale model fitted on (d_fit, y_fit, Z_fit): Ridge on ln(|y - d| + 1), floor = 1.0 student.
       - Program-level quantile calibrated on (d_cal, y_cal, Z_cal) with level ceil((n+1)(1-alpha))/n.
       - University-cluster-valid hierarchical quantile (Dunn, Wasserman, & Ramdas 2023):
         inverse-cluster-size weights w_i = 1 / (G_cal * n_{u(i)}) with level ceil((G_cal+1)(1-alpha))/G_cal.
    """
    sm = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(
        Z_fit, np.log(np.abs(y_fit - d_fit) + 1.0)
    )
    sig_cal = np.maximum(CONFORMAL_SIGMA_FLOOR, np.exp(sm.predict(Z_cal)))
    r_abs = np.abs(y_cal - d_cal)
    r_loc = r_abs / sig_cal
    n = len(r_loc)
    lvl_prog = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    q_loc_prog = float(np.quantile(r_loc, lvl_prog))
    q_const_prog = float(np.quantile(r_abs, lvl_prog))

    # Hierarchical / cluster-weighted quantile across G_cal universities
    u_counts = pd.Series(grp_cal).value_counts().to_dict()
    G_cal = len(u_counts)
    w_uni = np.array([1.0 / (G_cal * u_counts[g]) for g in grp_cal], dtype=float)
    w_uni /= w_uni.sum()
    lvl_clust = min(1.0, np.ceil((G_cal + 1) * (1.0 - alpha)) / G_cal)
    q_loc_clust = weighted_quantile(r_loc, w_uni, lvl_clust)
    return {
        "sm": sm,
        "q_loc_prog": q_loc_prog,
        "q_loc_clust": q_loc_clust,
        "q_const_prog": q_const_prog,
        "n_cal": int(n),
        "G_cal": int(G_cal),
    }


def apply_conformal(cf, d, Z):
    sig = np.maximum(CONFORMAL_SIGMA_FLOOR, np.exp(cf["sm"].predict(Z)))
    return {
        "prog_lo": np.maximum(0.0, d - cf["q_loc_prog"] * sig),
        "prog_hi": d + cf["q_loc_prog"] * sig,
        "clust_lo": np.maximum(0.0, d - cf["q_loc_clust"] * sig),
        "clust_hi": d + cf["q_loc_clust"] * sig,
        "const_lo": np.maximum(0.0, d - cf["q_const_prog"]),
        "const_hi": d + cf["q_const_prog"],
    }


def coverage_report(y, lo, hi, size_ref):
    cov = (y >= lo) & (y <= hi)
    q = pd.qcut(pd.Series(size_ref).rank(method="first"), 5, labels=False)
    return {
        "coverage": round(float(cov.mean() * 100), 1),
        "mean_width": round(float(np.mean(hi - lo)), 1),
        "coverage_by_size_quintile": [round(float(x) * 100, 1) for x in pd.Series(cov).groupby(q.values).mean().values],
    }


def metrics(y, p, weights=None):
    e = y - p
    if weights is None:
        return {
            "MAE": float(np.mean(np.abs(e))),
            "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MedAE": float(np.median(np.abs(e))),
            "R2": float(1.0 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
        }
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    ybar = float(np.sum(w * y))
    return {
        "MAE": float(np.sum(w * np.abs(e))),
        "RMSE": float(np.sqrt(np.sum(w * (e ** 2)))),
        "MedAE": weighted_quantile(np.abs(e), w, 0.5),
        "R2": float(1.0 - np.sum(w * (e ** 2)) / np.sum(w * ((y - ybar) ** 2))),
    }


def cluster_boot_mae(abs_err, groups, B=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = np.empty(B)
    for b in range(B):
        vals[b] = abs_err[np.concatenate([idx[g] for g in rng.choice(ug, size=len(ug), replace=True)])].mean()
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cluster_dm(y, p_bench, p_model, groups, squared=False, weights=None):
    d = ((y - p_bench) ** 2 - (y - p_model) ** 2) if squared else (np.abs(y - p_bench) - np.abs(y - p_model))
    if np.allclose(d, 0.0):
        return float("nan"), float("nan")
    if weights is None:
        w = np.ones(len(d), dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w))
    dbar = float(np.sum(w * d) / w_sum)
    gs = pd.Series(w * (d - dbar)).groupby(groups).sum().values
    G = len(gs)
    if G < 2:
        return float("nan"), float("nan")
    var = (G / (G - 1)) * np.sum(gs ** 2) / (w_sum ** 2)
    if var <= 0:
        return float("nan"), float("nan")
    t = dbar / np.sqrt(var)
    return float(t), float(2.0 * (1.0 - stats.t.cdf(abs(t), G - 1)))


def wild_cluster_dm(y, p_bench, p_model, groups, squared=False, B=2000, weights_type="rademacher", seed=SEED):
    """Restricted studentized wild cluster bootstrap for cluster-level DM test H0: E[d] = 0."""
    d = ((y - p_bench) ** 2 - (y - p_model) ** 2) if squared else (np.abs(y - p_bench) - np.abs(y - p_model))
    if np.allclose(d, 0.0):
        return float("nan"), float("nan")
    N_n = float(len(d))
    dbar = float(np.mean(d))
    s_grp = pd.Series(groups)
    e_g = pd.Series(d - dbar).groupby(s_grp).sum().values.astype(float)
    n_g = pd.Series(np.ones(len(d))).groupby(s_grp).sum().values.astype(float)
    G = len(e_g)
    if G < 2:
        return float("nan"), float("nan")
    var_obs = (G / (G - 1)) * np.sum(e_g ** 2) / (N_n ** 2)
    if var_obs <= 0:
        return float("nan"), float("nan")
    t_obs = dbar / np.sqrt(var_obs)
    rng = np.random.default_rng(seed)
    if weights_type == "webb":
        w6 = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
        V = rng.choice(w6, size=(B, G))
    elif weights_type == "rademacher_exact" and G <= 11:
        V = np.array(list(product([-1.0, 1.0], repeat=G)), dtype=float)
    else:
        V = rng.choice(np.array([-1.0, 1.0]), size=(B, G))
    D_star = V * e_g[None, :]
    dbar_star = D_star.sum(axis=1) / N_n
    e_star = D_star - dbar_star[:, None] * n_g[None, :]
    var_star = (G / (G - 1)) * np.sum(e_star ** 2, axis=1) / (N_n ** 2)
    t_star = np.where(var_star > 1e-18, dbar_star / np.sqrt(np.maximum(var_star, 1e-18)), 0.0)
    if weights_type == "rademacher_exact" and G <= 11:
        pval = float(np.mean(np.abs(t_star) >= abs(t_obs) - 1e-12))
    else:
        pval = float((1.0 + np.sum(np.abs(t_star) >= abs(t_obs) - 1e-12)) / (len(t_star) + 1.0))
    return float(t_obs), pval


def build_benchmark_df(rows, y, groups, ref_pred, weights=None):
    recs = []
    for name, p in rows:
        m = metrics(y, p, weights=weights)
        lo, hi = cluster_boot_mae(np.abs(y - p), groups) if weights is None else (float("nan"), float("nan"))
        t_ae, p_ae = cluster_dm(y, ref_pred, p, groups, squared=False, weights=weights)
        t_se, p_se = cluster_dm(y, ref_pred, p, groups, squared=True, weights=weights)
        recs.append({
            "Model": name, **m, "MAE_CI_low": lo, "MAE_CI_high": hi,
            "DM_t_abs": t_ae, "DM_p_abs": p_ae, "DM_t_sq": t_se, "DM_p_sq": p_se,
        })
    df_out = pd.DataFrame(recs)
    df_out["DM_q_abs"] = bh_fdr(df_out["DM_p_abs"].values)
    df_out["DM_q_sq"] = bh_fdr(df_out["DM_p_sq"].values)
    return df_out


# =============================================================================
# 3. Load Panel, Link Years, Exact-Fill Forensics & 2025 Attrition Audit
# =============================================================================
log("2. Loading audited 2022-2026 panel and linking trajectories ...")
df_panel = pd.read_excel(PANEL_XLSX, sheet_name="Data")
df_enr = pd.read_csv(ENR_CSV, low_memory=False)
for c in ["Commence 2022", "Commence 2023", "Commence 2024", "Enrolment 2022", "Enrolment 2023", "Enrolment 2024",
          "Enriched_Tuition_VND", "Estimated_Cutoff_Score_30"]:
    if c in df_enr.columns:
        df_enr[c] = pd.to_numeric(df_enr[c], errors="coerce")
df_enr["U"] = df_enr["University Code"].map(clean_str_code)
df_enr["M7"] = df_enr["MOET Program Code"].map(m7_code)
df_enr["region"] = df_enr["Geographic Region"].fillna("National / Other").astype(str)

H_unclean = df_enr[(df_enr["Commence 2022"] > 0) & (df_enr["Commence 2023"] > 0) & (df_enr["Commence 2024"] > 0)].copy()
S_unclean = H_unclean["Enrolment 2024"].fillna(H_unclean["Enrolment 2023"]).fillna(H_unclean["Commence 2023"]).values
m_unclean_quota = metrics(H_unclean["Commence 2024"].values, S_unclean)

UNI_REGION = df_enr.groupby("U")["region"].agg(lambda s: s.mode().iat[0] if len(s.mode()) > 0 else "National / Other").to_dict()
CUT_UM = df_enr.groupby(["U", "M7"])["Estimated_Cutoff_Score_30"].agg(lambda s: s.mode().iat[0] if s.notna().any() else np.nan).to_dict()
CUT_U = df_enr.groupby("U")["Estimated_Cutoff_Score_30"].median().to_dict()
TUI_UM = df_enr.groupby(["U", "M7"])["Enriched_Tuition_VND"].median().to_dict()
TUI_U = df_enr.groupby("U")["Enriched_Tuition_VND"].median().to_dict()


def parse_tuition(val, u, m7):
    if pd.notna(val):
        try:
            v_num = float(str(val).replace(",", "").strip())
            if v_num > 0:
                if v_num < 200:
                    return float(np.clip(v_num * 1e6, 5e6, 900e6))
                if v_num < 200000:
                    return float(np.clip(v_num * 1e3, 5e6, 900e6))
                return float(np.clip(v_num, 5e6, 900e6))
        except Exception:
            pass
    for fallback in (TUI_UM.get((u, m7), np.nan), TUI_U.get(u, np.nan)):
        if pd.notna(fallback) and fallback > 0:
            return float(np.clip(fallback, 5e6, 900e6))
    return 25e6


df_panel["U"] = df_panel["Uni code"].map(clean_str_code)
df_panel["M_exact"] = df_panel["Code"].map(clean_str_code)
df_panel["M7"] = df_panel["Code"].map(m7_code)
df_panel["P_norm"] = df_panel["Program"].map(norm_str)
df_panel["PT_cat"] = df_panel["Program type"].map(norm_pt)
df_panel["Q_num"] = pd.to_numeric(df_panel["Quota"], errors="coerce")
df_panel["C_num"] = pd.to_numeric(df_panel["Commence"], errors="coerce")
df_panel["region"] = [map_city_to_region(u, c, UNI_REGION) for u, c in zip(df_panel["U"], df_panel["City"])]
df_panel["T"] = [parse_tuition(t, u, m7) for t, u, m7 in zip(df_panel["HỌC PHÍ/ NĂM"], df_panel["U"], df_panel["M7"])]
df_panel["C_cut"] = pd.Series([CUT_UM.get((u, m7), CUT_U.get(u, 21.0)) for u, m7 in zip(df_panel["U"], df_panel["M7"])]).fillna(21.0).values
ch_all = [charter_and_tier(un, ut) for un, ut in zip(df_panel["Uni name"], df_panel["Uni type"])]
df_panel["intl"], df_panel["priv"], df_panel["pub"], df_panel["top"], df_panel["tier"] = zip(*ch_all)

df22 = df_panel[df_panel["Year"] == 2022].copy().reset_index(drop=True)
df23 = df_panel[df_panel["Year"] == 2023].copy().reset_index(drop=True)
df24 = df_panel[df_panel["Year"] == 2024].copy().reset_index(drop=True)
df25 = df_panel[df_panel["Year"] == 2025].copy().reset_index(drop=True)
df26 = df_panel[df_panel["Year"] == 2026].copy().reset_index(drop=True)

_, c22_23, _, mt23 = link_years(df23, df22)
df23["C_22"] = c22_23
q23_24, c23_24, p23_24, mt24 = link_years(df24, df23)
_, c22_direct_24, _, _ = link_years(df24, df22)
df24["Q_23"], df24["C_23"], df24["match_type"] = q23_24, c23_24, mt24
c22_via_23 = np.where(p23_24 >= 0, df23["C_22"].values[np.maximum(p23_24, 0)], np.nan)
df24["C_22"] = np.where(pd.notna(c22_via_23), c22_via_23, c22_direct_24)

q24_25, c24_25, p24_25, mt25 = link_years(df25, df24)
_, c23_direct_25, _, _ = link_years(df25, df23)
df25["Q_24"], df25["C_24"], df25["match_type"] = q24_25, c24_25, mt25
c23_via_24 = np.where(p24_25 >= 0, df24["C_23"].values[np.maximum(p24_25, 0)], np.nan)
df25["C_23"] = np.where(pd.notna(c23_via_24), c23_via_24, c23_direct_25)

q25_26, c25_26, p25_26, mt26 = link_years(df26, df25)
q24_26, c24_26, _, _ = link_years(df26, df24)
df26["Q_25"], df26["C_25"], df26["Q_24_fb"], df26["C_24_fb"], df26["match_type"] = q25_26, c25_26, q24_26, c24_26, mt26
c24_via_25 = np.where(p25_26 >= 0, df25["C_24"].values[np.maximum(p25_26, 0)], np.nan)
df26["C_24"] = np.where(pd.notna(c24_via_25), c24_via_25, c24_26)

# Panel summary & exact-fill vs near-fill forensics
panel_stats = {"total_rows": int(len(df_panel)), "total_universities": int(df_panel["U"].nunique()), "years": {}}
for yr, sub in [(2022, df22), (2023, df23), (2024, df24), (2025, df25), (2026, df26)]:
    q, c = sub["Q_num"], sub["C_num"]
    both = q.notna() & c.notna() & (q > 0) & (c > 0)
    u_ex = sub[both].groupby("U").apply(lambda g: (len(g) >= 3) and bool((g["C_num"] == g["Q_num"]).all())) if both.any() else pd.Series(dtype=bool)
    all_ex_unis = set(u_ex[u_ex].index) if len(u_ex) else set()
    mixed_mask = both & (~sub["U"].isin(all_ex_unis))
    panel_stats["years"][str(yr)] = {
        "rows": int(len(sub)), "unis": int(sub["U"].nunique()),
        "quota_observed": int((q.notna() & (q > 0)).sum()),
        "quota_sum": float(q.fillna(0).sum()),
        "commence_gt0": int((c.fillna(0) > 0).sum()),
        "commence_sum": float(c.fillna(0).sum()),
        "both_observed": int(both.sum()),
        "seat_weighted_fill_pct": round(float(c[both].sum() / q[both].sum() * 100), 1) if both.any() else 0.0,
        "tuition_direct_pct": round(float(sub["HỌC PHÍ/ NĂM"].notna().mean() * 100), 1) if "HỌC PHÍ/ NĂM" in sub else 0.0,
        "strict_exact_pct": round(float((c[both] == q[both]).mean() * 100), 2) if both.any() else 0.0,
        "near_fill_pct": round(float(is_near_fill(c[both], q[both]).mean() * 100), 2) if both.any() else 0.0,
        "all_exact_unis_n3": int(len(all_ex_unis)),
        "all_exact_rows": int((both & sub["U"].isin(all_ex_unis)).sum()),
        "mixed_unis_exact_pct": round(float((c[mixed_mask] == q[mixed_mask]).mean() * 100), 2) if mixed_mask.any() else 0.0,
    }

# Primary 2024 census H (N=5,385)
H = df24[(df24["C_num"] > 0) & (df24["C_23"] > 0) & (df24["Q_num"] > 0)].copy().reset_index(drop=True)
H["S_prev"] = H["Q_23"].where(H["Q_23"] > 0, H["C_23"]).clip(lower=1.0)
H["S_curr"] = H["Q_num"].clip(lower=1.0)
H["has_S_prev"] = (H["Q_23"].fillna(0) > 0).values
lab24 = [resolve_moet_cluster(m, p, "23_24") for m, p in zip(H["M7"], H["Program"])]
lab23 = [resolve_moet_cluster(m, p, "22_23") for m, p in zip(H["M7"], H["Program"])]
H["cluster"], H["g_job24"], H["tierM"] = zip(*lab24)
H["g_job23"] = [x[1] for x in lab23]
H["peer24"] = peer_growth(H, "S_curr", "S_prev")
H["rpeer24"] = peer_ratio(H, "S_curr", "C_23")
H["rpeer23"] = peer_ratio(H, "S_prev", "C_22")
H["lag_exact"] = ((H["C_23"] == H["Q_23"]) & H["has_S_prev"]).astype(float)
H["quota_same"] = ((H["S_curr"] == H["Q_23"]) & H["has_S_prev"]).astype(float)
H["uni_exact_rate_lag"] = H.groupby("U")["lag_exact"].transform("mean").values

N = len(H)
groups = H["U"].values
d_prev = H["C_23"].values.astype(float)
d_true = H["C_num"].values.astype(float)
S = H["S_curr"].values.astype(float)
S_prev = H["S_prev"].values.astype(float)
phi = np.clip(d_prev / S_prev, 0.25, 1.50)
phi_raw = np.clip(d_prev / S_prev, 0.10, 2.00)
y_grow = np.clip(np.log(d_true / d_prev), *LOG_GROWTH_CLIP)
z_fill = np.clip(np.log(d_true / S), *LOG_FILL_CLIP)
ln_jump24 = np.clip(np.log(S / np.maximum(d_prev, 1.0)), -1.50, 2.00)
exact24 = (d_true == S).astype(int)
near24 = is_near_fill(d_true, S).astype(int)
tiers24 = H["tier"].values
T24, C24, intl24 = H["T"].values, H["C_cut"].values, H["intl"].values

# Identify 100%-exact-fill universities in 2024 census (n >= 3) for sensitivity analysis
u24_ex_flags = H.groupby("U").apply(lambda g: (len(g) >= 3) and bool((g["C_num"] == g["S_curr"]).all()))
all_exact_unis_24 = set(u24_ex_flags[u24_ex_flags].index)
mixed_mask_24 = ~H["U"].isin(all_exact_unis_24).values

F24 = pd.DataFrame({
    "D_prev": H["C_23"], "D_prev2": H["C_22"].fillna(0.0), "S_prev": H["S_prev"], "S_curr": H["S_curr"],
    "T": H["T"], "C": H["C_cut"], "g_job": H["g_job23"], "tierM": H["tierM"],
    "top": H["top"], "pub": H["pub"], "priv": H["priv"], "intl": H["intl"],
    "peer": H["peer24"], "r_peer": H["rpeer24"],
    "lag_exact": H["lag_exact"], "quota_same": H["quota_same"], "uni_exact_rate_lag": H["uni_exact_rate_lag"],
})
X24_now = make_X(F24, "now")
X24_exa = make_X(F24, "exa")
X24_qa = make_X(F24, "qa")
d22_vals = H["C_22"].fillna(0.0).values
ghist24 = np.where(d22_vals > 0, np.clip((d_prev - d22_vals) / np.maximum(d22_vals, 1.0), -0.50, 0.75), 0.0)
X24_macro = np.column_stack([np.log1p(d_prev), ghist24, F24["g_job"].values])

log(f"Primary 2024 census: N={N:,}, {len(np.unique(groups))} unis; strict exact={exact24.mean()*100:.1f}%, near={near24.mean()*100:.1f}%; mixed-reporting N={int(mixed_mask_24.sum()):,} ({len(all_exact_unis_24)} 100%-exact unis)")

# =============================================================================
# 4. 2024 Census 5-Fold University-Grouped CV (All Four Model Families)
# =============================================================================
log("3. Running 5-fold university-grouped CV on 2024 census ...")
model_names_now = [
    "Published quota S_t", "0.95 x S_t", "Lagged fill x S_t", "Tier-median fill x S_t",
    "Monotone LightGBM (growth)", "Monotone XGBoost (growth)", "Random Forest (growth)",
    "Extra-Trees (growth)", "Huber regression (growth)",
    "G0: Growth stack", "G1: G0 + empirical tier de-bias", "G2: G1 + direct tuition decay",
    "G-19 (L1+Huber, matched feat/loss)", "QA-15 (Huber, matched feat/loss)",
    "HLM random-intercept (REML)", "Censored L1 quantile",
    "Tobit (median)", "Tobit (exact mean)", "Cragg two-part (EV, Duan)", "Cragg two-part (hard)",
    "QA-LightGBM (L1)", "QA-XGBoost (L1)", "QA-Stack", "QA-Stack (no e_bar)",
    "Jump-QA", "H-Hard", "H-Soft", "H-Soft (no e_bar)",
]
model_names_exa = [
    "Naive D_{t-1}", "1.05 x D_{t-1}", "Macro OLS (3-var)", "Linear-13 (Ridge)",
    "Monotone LightGBM (ex-ante)", "Monotone XGBoost (ex-ante)", "Random Forest (ex-ante)",
    "Extra-Trees (ex-ante)", "Huber regression (ex-ante)", "E0: Ex-ante stack",
]
oof = {k: np.zeros(N) for k in model_names_now + model_names_exa}
oof["Published quota S_t"] = S
oof["0.95 x S_t"] = 0.95 * S
oof["Lagged fill x S_t"] = phi_raw * S
oof["Naive D_{t-1}"] = d_prev
oof["1.05 x D_{t-1}"] = 1.05 * d_prev

oof_qa_spread = np.zeros(N)
oof_p_exact = np.zeros(N)
conf_hsoft_prog_lo, conf_hsoft_prog_hi = np.zeros(N), np.zeros(N)
conf_hsoft_clust_lo, conf_hsoft_clust_hi = np.zeros(N), np.zeros(N)
conf_hsoft_const_lo, conf_hsoft_const_hi = np.zeros(N), np.zeros(N)
hlm_iccs = []

# Index mask dropping `uni_exact_rate_lag` (col 18 of X_qa) for covariate-shift ablation
NO_EBAR_COLS = [i for i, n in enumerate(FEAT_QA) if n != "uni_exact_rate_lag"]

fold_records = []
gkf = GroupKFold(n_splits=5)
fold_splits = list(gkf.split(X24_now, y_grow, groups))

# Keep inner OOF residuals for clean single-split conformal calibration in each fold
for k, (tr, te) in enumerate(fold_splits):
    log(f"  Census fold {k+1}/5 (train={len(tr)}, test={len(te)}, test unis={len(np.unique(groups[te]))}) ...")
    # Simple tier-median fill baseline (strictly out-of-fold)
    tmed = pd.Series(d_true[tr] / S[tr]).groupby(tiers24[tr]).median().to_dict()
    oof["Tier-median fill x S_t"][te] = S[te] * np.array([tmed.get(t, 1.0) for t in tiers24[te]])

    # Family 2: Unanchored log-growth stack + empirical de-biasing + direct tuition decay
    tmf, kap, nkap = fit_empirical_debias_and_tuition(d_true[tr], S[tr], tiers24[tr], T24[tr], C24[tr], intl24[tr])
    st_g = fit_growth_stack("now", X24_now[tr], y_grow[tr], d_prev[tr], d_true[tr], groups[tr])
    g0_te, Hg_te = predict_growth_stack(st_g, X24_now[te], d_prev[te])
    for j, nm in enumerate(GROWTH_LEARNERS):
        oof[f"{nm} (growth)"][te] = Hg_te[:, j]
    oof["G0: Growth stack"][te] = g0_te
    oof["G1: G0 + empirical tier de-bias"][te] = apply_empirical_rule(
        g0_te, S[te], phi[te], tiers24[te], tmf, T24[te], C24[te], intl24[te], kap, debias=True, tuition_decay=False
    )
    oof["G2: G1 + direct tuition decay"][te] = apply_empirical_rule(
        g0_te, S[te], phi[te], tiers24[te], tmf, T24[te], C24[te], intl24[te], kap, debias=True, tuition_decay=True
    )

    # Controlled 2x2 factorial ablation cells (matched features & matched losses across Y vs Z)
    st_g19 = fit_generic_stack(X24_qa[tr], y_grow[tr], d_prev[tr], d_true[tr], groups[tr], LOG_GROWTH_CLIP, "l1_huber")
    oof["G-19 (L1+Huber, matched feat/loss)"][te], _ = predict_generic_stack(st_g19, X24_qa[te], d_prev[te])
    st_qa15 = fit_generic_stack(X24_now[tr], z_fill[tr], S[tr], d_true[tr], groups[tr], LOG_FILL_CLIP, "huber")
    oof["QA-15 (Huber, matched feat/loss)"][te], _ = predict_generic_stack(st_qa15, X24_now[te], S[te])

    # Family 3: Canonical HLM, Censored L1, exact Tobit & Duan-smeared Cragg baselines on Z_{i,t}
    hlm_te, icc_k = fit_predict_hlm(X24_qa[tr], z_fill[tr], groups[tr], X24_qa[te], S[te])
    oof["HLM random-intercept (REML)"][te] = hlm_te
    if np.isfinite(icc_k):
        hlm_iccs.append(icc_k)
    oof["Censored L1 quantile"][te] = fit_predict_clad_l1(X24_qa[tr], z_fill[tr], X24_qa[te], S[te])
    tob_ev_te, tob_med_te = fit_predict_tobit(X24_qa[tr], z_fill[tr], X24_qa[te], S[te])
    oof["Tobit (exact mean)"][te] = tob_ev_te
    oof["Tobit (median)"][te] = tob_med_te
    cragg_ev, cragg_hard = fit_predict_cragg(X24_qa[tr], d_true[tr], S[tr], z_fill[tr], X24_qa[te], S[te])
    oof["Cragg two-part (EV, Duan)"][te] = cragg_ev
    oof["Cragg two-part (hard)"][te] = cragg_hard

    # Family 4: Quota-anchored log-fill stack + Jump-QA + H-Hard + H-Soft (+ no-e_bar ablation)
    st_qa = fit_qa_stack(X24_qa[tr], z_fill[tr], S[tr], d_true[tr], groups[tr])
    qa_te, Hqa_te = predict_qa_stack(st_qa, X24_qa[te], S[te])
    oof["QA-LightGBM (L1)"][te] = Hqa_te[:, 0]
    oof["QA-XGBoost (L1)"][te] = Hqa_te[:, 2]
    oof["QA-Stack"][te] = qa_te
    oof_qa_spread[te] = Hqa_te.std(axis=1)

    qa_inner = st_qa["inner"] @ st_qa["w"]
    hm = fit_hurdle_and_jump(X24_qa[tr], d_true[tr], S[tr], ln_jump24[tr], groups[tr], qa_inner)
    hpreds_te, p_te = predict_hurdle_and_jump(hm, X24_qa[te], S[te], ln_jump24[te], qa_te)
    oof["Jump-QA"][te] = hpreds_te["Jump-QA"]
    oof["H-Hard"][te] = hpreds_te["H-Hard"]
    oof["H-Soft"][te] = hpreds_te["H-Soft"]
    oof_p_exact[te] = p_te

    # Ablation dropping host-university lagged exact-fill share `uni_exact_rate_lag` (e_bar)
    st_qa_ne = fit_generic_stack(X24_qa[tr][:, NO_EBAR_COLS], z_fill[tr], S[tr], d_true[tr], groups[tr], LOG_FILL_CLIP, "l1_huber")
    qa_ne_te, _ = predict_generic_stack(st_qa_ne, X24_qa[te][:, NO_EBAR_COLS], S[te])
    oof["QA-Stack (no e_bar)"][te] = qa_ne_te
    hm_ne = fit_hurdle_and_jump(X24_qa[tr][:, NO_EBAR_COLS], d_true[tr], S[tr], ln_jump24[tr], groups[tr], st_qa_ne["inner"] @ st_qa_ne["w"])
    hp_ne_te, _ = predict_hurdle_and_jump(hm_ne, X24_qa[te][:, NO_EBAR_COLS], S[te], ln_jump24[te], qa_ne_te)
    oof["H-Soft (no e_bar)"][te] = hp_ne_te["H-Soft"]

    # Clean single-split conformal calibration for H-Soft inside each outer training fold:
    # Split training universities 50/50 into scale-fit set (A) and calibration set (B); evaluate on outer test fold `te`.
    alpha_in = np.clip(hm["p_inner"] / hm["tau_soft"], 0.0, 1.0)
    hsoft_in = alpha_in * S[tr] + (1.0 - alpha_in) * qa_inner
    Z_tr = scale_feats(hsoft_in, d_prev[tr], S[tr], phi[tr], st_qa["inner"].std(axis=1))
    Z_te = scale_feats(hpreds_te["H-Soft"], d_prev[te], S[te], phi[te], Hqa_te.std(axis=1))
    rng_cf = np.random.default_rng(SEED + k)
    ug_tr = np.unique(groups[tr])
    half_fit = set(rng_cf.choice(ug_tr, size=len(ug_tr) // 2, replace=False))
    in_fit = np.array([g in half_fit for g in groups[tr]])
    cf_k = fit_single_split_conformal(
        hsoft_in[in_fit], d_true[tr][in_fit], Z_tr[in_fit],
        hsoft_in[~in_fit], d_true[tr][~in_fit], Z_tr[~in_fit], groups[tr][~in_fit], alpha=0.10
    )
    band_te = apply_conformal(cf_k, hpreds_te["H-Soft"], Z_te)
    conf_hsoft_prog_lo[te], conf_hsoft_prog_hi[te] = band_te["prog_lo"], band_te["prog_hi"]
    conf_hsoft_clust_lo[te], conf_hsoft_clust_hi[te] = band_te["clust_lo"], band_te["clust_hi"]
    conf_hsoft_const_lo[te], conf_hsoft_const_hi[te] = band_te["const_lo"], band_te["const_hi"]

    # Ex-ante models: true 3-predictor Macro OLS + matched 13-feature Linear Ridge + 5-learner stack
    ols = make_pipeline(StandardScaler(), LinearRegression()).fit(X24_macro[tr], y_grow[tr])
    oof["Macro OLS (3-var)"][te] = d_prev[te] * np.exp(np.clip(ols.predict(X24_macro[te]), *LOG_GROWTH_CLIP))
    lin13 = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X24_exa[tr], y_grow[tr])
    oof["Linear-13 (Ridge)"][te] = d_prev[te] * np.exp(np.clip(lin13.predict(X24_exa[te]), *LOG_GROWTH_CLIP))
    st_e = fit_growth_stack("exa", X24_exa[tr], y_grow[tr], d_prev[tr], d_true[tr], groups[tr])
    e0_te, He_te = predict_growth_stack(st_e, X24_exa[te], d_prev[te])
    for j, nm in enumerate(GROWTH_LEARNERS):
        oof[f"{nm} (ex-ante)"][te] = He_te[:, j]
    oof["E0: Ex-ante stack"][te] = e0_te

    fold_records.append({
        "fold": k + 1, "kappa_hat": kap, "n_kappa": nkap,
        "tau_hard": hm["tau_hard"], "tau_soft": hm["tau_soft"], "theta_jump": hm["theta_jump"],
        "auc_inner": hm["auc_inner"],
        **{f"w_grow_{nm}": float(w) for nm, w in zip(GROWTH_LEARNERS, st_g["w"])},
        **{f"w_exa_{nm}": float(w) for nm, w in zip(GROWTH_LEARNERS, st_e["w"])},
        **{f"w_qa_{nm}": float(w) for nm, w in zip(QA_LEARNERS, st_qa["w"])},
    })

folds_df = pd.DataFrame(fold_records)
folds_df.to_csv(os.path.join(OUT_DIR, "census_fold_weights.csv"), index=False)

tab_census_now = build_benchmark_df([(nm, oof[nm]) for nm in model_names_now], d_true, groups, S)
tab_census_exa = build_benchmark_df([(nm, oof[nm]) for nm in model_names_exa], d_true, groups, oof["Macro OLS (3-var)"])
tab_census_now.to_csv(os.path.join(OUT_DIR, "census_nowcast_benchmark.csv"), index=False)
tab_census_exa.to_csv(os.path.join(OUT_DIR, "census_exante_benchmark.csv"), index=False)

# Mixed-reporting sensitivity check (excluding uniform-exact universities)
sens_models = ["Published quota S_t", "0.95 x S_t", "G0: Growth stack", "HLM random-intercept (REML)",
               "Censored L1 quantile", "Tobit (median)", "Cragg two-part (EV, Duan)", "QA-Stack",
               "H-Hard", "H-Soft", "H-Soft (no e_bar)"]
tab_mixed_sens = build_benchmark_df(
    [(nm, oof[nm][mixed_mask_24]) for nm in sens_models],
    d_true[mixed_mask_24], groups[mixed_mask_24], S[mixed_mask_24]
)
tab_mixed_sens.to_csv(os.path.join(OUT_DIR, "census_mixed_reporting_sensitivity.csv"), index=False)

# Exact 1-to-1 linkage sensitivity check in 2024 census (match_type == '1to1_um7')
m_1to1_24 = (H["match_type"] == "1to1_um7").values
tab_1to1_24 = build_benchmark_df(
    [(nm, oof[nm][m_1to1_24]) for nm in ["Published quota S_t", "G0: Growth stack", "Tobit (median)", "QA-Stack", "H-Hard", "H-Soft"]],
    d_true[m_1to1_24], groups[m_1to1_24], S[m_1to1_24]
)
tab_1to1_24.to_csv(os.path.join(OUT_DIR, "census_1to1_linkage_sensitivity.csv"), index=False)

# Pairwise clustered DM tests comparing H-Soft against key competitors in 2024 census
pairwise_dm_24 = {}
for comp in ["Tobit (median)", "HLM random-intercept (REML)", "Censored L1 quantile", "QA-Stack", "H-Hard", "H-Soft (no e_bar)"]:
    t_a, p_a = cluster_dm(d_true, oof[comp], oof["H-Soft"], groups, squared=False)
    t_s, p_s = cluster_dm(d_true, oof[comp], oof["H-Soft"], groups, squared=True)
    pairwise_dm_24[comp] = {"t_abs": round(t_a, 2), "p_abs": round(p_a, 4), "t_sq": round(t_s, 2), "p_sq": round(p_s, 4)}

# Tier-stratified accuracy in 2024 census WITH clustered DM p-values (H-Soft vs Quota)
tier_acc_24 = []
for t_name in ["Flagship Public", "Other Public", "Private", "International"]:
    m_t = tiers24 == t_name
    row_t = {"Tier": t_name, "N": int(m_t.sum()), "Unis": int(H.loc[m_t, "U"].nunique()),
             "Exact_fill_pct": round(float(exact24[m_t].mean() * 100), 1)}
    for nm, tag in [("Published quota S_t", "Quota"), ("G0: Growth stack", "G0"),
                    ("Tobit (median)", "Tobit"), ("QA-Stack", "QA"), ("H-Soft", "HSoft")]:
        mt_ = metrics(d_true[m_t], oof[nm][m_t])
        row_t[f"{tag}_MAE"] = round(mt_["MAE"], 2)
        row_t[f"{tag}_RMSE"] = round(mt_["RMSE"], 1)
    t_a, p_a = cluster_dm(d_true[m_t], S[m_t], oof["H-Soft"][m_t], groups[m_t], squared=False)
    t_s, p_s = cluster_dm(d_true[m_t], S[m_t], oof["H-Soft"][m_t], groups[m_t], squared=True)
    row_t["HSoft_DM_t_abs"] = round(t_a, 2) if np.isfinite(t_a) else float("nan")
    row_t["HSoft_DM_p_abs"] = round(p_a, 4) if np.isfinite(p_a) else float("nan")
    row_t["HSoft_DM_p_sq"] = round(p_s, 4) if np.isfinite(p_s) else float("nan")
    tier_acc_24.append(row_t)
pd.DataFrame(tier_acc_24).to_csv(os.path.join(OUT_DIR, "tier_accuracy_2024.csv"), index=False)

# Strict 3-way university split-conformal verification in 2024 (60% train / 20% scale-fit / 20% cal -> evaluated on 20% held-out unis across 5 folds):
# In each fold k, fit point model on 75% of training unis (60% overall) and evaluate strictly held-out residuals on the remaining 25% of training unis (20% overall) split 50/50 into fit/cal.
strict_prog_lo, strict_prog_hi = np.zeros(N), np.zeros(N)
strict_clust_lo, strict_clust_hi = np.zeros(N), np.zeros(N)
for k, (tr, te) in enumerate(fold_splits):
    rng_s = np.random.default_rng(SEED + 100 + k)
    ug_tr = np.unique(groups[tr])
    n_cal_u = max(4, len(ug_tr) // 3)
    cal_u = set(rng_s.choice(ug_tr, size=n_cal_u, replace=False))
    is_cal_block = np.array([g in cal_u for g in groups[tr]])
    tr_sub = tr[~is_cal_block]
    cal_sub = tr[is_cal_block]
    st_s = fit_qa_stack(X24_qa[tr_sub], z_fill[tr_sub], S[tr_sub], d_true[tr_sub], groups[tr_sub])
    hm_s = fit_hurdle_and_jump(X24_qa[tr_sub], d_true[tr_sub], S[tr_sub], ln_jump24[tr_sub], groups[tr_sub], st_s["inner"] @ st_s["w"])
    qa_cal, Hqa_cal = predict_qa_stack(st_s, X24_qa[cal_sub], S[cal_sub])
    hp_cal, _ = predict_hurdle_and_jump(hm_s, X24_qa[cal_sub], S[cal_sub], ln_jump24[cal_sub], qa_cal)
    qa_te_s, Hqa_te_s = predict_qa_stack(st_s, X24_qa[te], S[te])
    hp_te_s, _ = predict_hurdle_and_jump(hm_s, X24_qa[te], S[te], ln_jump24[te], qa_te_s)
    Z_cal_s = scale_feats(hp_cal["H-Soft"], d_prev[cal_sub], S[cal_sub], phi[cal_sub], Hqa_cal.std(axis=1))
    Z_te_s = scale_feats(hp_te_s["H-Soft"], d_prev[te], S[te], phi[te], Hqa_te_s.std(axis=1))
    ug_c = np.unique(groups[cal_sub])
    fit_c_set = set(rng_s.choice(ug_c, size=max(2, len(ug_c) // 2), replace=False))
    in_fc = np.array([g in fit_c_set for g in groups[cal_sub]])
    cf_s = fit_single_split_conformal(
        hp_cal["H-Soft"][in_fc], d_true[cal_sub][in_fc], Z_cal_s[in_fc],
        hp_cal["H-Soft"][~in_fc], d_true[cal_sub][~in_fc], Z_cal_s[~in_fc], groups[cal_sub][~in_fc], alpha=0.10
    )
    b_s = apply_conformal(cf_s, hp_te_s["H-Soft"], Z_te_s)
    strict_prog_lo[te], strict_prog_hi[te] = b_s["prog_lo"], b_s["prog_hi"]
    strict_clust_lo[te], strict_clust_hi[te] = b_s["clust_lo"], b_s["clust_hi"]

# Conformal coverage in 2024 census (inner-OOF single-split AND strict 3-way split-conformal)
cov_census_hsoft = {
    "local_program": coverage_report(d_true, conf_hsoft_prog_lo, conf_hsoft_prog_hi, d_prev),
    "local_cluster": coverage_report(d_true, conf_hsoft_clust_lo, conf_hsoft_clust_hi, d_prev),
    "constant_program": coverage_report(d_true, conf_hsoft_const_lo, conf_hsoft_const_hi, d_prev),
    "strict_3way_local_program": coverage_report(d_true, strict_prog_lo, strict_prog_hi, d_prev),
    "strict_3way_local_cluster": coverage_report(d_true, strict_clust_lo, strict_clust_hi, d_prev),
}

# Lagged t-1 vacancy-share sensitivity check in 2024 CV (replacing g_job24 with strictly lagged g_job23)
F24_lagjob = F24.copy()
F24_lagjob["g_job"] = H["g_job23"]
X24_qa_lagjob = make_X(F24_lagjob, "qa")
oof_hsoft_lagjob = np.zeros(N)
for k, (tr, te) in enumerate(fold_splits):
    st_lj = fit_qa_stack(X24_qa_lagjob[tr], z_fill[tr], S[tr], d_true[tr], groups[tr])
    qa_lj, _ = predict_qa_stack(st_lj, X24_qa_lagjob[te], S[te])
    hm_lj = fit_hurdle_and_jump(X24_qa_lagjob[tr], d_true[tr], S[tr], ln_jump24[tr], groups[tr], st_lj["inner"] @ st_lj["w"])
    hp_lj, _ = predict_hurdle_and_jump(hm_lj, X24_qa_lagjob[te], S[te], ln_jump24[te], qa_lj)
    oof_hsoft_lagjob[te] = hp_lj["H-Soft"]
lagjob_24_metrics = metrics(d_true, oof_hsoft_lagjob)

# =============================================================================
# 5. Out-of-Time Within-Census Check (Train 2023 -> Test 2024)
# =============================================================================
log("4. Running out-of-time check within census (2023 -> 2024) ...")
tr23 = (H["Q_23"].fillna(0) > 0).values & (H["C_22"].fillna(0) > 0).values & (H["C_23"].fillna(0) > 0).values
F23 = pd.DataFrame({
    "D_prev": H["C_22"].fillna(0.0), "D_prev2": np.nan, "S_prev": np.nan, "S_curr": H["Q_23"].fillna(0.0),
    "T": H["T"], "C": H["C_cut"], "g_job": 0.0, "tierM": H["tierM"],
    "top": H["top"], "pub": H["pub"], "priv": H["priv"], "intl": H["intl"], "peer": 0.0, "r_peer": H["rpeer23"],
})
X23_red = make_X(F23, "red")[tr23]
d23_prev = H["C_22"].values[tr23].astype(float)
d23_true = H["C_23"].values[tr23].astype(float)
S23_tr = H["Q_23"].values[tr23].astype(float)
y23_grow = np.clip(np.log(d23_true / d23_prev), *LOG_GROWTH_CLIP)
z23_fill = np.clip(np.log(d23_true / S23_tr), *LOG_FILL_CLIP)
lj23_tr = np.clip(np.log(S23_tr / np.maximum(d23_prev, 1.0)), -1.50, 2.00)

st23_g = fit_growth_stack("red", X23_red, y23_grow, d23_prev, d23_true, groups[tr23])
X24_red = make_X(F24, "red")
g23_24, _ = predict_growth_stack(st23_g, X24_red, d_prev)
# Quota-anchored stack, Tobit (median), and H-Soft trained strictly on 2023 -> 2024
st23_qa = fit_generic_stack(X23_red, z23_fill, S23_tr, d23_true, groups[tr23], LOG_FILL_CLIP, "l1_huber")
qa23_stack_24, Hqa23_24 = predict_generic_stack(st23_qa, X24_red, S)
hm23 = fit_hurdle_and_jump(X23_red, d23_true, S23_tr, lj23_tr, groups[tr23], st23_qa["inner"] @ st23_qa["w"])
hp23_24, _ = predict_hurdle_and_jump(hm23, X24_red, S, ln_jump24, qa23_stack_24)
_, tob23_med_24 = fit_predict_tobit(X23_red, z23_fill, X24_red, S)
tmed23 = pd.Series(d23_true / S23_tr).groupby(tiers24[tr23]).median().to_dict()
oot23_rows = [
    ("Published quota S_2024", S),
    ("Tier-median fill (2023) x S_2024", S * np.array([tmed23.get(t, 1.0) for t in tiers24])),
    ("Growth stack (2023 -> 2024)", g23_24),
    ("Tobit (median, 2023 -> 2024)", tob23_med_24),
    ("QA-XGBoost L1 (2023 -> 2024)", Hqa23_24[:, 2]),
    ("QA-Stack (2023 -> 2024)", qa23_stack_24),
    ("H-Soft (2023 -> 2024)", hp23_24["H-Soft"]),
    ("Naive D_2023", d_prev),
]
tab_oot23 = build_benchmark_df(oot23_rows, d_true, groups, S)
tab_oot23.to_csv(os.path.join(OUT_DIR, "outoftime_2023_to_2024.csv"), index=False)

# =============================================================================
# 6. Final 2024 Models -> Strictly Out-of-Time 2025 Holdout + Attrition & IPW Audit
# =============================================================================
log("5. Fitting final 2024 models and evaluating strictly out-of-time on 2025 ...")
tmf_all, kap_all, nkap_all = fit_empirical_debias_and_tuition(d_true, S, tiers24, T24, C24, intl24)
fin_grow = fit_growth_stack("now", X24_now, y_grow, d_prev, d_true, groups)
fin_exa = fit_growth_stack("exa", X24_exa, y_grow, d_prev, d_true, groups)
fin_qa = fit_qa_stack(X24_qa, z_fill, S, d_true, groups)
fin_g19 = fit_generic_stack(X24_qa, y_grow, d_prev, d_true, groups, LOG_GROWTH_CLIP, "l1_huber")
fin_qa15 = fit_generic_stack(X24_now, z_fill, S, d_true, groups, LOG_FILL_CLIP, "huber")
fin_qa_ne = fit_generic_stack(X24_qa[:, NO_EBAR_COLS], z_fill, S, d_true, groups, LOG_FILL_CLIP, "l1_huber")
fin_ols = make_pipeline(StandardScaler(), LinearRegression()).fit(X24_macro, y_grow)
fin_lin13 = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X24_exa, y_grow)
hm_all = fit_hurdle_and_jump(X24_qa, d_true, S, ln_jump24, groups, fin_qa["inner"] @ fin_qa["w"])
hm_ne_all = fit_hurdle_and_jump(X24_qa[:, NO_EBAR_COLS], d_true, S, ln_jump24, groups, fin_qa_ne["inner"] @ fin_qa_ne["w"])
tmed24_all = pd.Series(d_true / S).groupby(tiers24).median().to_dict()

# Clean-training sensitivity: fit QA-Stack + H-Soft on 2024 mixed-reporting universities ONLY (excluding 71 uniform-exact unis)
fin_qa_clean = fit_qa_stack(X24_qa[mixed_mask_24], z_fill[mixed_mask_24], S[mixed_mask_24], d_true[mixed_mask_24], groups[mixed_mask_24])
hm_clean = fit_hurdle_and_jump(
    X24_qa[mixed_mask_24], d_true[mixed_mask_24], S[mixed_mask_24],
    ln_jump24[mixed_mask_24], groups[mixed_mask_24], fin_qa_clean["inner"] @ fin_qa_clean["w"]
)

# Single-split conformal calibration on full 2024 census OOF residuals for 2025 holdout
Z24_oof = scale_feats(oof["H-Soft"], d_prev, S, phi, oof_qa_spread)
rng_25 = np.random.default_rng(SEED)
ug24 = np.unique(groups)
half24 = set(rng_25.choice(ug24, size=len(ug24) // 2, replace=False))
in_fit24 = np.array([g in half24 for g in groups])
cf25_hsoft = fit_single_split_conformal(
    oof["H-Soft"][in_fit24], d_true[in_fit24], Z24_oof[in_fit24],
    oof["H-Soft"][~in_fit24], d_true[~in_fit24], Z24_oof[~in_fit24], groups[~in_fit24], alpha=0.10
)

# Prepare 2025 holdout (strictly lagged t-1 vacancy growth: 2023->2024 full calendar year)
lab25 = [resolve_moet_cluster(m, p, "23_24") for m, p in zip(df25["M7"], df25["Program"])]
df25["cluster"], df25["g_job"], df25["tierM"] = zip(*lab25)
df25["S_prev_tmp"] = df25["Q_24"].where(df25["Q_24"] > 0, df25["C_24"]).fillna(0.0)
df25["S_curr_tmp"] = df25["Q_num"].fillna(0.0)
df25["peer25"] = peer_growth(df25, "S_curr_tmp", "S_prev_tmp")

Hd = df25[(df25["C_num"] > 0) & (df25["C_24"] > 0) & (df25["Q_num"] > 0)].copy().reset_index(drop=True)
Hd["S_prev"] = Hd["Q_24"].where(Hd["Q_24"] > 0, Hd["C_24"]).clip(lower=1.0).astype(float)
Hd["S_curr"] = Hd["Q_num"].clip(lower=1.0).astype(float)
Hd["has_S_prev"] = (Hd["Q_24"].fillna(0) > 0).values
Hd["ratio_quota_25_24"] = Hd["S_curr"] / Hd["S_prev"]
Hd["grain_clean"] = Hd["ratio_quota_25_24"].between(0.50, 2.00)

uni_ex24_map = pd.Series(exact24.astype(float)).groupby(groups).mean().to_dict()
global_ex24 = float(exact24.mean())
Hd["lag_exact"] = ((Hd["C_24"] == Hd["Q_24"]) & Hd["has_S_prev"]).astype(float)
Hd["quota_same"] = ((Hd["S_curr"] == Hd["Q_24"]) & Hd["has_S_prev"]).astype(float)
Hd["uni_exact_rate_lag"] = [uni_ex24_map.get(u, global_ex24) for u in Hd["U"]]

F25 = pd.DataFrame({
    "D_prev": Hd["C_24"].astype(float), "D_prev2": Hd["C_23"].fillna(0.0).astype(float),
    "S_prev": Hd["S_prev"], "S_curr": Hd["S_curr"],
    "T": Hd["T"].astype(float), "C": Hd["C_cut"].astype(float),
    "g_job": Hd["g_job"].astype(float), "tierM": Hd["tierM"].astype(float),
    "top": Hd["top"].astype(float), "pub": Hd["pub"].astype(float),
    "priv": Hd["priv"].astype(float), "intl": Hd["intl"].astype(float),
    "peer": Hd["peer25"].astype(float),
    "lag_exact": Hd["lag_exact"].astype(float), "quota_same": Hd["quota_same"].astype(float),
    "uni_exact_rate_lag": Hd["uni_exact_rate_lag"].astype(float),
})
X25_now = make_X(F25, "now")
X25_exa = make_X(F25, "exa")
X25_qa = make_X(F25, "qa")
y25 = Hd["C_num"].values.astype(float)
dp25 = Hd["C_24"].values.astype(float)
d23_25 = Hd["C_23"].fillna(0.0).values.astype(float)
S25 = Hd["S_curr"].values.astype(float)
Sp25 = Hd["S_prev"].values.astype(float)
phi25 = np.clip(dp25 / Sp25, 0.25, 1.50)
phi25_raw = np.clip(dp25 / Sp25, 0.10, 2.00)
gh25 = np.where(d23_25 > 0, np.clip((dp25 - d23_25) / np.maximum(d23_25, 1.0), -0.50, 0.75), 0.0)
X25_macro = np.column_stack([np.log1p(dp25), gh25, np.clip(F25["g_job"].values, -0.35, 0.45)])
ln_jump25 = np.clip(np.log(S25 / np.maximum(dp25, 1.0)), -1.50, 2.00)
u25 = Hd["U"].values
tiers25 = Hd["tier"].values
T25, C25, intl25 = Hd["T"].values, Hd["C_cut"].values, Hd["intl"].values
m_clean = Hd["grain_clean"].values
exact25 = (y25 == S25).astype(int)
near25 = is_near_fill(y25, S25).astype(int)

# Generate all 2025 predictions strictly out-of-time
g0_25, Hg_25 = predict_growth_stack(fin_grow, X25_now, dp25)
e0_25, He_25 = predict_growth_stack(fin_exa, X25_exa, dp25)
qa_25, Hqa_25 = predict_qa_stack(fin_qa, X25_qa, S25)
g19_25, _ = predict_generic_stack(fin_g19, X25_qa, dp25)
qa15_25, _ = predict_generic_stack(fin_qa15, X25_now, S25)
qa_ne_25, _ = predict_generic_stack(fin_qa_ne, X25_qa[:, NO_EBAR_COLS], S25)
hp_ne_25, _ = predict_hurdle_and_jump(hm_ne_all, X25_qa[:, NO_EBAR_COLS], S25, ln_jump25, qa_ne_25)
qa_clean_25, _ = predict_qa_stack(fin_qa_clean, X25_qa, S25)
hp_clean_25, _ = predict_hurdle_and_jump(hm_clean, X25_qa, S25, ln_jump25, qa_clean_25)

hlm_25, _ = fit_predict_hlm(X24_qa, z_fill, groups, X25_qa, S25)
clad_25 = fit_predict_clad_l1(X24_qa, z_fill, X25_qa, S25)
tob_ev_25, tob_med_25 = fit_predict_tobit(X24_qa, z_fill, X25_qa, S25)
cragg_ev25, cragg_hard25 = fit_predict_cragg(X24_qa, d_true, S, z_fill, X25_qa, S25)
hpreds_25, p_ex25 = predict_hurdle_and_jump(hm_all, X25_qa, S25, ln_jump25, qa_25)

pred25 = {
    "Published quota S_2025": S25,
    "0.95 x S_2025": 0.95 * S25,
    "Lagged fill x S_2025": phi25_raw * S25,
    "Tier-median fill x S_2025": S25 * np.array([tmed24_all.get(t, 1.0) for t in tiers25]),
    "G0: Growth stack": g0_25,
    "G1: G0 + empirical tier de-bias": apply_empirical_rule(g0_25, S25, phi25, tiers25, tmf_all, T25, C25, intl25, kap_all, True, False),
    "G2: G1 + direct tuition decay": apply_empirical_rule(g0_25, S25, phi25, tiers25, tmf_all, T25, C25, intl25, kap_all, True, True),
    "G-19 (L1+Huber, matched feat/loss)": g19_25,
    "QA-15 (Huber, matched feat/loss)": qa15_25,
    "HLM random-intercept (REML)": hlm_25,
    "Censored L1 quantile": clad_25,
    "Tobit (median)": tob_med_25,
    "Tobit (exact mean)": tob_ev_25,
    "Cragg two-part (EV, Duan)": cragg_ev25,
    "Cragg two-part (hard)": cragg_hard25,
    "QA-LightGBM (L1)": Hqa_25[:, 0],
    "QA-XGBoost (L1)": Hqa_25[:, 2],
    "QA-Stack": qa_25,
    "QA-Stack (no e_bar)": qa_ne_25,
    "Jump-QA": hpreds_25["Jump-QA"],
    "H-Hard": hpreds_25["H-Hard"],
    "H-Soft": hpreds_25["H-Soft"],
    "H-Soft (no e_bar)": hp_ne_25["H-Soft"],
    "H-Soft (clean-trained)": hp_clean_25["H-Soft"],
    "Naive D_2024": dp25,
    "1.05 x D_2024": 1.05 * dp25,
    "Macro OLS (3-var)": dp25 * np.exp(np.clip(fin_ols.predict(X25_macro), *LOG_GROWTH_CLIP)),
    "Linear-13 (Ridge)": dp25 * np.exp(np.clip(fin_lin13.predict(X25_exa), *LOG_GROWTH_CLIP)),
    "E0: Ex-ante stack": e0_25,
}
now25_names = [
    "Published quota S_2025", "0.95 x S_2025", "Lagged fill x S_2025", "Tier-median fill x S_2025",
    "G0: Growth stack", "G1: G0 + empirical tier de-bias", "G2: G1 + direct tuition decay",
    "G-19 (L1+Huber, matched feat/loss)", "QA-15 (Huber, matched feat/loss)",
    "HLM random-intercept (REML)", "Censored L1 quantile",
    "Tobit (median)", "Tobit (exact mean)", "Cragg two-part (EV, Duan)", "Cragg two-part (hard)",
    "QA-LightGBM (L1)", "QA-XGBoost (L1)", "QA-Stack", "QA-Stack (no e_bar)",
    "Jump-QA", "H-Hard", "H-Soft", "H-Soft (no e_bar)", "H-Soft (clean-trained)",
]
exa25_names = ["Naive D_2024", "1.05 x D_2024", "Macro OLS (3-var)", "Linear-13 (Ridge)", "E0: Ex-ante stack"]

tab25_clean_now = build_benchmark_df([(nm, pred25[nm][m_clean]) for nm in now25_names], y25[m_clean], u25[m_clean], S25[m_clean])
tab25_clean_exa = build_benchmark_df([(nm, pred25[nm][m_clean]) for nm in exa25_names], y25[m_clean], u25[m_clean], pred25["Macro OLS (3-var)"][m_clean])
tab25_all_now = build_benchmark_df([(nm, pred25[nm]) for nm in now25_names], y25, u25, S25)
tab25_all_exa = build_benchmark_df([(nm, pred25[nm]) for nm in exa25_names], y25, u25, pred25["Macro OLS (3-var)"])

tab25_clean_now.to_csv(os.path.join(OUT_DIR, "holdout2025_clean_nowcast.csv"), index=False)
tab25_clean_exa.to_csv(os.path.join(OUT_DIR, "holdout2025_clean_exante.csv"), index=False)
tab25_all_now.to_csv(os.path.join(OUT_DIR, "holdout2025_all_nowcast.csv"), index=False)
tab25_all_exa.to_csv(os.path.join(OUT_DIR, "holdout2025_all_exante.csv"), index=False)

# Exact 1-to-1 linkage sensitivity in 2025 (match_type == '1to1_um7')
m_1to1_25c = m_clean & (Hd["match_type"] == "1to1_um7").values
m_1to1_25a = (Hd["match_type"] == "1to1_um7").values
tab_1to1_25_clean = build_benchmark_df(
    [(nm, pred25[nm][m_1to1_25c]) for nm in ["Published quota S_2025", "G0: Growth stack", "Tobit (median)", "QA-Stack", "H-Hard", "H-Soft"]],
    y25[m_1to1_25c], u25[m_1to1_25c], S25[m_1to1_25c]
)
tab_1to1_25_clean.to_csv(os.path.join(OUT_DIR, "holdout2025_1to1_linkage_sensitivity.csv"), index=False)

# Pairwise clustered DM tests in 2025 (grain-consistent)
pairwise_dm_25 = {}
for comp in ["Tobit (median)", "HLM random-intercept (REML)", "Censored L1 quantile", "QA-Stack", "H-Hard", "H-Soft (no e_bar)"]:
    t_a, p_a = cluster_dm(y25[m_clean], pred25[comp][m_clean], pred25["H-Soft"][m_clean], u25[m_clean], squared=False)
    t_s, p_s = cluster_dm(y25[m_clean], pred25[comp][m_clean], pred25["H-Soft"][m_clean], u25[m_clean], squared=True)
    pairwise_dm_25[comp] = {"t_abs": round(t_a, 2), "p_abs": round(p_a, 4), "t_sq": round(t_s, 2), "p_sq": round(p_s, 4)}

# Also explicit DM tests of E0 vs Naive D_2024 in BOTH 2025 samples
dm_e0_vs_naive_clean = cluster_dm(y25[m_clean], dp25[m_clean], e0_25[m_clean], u25[m_clean])
dm_e0_vs_naive_all = cluster_dm(y25, dp25, e0_25, u25)

# 2025 University Attrition Audit & IPW-reweighted accuracy sensitivity (with weighted clustered DM p-values!)
u25_all_set = set(u25)
u25_clean_set = set(u25[m_clean])
u24_census_set = set(groups)
non_census_u25 = sorted(list(u25_all_set - u24_census_set))

uni_df24 = H.groupby("U").agg(
    n_progs=("C_num", "size"),
    mean_D24=("C_num", "mean"),
    mean_fill24=("C_num", lambda s: float(np.clip((s / H.loc[s.index, "S_curr"]).mean(), 0.2, 2.0))),
    exact_rate24=("C_num", lambda s: float((s == H.loc[s.index, "S_curr"]).mean())),
    pub=("pub", "mean"), priv=("priv", "mean"), intl=("intl", "mean"), top=("top", "mean"),
    tier=("tier", lambda s: s.mode().iat[0]),
    region=("region", lambda s: s.mode().iat[0]),
).reset_index()
uni_df24["ret_all"] = uni_df24["U"].isin(u25_all_set).astype(int)
uni_df24["ret_clean"] = uni_df24["U"].isin(u25_clean_set).astype(int)

# Fit retention propensity model at university level for IPW weights
X_ret = np.column_stack([
    np.log1p(uni_df24["n_progs"]), np.log1p(uni_df24["mean_D24"]),
    uni_df24["mean_fill24"], uni_df24["exact_rate24"],
    uni_df24["top"], uni_df24["priv"], uni_df24["intl"],
    (uni_df24["region"] == "Northern Vietnam").astype(float),
    (uni_df24["region"] == "Southern Vietnam").astype(float),
])
if uni_df24["ret_all"].nunique() >= 2:
    prop_all = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500)).fit(X_ret, uni_df24["ret_all"])
    p_ret_all = np.clip(prop_all.predict_proba(X_ret)[:, 1], 0.15, 0.95)
else:
    p_ret_all = np.ones(len(uni_df24), dtype=float)
ipw_map_all = dict(zip(uni_df24["U"], 1.0 / p_ret_all))
w_ipw_25_all = np.array([ipw_map_all.get(u, 1.0) for u in u25])

if uni_df24["ret_clean"].nunique() >= 2:
    prop_clean = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500)).fit(X_ret, uni_df24["ret_clean"])
    p_ret_clean = np.clip(prop_clean.predict_proba(X_ret)[:, 1], 0.15, 0.95)
else:
    p_ret_clean = np.ones(len(uni_df24), dtype=float)
ipw_map_clean = dict(zip(uni_df24["U"], 1.0 / p_ret_clean))
w_ipw_25_clean = np.array([ipw_map_clean.get(u, 1.0) for u in u25[m_clean]])

ipw_summary = {"clean": {}, "all": {}}
for nm in ["Published quota S_2025", "0.95 x S_2025", "G0: Growth stack", "HLM random-intercept (REML)",
           "Tobit (median)", "QA-Stack", "H-Hard", "H-Soft", "H-Soft (no e_bar)"]:
    mc = metrics(y25[m_clean], pred25[nm][m_clean], weights=w_ipw_25_clean)
    tc_a, pc_a = cluster_dm(y25[m_clean], S25[m_clean], pred25[nm][m_clean], u25[m_clean], squared=False, weights=w_ipw_25_clean)
    tc_s, pc_s = cluster_dm(y25[m_clean], S25[m_clean], pred25[nm][m_clean], u25[m_clean], squared=True, weights=w_ipw_25_clean)
    mc["DM_p_abs"] = pc_a
    mc["DM_p_sq"] = pc_s
    ipw_summary["clean"][nm] = mc

    ma = metrics(y25, pred25[nm], weights=w_ipw_25_all)
    ta_a, pa_a = cluster_dm(y25, S25, pred25[nm], u25, squared=False, weights=w_ipw_25_all)
    ta_s, pa_s = cluster_dm(y25, S25, pred25[nm], u25, squared=True, weights=w_ipw_25_all)
    ma["DM_p_abs"] = pa_a
    ma["DM_p_sq"] = pa_s
    ipw_summary["all"][nm] = ma

# Attrition audit summary table (2025 intake waves + 2026 prospectus wave relative to 2024 census)
u26_set = set(df26["U"].unique())
uni_df24["ret_26"] = uni_df24["U"].isin(u26_set).astype(int)
attr_rows = []
for sample_lbl, col, st_pos, st_neg in [
    ("All matched 2025", "ret_all", "Retained", "Dropped"),
    ("Grain-consistent 2025", "ret_clean", "Retained", "Dropped"),
    ("2026 prospectus wave", "ret_26", "Reported", "Non-reporting"),
]:
    for flag, status in [(1, st_pos), (0, st_neg)]:
        usub = uni_df24[uni_df24[col] == flag]
        psub = H[H["U"].isin(usub["U"])]
        attr_rows.append({
            "Sample": sample_lbl, "Status": status,
            "Universities": int(len(usub)), "Programs_2024": int(len(psub)),
            "Public_pct": round(float(psub["pub"].mean() * 100), 1) if len(psub) else 0.0,
            "Private_pct": round(float(psub["priv"].mean() * 100), 1) if len(psub) else 0.0,
            "Intl_pct": round(float(psub["intl"].mean() * 100), 1) if len(psub) else 0.0,
            "Mean_D24": round(float(psub["C_num"].mean()), 1) if len(psub) else 0.0,
            "Mean_fill24": round(float(np.clip(psub["C_num"] / psub["S_curr"], 0.0, 2.0).mean()), 3) if len(psub) else 0.0,
            "Exact_fill24_pct": round(float((psub["C_num"] == psub["S_curr"]).mean() * 100), 1) if len(psub) else 0.0,
        })
pd.DataFrame(attr_rows).to_csv(os.path.join(OUT_DIR, "attrition_audit_2025.csv"), index=False)

# Tier-stratified accuracy in 2025 (grain-consistent) WITH clustered DM p-values
tier_acc_25 = []
for t_name in ["Flagship Public", "Other Public", "Private", "International"]:
    m_t = m_clean & (tiers25 == t_name)
    if m_t.sum() == 0:
        continue
    row_t = {"Tier": t_name, "N": int(m_t.sum()), "Unis": int(Hd.loc[m_t, "U"].nunique()),
             "Exact_fill_pct": round(float(exact25[m_t].mean() * 100), 1)}
    for nm, tag in [("Published quota S_2025", "Quota"), ("G0: Growth stack", "G0"),
                    ("Tobit (median)", "Tobit"), ("QA-Stack", "QA"), ("H-Soft", "HSoft")]:
        mt_ = metrics(y25[m_t], pred25[nm][m_t])
        row_t[f"{tag}_MAE"] = round(mt_["MAE"], 2)
        row_t[f"{tag}_RMSE"] = round(mt_["RMSE"], 1)
    t_a, p_a = cluster_dm(y25[m_t], S25[m_t], pred25["H-Soft"][m_t], u25[m_t], squared=False)
    t_s, p_s = cluster_dm(y25[m_t], S25[m_t], pred25["H-Soft"][m_t], u25[m_t], squared=True)
    row_t["HSoft_DM_t_abs"] = round(t_a, 2) if np.isfinite(t_a) else float("nan")
    row_t["HSoft_DM_p_abs"] = round(p_a, 4) if np.isfinite(p_a) else float("nan")
    row_t["HSoft_DM_p_sq"] = round(p_s, 4) if np.isfinite(p_s) else float("nan")
    tier_acc_25.append(row_t)
pd.DataFrame(tier_acc_25).to_csv(os.path.join(OUT_DIR, "tier_accuracy_2025.csv"), index=False)

# Parallel all-matched (N=3,348) 2025 tier-stratified accuracy panel
tier_acc_25_all = []
for t_name in ["Flagship Public", "Other Public", "Private", "International"]:
    m_t = (tiers25 == t_name)
    if m_t.sum() == 0:
        continue
    row_t = {"Tier": t_name, "N": int(m_t.sum()), "Unis": int(Hd.loc[m_t, "U"].nunique()),
             "Exact_fill_pct": round(float(exact25[m_t].mean() * 100), 1)}
    for nm, tag in [("Published quota S_2025", "Quota"), ("G0: Growth stack", "G0"),
                    ("Tobit (median)", "Tobit"), ("QA-Stack", "QA"), ("H-Soft", "HSoft")]:
        mt_ = metrics(y25[m_t], pred25[nm][m_t])
        row_t[f"{tag}_MAE"] = round(mt_["MAE"], 2)
        row_t[f"{tag}_RMSE"] = round(mt_["RMSE"], 1)
    t_a, p_a = cluster_dm(y25[m_t], S25[m_t], pred25["H-Soft"][m_t], u25[m_t], squared=False)
    t_s, p_s = cluster_dm(y25[m_t], S25[m_t], pred25["H-Soft"][m_t], u25[m_t], squared=True)
    row_t["HSoft_DM_t_abs"] = round(t_a, 2) if np.isfinite(t_a) else float("nan")
    row_t["HSoft_DM_p_abs"] = round(p_a, 4) if np.isfinite(p_a) else float("nan")
    row_t["HSoft_DM_p_sq"] = round(p_s, 4) if np.isfinite(p_s) else float("nan")
    tier_acc_25_all.append(row_t)
pd.DataFrame(tier_acc_25_all).to_csv(os.path.join(OUT_DIR, "tier_accuracy_2025_all.csv"), index=False)

# Conformal coverage in 2025 (both grain-consistent and all-matched) + strict 3-way university-split 2024 transfer
Z25 = scale_feats(pred25["H-Soft"], dp25, S25, phi25, Hqa_25.std(axis=1))
band25 = apply_conformal(cf25_hsoft, pred25["H-Soft"], Z25)

rng_s25 = np.random.default_rng(SEED + 2025)
_n_cal24 = max(4, len(ug24) // 3)
_cal_u24 = set(rng_s25.choice(ug24, size=_n_cal24, replace=False))
_is_cal24 = np.array([g in _cal_u24 for g in groups])
_tr_s, _cal_s = np.where(~_is_cal24)[0], np.where(_is_cal24)[0]
_st_s24 = fit_qa_stack(X24_qa[_tr_s], z_fill[_tr_s], S[_tr_s], d_true[_tr_s], groups[_tr_s])
_hm_s24 = fit_hurdle_and_jump(X24_qa[_tr_s], d_true[_tr_s], S[_tr_s], ln_jump24[_tr_s], groups[_tr_s], _st_s24["inner"] @ _st_s24["w"])
_qa_c24, _Hqa_c24 = predict_qa_stack(_st_s24, X24_qa[_cal_s], S[_cal_s])
_hp_c24, _ = predict_hurdle_and_jump(_hm_s24, X24_qa[_cal_s], S[_cal_s], ln_jump24[_cal_s], _qa_c24)
_Z_c24 = scale_feats(_hp_c24["H-Soft"], d_prev[_cal_s], S[_cal_s], phi[_cal_s], _Hqa_c24.std(axis=1))
_ug_c24 = np.unique(groups[_cal_s])
_fit_c24 = set(rng_s25.choice(_ug_c24, size=max(2, len(_ug_c24) // 2), replace=False))
_in_fc24 = np.array([g in _fit_c24 for g in groups[_cal_s]])
_cf25_s3 = fit_single_split_conformal(
    _hp_c24["H-Soft"][_in_fc24], d_true[_cal_s][_in_fc24], _Z_c24[_in_fc24],
    _hp_c24["H-Soft"][~_in_fc24], d_true[_cal_s][~_in_fc24], _Z_c24[~_in_fc24], groups[_cal_s][~_in_fc24], alpha=0.10
)
_qa25_s3, _Hqa25_s3 = predict_qa_stack(_st_s24, X25_qa, S25)
_hp25_s3, _ = predict_hurdle_and_jump(_hm_s24, X25_qa, S25, ln_jump25, _qa25_s3)
_band25_s3 = apply_conformal(_cf25_s3, _hp25_s3["H-Soft"], scale_feats(_hp25_s3["H-Soft"], dp25, S25, phi25, _Hqa25_s3.std(axis=1)))

cov_2025_hsoft = {
    "clean_local_program": coverage_report(y25[m_clean], band25["prog_lo"][m_clean], band25["prog_hi"][m_clean], dp25[m_clean]),
    "clean_local_cluster": coverage_report(y25[m_clean], band25["clust_lo"][m_clean], band25["clust_hi"][m_clean], dp25[m_clean]),
    "clean_constant_program": coverage_report(y25[m_clean], band25["const_lo"][m_clean], band25["const_hi"][m_clean], dp25[m_clean]),
    "all_local_program": coverage_report(y25, band25["prog_lo"], band25["prog_hi"], dp25),
    "all_local_cluster": coverage_report(y25, band25["clust_lo"], band25["clust_hi"], dp25),
    "strict_3way_2024_transfer": {
        "clean_local_cluster": coverage_report(y25[m_clean], _band25_s3["clust_lo"][m_clean], _band25_s3["clust_hi"][m_clean], dp25[m_clean]),
        "clean_local_program": coverage_report(y25[m_clean], _band25_s3["prog_lo"][m_clean], _band25_s3["prog_hi"][m_clean], dp25[m_clean]),
        "all_local_cluster": coverage_report(y25, _band25_s3["clust_lo"], _band25_s3["clust_hi"], dp25),
        "all_local_program": coverage_report(y25, _band25_s3["prog_lo"], _band25_s3["prog_hi"], dp25),
    },
}

# Save per-program predictions for figures & tables
census_out = pd.DataFrame({"U": groups, "y": d_true, "D_prev": d_prev, "S_t": S, "tier": tiers24, "mixed_rep": mixed_mask_24,
                           **{k: v for k, v in oof.items()},
                           "HSoft_prog_lo": conf_hsoft_prog_lo, "HSoft_prog_hi": conf_hsoft_prog_hi,
                           "HSoft_clust_lo": conf_hsoft_clust_lo, "HSoft_clust_hi": conf_hsoft_clust_hi})
census_out.to_csv(os.path.join(OUT_DIR, "census_oof_predictions.csv"), index=False)

out25 = pd.DataFrame({
    "U": Hd["U"], "M": Hd["M7"], "uni": Hd["Uni name"], "prog": Hd["Program"], "itype": Hd["Uni type"], "tier": tiers25,
    "Enrol_2025": S25, "Commence_2025": y25, "Commence_2024": dp25, "Phi_2024": phi25, "grain_clean": m_clean,
    "p_exact": p_ex25,
    **{k: v for k, v in pred25.items()},
    "HSoft_prog_lo": band25["prog_lo"], "HSoft_prog_hi": band25["prog_hi"],
    "HSoft_clust_lo": band25["clust_lo"], "HSoft_clust_hi": band25["clust_hi"],
})
out25.to_csv(os.path.join(OUT_DIR, "holdout2025_group_predictions.csv"), index=False, encoding="utf-8-sig")

# Top-10 2025 quota misses (grain-consistent) WITH prior-year fill Phi_2024
miss = out25[out25["grain_clean"]].copy()
miss["quota_abs_error"] = (miss["Commence_2025"] - miss["Enrol_2025"]).abs()
miss = miss.sort_values("quota_abs_error", ascending=False).head(10)
miss[["U", "uni", "prog", "itype", "Phi_2024", "Enrol_2025", "Commence_2025", "quota_abs_error",
      "H-Soft", "H-Hard", "QA-Stack", "Tobit (median)", "E0: Ex-ante stack"]].to_csv(
    os.path.join(OUT_DIR, "largest_quota_misses_2025.csv"), index=False, encoding="utf-8-sig"
)

# Exact phantom-quota tail diagnostics (STRICT unified definition: D/S < 0.50 AND S >= 100)
def top5_share(y_, p_):
    ae = np.sort(np.abs(y_ - p_))[::-1]
    return round(float(ae[:max(1, int(0.05 * len(ae)))].sum() / ae.sum() * 100), 1)

phantom_24 = ((d_true / S) < 0.50) & (S >= 100.0)
phantom_25 = ((y25[m_clean] / S25[m_clean]) < 0.50) & (S25[m_clean] >= 100.0)

# Flagged-program diagnostics for H-Soft & H-Hard (2024 & 2025)
def routing_diag(y_, S_, p_h, tag):
    chg = np.abs(p_h - S_) > 1e-6
    ae_q = np.abs(y_ - S_)
    ae_h = np.abs(y_ - p_h)
    return {
        "n_flagged": int(chg.sum()),
        "share_flagged_pct": round(float(chg.mean() * 100), 1),
        "MAE_flagged_quota": round(float(ae_q[chg].mean()), 1) if chg.any() else 0.0,
        "MAE_flagged_model": round(float(ae_h[chg].mean()), 1) if chg.any() else 0.0,
        "net_AE_change_flagged": round(float((ae_h[chg] - ae_q[chg]).sum()), 1) if chg.any() else 0.0,
        "MAE_kept_quota": round(float(ae_q[~chg].mean()), 1) if (~chg).any() else 0.0,
    }

# Exact TreeSHAP: (1) Main Growth (15-feat Huber) & QA (19-feat L1) AND (2) De-confounded Matched-Feature/Matched-Loss (19-feat L1 on Y vs Z; 15-feat Huber on Y vs Z)
shap_g_x = np.mean(np.abs(fin_grow["models"][1].get_booster().predict(xgb.DMatrix(X24_now), pred_contribs=True)[:, :-1]), axis=0)
shap_g_l = np.mean(np.abs(fin_grow["models"][0].predict(X24_now, pred_contrib=True)[:, :-1]), axis=0)
shap_qa15_x = np.mean(np.abs(fin_qa15["models"][1].get_booster().predict(xgb.DMatrix(X24_now), pred_contribs=True)[:, :-1]), axis=0)
pd.DataFrame({
    "Feature": FEAT_NOW,
    "XGBoost_growth_SHAP_pct": shap_g_x / shap_g_x.sum() * 100.0,
    "LightGBM_growth_SHAP_pct": shap_g_l / shap_g_l.sum() * 100.0,
    "XGBoost_QA15_Huber_SHAP_pct": shap_qa15_x / shap_qa15_x.sum() * 100.0,
}).to_csv(os.path.join(OUT_DIR, "treeshap_growth.csv"), index=False)

shap_qa_x = np.mean(np.abs(fin_qa["models"][2].get_booster().predict(xgb.DMatrix(X24_qa), pred_contribs=True)[:, :-1]), axis=0)
shap_qa_l = np.mean(np.abs(fin_qa["models"][0].predict(X24_qa, pred_contrib=True)[:, :-1]), axis=0)
shap_g19_x = np.mean(np.abs(fin_g19["models"][2].get_booster().predict(xgb.DMatrix(X24_qa), pred_contribs=True)[:, :-1]), axis=0)
shap_g19_l = np.mean(np.abs(fin_g19["models"][0].predict(X24_qa, pred_contrib=True)[:, :-1]), axis=0)
pd.DataFrame({
    "Feature": FEAT_QA,
    "XGBoost_QA_SHAP_pct": shap_qa_x / shap_qa_x.sum() * 100.0,
    "LightGBM_QA_SHAP_pct": shap_qa_l / shap_qa_l.sum() * 100.0,
    "XGBoost_G19_L1_SHAP_pct": shap_g19_x / shap_g19_x.sum() * 100.0,
    "LightGBM_G19_L1_SHAP_pct": shap_g19_l / shap_g19_l.sum() * 100.0,
}).to_csv(os.path.join(OUT_DIR, "treeshap_qa.csv"), index=False)

# Empirical institutional tier table (NO author-set v_tau!)
tier_desc = []
for t_name in ["Flagship Public", "Other Public", "Private", "International"]:
    mt = tiers24 == t_name
    tier_desc.append({
        "Tier": t_name,
        "N": int(mt.sum()),
        "Universities": int(H.loc[mt, "U"].nunique()),
        "Mean_lagged_fill": round(float(phi[mt].mean()), 3),
        "Mean_fill_2024": round(float(np.clip(d_true[mt] / S[mt], 0.25, 1.50).mean()), 3),
        "Median_fill_2024": round(float(np.median(d_true[mt] / S[mt])), 2),
        "Strict_exact_2024_pct": round(float(exact24[mt].mean() * 100), 1),
        "Near_fill_2024_pct": round(float(near24[mt].mean() * 100), 1),
        "Severe_phantom_pct": round(float(phantom_24[mt].mean() * 100), 1),
    })
pd.DataFrame(tier_desc).to_csv(os.path.join(OUT_DIR, "tier_summary_2024.csv"), index=False)

# =============================================================================
# 7. Unified Pooled 2023-2025 Retraining (Genuine 5-Fold University CV) & 2026 Projections
# =============================================================================
log("6. Running unified pooled 2023-2025 retraining (5-fold university CV) & 2026 projections with 90% CI ...")
# Strictly identical continuing-program inclusion rule: C_curr > 0, C_prev > 0, Q_curr > 0 -> exact 5,385 + 3,348 = 8,733!
X_pool_qa = np.vstack([X24_qa, X25_qa])
y_pool = np.concatenate([d_true, y25])
S_pool = np.concatenate([S, S25])
dp_pool = np.concatenate([d_prev, dp25])
z_pool = np.clip(np.log(y_pool / S_pool), *LOG_FILL_CLIP)
lj_pool = np.concatenate([ln_jump24, ln_jump25])
u_pool = np.concatenate([groups, u25])
yr_pool = np.concatenate([np.full(len(H), 2024), np.full(len(Hd), 2025)])

oof_pool_qa = np.zeros(len(y_pool))
oof_pool_hsoft = np.zeros(len(y_pool))
pool_w_folds = []
for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X_pool_qa, z_pool, u_pool)):
    st_p = fit_qa_stack(X_pool_qa[tr], z_pool[tr], S_pool[tr], y_pool[tr], u_pool[tr])
    qa_p_te, _ = predict_qa_stack(st_p, X_pool_qa[te], S_pool[te])
    oof_pool_qa[te] = qa_p_te
    hm_p = fit_hurdle_and_jump(X_pool_qa[tr], y_pool[tr], S_pool[tr], lj_pool[tr], u_pool[tr], st_p["inner"] @ st_p["w"])
    hp_te, _ = predict_hurdle_and_jump(hm_p, X_pool_qa[te], S_pool[te], lj_pool[te], qa_p_te)
    oof_pool_hsoft[te] = hp_te["H-Soft"]
    pool_w_folds.append(st_p["w"])

pool_cv_metrics = {
    "N_total": int(len(y_pool)),
    "N_2024": int(len(H)),
    "N_2025": int(len(Hd)),
    "universities": int(len(np.unique(u_pool))),
    "strict_exact_2024_pct": round(float(exact24.mean() * 100), 1),
    "near_fill_2024_pct": round(float(near24.mean() * 100), 1),
    "strict_exact_2025_pct": round(float(exact25.mean() * 100), 1),
    "near_fill_2025_pct": round(float(near25.mean() * 100), 1),
    "all_quota": metrics(y_pool, S_pool),
    "all_QA_Stack": metrics(y_pool, oof_pool_qa),
    "all_H_Soft": metrics(y_pool, oof_pool_hsoft),
    "DM_HSoft_vs_Quota_all": cluster_dm(y_pool, S_pool, oof_pool_hsoft, u_pool),
    "DM_HSoft_vs_Quota_sq_all": cluster_dm(y_pool, S_pool, oof_pool_hsoft, u_pool, squared=True),
    "y2025_quota": metrics(y_pool[yr_pool == 2025], S_pool[yr_pool == 2025]),
    "y2025_H_Soft": metrics(y_pool[yr_pool == 2025], oof_pool_hsoft[yr_pool == 2025]),
}

# Fit final pooled model on all 8,733 transitions AND a 2025-regime-only model (N=3,348) to show regime sensitivity for 2026
fin_pool_qa = fit_qa_stack(X_pool_qa, z_pool, S_pool, y_pool, u_pool)
fin_pool_hm = fit_hurdle_and_jump(X_pool_qa, y_pool, S_pool, lj_pool, u_pool, fin_pool_qa["inner"] @ fin_pool_qa["w"])
z25_only = np.clip(np.log(y25 / S25), *LOG_FILL_CLIP)
fin_25only_qa = fit_qa_stack(X25_qa, z25_only, S25, y25, u25)
fin_25only_hm = fit_hurdle_and_jump(X25_qa, y25, S25, ln_jump25, u25, fin_25only_qa["inner"] @ fin_25only_qa["w"])

# Prepare 2026 prospectus wave (all 5,755 rows across 257 universities; strictly lagged 2024->2025 full-year vacancies)
lab26 = [resolve_moet_cluster(m, p, "24_25") for m, p in zip(df26["M7"], df26["Program"])]
df26["cluster"], df26["g_job"], df26["tierM"] = zip(*lab26)
uni_med_q26 = df26.groupby("U")["Q_num"].median().to_dict()
uni_med_q25 = df25.groupby("U")["Q_num"].median().to_dict()
m7_med_q26 = df26.groupby("M7")["Q_num"].median().to_dict()

s26_eff = np.zeros(len(df26))
s26_imputed_flag = np.zeros(len(df26), dtype=bool)
for i, r in df26.iterrows():
    if pd.notna(r["Q_num"]) and r["Q_num"] > 0:
        s26_eff[i] = float(r["Q_num"])
    else:
        s26_imputed_flag[i] = True
        for cand in (r["Q_25"], r["C_25"], r["Q_24_fb"], r["C_24_fb"],
                     uni_med_q26.get(r["U"]), uni_med_q25.get(r["U"]), m7_med_q26.get(r["M7"]), 60.0):
            if pd.notna(cand) and cand > 0:
                s26_eff[i] = float(round(cand))
                break

df26["S_curr"] = s26_eff
df26["S_prev"] = df26["Q_25"].where(df26["Q_25"] > 0, df26["Q_24_fb"]).where(
    lambda s: s > 0, df26["S_curr"]
).clip(lower=1.0)
tier_fill_pool = pd.Series(y_pool / S_pool).groupby(np.concatenate([tiers24, tiers25])).median().to_dict()
dp26_raw = df26["C_25"].where(df26["C_25"] > 0, df26["C_24_fb"])
dp26 = np.where(
    pd.notna(dp26_raw) & (dp26_raw > 0), dp26_raw.fillna(0.0).values,
    df26["S_prev"].values * np.array([tier_fill_pool.get(t, 0.95) for t in df26["tier"]])
)
df26["peer26"] = peer_growth(df26, "S_curr", "S_prev")
uni_ex25_map = pd.Series(exact25.astype(float)).groupby(u25).mean().to_dict()
global_ex25 = float(exact25.mean())
has_q25_26 = (df26["Q_25"].fillna(0) > 0).values & (df26["C_25"].fillna(0) > 0).values
lag_ex26 = ((df26["C_25"].fillna(-1).values == df26["Q_25"].fillna(-2).values) & has_q25_26).astype(float)
q_same26 = ((df26["S_curr"].values == df26["Q_25"].fillna(-2).values) & (df26["Q_25"].fillna(0) > 0).values).astype(float)
ur26 = np.array([uni_ex25_map.get(u, uni_ex24_map.get(u, global_ex25)) for u in df26["U"]])

F26 = pd.DataFrame({
    "D_prev": dp26, "D_prev2": df26["C_24"].fillna(0.0).astype(float),
    "S_prev": df26["S_prev"].astype(float), "S_curr": df26["S_curr"].astype(float),
    "T": df26["T"].astype(float), "C": df26["C_cut"].astype(float),
    "g_job": df26["g_job"].astype(float), "tierM": df26["tierM"].astype(float),
    "top": df26["top"].astype(float), "pub": df26["pub"].astype(float),
    "priv": df26["priv"].astype(float), "intl": df26["intl"].astype(float),
    "peer": df26["peer26"].astype(float),
    "lag_exact": lag_ex26, "quota_same": q_same26, "uni_exact_rate_lag": ur26,
})
X26_qa = make_X(F26, "qa")
lj26 = np.clip(np.log(df26["S_curr"].values / np.maximum(dp26, 1.0)), -1.50, 2.00)
qa26, _ = predict_qa_stack(fin_pool_qa, X26_qa, df26["S_curr"].values)
hp26, _ = predict_hurdle_and_jump(fin_pool_hm, X26_qa, df26["S_curr"].values, lj26, qa26)
pred26_hsoft = np.maximum(0.0, hp26["H-Soft"])

# 2025-regime-only 2026 projection (trained strictly on post-reform 2025 wave)
qa26_25only, _ = predict_qa_stack(fin_25only_qa, X26_qa, df26["S_curr"].values)
hp26_25only, _ = predict_hurdle_and_jump(fin_25only_hm, X26_qa, df26["S_curr"].values, lj26, qa26_25only)
pred26_hsoft_25only = np.maximum(0.0, hp26_25only["H-Soft"])

# Within-regime cross-university bootstrap 90% CI (explicitly conditional on the pooled 2024-2025 mean regime,
# because T=2 observed transition waves cannot identify cross-year macro-shock variance) AND an explicit
# regime-mixture envelope spanning 2024-like and 2025-like aggregate residual shifts.
# ALSO diagnose median-to-sum aggregation bias by computing:
#   (a) macro-ratio-calibrated H-Soft national sum = (1 + agg_err_pool) * sum(pred26_hsoft)
#   (b) pooled conditional-mean exact-Tobit EV and Duan-smeared Cragg EV national sums.
u_pool_agg = pd.DataFrame({"U": u_pool, "yr": yr_pool, "y": y_pool, "p": oof_pool_hsoft}).groupby(["U", "yr"]).sum()
u_pool_rel = ((u_pool_agg["y"] - u_pool_agg["p"]) / np.maximum(u_pool_agg["p"], 1.0)).values
u_pool_rel_centered = u_pool_rel - float(np.mean(u_pool_rel))
agg_err_24 = float((y_pool[yr_pool == 2024].sum() - oof_pool_hsoft[yr_pool == 2024].sum()) / oof_pool_hsoft[yr_pool == 2024].sum())
agg_err_25 = float((y_pool[yr_pool == 2025].sum() - oof_pool_hsoft[yr_pool == 2025].sum()) / oof_pool_hsoft[yr_pool == 2025].sum())
agg_err_pool = float((y_pool.sum() - oof_pool_hsoft.sum()) / oof_pool_hsoft.sum())

pred26_tobit_ev, _ = fit_predict_tobit(X_pool_qa, z_pool, X26_qa, df26["S_curr"].values)
pred26_cragg_ev, _ = fit_predict_cragg(X_pool_qa, y_pool, S_pool, z_pool, X26_qa, df26["S_curr"].values)

u26_agg = pd.DataFrame({"U": df26["U"], "p": pred26_hsoft, "S": df26["S_curr"]}).groupby("U").sum()
u26_preds = u26_agg["p"].values
rng_b26 = np.random.default_rng(SEED)
B26 = 2000
boot_totals_26 = np.empty(B26)
boot_totals_26_macro = np.empty(B26)
for b in range(B26):
    s_c = rng_b26.choice(u_pool_rel_centered, size=len(u26_preds), replace=True)
    macro_shift = agg_err_24 if rng_b26.random() < 0.5 else agg_err_25
    boot_totals_26[b] = np.sum(np.maximum(0.0, u26_preds * (1.0 + s_c)))
    boot_totals_26_macro[b] = np.sum(np.maximum(0.0, u26_preds * (1.0 + s_c + macro_shift)))
ci26_lo, ci26_hi = float(np.percentile(boot_totals_26, 5.0)), float(np.percentile(boot_totals_26, 95.0))
ci26_mac_lo, ci26_mac_hi = float(np.percentile(boot_totals_26_macro, 5.0)), float(np.percentile(boot_totals_26_macro, 95.0))
pred26_hsoft_cal = float(pred26_hsoft.sum() * (1.0 + agg_err_pool))

proj_2026 = {
    "programs": int(len(df26)),
    "universities": int(df26["U"].nunique()),
    "published_quota_seats": int(round(df26.loc[~s26_imputed_flag, "S_curr"].sum())),
    "imputed_quota_seats": int(round(df26.loc[s26_imputed_flag, "S_curr"].sum())),
    "imputed_rows": int(s26_imputed_flag.sum()),
    "effective_seats": int(round(df26["S_curr"].sum())),
    "projected_intake_HSoft": int(round(pred26_hsoft.sum())),
    "projected_fill_pct": round(float(pred26_hsoft.sum() / df26["S_curr"].sum() * 100), 1),
    "projected_intake_HSoft_calibrated": int(round(pred26_hsoft_cal)),
    "projected_fill_HSoft_calibrated_pct": round(float(pred26_hsoft_cal / df26["S_curr"].sum() * 100), 1),
    "projected_intake_Tobit_EV": int(round(pred26_tobit_ev.sum())),
    "projected_fill_Tobit_EV_pct": round(float(pred26_tobit_ev.sum() / df26["S_curr"].sum() * 100), 1),
    "projected_intake_Cragg_EV": int(round(pred26_cragg_ev.sum())),
    "projected_fill_Cragg_EV_pct": round(float(pred26_cragg_ev.sum() / df26["S_curr"].sum() * 100), 1),
    "projected_intake_2025only": int(round(pred26_hsoft_25only.sum())),
    "projected_fill_2025only_pct": round(float(pred26_hsoft_25only.sum() / df26["S_curr"].sum() * 100), 1),
    "within_regime_90pct_CI_low": int(round(ci26_lo)),
    "within_regime_90pct_CI_high": int(round(ci26_hi)),
    "within_regime_fill_low_pct": round(float(ci26_lo / df26["S_curr"].sum() * 100), 1),
    "within_regime_fill_high_pct": round(float(ci26_hi / df26["S_curr"].sum() * 100), 1),
    "within_regime_cal_90pct_CI_low": int(round(ci26_lo * (1.0 + agg_err_pool))),
    "within_regime_cal_90pct_CI_high": int(round(ci26_hi * (1.0 + agg_err_pool))),
    "within_regime_cal_fill_low_pct": round(float(ci26_lo * (1.0 + agg_err_pool) / df26["S_curr"].sum() * 100), 1),
    "within_regime_cal_fill_high_pct": round(float(ci26_hi * (1.0 + agg_err_pool) / df26["S_curr"].sum() * 100), 1),
    "macro_regime_90pct_PI_low": int(round(ci26_mac_lo)),
    "macro_regime_90pct_PI_high": int(round(ci26_mac_hi)),
    "macro_regime_fill_low_pct": round(float(ci26_mac_lo / df26["S_curr"].sum() * 100), 1),
    "macro_regime_fill_high_pct": round(float(ci26_mac_hi / df26["S_curr"].sum() * 100), 1),
    "agg_rel_err_2024_pct": round(agg_err_24 * 100, 2),
    "agg_rel_err_2025_pct": round(agg_err_25 * 100, 2),
    "agg_rel_err_pooled_pct": round(agg_err_pool * 100, 2),
    "agg_overpred_vs_realized_pct": round(((1.0 / (1.0 + agg_err_pool)) - 1.0) * 100, 2),
}

# =============================================================================
# 8. Additional Domain & Statistical Robustness Checks (Round-4 Referee Requests)
# =============================================================================
log("7. Running directional FDR, Hansen (2011) MCS, field+region controls, 2023+2024 pooled check, phi_bar=1.03 censoring, and IPW ESS ...")

# (a) Directional (one-sided superiority: H1 MAE_model < MAE_quota) BH-FDR & Hansen (2011) MCS on 2024 census
cand_models_mcs = [
    "Published quota S_t", "0.95 x S_t", "Tier-median fill x S_t", "QA-15 (Huber, matched feat/loss)",
    "HLM random-intercept (REML)", "Censored L1 quantile", "Tobit (median)", "Tobit (exact mean)",
    "Cragg two-part (EV, Duan)", "QA-LightGBM (L1)", "QA-XGBoost (L1)", "QA-Stack", "Jump-QA", "H-Hard", "H-Soft",
]
sup_p_all, sup_psq_all, sup_names_all = [], [], []
for _, r in tab_census_now.iterrows():
    if pd.notna(r["DM_t_abs"]):
        sup_names_all.append(r["Model"])
        sup_p_all.append(float(stats.t.sf(r["DM_t_abs"], df=len(np.unique(groups)) - 1)))
        sup_psq_all.append(float(stats.t.sf(r["DM_t_sq"], df=len(np.unique(groups)) - 1)))
sup_q_all = dict(zip(sup_names_all, bh_fdr(sup_p_all)))
sup_qsq_all = dict(zip(sup_names_all, bh_fdr(sup_psq_all)))
cand_only = [nm for nm in cand_models_mcs if nm in sup_q_all]
sup_p_cand = [float(stats.t.sf(tab_census_now.set_index("Model").loc[nm, "DM_t_abs"], df=len(np.unique(groups)) - 1)) for nm in cand_only]
sup_psq_cand = [float(stats.t.sf(tab_census_now.set_index("Model").loc[nm, "DM_t_sq"], df=len(np.unique(groups)) - 1)) for nm in cand_only]
sup_q_cand = dict(zip(cand_only, bh_fdr(sup_p_cand)))
sup_qsq_cand = dict(zip(cand_only, bh_fdr(sup_psq_cand)))
mcs_mae_24 = model_confidence_set({nm: np.abs(d_true - oof[nm]) for nm in cand_models_mcs}, groups, alpha=0.10, B=1000)
mcs_sq_24 = model_confidence_set({nm: (d_true - oof[nm]) ** 2 for nm in cand_models_mcs}, groups, alpha=0.10, B=1000)

# (b) Broad MOET field cluster (K=9 + Tier3) + Geographic Region indicators added to X_qa
all_clusters = sorted(set(H["cluster"].dropna().unique()).union(set(Hd["cluster"].dropna().unique())))
all_regions = ["Northern Vietnam", "Southern Vietnam", "Central Vietnam"]
def add_field_region(X_base, df_src):
    cl_mat = np.column_stack([(df_src["cluster"].values == c).astype(float) for c in all_clusters])
    rg_mat = np.column_stack([(df_src["region"].values == r).astype(float) for r in all_regions])
    return np.hstack([X_base, cl_mat, rg_mat])

X24_qa_fr = add_field_region(X24_qa, H)
X25_qa_fr = add_field_region(X25_qa, Hd)
oof_qa_fr = np.zeros(N)
oof_hsoft_fr = np.zeros(N)
for k, (tr, te) in enumerate(fold_splits):
    st_fr = fit_generic_stack(X24_qa_fr[tr], z_fill[tr], S[tr], d_true[tr], groups[tr], LOG_FILL_CLIP, "l1_huber")
    qa_fr_te, _ = predict_generic_stack(st_fr, X24_qa_fr[te], S[te])
    oof_qa_fr[te] = qa_fr_te
    hm_fr = fit_hurdle_and_jump(X24_qa_fr[tr], d_true[tr], S[tr], ln_jump24[tr], groups[tr], st_fr["inner"] @ st_fr["w"])
    hp_fr_te, _ = predict_hurdle_and_jump(hm_fr, X24_qa_fr[te], S[te], ln_jump24[te], qa_fr_te)
    oof_hsoft_fr[te] = hp_fr_te["H-Soft"]
fin_qa_fr = fit_generic_stack(X24_qa_fr, z_fill, S, d_true, groups, LOG_FILL_CLIP, "l1_huber")
fin_hm_fr = fit_hurdle_and_jump(X24_qa_fr, d_true, S, ln_jump24, groups, fin_qa_fr["inner"] @ fin_qa_fr["w"])
qa25_fr, _ = predict_generic_stack(fin_qa_fr, X25_qa_fr, S25)
hp25_fr, _ = predict_hurdle_and_jump(fin_hm_fr, X25_qa_fr, S25, ln_jump25, qa25_fr)
# Matched Pillar II TreeSHAP with field+region controls (indices 5,6,7 are ln_Tuition, Cutoff_tier, Burden)
sh_fr = np.mean(np.abs(fin_qa_fr["models"][2].get_booster().predict(xgb.DMatrix(X24_qa_fr), pred_contribs=True)[:, :-1]), axis=0)
sh_fr_pct = sh_fr / sh_fr.sum() * 100.0
p2_fr_pct = float(sh_fr_pct[5] + sh_fr_pct[6] + sh_fr_pct[7])
field_fr_pct = float(sh_fr_pct[19:19+len(all_clusters)].sum())
reg_fr_pct = float(sh_fr_pct[19+len(all_clusters):].sum())

# (c) Streamlined pooled 2023+2024 training evaluated strictly out-of-time on 2025
Hd["rpeer25"] = peer_ratio(Hd, "S_curr", "C_24")
F25_red = F25.copy()
F25_red["r_peer"] = Hd["rpeer25"].astype(float)
X25_red = make_X(F25_red, "red")
X2324_red = np.vstack([X23_red, X24_red])
z2324_fill = np.concatenate([z23_fill, z_fill])
S2324 = np.concatenate([S23_tr, S])
y2324 = np.concatenate([d23_true, d_true])
lj2324 = np.concatenate([lj23_tr, ln_jump24])
u2324 = np.concatenate([groups[tr23], groups])
st_2324 = fit_generic_stack(X2324_red, z2324_fill, S2324, y2324, u2324, LOG_FILL_CLIP, "l1_huber")
hm_2324 = fit_hurdle_and_jump(X2324_red, y2324, S2324, lj2324, u2324, st_2324["inner"] @ st_2324["w"])
qa25_2324, _ = predict_generic_stack(st_2324, X25_red, S25)
hp25_2324, _ = predict_hurdle_and_jump(hm_2324, X25_red, S25, ln_jump25, qa25_2324)
_, tob25_2324 = fit_predict_tobit(X2324_red, z2324_fill, X25_red, S25)

# (d) Statutory tolerance phi_bar = 1.03 censoring check (ln(1.03) = 0.02956) for Tobit & Censored L1
C_103 = float(np.log(1.03))
oof_tob103_med, oof_tob103_ev, oof_clad103 = np.zeros(N), np.zeros(N), np.zeros(N)
for k, (tr, te) in enumerate(fold_splits):
    ev_t, md_t = fit_predict_tobit(X24_qa[tr], z_fill[tr], X24_qa[te], S[te], c_thresh=C_103)
    oof_tob103_ev[te], oof_tob103_med[te] = ev_t, md_t
    oof_clad103[te] = fit_predict_clad_l1(X24_qa[tr], z_fill[tr], X24_qa[te], S[te], c_thresh=C_103)
tob103_ev25, tob103_med25 = fit_predict_tobit(X24_qa, z_fill, X25_qa, S25, c_thresh=C_103)
clad103_25 = fit_predict_clad_l1(X24_qa, z_fill, X25_qa, S25, c_thresh=C_103)

# (e) IPW Weight Diagnostics & Kish Effective Sample Size (ESS)
def ess_stats(w, u_arr):
    w = np.asarray(w, dtype=float)
    ess_prog = float((w.sum() ** 2) / np.sum(w ** 2))
    uw = pd.Series(w).groupby(u_arr).mean().values
    ess_uni = float((uw.sum() ** 2) / np.sum(uw ** 2))
    return {
        "n_prog": int(len(w)), "ess_prog": round(ess_prog, 1),
        "n_uni": int(len(uw)), "ess_uni": round(ess_uni, 1),
        "w_min": round(float(uw.min()), 2), "w_median": round(float(np.median(uw)), 2), "w_max": round(float(uw.max()), 2),
    }

# (f) Round-6 targeted checks: (i) DNC/DVB/KTD C_i reclassification (25.5->16.5), (ii) near-fill D>=0.98*S hurdle,
#     (iii) widened log-fill winsorization [-2.50, 1.00], and (iv) 2025 conformal scale-shift diagnostic.
F24_fixc = F24.copy()
m_3priv = H["U"].isin(["DNC", "DVB", "KTD"]).values
F24_fixc.loc[m_3priv, "C"] = 16.5
X24_qa_fixc = make_X(F24_fixc, "qa")
oof_hsoft_fixc = np.zeros(N)
for k, (tr, te) in enumerate(fold_splits):
    st_fc = fit_qa_stack(X24_qa_fixc[tr], z_fill[tr], S[tr], d_true[tr], groups[tr])
    qa_fc_te, _ = predict_qa_stack(st_fc, X24_qa_fixc[te], S[te])
    hm_fc = fit_hurdle_and_jump(X24_qa_fixc[tr], d_true[tr], S[tr], ln_jump24[tr], groups[tr], st_fc["inner"] @ st_fc["w"])
    hp_fc_te, _ = predict_hurdle_and_jump(hm_fc, X24_qa_fixc[te], S[te], ln_jump24[te], qa_fc_te)
    oof_hsoft_fixc[te] = hp_fc_te["H-Soft"]
fin_qa_fixc = fit_qa_stack(X24_qa_fixc, z_fill, S, d_true, groups)
sh_fc = np.mean(np.abs(fin_qa_fixc["models"][2].get_booster().predict(xgb.DMatrix(X24_qa_fixc), pred_contribs=True)[:, :-1]), axis=0)
sh_fc_pct = sh_fc / sh_fc.sum() * 100.0
p2_fixc_pct = float(sh_fc_pct[5] + sh_fc_pct[6] + sh_fc_pct[7])
m_priv24 = (tiers24 == "Private")

# Near-fill hurdle target D >= 0.98 * S
oof_hsoft_nf98 = np.zeros(N)
for k, (tr, te) in enumerate(fold_splits):
    st_nf = fit_qa_stack(X24_qa[tr], z_fill[tr], S[tr], d_true[tr], groups[tr])
    qa_nf_te, _ = predict_qa_stack(st_nf, X24_qa[te], S[te])
    hm_nf = fit_hurdle_and_jump(X24_qa[tr], d_true[tr], S[tr], ln_jump24[tr], groups[tr], st_nf["inner"] @ st_nf["w"], near_thresh=0.98)
    hp_nf_te, _ = predict_hurdle_and_jump(hm_nf, X24_qa[te], S[te], ln_jump24[te], qa_nf_te)
    oof_hsoft_nf98[te] = hp_nf_te["H-Soft"]
hm_nf_all = fit_hurdle_and_jump(X24_qa, d_true, S, ln_jump24, groups, fin_qa["inner"] @ fin_qa["w"], near_thresh=0.98)
hp25_nf98, _ = predict_hurdle_and_jump(hm_nf_all, X25_qa, S25, ln_jump25, qa_25)

# Widened log-fill winsorization sensitivity [-2.50, 1.00]
WIDE_CLIP = (-2.50, 1.00)
z_fill_wide = np.clip(np.log(d_true / S), *WIDE_CLIP)
oof_qa_wide, oof_hsoft_wide = np.zeros(N), np.zeros(N)
for k, (tr, te) in enumerate(fold_splits):
    st_w = fit_generic_stack(X24_qa[tr], z_fill_wide[tr], S[tr], d_true[tr], groups[tr], WIDE_CLIP, "l1_huber")
    qa_w_te, _ = predict_generic_stack(st_w, X24_qa[te], S[te])
    oof_qa_wide[te] = qa_w_te
    hm_w = fit_hurdle_and_jump(X24_qa[tr], d_true[tr], S[tr], ln_jump24[tr], groups[tr], st_w["inner"] @ st_w["w"])
    hp_w_te, _ = predict_hurdle_and_jump(hm_w, X24_qa[te], S[te], ln_jump24[te], qa_w_te)
    oof_hsoft_wide[te] = hp_w_te["H-Soft"]

# Conformal scale-shift diagnostic (2024 vs 2025 clean)
sig24_est = np.maximum(CONFORMAL_SIGMA_FLOOR, np.exp(cf25_hsoft["sm"].predict(Z24_oof)))
sig25_est = np.maximum(CONFORMAL_SIGMA_FLOOR, np.exp(cf25_hsoft["sm"].predict(Z25[m_clean])))
conformal_shift_diag = {
    "mean_abs_phi_minus_1_2024": round(float(np.mean(np.abs(phi - 1.0))), 3),
    "mean_abs_phi_minus_1_2025_clean": round(float(np.mean(np.abs(phi25[m_clean] - 1.0))), 3),
    "share_lag_exact_2024_pct": round(float((np.abs(phi - 1.0) < 1e-6).mean() * 100), 1),
    "share_lag_exact_2025_clean_pct": round(float((np.abs(phi25[m_clean] - 1.0) < 1e-6).mean() * 100), 1),
    "mean_sigma_2024": round(float(np.mean(sig24_est)), 2),
    "mean_sigma_2025_clean": round(float(np.mean(sig25_est)), 2),
}

# (g) Round-7 targeted checks:
#     (i) Widened Y_{i,t} clipping [-2.50, 2.00] for G-19 (2024 CV + 2025 Panel C)
#     (ii) Interior-only (D < S) ML hurdle (Cragg-ML: 2024 CV, 2025 OOT, 2026 national sum)
#     (iii) Lagged t-1 vacancy check on ex-ante E0 & Macro OLS (2024 CV + 2025 all-matched)
#     (iv) Poisson GLM with ln(S) offset & S_{i,t}-weighted log-ratio QA-Stack / H-Soft (2024 CV + 2025 OOT)
#     (v) Nadeau & Bengio (2003) CV-fold-overlap corrected t-test on 2024 H-Soft vs S_t

# (i) Widened Y clipping for G-19
WIDE_Y_CLIP = (-2.50, 2.00)
y_grow_wide = np.clip(np.log(d_true / d_prev), *WIDE_Y_CLIP)
oof_g19_wide = np.zeros(N)
for k, (tr, te) in enumerate(fold_splits):
    st_gw = fit_generic_stack(X24_qa[tr], y_grow_wide[tr], d_prev[tr], d_true[tr], groups[tr], WIDE_Y_CLIP, "l1_huber")
    oof_g19_wide[te], _ = predict_generic_stack(st_gw, X24_qa[te], d_prev[te])
fin_g19_wide = fit_generic_stack(X24_qa, y_grow_wide, d_prev, d_true, groups, WIDE_Y_CLIP, "l1_huber")
g19_wide_25, _ = predict_generic_stack(fin_g19_wide, X25_qa, dp25)

# (ii) Interior-only (D < S) ML hurdle (Cragg-ML)
def fit_cragg_ml(Xtr, dtr, Str, ztr, grp_tr):
    bind = (dtr >= Str).astype(int)
    clf = make_clf().fit(Xtr, bind)
    u_mask = dtr < Str
    st_u = fit_qa_stack(Xtr[u_mask], ztr[u_mask], Str[u_mask], dtr[u_mask], grp_tr[u_mask])
    return {"clf": clf, "st_u": st_u}

def predict_cragg_ml(cm, X, S_curr):
    p = cm["clf"].predict_proba(X)[:, 1]
    du, _ = predict_qa_stack(cm["st_u"], X, S_curr)
    du = np.minimum(du, S_curr)
    return p * S_curr + (1.0 - p) * du

oof_cragg_ml = np.zeros(N)
for k, (tr, te) in enumerate(fold_splits):
    cm_k = fit_cragg_ml(X24_qa[tr], d_true[tr], S[tr], z_fill[tr], groups[tr])
    oof_cragg_ml[te] = predict_cragg_ml(cm_k, X24_qa[te], S[te])
fin_cragg_ml = fit_cragg_ml(X24_qa, d_true, S, z_fill, groups)
cragg_ml_25 = predict_cragg_ml(fin_cragg_ml, X25_qa, S25)
fin_pool_cragg_ml = fit_cragg_ml(X_pool_qa, y_pool, S_pool, z_pool, u_pool)
pred26_cragg_ml = np.maximum(0.0, predict_cragg_ml(fin_pool_cragg_ml, X26_qa, df26["S_curr"].values))

# Tier-stratified 2026 aggregate projections across the 257 prospectus-reporting universities
proj_2026_by_tier = []
for _t26 in ["Flagship Public", "Other Public", "Private", "International"]:
    _m26 = (df26["tier"].values == _t26)
    _seats = float(df26.loc[_m26, "S_curr"].sum())
    _hcal = float(pred26_hsoft[_m26].sum() * (1.0 + agg_err_pool))
    _cml = float(pred26_cragg_ml[_m26].sum())
    _cev = float(pred26_cragg_ev[_m26].sum())
    _tev = float(pred26_tobit_ev[_m26].sum())
    proj_2026_by_tier.append({
        "Tier": _t26,
        "Programs": int(_m26.sum()),
        "Universities": int(df26.loc[_m26, "U"].nunique()),
        "Effective_seats": int(round(_seats)),
        "HSoft_cal": int(round(_hcal)),
        "HSoft_cal_fill_pct": round(_hcal / max(_seats, 1.0) * 100.0, 1),
        "Cragg_ML": int(round(_cml)),
        "Cragg_ML_fill_pct": round(_cml / max(_seats, 1.0) * 100.0, 1),
        "Cragg_EV": int(round(_cev)),
        "Cragg_EV_fill_pct": round(_cev / max(_seats, 1.0) * 100.0, 1),
        "Tobit_EV": int(round(_tev)),
        "Tobit_EV_fill_pct": round(_tev / max(_seats, 1.0) * 100.0, 1),
    })
proj_2026["by_tier"] = proj_2026_by_tier

# (iii) Strictly lagged t-1 vacancies are now primary for autumn ex-ante models (X24_exa, X24_macro, X25_exa, X25_macro)
oof_e0_lj = oof["E0: Ex-ante stack"]
oof_ols_lj = oof["Macro OLS (3-var)"]
e0_25_lj = e0_25
ols_25_lj = pred25["Macro OLS (3-var)"]

# Empirical fill-ratio distributions across 2023, 2024, and 2025 for Figure 2
def summarize_fill_bins(d_arr, s_arr):
    r = d_arr / s_arr
    n = len(r)
    ex = np.isclose(d_arr, s_arr, atol=1e-9)
    bins = [
        ("<0.50", float((r < 0.50).mean() * 100)),
        ("0.50-0.80", float(((r >= 0.50) & (r < 0.80)).mean() * 100)),
        ("0.80-0.98", float(((r >= 0.80) & (r < 0.98)).mean() * 100)),
        ("0.98-<1.00", float(((r >= 0.98) & (~ex) & (r < 1.0)).mean() * 100)),
        ("Exact 1.00", float(ex.mean() * 100)),
        ("(1.00, 1.05]", float(((~ex) & (r > 1.0) & (r <= 1.05)).mean() * 100)),
        (">1.05", float((r > 1.05).mean() * 100)),
    ]
    return {
        "N": int(n),
        "bins": {k: round(v, 2) for k, v in bins},
        "median": round(float(np.median(r)), 3),
        "q10": round(float(np.percentile(r, 10)), 3),
        "q25": round(float(np.percentile(r, 25)), 3),
        "q75": round(float(np.percentile(r, 75)), 3),
        "severe_lt70_pct": round(float((r < 0.70).mean() * 100), 1),
        "exact_pct": round(float(ex.mean() * 100), 1),
    }

m23_q = df23["C_num"].notna() & (df23["C_num"] > 0) & df23["Q_num"].notna() & (df23["Q_num"] > 0)
fill_dist_2023_2025 = {
    "2023_all": summarize_fill_bins(df23.loc[m23_q, "C_num"].values.astype(float), df23.loc[m23_q, "Q_num"].values.astype(float)),
    "2024_census": summarize_fill_bins(d_true, S),
    "2025_clean": summarize_fill_bins(y25[m_clean], S25[m_clean]),
    "2025_all": summarize_fill_bins(y25, S25),
    "by_tier_2024": {
        t: summarize_fill_bins(d_true[tiers24 == t], S[tiers24 == t])
        for t in ["Flagship Public", "Other Public", "Private", "International"]
        if (tiers24 == t).sum() > 0
    },
    "by_tier_2025_clean": {
        t: summarize_fill_bins(y25[m_clean & (tiers25 == t)], S25[m_clean & (tiers25 == t)])
        for t in ["Flagship Public", "Other Public", "Private", "International"]
        if (m_clean & (tiers25 == t)).sum() > 0
    },
}

# (iv) Poisson GLM with ln(S) offset (PoissonRegressor on D/S with sample_weight=S) & S-weighted log-ratio QA/H-Soft
def fit_predict_poisson_offset(Xtr, dtr, Str, Xte, Ste):
    sc = StandardScaler().fit(Xtr)
    Xs_tr, Xs_te = sc.transform(Xtr), sc.transform(Xte)
    pr = PoissonRegressor(alpha=1.0, max_iter=500).fit(Xs_tr, np.clip(dtr / Str, 0.05, 1.50), sample_weight=Str)
    return Ste * np.clip(pr.predict(Xs_te), np.exp(-1.50), 1.0)

def fit_qa_stack_weighted(X, z, S_curr, d_true, grp):
    inner = np.zeros((len(z), 6))
    for itr, ival in GroupKFold(n_splits=4).split(X, z, grp):
        for j, mod in enumerate(make_qa_models()):
            if hasattr(mod, "steps"):
                mod.fit(X[itr], z[itr], huberregressor__sample_weight=S_curr[itr])
            else:
                mod.fit(X[itr], z[itr], sample_weight=S_curr[itr])
            inner[ival, j] = S_curr[ival] * np.exp(np.clip(mod.predict(X[ival]), *LOG_FILL_CLIP))
    w = solve_convex_simplex(inner, d_true)
    models = make_qa_models()
    for mod in models:
        if hasattr(mod, "steps"):
            mod.fit(X, z, huberregressor__sample_weight=S_curr)
        else:
            mod.fit(X, z, sample_weight=S_curr)
    return {"w": w, "inner": inner, "models": models}

oof_pois, oof_qaw, oof_hsoft_w = np.zeros(N), np.zeros(N), np.zeros(N)
for k, (tr, te) in enumerate(fold_splits):
    oof_pois[te] = fit_predict_poisson_offset(X24_qa[tr], d_true[tr], S[tr], X24_qa[te], S[te])
    stw = fit_qa_stack_weighted(X24_qa[tr], z_fill[tr], S[tr], d_true[tr], groups[tr])
    qw_te, _ = predict_qa_stack(stw, X24_qa[te], S[te])
    oof_qaw[te] = qw_te
    hmw = fit_hurdle_and_jump(X24_qa[tr], d_true[tr], S[tr], ln_jump24[tr], groups[tr], stw["inner"] @ stw["w"])
    hpw, _ = predict_hurdle_and_jump(hmw, X24_qa[te], S[te], ln_jump24[te], qw_te)
    oof_hsoft_w[te] = hpw["H-Soft"]
pois_25 = fit_predict_poisson_offset(X24_qa, d_true, S, X25_qa, S25)
fin_stw = fit_qa_stack_weighted(X24_qa, z_fill, S, d_true, groups)
qaw_25, _ = predict_qa_stack(fin_stw, X25_qa, S25)
fin_hmw = fit_hurdle_and_jump(X24_qa, d_true, S, ln_jump24, groups, fin_stw["inner"] @ fin_stw["w"])
hpw_25, _ = predict_hurdle_and_jump(fin_hmw, X25_qa, S25, ln_jump25, qaw_25)

# (v) Nadeau & Bengio (2003) CV-fold-overlap corrected resampled t-test (K=5, n_te/n_tr = 1/4 -> factor = 1/5 + 1/4 = 0.45)
fold_d_abs, fold_d_sq = [], []
for k, (tr, te) in enumerate(fold_splits):
    fold_d_abs.append(float(np.mean(np.abs(d_true[te] - S[te]) - np.abs(d_true[te] - oof["H-Soft"][te]))))
    fold_d_sq.append(float(np.mean((d_true[te] - S[te]) ** 2 - (d_true[te] - oof["H-Soft"][te]) ** 2)))
def nb_ttest(diffs):
    arr = np.asarray(diffs, dtype=float)
    K = len(arr)
    se = np.sqrt((1.0 / K + 1.0 / (K - 1)) * np.var(arr, ddof=1))
    t = float(np.mean(arr) / se) if se > 0 else float("nan")
    p = float(2.0 * stats.t.sf(abs(t), df=K - 1)) if np.isfinite(t) else float("nan")
    return {"mean_diff": round(float(np.mean(arr)), 3), "t_NB": round(t, 2), "p_NB": round(p, 4), "fold_diffs": [round(x, 2) for x in arr]}

# Exact-fill classifier probability calibration diagnostics (Brier score, calibration-in-the-large, calibration slope/intercept)
def clf_cal_diag(y_bin, p_hat):
    y_b = np.asarray(y_bin, dtype=float)
    p_c = np.clip(np.asarray(p_hat, dtype=float), 1e-4, 1.0 - 1e-4)
    brier = float(np.mean((p_c - y_b) ** 2))
    base = float(np.mean(y_b))
    b_clim = base * (1.0 - base)
    bss = float(1.0 - brier / b_clim) if b_clim > 0 else float("nan")
    logit_p = np.log(p_c / (1.0 - p_c)).reshape(-1, 1)
    if len(np.unique(y_b)) >= 2:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500).fit(logit_p, y_b.astype(int))
        slope = float(lr.coef_[0, 0])
        icpt = float(lr.intercept_[0])
    else:
        slope, icpt = float("nan"), float("nan")
    return {
        "base_rate_pct": round(base * 100.0, 1),
        "mean_pred_pct": round(float(np.mean(p_c)) * 100.0, 1),
        "cal_in_large_pp": round((base - float(np.mean(p_c))) * 100.0, 1),
        "brier": round(brier, 4),
        "brier_clim": round(b_clim, 4),
        "brier_skill": round(bss, 3),
        "cal_intercept": round(icpt, 2),
        "cal_slope": round(slope, 2),
    }

classifier_calibration = {
    "census_2024": clf_cal_diag(exact24, oof_p_exact),
    "holdout_2025_clean": clf_cal_diag(exact25[m_clean], p_ex25[m_clean]),
    "holdout_2025_all": clf_cal_diag(exact25, p_ex25),
}

# 2025 seat-weighted fill paradox decomposition (retained vs dropped universities + overshoot share)
ret_unis_25 = set(Hd["U"].unique()).intersection(set(H["U"].unique()))
m_ret_24 = H["U"].isin(ret_unis_25).values
m_ret_25 = Hd["U"].isin(ret_unis_25).values
fill_paradox_2025 = {
    "n_retained_unis": int(len(ret_unis_25)),
    "n_dropped_unis": int(len(set(H["U"].unique()) - ret_unis_25)),
    "sw_fill_2024_all_census_pct": round(float(d_true.sum() / S.sum() * 100.0), 1),
    "sw_fill_2024_retained_pct": round(float(d_true[m_ret_24].sum() / S[m_ret_24].sum() * 100.0), 1),
    "sw_fill_2024_dropped_pct": round(float(d_true[~m_ret_24].sum() / S[~m_ret_24].sum() * 100.0), 1) if (~m_ret_24).any() else float("nan"),
    "sw_fill_2025_retained_all_pct": round(float(y25[m_ret_25].sum() / S25[m_ret_25].sum() * 100.0), 1),
    "sw_fill_2025_retained_clean_pct": round(float(y25[m_ret_25 & m_clean].sum() / S25[m_ret_25 & m_clean].sum() * 100.0), 1),
    "overshoot_gt105_2024_pct": round(float(((d_true / S) > 1.05).mean() * 100.0), 1),
    "overshoot_gt105_2025_all_pct": round(float(((y25 / S25) > 1.05).mean() * 100.0), 1),
    "overshoot_gt105_2025_clean_pct": round(float(((y25[m_clean] / S25[m_clean]) > 1.05).mean() * 100.0), 1),
}

# Empirical-Bayes BLUP 2025 OOT check for REML HLM (adding u_hat_g for the 157 returning 2024 universities)
# Also compute unconditional null (intercept-only) REML ICC on 2024 census for transparent comparison
try:
    _mdf_null = sm_mixed.MixedLM(endog=np.minimum(z_fill, 0.0), exog=np.ones((len(z_fill), 1)), groups=groups).fit(
        reml=True, method=["powell", "bfgs"], maxiter=200, disp=False
    )
    _vu_n = float(np.asarray(_mdf_null.cov_re).ravel()[0])
    hlm_null_icc_24 = round(_vu_n / max(_vu_n + float(_mdf_null.scale), 1e-9), 3)
except Exception:
    hlm_null_icc_24 = float("nan")
hlm_blup_25, hlm_full24_icc = fit_predict_hlm(X24_qa, z_fill, groups, X25_qa, S25, grp_te=u25)
hlm_blup_2025 = {
    "null_24_icc": hlm_null_icc_24,
    "cv_fold_iccs": [round(float(x), 3) for x in hlm_iccs],
    "full24_icc": round(float(hlm_full24_icc), 3) if np.isfinite(hlm_full24_icc) else float("nan"),
    "holdout25_clean_HLM_BLUP": metrics(y25[m_clean], hlm_blup_25[m_clean]),
    "holdout25_clean_DM_abs": cluster_dm(y25[m_clean], S25[m_clean], hlm_blup_25[m_clean], u25[m_clean], squared=False),
    "holdout25_clean_DM_sq": cluster_dm(y25[m_clean], S25[m_clean], hlm_blup_25[m_clean], u25[m_clean], squared=True),
    "holdout25_all_HLM_BLUP": metrics(y25, hlm_blup_25),
    "holdout25_all_DM_abs": cluster_dm(y25, S25, hlm_blup_25, u25, squared=False),
    "holdout25_all_DM_sq": cluster_dm(y25, S25, hlm_blup_25, u25, squared=True),
}

# Pure single-factor target check: QA-19-nomono (identical 19 features, 6 L1+Huber learners, zero monotonicity)
# directly comparable 1-factor-at-a-time against G-19 (widened clip [-2.50, 2.00])
oof_qa19_nomono = np.zeros(N)
for k, (tr, te) in enumerate(fold_splits):
    st_qn = fit_generic_stack(X24_qa[tr], z_fill[tr], S[tr], d_true[tr], groups[tr], LOG_FILL_CLIP, "l1_huber")
    oof_qa19_nomono[te], _ = predict_generic_stack(st_qn, X24_qa[te], S[te])
qa19_nomono_check = {
    "census_QA19_nomono": metrics(d_true, oof_qa19_nomono),
    "census_QA19_nomono_CI": list(cluster_boot_mae(np.abs(d_true - oof_qa19_nomono), groups)),
    "census_QA19_nomono_DM_abs": cluster_dm(d_true, S, oof_qa19_nomono, groups, squared=False),
    "census_QA19_nomono_DM_sq": cluster_dm(d_true, S, oof_qa19_nomono, groups, squared=True),
    "vs_G19_wide_DM_abs": cluster_dm(d_true, oof_g19_wide, oof_qa19_nomono, groups, squared=False),
    "vs_G19_wide_DM_sq": cluster_dm(d_true, oof_g19_wide, oof_qa19_nomono, groups, squared=True),
}

# Tabulated Exact 1-to-1 Linkage Sensitivity (2024 N=3,801; 2025 grain-consistent N=1,240)
m24_1to1 = (H["match_type"].values == "1to1_um7")
m25_1to1_clean = m_clean & (Hd["match_type"].values == "1to1_um7")
def eval_subset_models(y_arr, S_arr, u_arr, pred_map):
    res = {"N": int(len(y_arr)), "unis": int(len(np.unique(u_arr)))}
    for nm, pr in pred_map.items():
        res[nm] = {
            **metrics(y_arr, pr),
            "DM_abs": list(cluster_dm(y_arr, S_arr, pr, u_arr, squared=False)) if nm != "Quota" else [float("nan"), float("nan")],
            "DM_sq": list(cluster_dm(y_arr, S_arr, pr, u_arr, squared=True)) if nm != "Quota" else [float("nan"), float("nan")],
        }
    return res

exact_1to1_linkage = {
    "census_2024": eval_subset_models(d_true[m24_1to1], S[m24_1to1], groups[m24_1to1], {
        "Quota": S[m24_1to1], "G0": oof["G0: Growth stack"][m24_1to1],
        "Tobit": oof["Tobit (median)"][m24_1to1], "QA-Stack": oof["QA-Stack"][m24_1to1], "H-Soft": oof["H-Soft"][m24_1to1],
    }),
    "holdout_2025_clean": eval_subset_models(y25[m25_1to1_clean], S25[m25_1to1_clean], u25[m25_1to1_clean], {
        "Quota": S25[m25_1to1_clean], "G0": pred25["G0: Growth stack"][m25_1to1_clean],
        "Tobit": pred25["Tobit (median)"][m25_1to1_clean], "QA-Stack": pred25["QA-Stack"][m25_1to1_clean], "H-Soft": pred25["H-Soft"][m25_1to1_clean],
    }),
}

# University-by-Broad-Field (u, f) Aggregation Check (testing Eq. 1 Circular 03/2022 sibling-major seat reallocation)
def eval_broad_field_agg(df_src, y_arr, S_arr, pred_map):
    bf = df_src["M7"].astype(str).str[:3].replace("", "UNK").values
    tmp = pd.DataFrame({"U": df_src["U"].values, "BF": bf, "D": y_arr, "S": S_arr})
    for nm, pr in pred_map.items():
        tmp[nm] = pr
    agg = tmp.groupby(["U", "BF"], as_index=False).sum(numeric_only=True)
    y_a, S_a, u_a = agg["D"].values, agg["S"].values, agg["U"].values
    out_bf = {
        "n_programs": int(len(tmp)), "n_uf_cells": int(len(agg)), "n_unis": int(len(np.unique(u_a))),
        "prog_gt105_pct": round(float(((y_arr / S_arr) > 1.05).mean() * 100.0), 1),
        "uf_gt105_pct": round(float(((y_a / S_a) > 1.05).mean() * 100.0), 1),
        "prog_gt120_pct": round(float(((y_arr / S_arr) > 1.20).mean() * 100.0), 1),
        "uf_gt120_pct": round(float(((y_a / S_a) > 1.20).mean() * 100.0), 1),
    }
    for nm in ["Quota", "G0", "Tobit", "QA-Stack", "H-Soft"]:
        pr = S_a if nm == "Quota" else agg[nm].values
        out_bf[nm] = {
            **metrics(y_a, pr),
            "DM_abs": list(cluster_dm(y_a, S_a, pr, u_a, squared=False)) if nm != "Quota" else [float("nan"), float("nan")],
            "DM_sq": list(cluster_dm(y_a, S_a, pr, u_a, squared=True)) if nm != "Quota" else [float("nan"), float("nan")],
        }
    return out_bf

broad_field_uf_agg = {
    "census_2024": eval_broad_field_agg(H, d_true, S, {
        "G0": oof["G0: Growth stack"], "Tobit": oof["Tobit (median)"],
        "QA-Stack": oof["QA-Stack"], "H-Soft": oof["H-Soft"],
    }),
    "holdout_2025_clean": eval_broad_field_agg(Hd.loc[m_clean].reset_index(drop=True), y25[m_clean], S25[m_clean], {
        "G0": pred25["G0: Growth stack"][m_clean], "Tobit": pred25["Tobit (median)"][m_clean],
        "QA-Stack": pred25["QA-Stack"][m_clean], "H-Soft": pred25["H-Soft"][m_clean],
    }),
}

# Re-run 90% Hansen (2011) MCS AND synchronize directional BH-FDR over the exact 16-model MCS (15 non-ref) & all 29 Table-4 rows
mcs_dict_abs = {nm: np.abs(d_true - oof[nm]) for nm in cand_models_mcs}
mcs_dict_abs["Cragg-ML"] = np.abs(d_true - oof_cragg_ml)
mcs_dict_sq = {nm: (d_true - oof[nm]) ** 2 for nm in cand_models_mcs}
mcs_dict_sq["Cragg-ML"] = (d_true - oof_cragg_ml) ** 2
mcs_mae_24 = model_confidence_set(mcs_dict_abs, groups, alpha=0.10, B=1000)
mcs_sq_24 = model_confidence_set(mcs_dict_sq, groups, alpha=0.10, B=1000)

_df_24 = len(np.unique(groups)) - 1
_t_g19w_abs, _ = cluster_dm(d_true, S, oof_g19_wide, groups, squared=False)
_t_g19w_sq, _ = cluster_dm(d_true, S, oof_g19_wide, groups, squared=True)
_t_cml_abs, _ = cluster_dm(d_true, S, oof_cragg_ml, groups, squared=False)
_t_cml_sq, _ = cluster_dm(d_true, S, oof_cragg_ml, groups, squared=True)
_names_all29 = sup_names_all + ["G-19 (widened clip)", "Cragg-ML"]
_p_all29 = sup_p_all + [float(stats.t.sf(_t_g19w_abs, df=_df_24)), float(stats.t.sf(_t_cml_abs, df=_df_24))]
_psq_all29 = sup_psq_all + [float(stats.t.sf(_t_g19w_sq, df=_df_24)), float(stats.t.sf(_t_cml_sq, df=_df_24))]
sup_q_all29 = dict(zip(_names_all29, bh_fdr(_p_all29)))
sup_qsq_all29 = dict(zip(_names_all29, bh_fdr(_psq_all29)))
_cand15 = cand_only + ["Cragg-ML"]
_p_cand15 = sup_p_cand + [float(stats.t.sf(_t_cml_abs, df=_df_24))]
_psq_cand15 = sup_psq_cand + [float(stats.t.sf(_t_cml_sq, df=_df_24))]
sup_q_cand15 = dict(zip(_cand15, bh_fdr(_p_cand15)))
sup_qsq_cand15 = dict(zip(_cand15, bh_fdr(_psq_cand15)))

# Finite-sample Wild Cluster Bootstrap (Rademacher B=2,000 + Webb 6-point) across tier subgroups
wcb_small_clusters = {"census_2024": {}, "holdout_2025_clean": {}, "holdout_2025_all": {}}
for _lbl, _y, _S, _p, _g, _t_arr, _msk in [
    ("census_2024", d_true, S, oof["H-Soft"], groups, tiers24, np.ones(N, dtype=bool)),
    ("holdout_2025_clean", y25, S25, pred25["H-Soft"], u25, tiers25, m_clean),
    ("holdout_2025_all", y25, S25, pred25["H-Soft"], u25, tiers25, np.ones(len(y25), dtype=bool)),
]:
    for _tn in ["Flagship Public", "Other Public", "Private", "International"]:
        _mt = _msk & (_t_arr == _tn)
        if _mt.sum() == 0:
            continue
        _G = int(len(np.unique(_g[_mt])))
        _ta, _pa = cluster_dm(_y[_mt], _S[_mt], _p[_mt], _g[_mt], squared=False)
        _, _ps = cluster_dm(_y[_mt], _S[_mt], _p[_mt], _g[_mt], squared=True)
        _, _par = wild_cluster_dm(_y[_mt], _S[_mt], _p[_mt], _g[_mt], squared=False, B=2000, weights_type="rademacher", seed=SEED)
        _, _psr = wild_cluster_dm(_y[_mt], _S[_mt], _p[_mt], _g[_mt], squared=True, B=2000, weights_type="rademacher", seed=SEED)
        _, _paw = wild_cluster_dm(_y[_mt], _S[_mt], _p[_mt], _g[_mt], squared=False, B=2000, weights_type="webb", seed=SEED)
        _, _psw = wild_cluster_dm(_y[_mt], _S[_mt], _p[_mt], _g[_mt], squared=True, B=2000, weights_type="webb", seed=SEED)
        _rec = {
            "N": int(_mt.sum()), "G": _G,
            "DM_t_abs": round(_ta, 2) if np.isfinite(_ta) else float("nan"),
            "p_asym_abs": round(_pa, 4) if np.isfinite(_pa) else float("nan"),
            "p_asym_sq": round(_ps, 4) if np.isfinite(_ps) else float("nan"),
            "p_wcb_rad_abs": round(_par, 4) if np.isfinite(_par) else float("nan"),
            "p_wcb_rad_sq": round(_psr, 4) if np.isfinite(_psr) else float("nan"),
            "p_wcb_webb_abs": round(_paw, 4) if np.isfinite(_paw) else float("nan"),
            "p_wcb_webb_sq": round(_psw, 4) if np.isfinite(_psw) else float("nan"),
        }
        if _G <= 11:
            _, _pae = wild_cluster_dm(_y[_mt], _S[_mt], _p[_mt], _g[_mt], squared=False, weights_type="rademacher_exact", seed=SEED)
            _, _pse = wild_cluster_dm(_y[_mt], _S[_mt], _p[_mt], _g[_mt], squared=True, weights_type="rademacher_exact", seed=SEED)
            _rec["p_wcb_exact_abs"] = round(_pae, 4) if np.isfinite(_pae) else float("nan")
            _rec["p_wcb_exact_sq"] = round(_pse, 4) if np.isfinite(_pse) else float("nan")
        wcb_small_clusters[_lbl][_tn] = _rec

def _lin13_pair(y_a, g_a, p_ols3, p_r13, p_e0):
    ta, pa = cluster_dm(y_a, p_r13, p_e0, g_a, squared=False)
    ts, ps = cluster_dm(y_a, p_r13, p_e0, g_a, squared=True)
    return {
        "Linear-13 (Ridge)": {**metrics(y_a, p_r13), "CI": list(cluster_boot_mae(np.abs(y_a - p_r13), g_a))},
        "E0_vs_Linear-13 (Ridge)": {"t_abs": round(ta, 2), "p_abs": round(pa, 4), "t_sq": round(ts, 2), "p_sq": round(ps, 4)},
    }

exante_linear13 = {
    "census_2024": _lin13_pair(d_true, groups, oof["Macro OLS (3-var)"], oof["Linear-13 (Ridge)"], oof["E0: Ex-ante stack"]),
    "holdout_2025_all": _lin13_pair(y25, u25, pred25["Macro OLS (3-var)"], pred25["Linear-13 (Ridge)"], pred25["E0: Ex-ante stack"]),
    "holdout_2025_clean": _lin13_pair(y25[m_clean], u25[m_clean], pred25["Macro OLS (3-var)"][m_clean], pred25["Linear-13 (Ridge)"][m_clean], pred25["E0: Ex-ante stack"][m_clean]),
}

attrition_2026_audit = {
    "rows": [r for r in attr_rows if r["Sample"] == "2026 prospectus wave"],
    "overlap": {
        "n_2026_unis": int(len(u26_set)),
        "n_2024_census_unis": int(len(u24_census_set)),
        "n_2024_census_reported_2026": int(len(u24_census_set & u26_set)),
        "n_2024_census_nonreporting_2026": int(len(u24_census_set - u26_set)),
        "n_2026_new_not_in_2024_census": int(len(u26_set - u24_census_set)),
    },
}

# Round-16 checks: Iterative Powell (1984) CLAD, asymmetric pinball loss (2:1 & 3:1), MNAR tipping bounds, tier-specific 2026 calibration
oof_pclad = np.zeros(N)
for _tr, _te in fold_splits:
    oof_pclad[_te] = fit_predict_powell_clad(X24_qa[_tr], z_fill[_tr], X24_qa[_te], S[_te])
p25_pclad = fit_predict_powell_clad(X24_qa, z_fill, X25_qa, S25)
powell_clad_iterative = {
    "census_2024": {**metrics(d_true, oof_pclad), "DM_abs": list(cluster_dm(d_true, S, oof_pclad, groups, squared=False)), "DM_sq": list(cluster_dm(d_true, S, oof_pclad, groups, squared=True))},
    "holdout_2025_all": {**metrics(y25, p25_pclad), "DM_abs": list(cluster_dm(y25, S25, p25_pclad, u25, squared=False)), "DM_sq": list(cluster_dm(y25, S25, p25_pclad, u25, squared=True))},
    "holdout_2025_clean": {**metrics(y25[m_clean], p25_pclad[m_clean]), "DM_abs": list(cluster_dm(y25[m_clean], S25[m_clean], p25_pclad[m_clean], u25[m_clean], squared=False)), "DM_sq": list(cluster_dm(y25[m_clean], S25[m_clean], p25_pclad[m_clean], u25[m_clean], squared=True))},
}

asymmetric_pinball_loss = {}
for _sl, _ya, _Sa, _ga, _pm in [
    ("census_2024", d_true, S, groups, {"Published quota S_t": S, "G0: Growth stack": oof["G0: Growth stack"], "Tobit (median)": oof["Tobit (median)"], "Capped L1": oof["Censored L1 quantile"], "QA-Stack": oof["QA-Stack"], "Cragg-ML": oof_cragg_ml, "H-Soft": oof["H-Soft"]}),
    ("holdout_2025_all", y25, S25, u25, {"Published quota S_t": S25, "G0: Growth stack": pred25["G0: Growth stack"], "Tobit (median)": pred25["Tobit (median)"], "Capped L1": pred25["Censored L1 quantile"], "QA-Stack": pred25["QA-Stack"], "Cragg-ML": cragg_ml_25, "H-Soft": pred25["H-Soft"]}),
]:
    asymmetric_pinball_loss[_sl] = {}
    _lqs2, _lqs3 = asym_loss_arr(_ya, _Sa, 2.0, 1.0), asym_loss_arr(_ya, _Sa, 3.0, 1.0)
    _lqo2, _lqo3 = asym_loss_arr(_ya, _Sa, 1.0, 2.0), asym_loss_arr(_ya, _Sa, 1.0, 3.0)
    for _mn, _pr in _pm.items():
        _ls2, _ls3 = asym_loss_arr(_ya, _pr, 2.0, 1.0), asym_loss_arr(_ya, _pr, 3.0, 1.0)
        _lo2, _lo3 = asym_loss_arr(_ya, _pr, 1.0, 2.0), asym_loss_arr(_ya, _pr, 1.0, 3.0)
        _, _ps2 = cluster_dm_loss(_lqs2, _ls2, _ga)
        _, _ps3 = cluster_dm_loss(_lqs3, _ls3, _ga)
        _, _po2 = cluster_dm_loss(_lqo2, _lo2, _ga)
        _, _po3 = cluster_dm_loss(_lqo3, _lo3, _ga)
        asymmetric_pinball_loss[_sl][_mn] = {
            "shortfall_2to1": round(float(_ls2.mean()), 2), "p_short2": round(_ps2, 4) if np.isfinite(_ps2) else None,
            "shortfall_3to1": round(float(_ls3.mean()), 2), "p_short3": round(_ps3, 4) if np.isfinite(_ps3) else None,
            "overadm_2to1": round(float(_lo2.mean()), 2), "p_over2": round(_po2, 4) if np.isfinite(_po2) else None,
            "overadm_3to1": round(float(_lo3.mean()), 2), "p_over3": round(_po3, 4) if np.isfinite(_po3) else None,
        }

_nr24 = int(H["U"].isin(u25_all_set).sum())
_nd24 = int((~H["U"].isin(u25_all_set)).sum())
_wo, _wm = _nr24 / max(_nr24 + _nd24, 1), _nd24 / max(_nr24 + _nd24, 1)
_dg0 = float(np.mean(np.abs(y25 - pred25["G0: Growth stack"])) - np.mean(np.abs(y25 - pred25["H-Soft"])))
_mp25 = (tiers25 == "Private")
_dp25 = float(np.mean(np.abs(y25[_mp25] - S25[_mp25])) - np.mean(np.abs(y25[_mp25] - pred25["H-Soft"][_mp25]))) if _mp25.any() else 0.0
_npr = int((H["U"].isin(u25_all_set) & (tiers24 == "Private")).sum())
_npd = int(((~H["U"].isin(u25_all_set)) & (tiers24 == "Private")).sum())
_wpo, _wpm = _npr / max(_npr + _npd, 1), _npd / max(_npr + _npd, 1)
mnar_2025_tipping_bounds = {
    "all_matched_weights": {"n_ret_24progs": _nr24, "n_drp_24progs": _nd24, "w_obs": round(_wo, 3), "w_miss": round(_wm, 3)},
    "target_param_G0_vs_HSoft": {"obs_gap_MAE": round(_dg0, 2), "tipping_point_miss_MAE": round(-(_wo / max(_wm, 1e-6)) * _dg0, 2)},
    "private_tier_weights": {"n_priv_ret_24progs": _npr, "n_priv_drp_24progs": _npd, "w_obs": round(_wpo, 3), "w_miss": round(_wpm, 3)},
    "private_Quota_vs_HSoft": {"obs_gap_MAE": round(_dp25, 2), "tipping_point_miss_MAE": round(-(_wpo / max(_wpm, 1e-6)) * _dp25, 2)},
}

_t_pool = np.concatenate([tiers24, tiers25])
_tcal_rows, _tcal_tot = [], 0.0
for _rec in proj_2026_by_tier:
    _tn = _rec["Tier"]
    _mt_p = (_t_pool == _tn)
    _et = float((y_pool[_mt_p].sum() - oof_pool_hsoft[_mt_p].sum()) / max(oof_pool_hsoft[_mt_p].sum(), 1.0)) if _mt_p.any() else agg_err_pool
    _m26_t = (df26["tier"].values == _tn)
    _tc26 = float(pred26_hsoft[_m26_t].sum() * (1.0 + _et))
    _tcal_tot += _tc26
    _tcal_rows.append({"Tier": _tn, "pooled_rel_err_pct": round(_et * 100.0, 2), "HSoft_tier_cal_2026": int(round(_tc26)), "HSoft_tier_fill_pct": round(_tc26 / max(_rec["Effective_seats"], 1.0) * 100.0, 1)})
proj_2026["tier_specific_cal_check"] = {"by_tier": _tcal_rows, "total_tier_cal": int(round(_tcal_tot)), "total_tier_cal_fill_pct": round(_tcal_tot / max(float(df26["S_curr"].sum()), 1.0) * 100.0, 1)}

robustness_r4 = {
    "powell_clad_iterative": powell_clad_iterative,
    "asymmetric_pinball_loss": asymmetric_pinball_loss,
    "mnar_2025_tipping_bounds": mnar_2025_tipping_bounds,
    "wcb_small_clusters": wcb_small_clusters,
    "exante_linear13": exante_linear13,
    "attrition_2026_audit": attrition_2026_audit,
    "hlm_blup_2025": hlm_blup_2025,
    "qa19_nomono_check": qa19_nomono_check,
    "exact_1to1_linkage": exact_1to1_linkage,
    "broad_field_uf_agg": broad_field_uf_agg,
    "classifier_calibration": classifier_calibration,
    "fill_paradox_2025": fill_paradox_2025,
    "fill_dist_2023_2025": fill_dist_2023_2025,
    "g19_wide_clip": {
        "census_G19_wide": metrics(d_true, oof_g19_wide),
        "census_G19_wide_CI": list(cluster_boot_mae(np.abs(d_true - oof_g19_wide), groups)),
        "census_G19_wide_DM_abs": cluster_dm(d_true, S, oof_g19_wide, groups, squared=False),
        "census_G19_wide_DM_sq": cluster_dm(d_true, S, oof_g19_wide, groups, squared=True),
        "census_G19_wide_vs_QA_DM_abs": cluster_dm(d_true, oof_g19_wide, oof["QA-Stack"], groups, squared=False),
        "census_G19_wide_vs_QA_DM_sq": cluster_dm(d_true, oof_g19_wide, oof["QA-Stack"], groups, squared=True),
        "holdout25_clean_G19_wide": metrics(y25[m_clean], g19_wide_25[m_clean]),
        "holdout25_all_G19_wide": metrics(y25, g19_wide_25),
        "holdout25_all_G19_wide_DM_abs": cluster_dm(y25, S25, g19_wide_25, u25, squared=False),
        "holdout25_all_G19_wide_DM_sq": cluster_dm(y25, S25, g19_wide_25, u25, squared=True),
    },
    "cragg_ml_interior": {
        "census_CraggML": metrics(d_true, oof_cragg_ml),
        "census_CraggML_CI": list(cluster_boot_mae(np.abs(d_true - oof_cragg_ml), groups)),
        "census_CraggML_DM_abs": cluster_dm(d_true, S, oof_cragg_ml, groups, squared=False),
        "census_CraggML_DM_sq": cluster_dm(d_true, S, oof_cragg_ml, groups, squared=True),
        "holdout25_clean_CraggML": metrics(y25[m_clean], cragg_ml_25[m_clean]),
        "holdout25_clean_CraggML_CI": list(cluster_boot_mae(np.abs(y25[m_clean] - cragg_ml_25[m_clean]), u25[m_clean])),
        "holdout25_clean_DM_abs": cluster_dm(y25[m_clean], S25[m_clean], cragg_ml_25[m_clean], u25[m_clean], squared=False),
        "holdout25_clean_DM_sq": cluster_dm(y25[m_clean], S25[m_clean], cragg_ml_25[m_clean], u25[m_clean], squared=True),
        "holdout25_all_CraggML": metrics(y25, cragg_ml_25),
        "holdout25_all_CraggML_CI": list(cluster_boot_mae(np.abs(y25 - cragg_ml_25), u25)),
        "holdout25_all_DM_abs": cluster_dm(y25, S25, cragg_ml_25, u25, squared=False),
        "holdout25_all_DM_sq": cluster_dm(y25, S25, cragg_ml_25, u25, squared=True),
        "proj26_CraggML": int(round(pred26_cragg_ml.sum())),
        "proj26_CraggML_fill_pct": round(float(pred26_cragg_ml.sum() / df26["S_curr"].sum() * 100), 1),
    },
    "exante_lag_job": {
        "census_E0_lag": metrics(d_true, oof_e0_lj),
        "census_OLS_lag": metrics(d_true, oof_ols_lj),
        "census_E0_vs_OLS_lag_DM": cluster_dm(d_true, oof_ols_lj, oof_e0_lj, groups, squared=False),
        "holdout25_all_E0_lag": metrics(y25, e0_25_lj),
        "holdout25_all_OLS_lag": metrics(y25, ols_25_lj),
        "holdout25_all_E0_vs_OLS_lag_DM": cluster_dm(y25, ols_25_lj, e0_25_lj, u25, squared=False),
    },
    "poisson_and_Sweighted": {
        "census_Poisson": metrics(d_true, oof_pois),
        "census_Poisson_DM_abs": cluster_dm(d_true, S, oof_pois, groups, squared=False),
        "census_Poisson_DM_sq": cluster_dm(d_true, S, oof_pois, groups, squared=True),
        "holdout25_clean_Poisson": metrics(y25[m_clean], pois_25[m_clean]),
        "holdout25_clean_Poisson_DM_abs": cluster_dm(y25[m_clean], S25[m_clean], pois_25[m_clean], u25[m_clean], squared=False),
        "holdout25_clean_Poisson_DM_sq": cluster_dm(y25[m_clean], S25[m_clean], pois_25[m_clean], u25[m_clean], squared=True),
        "census_QA_Sweighted": metrics(d_true, oof_qaw),
        "census_HSoft_Sweighted": metrics(d_true, oof_hsoft_w),
        "census_HSoft_Sweighted_DM_abs": cluster_dm(d_true, S, oof_hsoft_w, groups, squared=False),
        "census_HSoft_Sweighted_DM_sq": cluster_dm(d_true, S, oof_hsoft_w, groups, squared=True),
        "holdout25_clean_HSoft_Sweighted": metrics(y25[m_clean], hpw_25["H-Soft"][m_clean]),
        "holdout25_clean_HSoft_Sweighted_DM_abs": cluster_dm(y25[m_clean], S25[m_clean], hpw_25["H-Soft"][m_clean], u25[m_clean], squared=False),
        "holdout25_clean_HSoft_Sweighted_DM_sq": cluster_dm(y25[m_clean], S25[m_clean], hpw_25["H-Soft"][m_clean], u25[m_clean], squared=True),
        "holdout25_all_HSoft_Sweighted": metrics(y25, hpw_25["H-Soft"]),
    },
    "cv_overlap_nb_2024": {"abs": nb_ttest(fold_d_abs), "sq": nb_ttest(fold_d_sq)},
    "c_i_reclass_3priv": {
        "n_reclass": int(m_3priv.sum()),
        "census_H_Soft": metrics(d_true, oof_hsoft_fixc),
        "census_H_Soft_DM_abs": cluster_dm(d_true, S, oof_hsoft_fixc, groups, squared=False),
        "census_H_Soft_DM_sq": cluster_dm(d_true, S, oof_hsoft_fixc, groups, squared=True),
        "private_H_Soft": metrics(d_true[m_priv24], oof_hsoft_fixc[m_priv24]),
        "private_H_Soft_DM_abs": cluster_dm(d_true[m_priv24], S[m_priv24], oof_hsoft_fixc[m_priv24], groups[m_priv24], squared=False),
        "private_H_Soft_DM_sq": cluster_dm(d_true[m_priv24], S[m_priv24], oof_hsoft_fixc[m_priv24], groups[m_priv24], squared=True),
        "treeshap_pillar2_pct": round(p2_fixc_pct, 1),
    },
    "near_fill_hurdle_098": {
        "census_H_Soft": metrics(d_true, oof_hsoft_nf98),
        "census_H_Soft_DM_abs": cluster_dm(d_true, S, oof_hsoft_nf98, groups, squared=False),
        "census_H_Soft_DM_sq": cluster_dm(d_true, S, oof_hsoft_nf98, groups, squared=True),
        "holdout25_clean_H_Soft": metrics(y25[m_clean], hp25_nf98["H-Soft"][m_clean]),
        "holdout25_clean_DM_abs": cluster_dm(y25[m_clean], S25[m_clean], hp25_nf98["H-Soft"][m_clean], u25[m_clean], squared=False),
        "holdout25_clean_DM_sq": cluster_dm(y25[m_clean], S25[m_clean], hp25_nf98["H-Soft"][m_clean], u25[m_clean], squared=True),
        "holdout25_all_H_Soft": metrics(y25, hp25_nf98["H-Soft"]),
        "holdout25_all_DM_abs": cluster_dm(y25, S25, hp25_nf98["H-Soft"], u25, squared=False),
        "holdout25_all_DM_sq": cluster_dm(y25, S25, hp25_nf98["H-Soft"], u25, squared=True),
    },
    "winsor_wide_250_100": {
        "census_QA_Stack": metrics(d_true, oof_qa_wide),
        "census_H_Soft": metrics(d_true, oof_hsoft_wide),
        "census_H_Soft_DM_abs": cluster_dm(d_true, S, oof_hsoft_wide, groups, squared=False),
        "census_H_Soft_DM_sq": cluster_dm(d_true, S, oof_hsoft_wide, groups, squared=True),
    },
    "conformal_shift_diag": conformal_shift_diag,
    "directional_fdr_2024": {
        "HSoft_p_one_sided_abs": round(float(stats.t.sf(tab_census_now.set_index("Model").loc["H-Soft", "DM_t_abs"], df=len(np.unique(groups)) - 1)), 4),
        "HSoft_p_one_sided_sq": round(float(stats.t.sf(tab_census_now.set_index("Model").loc["H-Soft", "DM_t_sq"], df=len(np.unique(groups)) - 1)), 4),
        "HSoft_q_sup_all27": round(float(sup_q_all["H-Soft"]), 4),
        "HSoft_q_sup_all29": round(float(sup_q_all29["H-Soft"]), 4),
        "HSoft_q_sup_cand14": round(float(sup_q_cand["H-Soft"]), 4),
        "HSoft_q_sup_cand15": round(float(sup_q_cand15["H-Soft"]), 4),
        "HSoft_q_sup_sq_all27": round(float(sup_qsq_all["H-Soft"]), 4),
        "HSoft_q_sup_sq_all29": round(float(sup_qsq_all29["H-Soft"]), 4),
        "HSoft_q_sup_sq_cand14": round(float(sup_qsq_cand["H-Soft"]), 4),
        "HSoft_q_sup_sq_cand15": round(float(sup_qsq_cand15["H-Soft"]), 4),
        "HHard_q_sup_cand15": round(float(sup_q_cand15["H-Hard"]), 4),
        "CLAD_q_sup_cand15": round(float(sup_q_cand15["Censored L1 quantile"]), 4),
    },
    "mcs_2024_90pct": {"MAE": mcs_mae_24, "RMSE": mcs_sq_24},
    "field_region_controls": {
        "census_QA_Stack": metrics(d_true, oof_qa_fr),
        "census_QA_Stack_DM_abs": cluster_dm(d_true, S, oof_qa_fr, groups, squared=False),
        "census_QA_Stack_DM_sq": cluster_dm(d_true, S, oof_qa_fr, groups, squared=True),
        "census_H_Soft": metrics(d_true, oof_hsoft_fr),
        "census_H_Soft_DM_abs": cluster_dm(d_true, S, oof_hsoft_fr, groups, squared=False),
        "census_H_Soft_DM_sq": cluster_dm(d_true, S, oof_hsoft_fr, groups, squared=True),
        "holdout25_clean_H_Soft": metrics(y25[m_clean], hp25_fr["H-Soft"][m_clean]),
        "holdout25_clean_H_Soft_DM_abs": cluster_dm(y25[m_clean], S25[m_clean], hp25_fr["H-Soft"][m_clean], u25[m_clean], squared=False),
        "holdout25_clean_H_Soft_DM_sq": cluster_dm(y25[m_clean], S25[m_clean], hp25_fr["H-Soft"][m_clean], u25[m_clean], squared=True),
        "holdout25_all_H_Soft": metrics(y25, hp25_fr["H-Soft"]),
        "holdout25_all_H_Soft_DM_abs": cluster_dm(y25, S25, hp25_fr["H-Soft"], u25, squared=False),
        "holdout25_all_H_Soft_DM_sq": cluster_dm(y25, S25, hp25_fr["H-Soft"], u25, squared=True),
        "treeshap_pillar2_pct": round(p2_fr_pct, 1),
        "treeshap_field_dummies_pct": round(field_fr_pct, 1),
        "treeshap_region_dummies_pct": round(reg_fr_pct, 1),
    },
    "pooled_2023_2024_for_2025": {
        "N_train": int(len(y2324)),
        "clean_QA_Stack": metrics(y25[m_clean], qa25_2324[m_clean]),
        "clean_H_Soft": metrics(y25[m_clean], hp25_2324["H-Soft"][m_clean]),
        "clean_H_Soft_DM_abs": cluster_dm(y25[m_clean], S25[m_clean], hp25_2324["H-Soft"][m_clean], u25[m_clean], squared=False),
        "clean_H_Soft_DM_sq": cluster_dm(y25[m_clean], S25[m_clean], hp25_2324["H-Soft"][m_clean], u25[m_clean], squared=True),
        "clean_Tobit_med": metrics(y25[m_clean], tob25_2324[m_clean]),
        "clean_Tobit_med_DM_abs": cluster_dm(y25[m_clean], S25[m_clean], tob25_2324[m_clean], u25[m_clean], squared=False),
        "clean_Tobit_med_DM_sq": cluster_dm(y25[m_clean], S25[m_clean], tob25_2324[m_clean], u25[m_clean], squared=True),
        "all_H_Soft": metrics(y25, hp25_2324["H-Soft"]),
        "all_H_Soft_DM_abs": cluster_dm(y25, S25, hp25_2324["H-Soft"], u25, squared=False),
        "all_H_Soft_DM_sq": cluster_dm(y25, S25, hp25_2324["H-Soft"], u25, squared=True),
    },
    "censoring_phi_103": {
        "census_Tobit_med": metrics(d_true, oof_tob103_med),
        "census_Tobit_med_DM_abs": cluster_dm(d_true, S, oof_tob103_med, groups, squared=False),
        "census_Tobit_med_DM_sq": cluster_dm(d_true, S, oof_tob103_med, groups, squared=True),
        "census_Tobit_ev": metrics(d_true, oof_tob103_ev),
        "census_CLAD": metrics(d_true, oof_clad103),
        "census_CLAD_DM_abs": cluster_dm(d_true, S, oof_clad103, groups, squared=False),
        "census_CLAD_DM_sq": cluster_dm(d_true, S, oof_clad103, groups, squared=True),
        "holdout25_clean_Tobit_med": metrics(y25[m_clean], tob103_med25[m_clean]),
        "holdout25_clean_CLAD": metrics(y25[m_clean], clad103_25[m_clean]),
    },
    "ipw_ess_diagnostics": {
        "clean": ess_stats(w_ipw_25_clean, u25[m_clean]),
        "all": ess_stats(w_ipw_25_all, u25),
    },
}

# Check whether RMIT University appears in the analytical samples
rmit_in_24 = bool(H["Uni name"].astype(str).str.contains("RMIT", case=False, na=False).any())
rmit_in_25 = bool(Hd["Uni name"].astype(str).str.contains("RMIT", case=False, na=False).any())
rmit_in_26 = bool(df26["Uni name"].astype(str).str.contains("RMIT", case=False, na=False).any())

# Assemble master JSON summary
summary = {
    "panel_stats": panel_stats,
    "rmit_sample_inclusion": {"in_2024_census": rmit_in_24, "in_2025_matched": rmit_in_25, "in_2026_prospectus": rmit_in_26},
    "uncleaned_enr_csv_census": {"N": int(len(H_unclean)), **m_unclean_quota},
    "linkage_diagnostics": {
        "census_2024": H["match_type"].value_counts().to_dict(),
        "holdout_2025_all": Hd["match_type"].value_counts().to_dict(),
        "holdout_2025_clean": Hd.loc[m_clean, "match_type"].value_counts().to_dict(),
    },
    "census": {
        "N": int(N), "N_3yr_positive": int((H["C_22"].fillna(0) > 0).sum()),
        "universities": int(len(np.unique(groups))),
        "hlm_mean_icc": round(float(np.mean(hlm_iccs)), 3) if hlm_iccs else float("nan"),
        "regions": H["region"].value_counts().to_dict(),
        "tierM_counts": H["tierM"].value_counts().sort_index().to_dict(),
        "strict_exact_2023_pct": round(float(H.loc[H["has_S_prev"], "lag_exact"].mean() * 100), 1),
        "strict_exact_2024_pct": round(float(exact24.mean() * 100), 1),
        "near_fill_2024_pct": round(float(near24.mean() * 100), 1),
        "seat_weighted_fill_2024_pct": round(float(d_true.sum() / S.sum() * 100), 1),
        "persistence_exact24_given_23_pct": round(float(exact24[H["lag_exact"] == 1].mean() * 100), 1),
        "persistence_exact24_given_not23_pct": round(float(exact24[H["lag_exact"] == 0].mean() * 100), 1),
        "all_exact_unis_n3_2024": int(len(all_exact_unis_24)),
        "mixed_reporting_N_2024": int(mixed_mask_24.sum()),
        "mixed_reporting_exact_pct": round(float(exact24[mixed_mask_24].mean() * 100), 1),
        "fill_above_130_pct": round(float((d_true / S > 1.30).mean() * 100), 1),
        "contraction_lt_035_pct": round(float((d_true / d_prev < 0.35).mean() * 100), 1),
        "severe_phantom_N": int(phantom_24.sum()),
        "severe_phantom_pct": round(float(phantom_24.mean() * 100), 1),
        "severe_phantom_quota_MAE": round(float(np.abs(d_true - S)[phantom_24].mean()), 1),
        "non_phantom_quota_MAE": round(float(np.abs(d_true - S)[~phantom_24].mean()), 1),
        "severe_phantom_HSoft_MAE": round(float(np.abs(d_true - oof["H-Soft"])[phantom_24].mean()), 1),
        "top5_abs_err_share_pct": {
            "Quota": top5_share(d_true, S),
            "QA-Stack": top5_share(d_true, oof["QA-Stack"]),
            "H-Soft": top5_share(d_true, oof["H-Soft"]),
        },
        "kappa_direct_full": round(kap_all, 4), "n_kappa_direct": int(nkap_all),
        "classifier_AUC_census": round(float(roc_auc_score(exact24, oof_p_exact)), 3),
        "full_census_params": {"tau_hard": hm_all["tau_hard"], "tau_soft": hm_all["tau_soft"], "theta_jump": hm_all["theta_jump"]},
        "routing_HSoft": routing_diag(d_true, S, oof["H-Soft"], "census_HSoft"),
        "routing_HHard": routing_diag(d_true, S, oof["H-Hard"], "census_HHard"),
        "pairwise_dm_HSoft": pairwise_dm_24,
        "lagged_job_sensitivity_HSoft": lagjob_24_metrics,
        "conformal_HSoft": cov_census_hsoft,
    },
    "holdout2025": {
        "N_all": int(len(Hd)), "unis_all": int(len(np.unique(u25))),
        "unis_retained_from_2024_census": int(uni_df24["ret_all"].sum()),
        "non_census_unis_in_2025": len(non_census_u25),
        "N_clean": int(m_clean.sum()), "unis_clean": int(len(np.unique(u25[m_clean]))),
        "seat_weighted_fill_clean_pct": round(float(y25[m_clean].sum() / S25[m_clean].sum() * 100), 1),
        "seat_weighted_fill_all_pct": round(float(y25.sum() / S25.sum() * 100), 1),
        "public_share_clean_pct": round(float(Hd.loc[m_clean, "pub"].mean() * 100), 1),
        "public_share_all_pct": round(float(Hd["pub"].mean() * 100), 1),
        "strict_exact_clean_pct": round(float(exact25[m_clean].mean() * 100), 1),
        "near_fill_clean_pct": round(float(near25[m_clean].mean() * 100), 1),
        "strict_exact_all_pct": round(float(exact25.mean() * 100), 1),
        "near_fill_all_pct": round(float(near25.mean() * 100), 1),
        "classifier_AUC_clean": round(float(roc_auc_score(exact25[m_clean], p_ex25[m_clean])), 3),
        "classifier_AUC_all": round(float(roc_auc_score(exact25, p_ex25)), 3),
        "DM_E0_vs_Naive_clean": dm_e0_vs_naive_clean,
        "DM_E0_vs_Naive_all": dm_e0_vs_naive_all,
        "pairwise_dm_HSoft_clean": pairwise_dm_25,
        "top5_abs_err_share_clean_pct": {
            "Quota": top5_share(y25[m_clean], S25[m_clean]),
            "G0": top5_share(y25[m_clean], pred25["G0: Growth stack"][m_clean]),
            "QA-Stack": top5_share(y25[m_clean], pred25["QA-Stack"][m_clean]),
            "H-Soft": top5_share(y25[m_clean], pred25["H-Soft"][m_clean]),
        },
        "routing_clean_HSoft": routing_diag(y25[m_clean], S25[m_clean], pred25["H-Soft"][m_clean], "2025_clean_HSoft"),
        "routing_clean_HHard": routing_diag(y25[m_clean], S25[m_clean], pred25["H-Hard"][m_clean], "2025_clean_HHard"),
        "routing_all_HSoft": routing_diag(y25, S25, pred25["H-Soft"], "2025_all_HSoft"),
        "ipw_sensitivity": ipw_summary,
        "conformal_HSoft": cov_2025_hsoft,
    },
    "pooled_2023_2025": pool_cv_metrics,
    "pooled_qa_weights_mean": {nm: round(float(w), 3) for nm, w in zip(QA_LEARNERS, np.mean(pool_w_folds, axis=0))},
    "projections_2026": proj_2026,
    "robustness_r4": robustness_r4,
    "runtime_s": round(time.time() - T0, 1),
}

with open(os.path.join(OUT_DIR, "reanalysis_summary.json"), "w", encoding="utf-8") as fp:
    json.dump(summary, fp, indent=2, ensure_ascii=False, default=float)

log(f"Complete audited pipeline finished in {summary['runtime_s']}s. Outputs saved to {OUT_DIR}.")
