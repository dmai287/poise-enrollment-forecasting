# -*- coding: utf-8 -*-
"""
Program-level intake forecasting against the published quota: full analysis.

Reproduces the model-based results in the paper on the audited 2022-2026
undergraduate panel:

  1. Labour-demand signal from job postings, mapped to occupational clusters via crosswalk.json.
  2. Bipartite track-level program linking across 2022 -> 2023 -> 2024 -> 2025.
  3. Primary 2024 census (N = 5,385 continuing programs across 298 universities), five-fold
     cross-validation grouped by university at two information sets (ex-ante and nowcast).
  4. Out-of-time check inside the census: train on 2023 targets, test on 2024.
  5. Out-of-time 2025 holdout (grain-consistent 2,180 programs across 146 universities and
     all 3,348 matched programs across 158 universities; models trained on 2024 only).
  6. Hurdle forecast H, quota-anchored median Q, split-conformal 90% intervals, TreeSHAP
     attributions, tier table, and top-10 2025 quota misses.

The proprietary data and private institutional crosswalk cannot be shared. See README.md.

Usage:
    python run_analysis.py --data-dir PATH [--crosswalk FILE] [--out-dir DIR]
    python run_analysis.py --panel-xlsx FILE --census-csv FILE --jobs-xlsx FILE --crosswalk FILE
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from scipy.optimize import linear_sum_assignment, minimize
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
T0 = time.time()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--data-dir", default=os.environ.get("INTAKE_DATA_DIR"),
                 help="folder holding the input files (or set INTAKE_DATA_DIR)")
_ap.add_argument("--panel-xlsx", default=None,
                 help="path to audited panel workbook (default: <data-dir>/UG 22-26_cleaned_v2.xlsx)")
_ap.add_argument("--census-csv", default=None,
                 help="path to enriched metadata CSV (default: <data-dir>/phase2_improved_model/enriched_program_dataset_phase2.csv)")
_ap.add_argument("--jobs-xlsx", default=None,
                 help="path to job postings workbook (default: <data-dir>/Job list in Vietnam.xlsx)")
_ap.add_argument("--crosswalk", default=None,
                 help="program-to-cluster crosswalk JSON (default: <data-dir>/crosswalk.json)")
_ap.add_argument("--out-dir", default=os.path.join(SCRIPT_DIR, "outputs"), help="folder for the results")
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
    _ap.error("provide --data-dir (or INTAKE_DATA_DIR), or specify --panel-xlsx, --census-csv, --jobs-xlsx, and --crosswalk")

OUT_DIR = ARGS.out_dir
os.makedirs(OUT_DIR, exist_ok=True)
with open(CROSSWALK_JSON, encoding="utf-8") as _fh:
    CW = json.load(_fh)
KC = CW["keyword_codes"]
INTL_NAMES = [s.lower() for s in CW["international_name_keywords"]]

SEED = 42
WAGE_CONST = 15e6
LOG_CLIP = (-1.20, 1.00)
LEARNERS = ["Monotone LightGBM", "Monotone XGBoost", "Random Forest", "Extra-Trees", "Huber linear"]
TAUS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
LAMS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]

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
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# =============================================================================
# 1. Labour-demand signal & institutional helpers
# =============================================================================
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
tot_J = {yr: jp[f"J_{yr}"].sum() for yr in [2022, 2023, 2024, 2025, 2026]}
for yr in [2022, 2023, 2024, 2025, 2026]:
    jp[f"share_{yr}"] = (jp[f"J_{yr}"] + 10.0) / (tot_J[yr] + 270.0)
for p_str, y0, y1 in [("22_23", 2022, 2023), ("23_24", 2023, 2024), ("24_25", 2024, 2025), ("25_26", 2025, 2026)]:
    jp[f"g_{p_str}"] = np.clip(np.log(jp[f"share_{y1}"] / jp[f"share_{y0}"]), -0.35, 0.45)
jp_dict = jp.set_index("Clean_Code").to_dict("index")
cluster_codes = CW["clusters"]
cluster_job = {}
for cname, clist in cluster_codes.items():
    sub = jp[jp["Clean_Code"].isin(clist)]
    shares = {yr: (sub[f"J_{yr}"].sum() + 20.0) / (tot_J[yr] + 270.0) for yr in [2022, 2023, 2024, 2025, 2026]}
    cluster_job[cname] = {
        f"g_{a}_{b}": float(np.clip(np.log(shares[2000 + int(b)] / shares[2000 + int(a)]), -0.30, 0.40))
        for a, b in [("22", "23"), ("23", "24"), ("24", "25"), ("25", "26")]
    }


def resolve_moet_labor_signal(moet_raw, prog_vn, period):
    m_str = str(moet_raw).strip() if pd.notna(moet_raw) else ""
    digits = "".join(ch for ch in m_str if ch.isdigit())
    m4 = digits[:4] if len(digits) >= 4 else ""
    m2 = digits[:2] if len(digits) >= 2 else ""
    p = str(prog_vn).lower() if pd.notna(prog_vn) else ""
    g_key = f"g_{period}"
    if any(k in p for k in ["vi mạch", "bán dẫn", "ic design"]):
        return "Eng_Tech", 0.45, 0.28, jp_dict[KC["semiconductor"]][g_key], 1
    if any(k in p for k in ["robot", "tự động hóa", "cơ điện tử"]):
        return "Eng_Tech", 0.45, 0.28, jp_dict[KC["robotics"]][g_key], 1
    if any(k in p for k in ["trí tuệ nhân tạo", "khoa học dữ liệu", "phân tích dữ liệu"]):
        code = KC["data_ai_moet73"] if m2 == "73" else KC["data_ai_other"]
        return "IT_Computing", 0.45, 0.28, jp_dict[code][g_key], 1
    if any(k in p for k in ["an toàn thông tin", "an ninh mạng"]):
        return "IT_Computing", 0.45, 0.28, jp_dict[KC["cybersecurity"]][g_key], 1
    if any(k in p for k in ["logistics", "chuỗi cung ứng"]):
        return "Business", 0.38, 0.22, jp_dict[KC["logistics"]][g_key], 1
    if any(k in p for k in ["nội thất"]):
        return "Arts_Design", 0.35, 0.21, jp_dict[KC["interior_design"]][g_key], 1
    if any(k in p for k in ["kiến trúc", "quy hoạch"]):
        return "Arch_Const", 0.35, 0.21, jp_dict[KC["architecture"]][g_key], 1
    if any(k in p for k in ["truyền thông", "báo chí", "quan hệ công chúng", "đa phương tiện"]):
        return "Comm_Media", 0.35, 0.21, cluster_job["Comm_Media"][g_key], 1
    if any(k in p for k in ["tâm lý"]):
        return "SocSci_Psych", 0.25, 0.14, jp_dict[KC["psychology"]][g_key], 1
    if m4 == "7480" or (m2 == "74" and m4 in ["7480", "7460"]):
        return "IT_Computing", 0.45, 0.28, cluster_job["IT_Computing"][g_key], 2
    if m4 == "7510":
        return "Eng_Tech", 0.40, 0.24, cluster_job["Eng_Tech"][g_key], 2
    if m4 in ["7520", "7540"] or m2 == "75":
        if m4 == "7580":
            return "Arch_Const", 0.35, 0.21, cluster_job["Arch_Const"][g_key], 2
        return "Engineering", 0.36, 0.22, cluster_job["Engineering"][g_key], 2
    if m4 in ["7340", "7810"] or (m2 in ["73", "78"] and m4 not in ["7310", "7320", "7380"]):
        return "Business", 0.35, 0.21, cluster_job["Business"][g_key], 2
    if m4 == "7320":
        return "Comm_Media", 0.35, 0.21, cluster_job["Comm_Media"][g_key], 2
    if m4 == "7210":
        return "Arts_Design", 0.35, 0.21, cluster_job["Arts_Design"][g_key], 2
    if m4 in ["7420", "7440", "7620", "7640", "7850"] or m2 in ["74", "76"]:
        return "Sci_Env", 0.22, 0.12, cluster_job["Sci_Env"][g_key], 2
    if m4 == "7310" or m2 == "72":
        return "SocSci_Psych", 0.25, 0.14, cluster_job["SocSci_Psych"][g_key], 2
    if m2 in ["71", "77", "86"] or m4 == "7380":
        return "Regulated", 0.18, 0.08, 0.00, 3
    return "Business", 0.30, 0.18, cluster_job["Business"][g_key], 2


def get_virtual_rate(uni_name, itype, prog_vn):
    uname = str(uni_name).lower() if pd.notna(uni_name) else ""
    it = str(itype).lower() if pd.notna(itype) else "public"
    pname = str(prog_vn).lower() if pd.notna(prog_vn) else ""
    if any(k in pname for k in ["kiến trúc", "quy hoạch", "mỹ thuật"]):
        return 0.40
    if "international" in it or "quốc tế" in it or any(k in uname for k in INTL_NAMES):
        return 0.18
    if "private" in it or "dân lập" in it or "tư thục" in it:
        return 0.20
    if any(kw in uname for kw in TOP_PUBLIC_KEYWORDS):
        return 0.02
    return 0.08


def charter(uni_name, itype):
    uname = str(uni_name).lower() if pd.notna(uni_name) else ""
    it = str(itype).lower() if pd.notna(itype) else "public"
    intl = 1.0 if ("international" in it or "quốc tế" in it or any(k in uname for k in INTL_NAMES)) else 0.0
    priv = 1.0 if (("private" in it or "dân lập" in it or "tư thục" in it) and not intl) else 0.0
    pub = 1.0 if (not intl and not priv) else 0.0
    top = 1.0 if (pub and any(k in uname for k in TOP_PUBLIC_KEYWORDS)) else 0.0
    return intl, priv, pub, top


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
    return np.where(oD > 50, np.clip(np.log(np.maximum(oS, 1) / np.maximum(oD, 1)), -1.0, 1.5), 0.0)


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
    """Bipartite row-level linker across adjacent years preserving exact track grain."""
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
                prev_Q[ci] = grp_p["Q_num"].iloc[0]
                prev_C[ci] = grp_p["C_num"].iloc[0]
                prev_pos[ci] = p_locs[0]
                match_type[ci] = "1to1_um7"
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
                        if pd.notna(sc) and pd.notna(sp) and sc > 0 and sp > 0:
                            s_scale = max(0.0, 1.0 - abs(np.log(sc / sp)))
                        else:
                            s_scale = 0.0
                        cost[i, j] = -(s_m + s_pt + s_p + s_scale)
                ri, cj = linear_sum_assignment(cost)
                matched_c = set()
                for r_i, c_j in zip(ri, cj):
                    ci = c_locs[r_i]
                    rp = grp_p.iloc[c_j]
                    prev_Q[ci] = rp["Q_num"]
                    prev_C[ci] = rp["C_num"]
                    prev_pos[ci] = p_locs[c_j]
                    match_type[ci] = "bipartite_um7"
                    matched_c.add(r_i)
                tot_q_c = grp_c["Q_num"].fillna(0).sum()
                tot_q_p = grp_p["Q_num"].fillna(0).sum()
                tot_c_p = grp_p["C_num"].fillna(0).sum()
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
                            prev_Q[ci] = rp["Q_num"]
                            prev_C[ci] = rp["C_num"]
                        prev_pos[ci] = p_locs[best_j]
                        match_type[ci] = "group_share_um7"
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
                    prev_Q[ci] = rp["Q_num"]
                    prev_C[ci] = rp["C_num"]
                    prev_pos[ci] = p_locs[best_j]
                    match_type[ci] = "pname_u"
    return prev_Q, prev_C, prev_pos, match_type


# =============================================================================
# 2. Features, models, stacking, rule layer, conformal, hurdle, metrics
# =============================================================================
FEAT_NOW = ["ln_D_prev", "ln_S_curr", "g_S_quota", "Phi_prev", "g_S_peer", "ln_Tuition", "Cutoff_tier", "Burden",
            "g_hist", "g_job", "alpha_k", "beta_k", "I_flagship", "I_public", "I_private", "I_intl", "Tier_MOET"]
MONO_NOW = {"g_S_quota": 1, "g_S_peer": -1, "Burden": -1}
FEAT_EXA = ["ln_D_prev", "ln_S_prev", "Phi_prev", "ln_Tuition", "Cutoff_tier", "Burden", "g_hist", "g_job",
            "alpha_k", "beta_k", "I_flagship", "I_public", "I_private", "I_intl", "Tier_MOET"]
MONO_EXA = {"Burden": -1}
FEAT_RED = ["ln_D_prev", "ln_S_curr", "r_quota", "r_peer", "ln_Tuition", "Cutoff_tier", "Burden", "g_job",
            "alpha_k", "beta_k", "I_flagship", "I_public", "I_private", "I_intl", "Tier_MOET"]
MONO_RED = {"r_quota": 1, "r_peer": -1, "Burden": -1}
FEATS = {"now": (FEAT_NOW, MONO_NOW), "exa": (FEAT_EXA, MONO_EXA), "red": (FEAT_RED, MONO_RED)}


def make_X(F, kind):
    T = F["T"].fillna(25e6).clip(lower=5e6)
    C = F["C"].fillna(21.0)
    d_prev2 = F["D_prev2"].fillna(0.0)
    cols = {
        "ln_D_prev": np.log1p(F["D_prev"].clip(lower=0)),
        "ln_S_prev": np.log1p(F["S_prev"].clip(lower=0)),
        "Phi_prev": np.clip(F["D_prev"] / F["S_prev"].clip(lower=1), 0.25, 1.50),
        "ln_Tuition": np.log1p(T),
        "Cutoff_tier": C,
        "Burden": (T / 1e8) * np.maximum(0.0, (24.5 - C) / 6.0),
        "g_hist": np.where(d_prev2 > 0, np.clip((F["D_prev"] - d_prev2) / np.maximum(d_prev2, 1), -0.5, 0.75), 0.0),
        "g_job": np.clip(F["g_job"], -0.35, 0.45),
        "alpha_k": F["alpha"], "beta_k": F["beta"],
        "I_flagship": F["top"], "I_public": F["pub"], "I_private": F["priv"], "I_intl": F["intl"],
        "Tier_MOET": F["tierM"],
    }
    if kind in ("now", "red"):
        cols["ln_S_curr"] = np.log1p(F["S_curr"].clip(lower=0))
    if kind == "now":
        cols["g_S_quota"] = np.clip((F["S_curr"] - F["S_prev"]) / F["S_prev"].clip(lower=1), -0.55, 0.85)
        cols["g_S_peer"] = F["peer"]
    if kind == "red":
        cols["r_quota"] = np.clip(np.log(F["S_curr"].clip(lower=1) / F["D_prev"].clip(lower=1)), -1.5, 2.0)
        cols["r_peer"] = F["r_peer"]
    return np.column_stack([np.asarray(cols[n], dtype=float) for n in FEATS[kind][0]])


def make_models(kind):
    names, mono_map = FEATS[kind]
    mono = [mono_map.get(n, 0) for n in names]
    return [
        lgb.LGBMRegressor(objective="huber", alpha=0.14, n_estimators=260, learning_rate=0.03, max_depth=5,
                          num_leaves=23, subsample=0.8, colsample_bytree=0.8, min_child_samples=18,
                          monotone_constraints=mono, random_state=SEED, verbosity=-1),
        xgb.XGBRegressor(objective="reg:pseudohubererror", huber_slope=0.14, n_estimators=260, learning_rate=0.03,
                         max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=15,
                         monotone_constraints=tuple(mono), random_state=SEED, verbosity=0, n_jobs=-1),
        RandomForestRegressor(n_estimators=180, max_depth=9, min_samples_leaf=10, max_features=0.70,
                              random_state=SEED, n_jobs=-1),
        ExtraTreesRegressor(n_estimators=180, max_depth=10, min_samples_leaf=10, max_features=0.75,
                            random_state=SEED, n_jobs=-1),
        make_pipeline(StandardScaler(), HuberRegressor(max_iter=500, alpha=1.0)),
    ]


def make_clf():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbosity=-1)


def make_med():
    return lgb.LGBMRegressor(objective="quantile", alpha=0.5, n_estimators=400, learning_rate=0.03, num_leaves=15,
                             min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             random_state=SEED, verbosity=-1)


def to_head(d_prev, yhat):
    return d_prev * np.exp(np.clip(yhat, *LOG_CLIP))


def simplex_weights(Hm, y):
    def obj(w):
        p = Hm @ w
        return 0.8 * np.mean(np.abs(y - p)) + 0.2 * np.sqrt(np.mean((y - p) ** 2))
    k = Hm.shape[1]
    res = minimize(obj, np.ones(k) / k, method="SLSQP", bounds=[(0.0, 1.0)] * k,
                   constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def fit_stack(kind, X, y, d_prev, d_true, grp):
    inner = np.zeros((len(y), 5))
    for itr, ival in GroupKFold(n_splits=4).split(X, y, grp):
        for j, mod in enumerate(make_models(kind)):
            mod.fit(X[itr], y[itr])
            inner[ival, j] = to_head(d_prev[ival], mod.predict(X[ival]))
    w = simplex_weights(inner, d_true)
    models = make_models(kind)
    for mod in models:
        mod.fit(X, y)
    return {"w": w, "inner": inner, "models": models}


def predict_stack(st, X, d_prev):
    Hm = np.column_stack([to_head(d_prev, m.predict(X)) for m in st["models"]])
    return Hm @ st["w"], Hm


def estimate_kappa(T, C, intl, s_curr, d_true, ok):
    roi = 12.0 * WAGE_CONST / T
    m = ok & (T > 35e6) & (C < 24.0) & (roi < 3.5) & (intl < 0.5) & (s_curr > 0)
    if m.sum() < 8:
        return 0.0, int(m.sum())
    x = 3.5 - roi[m]
    ylog = np.log(np.clip(d_true[m] / s_curr[m], 0.10, 1.30))
    return float(max(0.0, -np.sum(x * ylog) / np.sum(x ** 2))), int(m.sum())


def rule_layer(d_ml, s_curr, phi_prev, v, C, T, intl, kappa, debias=True, cliff=True, cap=False):
    d = d_ml.copy()
    if debias:
        sel = (phi_prev >= 0.98) & (v < 0.18) & (C >= 24.0)
        mult = np.where(sel, np.minimum(1.18, np.maximum(0.98, phi_prev)), np.minimum(phi_prev, 1.0 / (1.0 + v)))
        wt = np.clip(np.where(v >= 0.18, 0.48, 0.36), 0.0, 0.65)
        d = (1.0 - wt) * d + wt * (s_curr * mult)
    if cliff and kappa > 0:
        roi = 12.0 * WAGE_CONST / T
        m = (T > 45e6) & (C < 24.0) & (roi < 3.5) & (intl < 0.5)
        anchor = np.minimum(d_ml, s_curr * np.minimum(phi_prev, 1.0 / (1.0 + v)))
        d = np.where(m, anchor * np.exp(-kappa * np.maximum(0.0, 3.5 - roi)), d)
    if cap:
        d = np.minimum(d, 1.30 * s_curr)
    return np.maximum(d, 0.0)


def rule_exante(d_ml, C, T, intl, kappa):
    roi = 12.0 * WAGE_CONST / T
    m = (T > 45e6) & (C < 24.0) & (roi < 3.5) & (intl < 0.5)
    return np.where(m, d_ml * np.exp(-kappa * np.maximum(0.0, 3.5 - roi)), d_ml)


def scale_feats(d_pred, d_prev, mag, phi, v, spread):
    return np.column_stack([np.log1p(np.maximum(d_pred, 0)), np.log1p(np.maximum(d_prev, 0)), np.abs(mag),
                            np.abs(phi - 1.0), v, np.log1p(spread)])


def fit_conformal(d_cal, y_cal, Z_cal, grp_cal, alpha=0.10, seed=SEED):
    rng = np.random.default_rng(seed)
    ug = np.unique(grp_cal)
    half_a = set(rng.choice(ug, size=len(ug) // 2, replace=False))
    in_a = np.array([g in half_a for g in grp_cal])
    sm = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Z_cal[in_a], np.log(np.abs(y_cal[in_a] - d_cal[in_a]) + 4.0))
    sig_b = np.maximum(5.0, np.exp(sm.predict(Z_cal[~in_a])))
    r_b = np.abs(y_cal[~in_a] - d_cal[~in_a])
    n = len(r_b)
    lvl = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return {"sm": sm, "q_loc": float(np.quantile(r_b / sig_b, lvl)), "q_const": float(np.quantile(r_b, lvl))}


def apply_conformal(cf, d, Z):
    sig = np.maximum(5.0, np.exp(cf["sm"].predict(Z)))
    return (np.maximum(0.0, d - cf["q_loc"] * sig), d + cf["q_loc"] * sig,
            np.maximum(0.0, d - cf["q_const"]), d + cf["q_const"])


def metrics(y, p):
    e = y - p
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MedAE": float(np.median(np.abs(e))), "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
            "r": float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else float("nan")}


def cluster_boot_mae(abs_err, groups, B=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = np.empty(B)
    for b in range(B):
        vals[b] = abs_err[np.concatenate([idx[g] for g in rng.choice(ug, size=len(ug), replace=True)])].mean()
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cluster_dm(y, p_bench, p_model, groups, squared=False):
    if squared:
        d = (y - p_bench) ** 2 - (y - p_model) ** 2
    else:
        d = np.abs(y - p_bench) - np.abs(y - p_model)
    n, dbar = len(d), d.mean()
    gs = pd.Series(d - dbar).groupby(groups).sum().values
    G = len(gs)
    var = (G / (G - 1)) * np.sum(gs ** 2) / n ** 2
    if var <= 0:
        return float("nan"), float("nan")
    t = dbar / np.sqrt(var)
    return float(t), float(2 * (1 - stats.t.cdf(abs(t), G - 1)))


def coverage_report(y, lo, hi, size_ref):
    cov = (y >= lo) & (y <= hi)
    q = pd.qcut(pd.Series(size_ref).rank(method="first"), 5, labels=False)
    return {"coverage": float(cov.mean() * 100), "mean_width": float(np.mean(hi - lo)),
            "coverage_by_size_quintile": [round(float(x) * 100, 1) for x in pd.Series(cov).groupby(q.values).mean().values]}


def table(rows, y, groups, ref_name=None, ref_pred=None):
    out = []
    for name, p in rows:
        m = metrics(y, p)
        lo, hi = cluster_boot_mae(np.abs(y - p), groups)
        rec = {"Model": name, **m, "MAE_CI_low": lo, "MAE_CI_high": hi}
        if ref_pred is not None:
            t, pv = cluster_dm(y, p, ref_pred, groups)
            rec[f"DM_t_vs_{ref_name}"] = t
            rec["DM_p"] = pv
        out.append(rec)
    return pd.DataFrame(out)


def fit_mae_models(Xtr, dtr, Str, has_tr, grp_tr, p1_inner):
    ex = ((dtr == Str) & has_tr).astype(int)
    r = np.clip(np.log(dtr / np.maximum(Str, 1)), -2.0, 1.5)
    p_in, r_in = np.zeros(len(ex)), np.zeros(len(ex))
    for itr, ival in GroupKFold(n_splits=4).split(Xtr, ex, grp_tr):
        p_in[ival] = make_clf().fit(Xtr[itr], ex[itr]).predict_proba(Xtr[ival])[:, 1]
        r_in[ival] = make_med().fit(Xtr[itr], r[itr]).predict(Xtr[ival])
    tau = min(TAUS, key=lambda t: np.mean(np.abs(dtr - np.where(p_in > t, Str, p1_inner))))
    lam = min(LAMS, key=lambda l_: np.mean(np.abs(dtr - Str * np.exp(l_ * r_in))))
    return {"clf": make_clf().fit(Xtr, ex), "med": make_med().fit(Xtr, r), "tau": tau, "lam": lam,
            "auc_inner": float(roc_auc_score(ex, p_in)) if 0 < ex.mean() < 1 else float("nan")}


def predict_mae_models(mm, X, S_, p1):
    p = mm["clf"].predict_proba(X)[:, 1]
    r_hat = mm["med"].predict(X)
    return {"H hurdle (exact-fill classifier)": np.where(p > mm["tau"], S_, p1),
            "Q quota-anchored median (lam = 1)": S_ * np.exp(r_hat),
            "Q quota-anchored median (lam tuned)": S_ * np.exp(mm["lam"] * r_hat)}, p


# =============================================================================
# 3. Load Audited Panel + Metadata Priors
# =============================================================================
log("Loading audited panel and metadata priors ...")
df_panel = pd.read_excel(PANEL_XLSX, sheet_name="Data")
df_enr = pd.read_csv(ENR_CSV, low_memory=False)
for c in ["Commence 2022", "Commence 2023", "Commence 2024", "Enrolment 2022", "Enrolment 2023", "Enrolment 2024",
          "Enriched_Tuition_VND", "Estimated_Cutoff_Score_30"]:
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

df_panel["U"] = df_panel["Uni code"].map(clean_str_code)
df_panel["M_exact"] = df_panel["Code"].map(clean_str_code)
df_panel["M7"] = df_panel["Code"].map(m7_code)
df_panel["P_norm"] = df_panel["Program"].map(norm_str)
df_panel["PT_cat"] = df_panel["Program type"].map(norm_pt)
df_panel["Q_num"] = pd.to_numeric(df_panel["Quota"], errors="coerce")
df_panel["C_num"] = pd.to_numeric(df_panel["Commence"], errors="coerce")
df_panel["PQ_num"] = pd.to_numeric(df_panel["Predict Quota"], errors="coerce") if "Predict Quota" in df_panel.columns else np.nan
df_panel["PE_num"] = pd.to_numeric(df_panel["Predict Enrol"], errors="coerce") if "Predict Enrol" in df_panel.columns else np.nan
df_panel["region"] = [map_city_to_region(u, c, UNI_REGION) for u, c in zip(df_panel["U"], df_panel["City"])]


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
    v_um = TUI_UM.get((u, m7), np.nan)
    if pd.notna(v_um) and v_um > 0:
        return float(np.clip(v_um, 5e6, 900e6))
    v_u = TUI_U.get(u, np.nan)
    if pd.notna(v_u) and v_u > 0:
        return float(np.clip(v_u, 5e6, 900e6))
    return 25e6


df_panel["T"] = [parse_tuition(t, u, m7) for t, u, m7 in zip(df_panel["HỌC PHÍ/ NĂM"], df_panel["U"], df_panel["M7"])]
df_panel["C_cut"] = pd.Series([CUT_UM.get((u, m7), CUT_U.get(u, 21.0)) for u, m7 in zip(df_panel["U"], df_panel["M7"])]).fillna(21.0).values
df_panel["v"] = [get_virtual_rate(un, ut, pn) for un, ut, pn in zip(df_panel["Uni name"], df_panel["Uni type"], df_panel["Program"])]
ch_all = [charter(un, ut) for un, ut in zip(df_panel["Uni name"], df_panel["Uni type"])]
df_panel["intl"], df_panel["priv"], df_panel["pub"], df_panel["top"] = zip(*ch_all)

df22 = df_panel[df_panel["Year"] == 2022].copy().reset_index()
df23 = df_panel[df_panel["Year"] == 2023].copy().reset_index()
df24 = df_panel[df_panel["Year"] == 2024].copy().reset_index()
df25 = df_panel[df_panel["Year"] == 2025].copy().reset_index()
df26 = df_panel[df_panel["Year"] == 2026].copy().reset_index()

log("Linking 2022 -> 2023 -> 2024 -> 2025 ...")
q22_23, c22_23, _, _ = link_years(df23, df22)
df23["C_22"] = c22_23
q23_24, c23_24, p23_24, _ = link_years(df24, df23)
_, c22_direct_24, _, _ = link_years(df24, df22)
df24["Q_23"] = q23_24
df24["C_23"] = c23_24
c22_via_23 = np.where(p23_24 >= 0, df23["C_22"].values[np.maximum(p23_24, 0)], np.nan)
df24["C_22"] = np.where(pd.notna(c22_via_23), c22_via_23, c22_direct_24)

q24_25, c24_25, p24_25, _ = link_years(df25, df24)
_, c23_direct_25, _, _ = link_years(df25, df23)
df25["Q_24"] = q24_25
df25["C_24"] = c24_25
c23_via_24 = np.where(p24_25 >= 0, df24["C_23"].values[np.maximum(p24_25, 0)], np.nan)
df25["C_23"] = np.where(pd.notna(c23_via_24), c23_via_24, c23_direct_25)

panel_stats = {"total_rows": int(len(df_panel)), "total_universities": int(df_panel["U"].nunique()), "years": {}}
for yr, sub in [(2022, df22), (2023, df23), (2024, df24), (2025, df25), (2026, df26)]:
    q = sub["Q_num"]; c = sub["C_num"]; pq = sub["PQ_num"]; pe = sub["PE_num"]
    both = q.notna() & c.notna() & (q > 0) & (c > 0)
    panel_stats["years"][str(yr)] = {
        "rows": int(len(sub)), "unis": int(sub["U"].nunique()),
        "quota_observed": int((q.notna() & (q > 0)).sum()), "quota_sum": float(q.fillna(0).sum()),
        "commence_gt0": int((c.fillna(0) > 0).sum()), "commence_sum": float(c.fillna(0).sum()),
        "predict_quota_sum": float(pq.fillna(0).sum()), "predict_enrol_sum": float(pe.fillna(0).sum()),
        "exact_fill_pct": float((q[both] == c[both]).mean() * 100) if both.any() else 0.0,
    }

H = df24[(df24["C_num"] > 0) & (df24["C_23"] > 0) & (df24["Q_num"] > 0)].copy().reset_index(drop=True)
H["S23"] = H["Q_23"].where(H["Q_23"] > 0, H["C_23"]).clip(lower=1)
H["S24"] = H["Q_num"].clip(lower=1)
H["has_S24"] = True
H["has_S23"] = (H["Q_23"].fillna(0) > 0).values

lab23 = [resolve_moet_labor_signal(m, p, "22_23") for m, p in zip(H["M7"], H["Program"])]
lab24 = [resolve_moet_labor_signal(m, p, "23_24") for m, p in zip(H["M7"], H["Program"])]
H["cluster"] = [x[0] for x in lab24]
H["alpha"] = [x[1] for x in lab24]
H["beta"] = [x[2] for x in lab24]
H["g_job24"] = [x[3] for x in lab24]
H["g_job23"] = [x[3] for x in lab23]
H["tierM"] = [x[4] for x in lab24]
H["C"] = H["C_cut"]
H["peer24"] = peer_growth(H, "S24", "S23")
H["rpeer24"] = peer_ratio(H, "S24", "C_23")
H["rpeer23"] = peer_ratio(H, "S23", "C_22")
groups = H["U"].values
N = len(H)
balanced_3yr_mask = (H["C_22"].fillna(0) > 0).values
log(f"Cleaned Census: N = {N} (3-yr positive = {int(balanced_3yr_mask.sum())}), {len(np.unique(groups))} unis")

F24 = pd.DataFrame({
    "D_prev": H["C_23"], "D_prev2": H["C_22"].fillna(0.0), "S_prev": H["S23"], "S_curr": H["S24"],
    "T": H["T"], "C": H["C"], "g_job": H["g_job24"], "alpha": H["alpha"], "beta": H["beta"], "tierM": H["tierM"],
    "top": H["top"], "pub": H["pub"], "priv": H["priv"], "intl": H["intl"], "peer": H["peer24"], "r_peer": H["rpeer24"],
})
X_now, X_exa = make_X(F24, "now"), make_X(F24, "exa")
d_prev = H["C_23"].values.astype(float)
d_true = H["C_num"].values.astype(float)
y = np.clip(np.log(d_true / d_prev), *LOG_CLIP)
S = H["S24"].values.astype(float)
S_prev = H["S23"].values.astype(float)
phi = np.clip(d_prev / S_prev, 0.25, 1.50)
gS = np.clip((S - S_prev) / np.maximum(S_prev, 1), -0.55, 0.85)
d22_vals = H["C_22"].fillna(0.0).values
ghist = np.where(d22_vals > 0, np.clip((d_prev - d22_vals) / np.maximum(d22_vals, 1.0), -0.5, 0.75), 0.0)
v, C, T, intl, has_S = H["v"].values, H["C"].values, H["T"].values, H["intl"].values, H["has_S24"].values

# =============================================================================
# 4. Census 5-fold University-Grouped CV + Hurdle H
# =============================================================================
names_now = ["P0 stack", "P1 +de-bias", "P2 +de-bias +cliff", "P3 +de-bias +cliff +130% cap", "P0 +130% cap only"]
oof = {k: np.zeros(N) for k in names_now + ["E0 stack (ex-ante)", "E2 +cliff (ex-ante)", "Macro OLS (ex-ante)", "Tier-median fill x S_t"]}
oof_base_now = np.zeros((N, 5))
oof_base_exa = np.zeros((N, 5))
cov_now = {k: np.zeros(N) for k in ["lo", "hi", "clo", "chi"]}
cov_exa = {k: np.zeros(N) for k in ["lo", "hi", "clo", "chi"]}
fold_rec, fold_idx, inner_p1_store = [], [], []
for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X_now, y, groups)):
    log(f"Census CV fold {k + 1}/5 ...")
    kap, nk = estimate_kappa(T[tr], C[tr], intl[tr], S[tr], d_true[tr], has_S[tr])
    st = fit_stack("now", X_now[tr], y[tr], d_prev[tr], d_true[tr], groups[tr])
    p0, Hte = predict_stack(st, X_now[te], d_prev[te])
    oof_base_now[te] = Hte
    args_te = (S[te], phi[te], v[te], C[te], T[te], intl[te], kap)
    oof["P0 stack"][te] = p0
    oof["P1 +de-bias"][te] = rule_layer(p0, *args_te, debias=True, cliff=False)
    oof["P2 +de-bias +cliff"][te] = rule_layer(p0, *args_te, debias=True, cliff=True)
    oof["P3 +de-bias +cliff +130% cap"][te] = rule_layer(p0, *args_te, debias=True, cliff=True, cap=True)
    oof["P0 +130% cap only"][te] = rule_layer(p0, *args_te, debias=False, cliff=False, cap=True)
    inner_p2 = rule_layer(st["inner"] @ st["w"], S[tr], phi[tr], v[tr], C[tr], T[tr], intl[tr], kap, True, True)
    cf = fit_conformal(inner_p2, d_true[tr], scale_feats(inner_p2, d_prev[tr], gS[tr], phi[tr], v[tr], st["inner"].std(1)), groups[tr])
    cov_now["lo"][te], cov_now["hi"][te], cov_now["clo"][te], cov_now["chi"][te] = apply_conformal(
        cf, oof["P2 +de-bias +cliff"][te], scale_feats(oof["P2 +de-bias +cliff"][te], d_prev[te], gS[te], phi[te], v[te], Hte.std(1))
    )
    se = fit_stack("exa", X_exa[tr], y[tr], d_prev[tr], d_true[tr], groups[tr])
    e0, He = predict_stack(se, X_exa[te], d_prev[te])
    oof_base_exa[te] = He
    oof["E0 stack (ex-ante)"][te] = e0
    oof["E2 +cliff (ex-ante)"][te] = rule_exante(e0, C[te], T[te], intl[te], kap)
    inner_e0 = se["inner"] @ se["w"]
    cfe = fit_conformal(inner_e0, d_true[tr], scale_feats(inner_e0, d_prev[tr], ghist[tr], phi[tr], v[tr], se["inner"].std(1)), groups[tr])
    cov_exa["lo"][te], cov_exa["hi"][te], cov_exa["clo"][te], cov_exa["chi"][te] = apply_conformal(
        cfe, e0, scale_feats(e0, d_prev[te], ghist[te], phi[te], v[te], He.std(1))
    )
    ols = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(np.column_stack([np.log1p(d_prev[tr]), ghist[tr], F24["g_job"].values[tr]]), y[tr])
    oof["Macro OLS (ex-ante)"][te] = d_prev[te] * np.exp(np.clip(ols.predict(np.column_stack([np.log1p(d_prev[te]), ghist[te], F24["g_job"].values[te]])), -0.60, 0.60))
    fill_tr = pd.Series(d_true[tr][has_S[tr]] / S[tr][has_S[tr]]).groupby(v[tr][has_S[tr]]).median().to_dict()
    oof["Tier-median fill x S_t"][te] = S[te] * np.array([fill_tr.get(x, 1.0) for x in v[te]])
    fold_idx.append((tr, te))
    inner_p1_store.append(rule_layer(st["inner"] @ st["w"], S[tr], phi[tr], v[tr], C[tr], T[tr], intl[tr], kap, debias=True, cliff=False))
    fold_rec.append({"fold": k + 1, "kappa_hat": kap, "n_kappa": nk,
                     **{f"w_now_{n}": float(w) for n, w in zip(LEARNERS, st["w"])},
                     **{f"w_exa_{n}": float(w) for n, w in zip(LEARNERS, se["w"])}})

folds_df = pd.DataFrame(fold_rec)
folds_df.to_csv(os.path.join(OUT_DIR, "census_fold_weights_kappa.csv"), index=False)

phi_raw = np.clip(d_prev / S_prev, 0.10, 2.00)
now_rows = [
    ("Published quota S_t", S), ("0.95 x S_t", 0.95 * S), ("Lagged fill x S_t", phi_raw * S),
    ("Tier-median fill x S_t", oof["Tier-median fill x S_t"]),
] + [(f"{n} (nowcast)", oof_base_now[:, j]) for j, n in enumerate(LEARNERS)] + [(n, oof[n]) for n in names_now]
exa_rows = [
    ("Naive D_t-1", d_prev), ("Damped momentum D_t-1(1+0.5 g)", d_prev * (1 + 0.5 * ghist)),
    ("Macro OLS (ex-ante)", oof["Macro OLS (ex-ante)"]),
] + [(f"{n} (ex-ante)", oof_base_exa[:, j]) for j, n in enumerate(LEARNERS)] + [
    ("E0 stack (ex-ante)", oof["E0 stack (ex-ante)"]), ("E2 +cliff (ex-ante)", oof["E2 +cliff (ex-ante)"])]
tab_now = table(now_rows, d_true, groups, "P2", oof["P2 +de-bias +cliff"])
tab_exa = table(exa_rows, d_true, groups, "E0", oof["E0 stack (ex-ante)"])
tab_now.to_csv(os.path.join(OUT_DIR, "census_nowcast_benchmark.csv"), index=False)
tab_exa.to_csv(os.path.join(OUT_DIR, "census_exante_benchmark.csv"), index=False)
dm_quota = cluster_dm(d_true, S, oof["P2 +de-bias +cliff"], groups)
dm_quota_p0 = cluster_dm(d_true, S, oof["P0 stack"], groups)
dm_fill = cluster_dm(d_true, phi_raw * S, oof["P2 +de-bias +cliff"], groups)
cov_census = {
    "nowcast_local": coverage_report(d_true, cov_now["lo"], cov_now["hi"], d_prev),
    "nowcast_constant": coverage_report(d_true, cov_now["clo"], cov_now["chi"], d_prev),
    "exante_local": coverage_report(d_true, cov_exa["lo"], cov_exa["hi"], d_prev),
    "exante_constant": coverage_report(d_true, cov_exa["clo"], cov_exa["chi"], d_prev),
}

# =============================================================================
# 5. Out-of-time check inside the census: train on 2023 -> test on 2024
# =============================================================================
log("Out-of-time 2023 -> 2024 ...")
tr23 = (H["Q_23"].fillna(0) > 0).values & (H["C_22"].fillna(0) > 0).values & (H["C_23"].fillna(0) > 0).values
F23 = pd.DataFrame({
    "D_prev": H["C_22"].fillna(0.0), "D_prev2": np.nan, "S_prev": np.nan, "S_curr": H["Q_23"].fillna(0.0),
    "T": H["T"], "C": H["C"], "g_job": H["g_job23"], "alpha": H["alpha"], "beta": H["beta"], "tierM": H["tierM"],
    "top": H["top"], "pub": H["pub"], "priv": H["priv"], "intl": H["intl"], "peer": 0.0, "r_peer": H["rpeer23"],
})
X23 = make_X(F23, "red")[tr23]
d23_prev = H["C_22"].values[tr23].astype(float)
d23 = H["C_23"].values[tr23].astype(float)
y23 = np.clip(np.log(d23 / d23_prev), *LOG_CLIP)
st23 = fit_stack("red", X23, y23, d23_prev, d23, groups[tr23])
te24 = has_S
X24r = make_X(F24, "red")[te24]
p_oot, _ = predict_stack(st23, X24r, d_prev[te24])
fill23 = pd.Series(d23 / H["Q_23"].values[tr23]).groupby(v[tr23]).median().to_dict()
oot_rows = [
    ("Published quota S_2024", S[te24]), ("0.95 x S_2024", 0.95 * S[te24]),
    ("Lagged fill x S_2024", (phi_raw * S)[te24]),
    ("Tier-median fill (2023) x S_2024", S[te24] * np.array([fill23.get(x, 1.0) for x in v[te24]])),
    ("Naive D_2023", d_prev[te24]),
    ("Stack trained on 2023 (reduced nowcast)", p_oot),
    ("Stack trained on 2023 + de-bias", rule_layer(p_oot, S[te24], phi[te24], v[te24], C[te24], T[te24], intl[te24], 0.0, True, False)),
]
tab_oot = table(oot_rows, d_true[te24], groups[te24], "stack", p_oot)
tab_oot.to_csv(os.path.join(OUT_DIR, "outoftime_2023_to_2024.csv"), index=False)

# =============================================================================
# 6. Final 2024 Census Models -> Out-of-Time 2025 Evaluation
# =============================================================================
log("Fitting final 2024 census models for 2025 OOT evaluation ...")
kap_all, nk_all = estimate_kappa(T, C, intl, S, d_true, has_S)
fin_now = fit_stack("now", X_now, y, d_prev, d_true, groups)
fin_exa = fit_stack("exa", X_exa, y, d_prev, d_true, groups)
cf25_now = fit_conformal(oof["P2 +de-bias +cliff"], d_true, scale_feats(oof["P2 +de-bias +cliff"], d_prev, gS, phi, v, oof_base_now.std(1)), groups)
cf25_exa = fit_conformal(oof["E0 stack (ex-ante)"], d_true, scale_feats(oof["E0 stack (ex-ante)"], d_prev, ghist, phi, v, oof_base_exa.std(1)), groups)

lab25_all = [resolve_moet_labor_signal(m, p, "24_25") for m, p in zip(df25["M7"], df25["Program"])]
df25["cluster"] = [x[0] for x in lab25_all]
df25["alpha"] = [x[1] for x in lab25_all]
df25["beta"] = [x[2] for x in lab25_all]
df25["g_job"] = [x[3] for x in lab25_all]
df25["tierM"] = [x[4] for x in lab25_all]
df25["S_prev_tmp"] = df25["Q_24"].where(df25["Q_24"] > 0, df25["C_24"]).fillna(0.0)
df25["S_curr_tmp"] = df25["Q_num"].fillna(0.0)
df25["peer25_all"] = peer_growth(df25, "S_curr_tmp", "S_prev_tmp")

Hd = df25[(df25["C_num"] > 0) & (df25["C_24"] > 0) & (df25["Q_num"] > 0)].copy().reset_index(drop=True)
Hd["S_prev"] = Hd["Q_24"].where(Hd["Q_24"] > 0, Hd["C_24"]).astype(float)
Hd["S_curr"] = Hd["Q_num"].astype(float)
Hd["ratio_quota_25_24"] = Hd["S_curr"] / np.maximum(Hd["S_prev"], 1.0)
Hd["grain_clean"] = Hd["ratio_quota_25_24"].between(0.50, 2.00)

F25 = pd.DataFrame({
    "D_prev": Hd["C_24"].astype(float), "D_prev2": Hd["C_23"].fillna(0.0).astype(float),
    "S_prev": Hd["S_prev"], "S_curr": Hd["S_curr"],
    "T": Hd["T"].astype(float), "C": Hd["C_cut"].astype(float),
    "g_job": Hd["g_job"].astype(float), "alpha": Hd["alpha"].astype(float), "beta": Hd["beta"].astype(float),
    "tierM": Hd["tierM"].astype(float), "top": Hd["top"].astype(float), "pub": Hd["pub"].astype(float),
    "priv": Hd["priv"].astype(float), "intl": Hd["intl"].astype(float), "peer": Hd["peer25_all"].astype(float),
    "r_peer": 0.0,
})
y25 = Hd["C_num"].values.astype(float)
dp25 = Hd["C_24"].values.astype(float)
d23_25 = Hd["C_23"].fillna(0.0).values.astype(float)
S25 = Hd["S_curr"].values.astype(float)
Sp25 = Hd["S_prev"].values.astype(float)
phi25 = np.clip(dp25 / np.maximum(Sp25, 1.0), 0.25, 1.50)
gS25 = np.clip((S25 - Sp25) / np.maximum(Sp25, 1.0), -0.55, 0.85)
gh25 = np.where(d23_25 > 0, np.clip((dp25 - d23_25) / np.maximum(d23_25, 1.0), -0.5, 0.75), 0.0)
v25, C25, T25, intl25, u25 = Hd["v"].values, Hd["C_cut"].values, Hd["T"].values, Hd["intl"].values, Hd["U"].values

X25n, X25e = make_X(F25, "now"), make_X(F25, "exa")
P0_25, Hn25 = predict_stack(fin_now, X25n, dp25)
E0_25, He25 = predict_stack(fin_exa, X25e, dp25)
args25 = (S25, phi25, v25, C25, T25, intl25, kap_all)
fill24_by_tier = pd.Series(d_true[has_S] / S[has_S]).groupby(v[has_S]).median().to_dict()
pred25 = {
    "Naive D_2024": dp25,
    "+5% heuristic 1.05 x D_2024": 1.05 * dp25,
    "Damped momentum D_2024(1+0.5 g)": dp25 * (1 + 0.5 * gh25),
    "Macro OLS (ex-ante)": dp25 * np.exp(np.clip(make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(
        np.column_stack([np.log1p(d_prev), ghist, F24["g_job"].values]), y).predict(
        np.column_stack([np.log1p(dp25), gh25, np.clip(Hd["g_job"].values, -0.35, 0.45)])), -0.60, 0.60)),
    "E0 stack (ex-ante)": E0_25,
    "E2 +cliff (ex-ante)": rule_exante(E0_25, C25, T25, intl25, kap_all),
    "Published quota S_2025": S25,
    "0.95 x S_2025": 0.95 * S25,
    "Lagged fill x S_2025": np.clip(dp25 / np.maximum(Sp25, 1), 0.10, 2.00) * S25,
    "Tier-median fill (2024) x S_2025": S25 * np.array([fill24_by_tier.get(x, 1.0) for x in v25]),
    "P0 stack": P0_25,
    "P1 +de-bias": rule_layer(P0_25, *args25, debias=True, cliff=False),
    "P2 +de-bias +cliff": rule_layer(P0_25, *args25, debias=True, cliff=True),
    "P3 +de-bias +cliff +130% cap": rule_layer(P0_25, *args25, debias=True, cliff=True, cap=True),
}
lo_n, hi_n, clo_n, chi_n = apply_conformal(cf25_now, pred25["P2 +de-bias +cliff"], scale_feats(pred25["P2 +de-bias +cliff"], dp25, gS25, phi25, v25, Hn25.std(1)))
lo_e, hi_e, clo_e, chi_e = apply_conformal(cf25_exa, E0_25, scale_feats(E0_25, dp25, gh25, phi25, v25, He25.std(1)))

out25 = pd.DataFrame({
    "U": Hd["U"], "M": Hd["M7"], "M_exact": Hd["M_exact"], "uni": Hd["Uni name"], "prog": Hd["Program"],
    "Program_type": Hd["Program type"], "itype": Hd["Uni type"], "region": Hd["region"],
    "Commence_2023": Hd["C_23"], "Commence_2024": Hd["C_24"], "Enrol_2024": Hd["Q_24"],
    "Enrol_2025": Hd["Q_num"], "Commence_2025": Hd["C_num"],
    "ratio_quota_25_24": Hd["ratio_quota_25_24"], "grain_clean": Hd["grain_clean"],
    "T": Hd["T"], "C": Hd["C_cut"],
})
for k_, p_ in pred25.items():
    out25[k_] = p_
out25["P2_lo90"], out25["P2_hi90"], out25["E0_lo90"], out25["E0_hi90"] = lo_n, hi_n, lo_e, hi_e


def holdout_tables(mask, label):
    yy, gg = y25[mask], u25[mask]
    exa = [(k_, pred25[k_][mask]) for k_ in ["Naive D_2024", "+5% heuristic 1.05 x D_2024", "Damped momentum D_2024(1+0.5 g)",
                                            "Macro OLS (ex-ante)", "E0 stack (ex-ante)", "E2 +cliff (ex-ante)"]]
    now = [(k_, pred25[k_][mask]) for k_ in ["Published quota S_2025", "0.95 x S_2025", "Lagged fill x S_2025",
                                            "Tier-median fill (2024) x S_2025", "P0 stack", "P1 +de-bias",
                                            "P2 +de-bias +cliff", "P3 +de-bias +cliff +130% cap"]]
    te = table(exa, yy, gg, "E0", pred25["E0 stack (ex-ante)"][mask]); te.insert(0, "Horizon", "Ex-ante")
    tn = table(now, yy, gg, "P2", pred25["P2 +de-bias +cliff"][mask]); tn.insert(0, "Horizon", "Nowcast")
    t = pd.concat([te, tn], ignore_index=True)
    t.insert(0, "Sample", label)
    return t


m_clean = Hd["grain_clean"].values
tab25 = pd.concat([
    holdout_tables(m_clean, f"Grain-consistent ({int(m_clean.sum())} programs)"),
    holdout_tables(np.ones(len(Hd), dtype=bool), f"All matched 2025 programs ({len(Hd)})"),
], ignore_index=True)
tab25.to_csv(os.path.join(OUT_DIR, "holdout2025_benchmark.csv"), index=False)

cov25 = {
    "nowcast_local": coverage_report(y25[m_clean], lo_n[m_clean], hi_n[m_clean], dp25[m_clean]),
    "nowcast_constant": coverage_report(y25[m_clean], clo_n[m_clean], chi_n[m_clean], dp25[m_clean]),
    "exante_local": coverage_report(y25[m_clean], lo_e[m_clean], hi_e[m_clean], dp25[m_clean]),
    "exante_constant": coverage_report(y25[m_clean], clo_e[m_clean], chi_e[m_clean], dp25[m_clean]),
}
dm25 = {
    "P2 vs published quota": cluster_dm(y25[m_clean], S25[m_clean], pred25["P2 +de-bias +cliff"][m_clean], u25[m_clean]),
    "P0 vs published quota": cluster_dm(y25[m_clean], S25[m_clean], P0_25[m_clean], u25[m_clean]),
    "P2 vs lagged fill x S": cluster_dm(y25[m_clean], pred25["Lagged fill x S_2025"][m_clean], pred25["P2 +de-bias +cliff"][m_clean], u25[m_clean]),
    "E0 vs naive D_2024": cluster_dm(y25[m_clean], dp25[m_clean], E0_25[m_clean], u25[m_clean]),
    "E0 vs macro OLS": cluster_dm(y25[m_clean], pred25["Macro OLS (ex-ante)"][m_clean], E0_25[m_clean], u25[m_clean]),
}

P2c, P3c = oof["P2 +de-bias +cliff"], oof["P3 +de-bias +cliff +130% cap"]
P2h, P3h = pred25["P2 +de-bias +cliff"][m_clean], pred25["P3 +de-bias +cliff +130% cap"][m_clean]
yh, gh, Sh = y25[m_clean], u25[m_clean], S25[m_clean]


def top5_share(y_, p_):
    ae = np.sort(np.abs(y_ - p_))[::-1]
    return float(ae[:max(1, int(0.05 * len(ae)))].sum() / ae.sum() * 100)


ws_grid = np.linspace(0, 1, 101)
blend = {}
for nm, pc, ph in [("P2", P2c, P2h), ("P3", P3c, P3h)]:
    w_best = float(ws_grid[int(np.argmin([np.mean(np.abs(d_true - (w * S + (1 - w) * pc))) for w in ws_grid]))])
    bc, bh = w_best * S + (1 - w_best) * pc, w_best * Sh + (1 - w_best) * ph
    blend[nm] = {"w_quota": w_best, "census": metrics(d_true, bc), "holdout2025": metrics(yh, bh),
                 "holdout_DM_abs_vs_quota": cluster_dm(yh, Sh, bh, gh), "holdout_DM_sq_vs_quota": cluster_dm(yh, Sh, bh, gh, squared=True)}
phantom = S >= 2 * d_true
tail = {
    "census_DM_sq_quota_vs_P2": cluster_dm(d_true, S, P2c, groups, squared=True),
    "census_DM_sq_quota_vs_P3": cluster_dm(d_true, S, P3c, groups, squared=True),
    "holdout_DM_sq_quota_vs_P2": cluster_dm(yh, Sh, P2h, gh, squared=True),
    "holdout_DM_sq_quota_vs_P3": cluster_dm(yh, Sh, P3h, gh, squared=True),
    "top5pct_share_abs_error": {"census quota": top5_share(d_true, S), "census P2": top5_share(d_true, P2c),
                                "2025 quota": top5_share(yh, Sh), "2025 P2": top5_share(yh, P2h)},
    "census_phantom_share_pct": float(phantom.mean() * 100),
    "census_phantom_MAE": {"quota": float(np.mean(np.abs(d_true - S)[phantom])), "P2": float(np.mean(np.abs(d_true - P2c)[phantom]))},
    "census_nonphantom_MAE": {"quota": float(np.mean(np.abs(d_true - S)[~phantom])), "P2": float(np.mean(np.abs(d_true - P2c)[~phantom]))},
}

# =============================================================================
# 7b. MAE-targeted Hurdle Forecast H and Q
# =============================================================================
log("MAE-targeted models (H hurdle & Q median) ...")
lag_exact = ((H["C_23"] == H["Q_23"]) & (H["Q_23"].fillna(0) > 0)).astype(float).values
quota_same = ((H["S24"] == H["Q_23"]) & (H["Q_23"].fillna(0) > 0)).astype(float).values
uni_rate_lag = pd.Series(lag_exact).groupby(groups).transform("mean").values
X_hq = np.column_stack([X_now, lag_exact, quota_same, uni_rate_lag, np.log(np.maximum(S, 1) / np.maximum(d_prev, 1))])
exact24 = ((d_true == S) & has_S).astype(int)

mae_oof = {k_: np.zeros(N) for k_ in ["H hurdle (exact-fill classifier)", "Q quota-anchored median (lam = 1)", "Q quota-anchored median (lam tuned)"]}
p_exact_oof = np.zeros(N)
mae_fold = []
for k, (tr, te) in enumerate(fold_idx):
    mm = fit_mae_models(X_hq[tr], d_true[tr], S[tr], has_S[tr], groups[tr], inner_p1_store[k])
    preds, p_ = predict_mae_models(mm, X_hq[te], S[te], oof["P1 +de-bias"][te])
    for k_, p__ in preds.items():
        mae_oof[k_][te] = p__
    p_exact_oof[te] = p_
    mae_fold.append({"fold": k + 1, "tau": mm["tau"], "lam": mm["lam"], "auc_inner": mm["auc_inner"]})
auc_census = float(roc_auc_score(exact24, p_exact_oof))
tab_mae_c = table([("Published quota S_t", S), ("P1 +de-bias", oof["P1 +de-bias"])] + list(mae_oof.items()), d_true, groups, "quota", S)

mm_all = fit_mae_models(X_hq, d_true, S, has_S, groups,
                        rule_layer(fin_now["inner"] @ fin_now["w"], S, phi, v, C, T, intl, kap_all, debias=True, cliff=False))
uni_rate_24 = pd.Series(exact24.astype(float)).groupby(groups).mean().to_dict()
ur25 = np.array([uni_rate_24.get(u_, float(np.mean(exact24))) for u_ in Hd["U"]])
lag_exact25 = ((Hd["C_24"] == Hd["Q_24"]) & (Hd["Q_24"].fillna(0) > 0)).astype(float).values
quota_same25 = ((Hd["Q_num"] == Hd["Q_24"]) & (Hd["Q_24"].fillna(0) > 0)).astype(float).values
X25_hq = np.column_stack([X25n, lag_exact25, quota_same25, ur25, np.log(np.maximum(S25, 1) / np.maximum(dp25, 1))])
preds25_mae, p_exact25 = predict_mae_models(mm_all, X25_hq, S25, pred25["P1 +de-bias"])
exact25 = (y25 == S25).astype(int)
auc_2025 = float(roc_auc_score(exact25[m_clean], p_exact25[m_clean])) if 0 < exact25[m_clean].mean() < 1 else float("nan")
auc_2025_all = float(roc_auc_score(exact25, p_exact25)) if 0 < exact25.mean() < 1 else float("nan")
tab_mae_h = table([("Published quota S_2025", Sh), ("P1 +de-bias", pred25["P1 +de-bias"][m_clean])] + [(k_, p__[m_clean]) for k_, p__ in preds25_mae.items()], yh, gh, "quota", Sh)
tab_mae_h_all = table([("Published quota S_2025", S25), ("P1 +de-bias", pred25["P1 +de-bias"])] + [(k_, p__) for k_, p__ in preds25_mae.items()], y25, u25, "quota", S25)

for k_, p__ in preds25_mae.items():
    out25[k_] = p__
routed_c = mae_oof["H hurdle (exact-fill classifier)"] != S
routed_h = (preds25_mae["H hurdle (exact-fill classifier)"] != S25)[m_clean]
routed_h_all = preds25_mae["H hurdle (exact-fill classifier)"] != S25
Hh = preds25_mae["H hurdle (exact-fill classifier)"][m_clean]
Hh_all = preds25_mae["H hurdle (exact-fill classifier)"]

routing = {
    "census_share_routed_to_P1": float(routed_c.mean()),
    "census_MAE_routed": {"quota": float(np.mean(np.abs(d_true - S)[routed_c])), "H": float(np.mean(np.abs(d_true - mae_oof["H hurdle (exact-fill classifier)"])[routed_c]))},
    "census_MAE_kept_quota": float(np.mean(np.abs(d_true - S)[~routed_c])),
    "holdout_share_routed_to_P1": float(routed_h.mean()),
    "holdout_MAE_routed": {"quota": float(np.mean(np.abs(yh - Sh)[routed_h])) if routed_h.any() else 0.0,
                           "H": float(np.mean(np.abs(yh - Hh)[routed_h])) if routed_h.any() else 0.0},
    "holdout_MAE_kept_quota": float(np.mean(np.abs(yh - Sh)[~routed_h])),
    "holdout_all_share_routed_to_P1": float(routed_h_all.mean()),
    "holdout_all_MAE_routed": {"quota": float(np.mean(np.abs(y25 - S25)[routed_h_all])) if routed_h_all.any() else 0.0,
                               "H": float(np.mean(np.abs(y25 - Hh_all)[routed_h_all])) if routed_h_all.any() else 0.0},
}

H_oof = mae_oof["H hurdle (exact-fill classifier)"]
H25 = preds25_mae["H hurdle (exact-fill classifier)"]
ZH_c = scale_feats(H_oof, d_prev, gS, phi, v, oof_base_now.std(1))
_rng = np.random.default_rng(SEED)
_ug = np.unique(groups)
_half = set(_rng.choice(_ug, size=len(_ug) // 2, replace=False))
_in_a = np.array([g in _half for g in groups])
loH_c, hiH_c, cloH_c, chiH_c = (np.zeros(N) for _ in range(4))
for cal in (_in_a, ~_in_a):
    cf_ = fit_conformal(H_oof[cal], d_true[cal], ZH_c[cal], groups[cal])
    loH_c[~cal], hiH_c[~cal], cloH_c[~cal], chiH_c[~cal] = apply_conformal(cf_, H_oof[~cal], ZH_c[~cal])
cf_H = fit_conformal(H_oof, d_true, ZH_c, groups)
loH25, hiH25, cloH25, chiH25 = apply_conformal(cf_H, H25, scale_feats(H25, dp25, gS25, phi25, v25, Hn25.std(1)))
cov_H = {
    "census_local": coverage_report(d_true, loH_c, hiH_c, d_prev),
    "census_constant": coverage_report(d_true, cloH_c, chiH_c, d_prev),
    "holdout_local": coverage_report(y25[m_clean], loH25[m_clean], hiH25[m_clean], dp25[m_clean]),
    "holdout_constant": coverage_report(y25[m_clean], cloH25[m_clean], chiH25[m_clean], dp25[m_clean]),
    "holdout_all_local": coverage_report(y25, loH25, hiH25, dp25),
}

mae_models = {
    "routing": routing,
    "exact_fill_rates": {
        "census_2023": float(lag_exact[H["has_S23"].values].mean()),
        "census_2024": float(exact24[has_S].mean()),
        "holdout_2025_grain_clean": float(exact25[m_clean].mean()),
        "holdout_2025_all": float(exact25.mean()),
    },
    "exact_fill_persistence": {
        "P(exact24|exact23)": float(exact24[lag_exact == 1].mean()),
        "P(exact24|not exact23)": float(exact24[lag_exact == 0].mean()),
    },
    "classifier_AUC": {"census_oof": auc_census, "holdout2025": auc_2025, "holdout2025_all": auc_2025_all},
    "folds": mae_fold, "full_census_tau": mm_all["tau"], "full_census_lam": mm_all["lam"],
    "squared_DM_vs_quota": {
        "census": {k_: cluster_dm(d_true, S, p__, groups, squared=True) for k_, p__ in mae_oof.items()},
        "holdout2025": {k_: cluster_dm(yh, Sh, p__[m_clean], gh, squared=True) for k_, p__ in preds25_mae.items()},
        "holdout2025_all": {k_: cluster_dm(y25, S25, p__, u25, squared=True) for k_, p__ in preds25_mae.items()},
    },
    "conformal_H": cov_H,
}
tab_mae_c.to_csv(os.path.join(OUT_DIR, "mae_models_census.csv"), index=False)
tab_mae_h.to_csv(os.path.join(OUT_DIR, "mae_models_holdout2025.csv"), index=False)
tab_mae_h_all.to_csv(os.path.join(OUT_DIR, "mae_models_holdout2025_all.csv"), index=False)
out25["H_lo90"], out25["H_hi90"] = loH25, hiH25
out25.to_csv(os.path.join(OUT_DIR, "holdout2025_group_predictions.csv"), index=False, encoding="utf-8-sig")

census_full = pd.DataFrame({
    "U": groups, "y": d_true, "D_prev": d_prev, "S_t": S, "has_S_t": has_S,
    **{f"{n} (nowcast)": oof_base_now[:, j] for j, n in enumerate(LEARNERS)},
    **{f"{n} (ex-ante)": oof_base_exa[:, j] for j, n in enumerate(LEARNERS)},
    **{k_: v_ for k_, v_ in oof.items()}, **{k_: v_ for k_, v_ in mae_oof.items()},
    "H_lo90": loH_c, "H_hi90": hiH_c,
})
census_full.to_csv(os.path.join(OUT_DIR, "census_oof_predictions.csv"), index=False)

# =============================================================================
# 7c. TreeSHAP, tier table, top 10 misses in 2025, panel aggregates
# =============================================================================
contrib_x = fin_now["models"][1].get_booster().predict(xgb.DMatrix(X_now), pred_contribs=True)[:, :-1]
contrib_l = fin_now["models"][0].predict(X_now, pred_contrib=True)[:, :-1]
shap_x = np.mean(np.abs(contrib_x), axis=0)
shap_l = np.mean(np.abs(contrib_l), axis=0)
shap_df = pd.DataFrame({
    "Feature": FEAT_NOW,
    "XGBoost_meanabs_SHAP_pct": shap_x / shap_x.sum() * 100,
    "LightGBM_meanabs_SHAP_pct": shap_l / shap_l.sum() * 100,
}).sort_values("XGBoost_meanabs_SHAP_pct", ascending=False).reset_index(drop=True)
shap_df.to_csv(os.path.join(OUT_DIR, "treeshap_nowcast_boosted.csv"), index=False)

TIER_NAME = {
    0.18: "Tier 1: International",
    0.02: "Tier 2: National flagship public",
    0.08: "Tier 3: Other public",
    0.20: "Tier 4: Private",
    0.40: "Tier 5: Architecture, planning, fine arts (program-level)",
}
tier_tab = pd.DataFrame({
    "v_tau": v, "Tier": [TIER_NAME[x] for x in v],
    "lagged_fill": np.clip(d_prev / S_prev, 0.25, 1.50),
    "fill_2024": np.where(has_S, d_true / S, np.nan), "exact_2024": exact24.astype(float),
})
tier_tab = tier_tab.groupby(["v_tau", "Tier"]).agg(
    N=("v_tau", "size"), mean_lagged_fill=("lagged_fill", "mean"),
    median_fill_2024=("fill_2024", "median"), mean_fill_2024=("fill_2024", "mean"),
    exact_fill_share_2024=("exact_2024", "mean"),
).reset_index()
tier_tab["mean_phi_eff"] = [float(np.mean(np.clip(d_prev / S_prev, 0.40, 1.50)[v == x] * (1 + x))) for x in tier_tab["v_tau"]]
tier_tab.to_csv(os.path.join(OUT_DIR, "tier_table.csv"), index=False)

miss = out25[out25["grain_clean"]].copy()
miss["quota_abs_error"] = (miss["Commence_2025"] - miss["Enrol_2025"]).abs()
miss = miss.sort_values("quota_abs_error", ascending=False).head(10)
miss[["U", "M_exact", "uni", "prog", "Program_type", "itype", "Enrol_2025", "Commence_2025", "quota_abs_error",
      "H hurdle (exact-fill classifier)", "P1 +de-bias", "E0 stack (ex-ante)"]].to_csv(
    os.path.join(OUT_DIR, "largest_quota_misses_2025.csv"), index=False, encoding="utf-8-sig"
)

summary = {
    "panel_stats": panel_stats,
    "uncleaned_enr_csv_census": {"N": int(len(H_unclean)), **m_unclean_quota},
    "census": {
        "N": int(N), "N_3yr_positive": int(balanced_3yr_mask.sum()), "universities": int(len(np.unique(groups))),
        "regions": H["region"].value_counts().to_dict(),
        "tierM_counts": H["tierM"].value_counts().sort_index().to_dict(),
        "fill_above_130_pct": float((d_true / S > 1.30).mean() * 100),
        "contraction_lt_035_pct": float((d_true / d_prev < 0.35).mean() * 100),
        "kappa_hat_full_census": kap_all, "n_kappa_subset": nk_all,
        "kappa_hat_by_fold": folds_df["kappa_hat"].round(4).tolist(),
        "weights_nowcast_mean": dict(zip(LEARNERS, np.round(folds_df[[f"w_now_{n}" for n in LEARNERS]].mean().values, 4))),
        "weights_nowcast_sd": dict(zip(LEARNERS, np.round(folds_df[[f"w_now_{n}" for n in LEARNERS]].std(ddof=0).values, 4))),
        "weights_exante_mean": dict(zip(LEARNERS, np.round(folds_df[[f"w_exa_{n}" for n in LEARNERS]].mean().values, 4))),
        "DM_P2_vs_quota": dm_quota, "DM_P0_vs_quota": dm_quota_p0, "DM_P2_vs_lagged_fill": dm_fill,
        "conformal": cov_census,
    },
    "holdout2025": {
        "groups_total": int(len(Hd)), "universities_all": int(len(np.unique(u25))),
        "groups_grain_clean": int(m_clean.sum()), "universities_grain_clean": int(len(np.unique(u25[m_clean]))),
        "public_share_clean": float(Hd.loc[m_clean, "pub"].mean() * 100),
        "DM": dm25, "conformal": cov25,
    },
    "tail_diagnostics": tail,
    "quota_poise_blend": blend,
    "mae_targeted_models": mae_models,
    "runtime_s": round(time.time() - T0, 1),
}
with open(os.path.join(OUT_DIR, "reanalysis_summary.json"), "w", encoding="utf-8") as fp:
    json.dump(summary, fp, indent=2, ensure_ascii=False, default=float)


def md(df_, cols, fmt=None):
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df_.iterrows():
        cells = [
            fmt.get(c, "{:.2f}").format(r[c]) if isinstance(r[c], (float, np.floating)) and pd.notna(r[c]) else str(r[c])
            for c in cols
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


fmt = {"MAE": "{:.2f}", "RMSE": "{:.1f}", "MedAE": "{:.1f}", "R2": "{:.3f}", "r": "{:.3f}", "DM_p": "{:.3g}",
       "MAE_CI_low": "{:.1f}", "MAE_CI_high": "{:.1f}"}
for t_ in (tab_now, tab_exa, tab_oot, tab25, tab_mae_c, tab_mae_h, tab_mae_h_all):
    t_["MAE [95% CI]"] = [f"{a:.2f} [{b:.1f}, {c:.1f}]" for a, b, c in zip(t_["MAE"], t_["MAE_CI_low"], t_["MAE_CI_high"])]
dmcol_now = [c for c in tab_now.columns if c.startswith("DM_t_vs")][0]
dmcol_exa = [c for c in tab_exa.columns if c.startswith("DM_t_vs")][0]
dmcol_oot = [c for c in tab_oot.columns if c.startswith("DM_t_vs")][0]
lines = [
    "# POISE v3 re-analysis on audited 2022-2026 UG panel",
    "",
    f"Generated by `run_analysis.py` in {summary['runtime_s']} s.",
    "",
    f"## 1. Census nowcast (2024; N = {N:,}, {len(np.unique(groups))} universities; 5-fold university-grouped CV)",
    "",
    md(tab_now, ["Model", "MAE [95% CI]", "RMSE", "MedAE", "R2", dmcol_now, "DM_p"], fmt),
    "",
    "## 2. Census ex-ante (2024; no 2024 quota; same folds)",
    "",
    md(tab_exa, ["Model", "MAE [95% CI]", "RMSE", "MedAE", "R2", dmcol_exa, "DM_p"], fmt),
    "",
    "## 3. Out-of-time check: train on 2023 targets -> test on 2024",
    "",
    md(tab_oot, ["Model", "MAE [95% CI]", "RMSE", "MedAE", "R2", dmcol_oot, "DM_p"], fmt),
    "",
    "## 4. 2025 out-of-time holdout (trained on 2024 only)",
    "",
    f"All matched 2025 programs: N = {len(Hd):,} ({summary['holdout2025']['universities_all']} universities). "
    f"Grain-consistent (`0.50 <= S25/S24 <= 2.00`): N = {int(m_clean.sum()):,} ({summary['holdout2025']['universities_grain_clean']} universities).",
    "",
    md(tab25, ["Sample", "Horizon", "Model", "MAE [95% CI]", "RMSE", "MedAE", "R2", "DM_t_vs_E0", "DM_t_vs_P2", "DM_p"], fmt).replace("nan", "—"),
    "",
    f"## 5. Hurdle H vs Published Quota (Census N={N:,}, 2025 Grain-Clean N={int(m_clean.sum()):,}, 2025 All N={len(Hd):,})",
    "",
    md(tab_mae_c, ["Model", "MAE [95% CI]", "RMSE", "MedAE", "R2", "DM_t_vs_quota", "DM_p"], fmt),
    "",
    md(tab_mae_h, ["Model", "MAE [95% CI]", "RMSE", "MedAE", "R2", "DM_t_vs_quota", "DM_p"], fmt),
    "",
    md(tab_mae_h_all, ["Model", "MAE [95% CI]", "RMSE", "MedAE", "R2", "DM_t_vs_quota", "DM_p"], fmt),
]
with open(os.path.join(OUT_DIR, "REANALYSIS_RESULTS.md"), "w", encoding="utf-8") as fp:
    fp.write("\n".join(lines) + "\n")
log("Done. Outputs written to " + OUT_DIR)
