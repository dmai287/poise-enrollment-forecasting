# -*- coding: utf-8 -*-
"""
Synthetic benchmark dataset generator for the POISE replication pipeline.

Generates a completely synthetic dataset with zero real institutional records
matching the schema expected by `run_analysis.py`, so reviewers and users can
execute the full pipeline end-to-end (analysis -> LaTeX tables -> vector figures)
without access to the proprietary admission dataset or private crosswalk.

Usage:
    python generate_synthetic_data.py [--out-dir DIR] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def build_synthetic_dataset(out_dir: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    phase2_dir = out_dir / "phase2_improved_model"
    phase2_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic crosswalk copied from crosswalk.example.json
    cw_src = HERE / "crosswalk.example.json"
    cw_dst = out_dir / "crosswalk.json"
    shutil.copy2(cw_src, cw_dst)

    # 2. Synthetic job postings workbook matching crosswalk.example.json codes (PRG-A..PRG-L)
    prog_titles = [
        ("PRG-A", "Synthetic Data Science & AI"),
        ("PRG-B", "Synthetic Logistics & Supply Chain"),
        ("PRG-C", "Synthetic Cybersecurity"),
        ("PRG-D", "Synthetic Semiconductor Engineering"),
        ("PRG-E", "Synthetic Robotics & Automation"),
        ("PRG-F", "Synthetic Civil Engineering"),
        ("PRG-G", "Synthetic Business Administration"),
        ("PRG-H", "Synthetic Architecture"),
        ("PRG-I", "Synthetic Interior Design"),
        ("PRG-J", "Synthetic Digital Media"),
        ("PRG-K", "Synthetic Psychology"),
        ("PRG-L", "Synthetic Environmental Science"),
    ]
    job_rows = []
    for i, (code, title) in enumerate(prog_titles):
        base_lc = 300 + 80 * i
        base_vnu = 200 + 50 * i
        job_rows.append({
            "Program Code": code,
            "Program Title": title,
            "Lightcast Occupation Postings 2022": int(base_lc * rng.uniform(0.85, 1.15)),
            "Lightcast Occupation Postings 2023": int(base_lc * 1.45 * rng.uniform(0.85, 1.15)),
            "Lightcast Occupation Postings 2024": int(base_lc * 1.75 * rng.uniform(0.85, 1.15)),
            "Lightcast Occupation Postings 2025": int(base_lc * 1.90 * rng.uniform(0.85, 1.15)),
            "Lightcast Occupation Postings 2026 (Jan-Jun)": int(base_lc * 0.95 * rng.uniform(0.85, 1.15)),
            "VNU Postings 2022": int(base_vnu * rng.uniform(0.85, 1.15)),
            "VNU Postings 2023": int(base_vnu * 1.40 * rng.uniform(0.85, 1.15)),
            "VNU Postings 2024": int(base_vnu * 1.65 * rng.uniform(0.85, 1.15)),
            "VNU Postings 2025": int(base_vnu * 1.80 * rng.uniform(0.85, 1.15)),
            "VNU Postings 2026 (YTD)": int(base_vnu * 0.90 * rng.uniform(0.85, 1.15)),
        })
    with pd.ExcelWriter(out_dir / "Job list in Vietnam.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(job_rows).to_excel(writer, sheet_name="Combined_Titles", index=False)

    # 3. Synthetic 40-university panel across 2022-2026 covering all 5 institutional tiers
    cities_regions = [
        ("Hà Nội", "Northern Vietnam"),
        ("TP. Hồ Chí Minh", "Southern Vietnam"),
        ("Đà Nẵng", "Central Vietnam"),
    ]
    catalog = [
        ("7480201", "Công nghệ thông tin", "Đại trà"),
        ("7510301", "Công nghệ kỹ thuật điều khiển và tự động hóa", "Đại trà"),
        ("7520103", "Kỹ thuật xây dựng", "Đại trà"),
        ("7340101", "Quản trị kinh doanh", "Đại trà"),
        ("7580101", "Kiến trúc", "Đại trà"),
        ("7320104", "Truyền thông đa phương tiện", "Đại trà"),
        ("7420101", "Khoa học môi trường", "Đại trà"),
        ("7310401", "Tâm lý học", "Đại trà"),
        ("7720201", "Dược học", "Đại trà"),
    ]

    uni_specs = []
    for u_idx in range(1, 41):
        u_code = f"U{u_idx:03d}"
        city, region = cities_regions[(u_idx - 1) % len(cities_regions)]
        if u_idx <= 3:
            uni_name = f"Example International University {u_idx}"
            utype = "QUỐC TẾ"
            tier_tuition = 180e6
            cutoff = 21.0
            exact_p = 0.35
            mean_fill = 0.86
        elif u_idx <= 13:
            uni_name = f"Đại học Quốc gia Synthetic {u_idx}"
            utype = "CÔNG LẬP"
            tier_tuition = 28e6
            cutoff = 25.5
            exact_p = 0.70
            mean_fill = 1.00
        elif u_idx <= 27:
            uni_name = f"Đại học Công lập Synthetic {u_idx}"
            utype = "CÔNG LẬP"
            tier_tuition = 24e6
            cutoff = 21.0
            exact_p = 0.65
            mean_fill = 0.94
        else:
            uni_name = f"Đại học Dân lập Synthetic {u_idx}"
            utype = "DÂN LẬP"
            tier_tuition = 62e6 if u_idx % 2 == 0 else 48e6
            cutoff = 16.5
            exact_p = 0.35
            mean_fill = 0.72
        uni_specs.append((u_code, uni_name, utype, city, region, tier_tuition, cutoff, exact_p, mean_fill))

    panel_rows = []
    enr_rows = []
    for u_code, uni_name, utype, city, region, tier_tuition, cutoff, exact_p, mean_fill in uni_specs:
        for m_code, prog_name, ptype in catalog:
            q23 = int(rng.integers(60, 420))
            fill23 = 1.0 if rng.random() < exact_p * 0.6 else float(np.clip(rng.normal(mean_fill, 0.16), 0.25, 1.15))
            c23 = max(10, int(round(q23 * fill23)))
            c22 = max(10, int(round(c23 * rng.uniform(0.80, 1.18))))

            q24 = int(np.clip(round(q23 * rng.uniform(0.85, 1.25)), 40, 600))
            if "kiến trúc" in prog_name.lower():
                eff_fill24 = 0.65
            else:
                eff_fill24 = mean_fill
            if cutoff < 24.0 and tier_tuition > 50e6 and utype != "QUỐC TẾ":
                eff_fill24 *= float(np.exp(-0.10 * (3.5 - 12.0 * 15e6 / tier_tuition)))
            fill24 = 1.0 if rng.random() < exact_p else float(np.clip(rng.normal(eff_fill24, 0.22), 0.18, 1.18))
            c24 = max(8, int(round(q24 * fill24)))

            # Synthetic 2025 with lower exact-fill probability (~15%) and realistic tails
            q25 = int(np.clip(round(q24 * rng.uniform(0.75, 1.35)), 40, 650))
            fill25 = 1.0 if rng.random() < 0.14 else float(np.clip(rng.normal(eff_fill24 * 0.96, 0.25), 0.12, 1.25))
            c25 = max(5, int(round(q25 * fill25)))

            q26 = int(np.clip(round(q25 * rng.uniform(0.85, 1.20)), 40, 700))

            for yr, q_val, c_val in [
                (2022, np.nan, c22),
                (2023, q23, c23),
                (2024, q24, c24),
                (2025, q25, c25),
                (2026, q26, np.nan),
            ]:
                panel_rows.append({
                    "Year": yr,
                    "Uni code": u_code,
                    "Uni name": uni_name,
                    "Uni type": utype,
                    "City": city,
                    "Code": m_code,
                    "Program": prog_name,
                    "Program type": ptype,
                    "Quota": q_val,
                    "Commence": c_val,
                    "HỌC PHÍ/ NĂM": int(tier_tuition),
                })

            enr_rows.append({
                "University Code": u_code,
                "MOET Program Code": m_code,
                "Geographic Region": region,
                "Commence 2022": c22,
                "Commence 2023": c23,
                "Commence 2024": c24,
                "Enrolment 2022": np.nan,
                "Enrolment 2023": q23,
                "Enrolment 2024": q24,
                "Enriched_Tuition_VND": int(tier_tuition),
                "Estimated_Cutoff_Score_30": cutoff,
            })

    with pd.ExcelWriter(out_dir / "UG 22-26_cleaned_v2.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(panel_rows).to_excel(writer, sheet_name="Data", index=False)
    pd.DataFrame(enr_rows).to_csv(phase2_dir / "enriched_program_dataset_phase2.csv", index=False)
    print(f"Wrote synthetic benchmark dataset ({len(panel_rows):,} rows across {len(uni_specs)} synthetic universities) to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(HERE / "synthetic_data"), help="output folder for synthetic dataset")
    ap.add_argument("--seed", type=int, default=42, help="random seed")
    args = ap.parse_args()
    build_synthetic_dataset(Path(args.out_dir), seed=args.seed)
