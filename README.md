<div align="center">

# Forecasting Against a Published Ceiling
### Quota-Anchored Targets, Censored Benchmarks, and Out-of-Time Evaluation of University Intake

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-1baf7a.svg)](LICENSE)
[![Methodology](https://img.shields.io/badge/Framework-Quota--Anchored%20Censored%20%26%20Hurdle%20ML-eb6834.svg)](#model-architecture)

**Dat Tat Mai** [![ORCID](https://img.shields.io/badge/ORCID-0009--0006--5256--5646-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0006-5256-5646) · **James Jin Kang** [![ORCID](https://img.shields.io/badge/ORCID-0000--0002--0242--4187-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0002-0242-4187)  
*RMIT University Vietnam: School of Science, Engineering & Technology & Market Intelligence & Strategy*

[Architecture](#model-architecture) · [Key Benchmarks](#benchmark-results) · [Quick Start (Synthetic Data)](#quick-synthetic-smoke-test-no-proprietary-data-required) · [Full Reproduction](#reproducing-the-papers-exact-tables-and-figures)

</div>

---

> [!IMPORTANT]
> **Central empirical finding:** Across Vietnam's audited 2022-2026 national panel (`26,895` rows, `309` universities; strictly lagged $t-1$ vacancies across every model), **62.8%** of continuing programs in the 2024 census (`N = 5,385`, `298` universities) report intake matching their **exact published quota** (`51.2%` after excluding 71 uniform-exact campuses). Target ablations, including a pure single-factor control under widened non-binding clipping, show that modeling the **log fill ratio** $Z_{i,t} = \ln(D_{i,t}/S_{i,t})$ rather than unanchored log growth $Y_{i,t} = \ln(D_{i,t}/D_{i,t-1})$ cuts 2024 MAE by **21.5%** (`14.86 -> 11.67`, paired difference `-3.19`, 95% CI `[-4.44, -1.93]`, $p < 0.001$), aligns ML with canonical censored/multilevel baselines (REML HLM, Capped L1, iterative Powell CLAD, upper-censored Tobit, Duan-smeared Cragg EV), and raises combined tuition and institutional-tier TreeSHAP attribution from **2.5%** to **45.8%**. Hurdle stacking attains the lowest full-census 2024 MAE (**H-Hard** `11.29`; **H-Soft** `11.32 vs. 12.35`, paired difference `-1.03`, 95% CI `[-1.92, -0.15]`, $p = 0.022$, fold-overlap $p = 0.134$), yet continuous **QA-Stack** (`14.24/34.4`) beats H-Soft (`14.45/36.5`) on mixed-reporting campuses, Tobit (median) (`11.77/29.5`) enters *both* 90% MCS sets, and interior-only **Cragg-ML** lowers RMSE to `28.1` and removes raw ceiling sum bias. Strictly out of time in 2025, after admission-round unification compressed reported exact filling to `10.4%` (`11.3%` all-matched), H-Soft and Capped L1 tie $S_{2025}$ on aggregate MAE (`18.50 / 18.46 vs. 18.51` grain-consistent; `20.13 vs. 20.21` all-matched), 90% cluster-weighted conformal coverage falls from `89.3%` to `74.6%`, and quantile-consistent 2:1/3:1 asymmetric pinball-loss tests show that a rescaled quota ties every fitted model ($p \ge 0.68$).

---

## Model Architecture

1. **Multi-Level Feature Pillars (19 quota-anchored / 15 growth / 13 ex-ante features; zero hand-set priors):** Scale, lagged fill, leave-one-institution-out peer quota growth, and quota-jump/reporting history (`Pillar I / I-QA`); tuition, predetermined institutional selectivity tier $C_i$, and unshielded tuition burden (`Pillar II`); lagged intake momentum and strictly lagged $t-1$ normalized $K=9$ Dirichlet-smoothed vacancy-share growth (`Pillar III`); charter indicators and MOET taxonomy tier (`Pillar IV`).
2. **Four Head-to-Head Model Families:**
   - Operational quota & simple scaling rules ($S_t$, $0.95 S_t$, lagged fill $\times S_t$, OOF tier-median fill $\times S_t$)
   - Unanchored log-growth ML ($Y_{i,t} = \ln(D_{i,t}/D_{i,t-1})$: `G0`, `G1`, `G2`, `G-19`, widened-clip `G-19`)
   - Canonical higher-education & censored econometric baselines on $Z_{i,t} = \ln(D_{i,t}/S_{i,t})$ (REML HLM, Capped L1, iterative Powell CLAD, upper-censored Tobit median/exact EV, Cragg two-part EV/threshold, Poisson offset)
   - Quota-anchored log-fill ML & hurdles (**QA-19-nomono**, **QA-Stack**, **Jump-QA**, **H-Hard**, **H-Soft**, interior-only **Cragg-ML**)
3. **Smooth-Convex Simplex Stacking, Uncertainty & Inference:** Back-transform log-fill to headcounts first, estimate simplex weights via a $C^\infty$ convex pseudo-Huber composite loss ($\delta = 0.5$ students) inside nested university-grouped CV; evaluate via university-clustered Diebold–Mariano tests, restricted Rademacher/Webb wild cluster bootstrap, 16-model 90% MCS, asymmetric 2:1/3:1 pinball loss, and single-split cluster-weighted 90% conformal intervals (Dunn et al., 2023).

---

## Benchmark Results

| Evaluation Set | Model | Horizon | MAE [95% CI] | RMSE | MedAE | $R^2$ | Clustered DM $t$ ($p_{\text{abs}} / p_{\text{sq}}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2024 Census** (`N = 5,385`, `298` unis) | Published quota $S_t$ | Nowcast | 12.35 `[9.9, 15.0]` | 36.6 | 0.0 | 0.886 | Reference |
| | G0 / G-19 / G-19 wide-clip | Nowcast | 25.57 / 23.29 / 14.86 | 57.2 / 55.5 / 38.3 | 9.0 / 5.9 / 4.0 | 0.723–0.876 | $-7.57$ / $-6.75$ / $-2.82$ |
| | QA-19-nomono (single-factor $Z_{i,t}$) | Nowcast | 11.67 `[9.9, 13.6]` | 30.3 | 2.7 | 0.922 | `+1.20` (`0.231 / 0.001`) |
| | HLM (REML, cond. $\text{ICC}=0.479$) / Capped L1 | Nowcast | 14.74 / 12.14 | 28.5 / 35.8 | 7.3 / 0.3 | 0.931 / 0.891 | `-2.65` (`0.008 / 0.009`) / `+2.09` (`0.037 / <0.001`) |
| | Upper-censored Tobit (median / exact EV) | Nowcast | 11.77 / 14.39 | 29.5 / **28.1** | 0.0 / 6.3 | 0.926 / **0.933** | `+0.99` (`0.323 / 0.044`) / `-2.22` (`0.027 / 0.024`) |
| | Cragg two-part (EV, Duan) / Iterative Powell CLAD | Nowcast | 13.92 / 11.81 | **28.1** / 30.4 | 6.1 / --- | **0.933** / 0.922 | `-1.97` (`0.050 / 0.005`) / `+1.04` (`0.301 / 0.013`) |
| | QA-Stack / **H-Hard** / **H-Soft** / **Cragg-ML** | Nowcast | 11.80 / **11.29** / 11.32 / 12.79 | 30.3 / 31.9 / 32.0 / **28.1** | 2.9 / 0.0 / 0.5 / 5.3 | 0.913–**0.933** | H-Soft: `+2.31` (`0.022 / 0.005`) |
| | Macro OLS / Linear-13 (Ridge) / **E0** | Ex-ante | 59.97 / 60.10 / **59.11** | 99.7 / 99.9 / **95.9** | 34.6 / 34.4 / 34.4 | 0.156–0.221 | E0 vs OLS: `+1.20` (`0.232 / 0.070`) |
| **2024 Mixed-Reporting** (`N = 4,108`, `227` unis) | Quota / **QA-Stack** / H-Soft | Nowcast | 16.19 / **14.24** / 14.45 | 41.9 / **34.4** / 36.5 | 0.0 / 4.2 / 2.9 | 0.858–0.905 | QA-Stack: `+2.91` (`0.004 / <0.001`) |
| **2025 Holdout — Primary All-Matched** (`N = 3,348`, `158` unis) | Quota / G0 / QA-Stack / **H-Soft** / Cragg-ML | Nowcast | 20.21 / 31.66 / 20.43 / **20.13** / 21.20 | 79.0 / 99.0 / 78.7 / 78.5 / 79.3 | 6.0 / 12.1 / 7.2 / 6.7 / 8.2 | 0.571–0.731 | H-Soft: `+0.48` (`0.632 / 0.323`) |
| | Naive $D_{2024}$ / Macro OLS / Linear-13 / **E0** | Ex-ante | 72.86 / 67.86 / 68.43 / **65.85** | 141.5 / 140.1 / 140.6 / **134.0** | 39.0 / 39.0 / 39.4 / **38.6** | 0.122–0.213 | E0 vs OLS: `+2.85` (`0.005 / <0.001`) |
| **2025 Holdout — Grain-Consistent** (`N = 2,179`, `146` unis) | Quota / **Capped L1** / Tobit / QA-Stack / H-Soft | Nowcast | 18.51 / **18.46** / 18.77 / 18.82 / 18.50 | 41.2 / 40.9 / 41.4 / 40.0 / 39.6 | 6.6–7.3 | 0.888–0.898 | H-Soft: `+0.03` (`0.979 / 0.341`) |
| **Pooled 2023–2025 CV** (`N = 8,733`, `299` unis) | Quota / QA-Stack / **H-Soft** | Nowcast | 15.37 / 15.01 / **14.81** | 56.8 / **54.3** / 54.8 | --- | 0.799–0.813 | H-Soft: (`0.055 / 0.023`) |

- **2026 National Projection (`5,755` programs, `257` reporting universities, `693,171` effective seats):** Raw pooled H-Soft sum is **665,742** (`96.0%` fill; $-5.48\%$ pooled CV deviation of predicted sums, or $+5.80\%$ over-prediction vs. realized intake); macro-ratio-calibrated H-Soft is **629,256** (`90.8%` fill; tier-specific calibrated total **629,233**; calibrated within-regime 90% CI `[614,756, 642,798]`), closely matching interior-only **Cragg-ML** (**629,077**, `90.8%`), pooled Duan-smeared **Cragg EV** (**627,114**, `90.5%`), and post-reform 2025-only H-Soft (**651,620**, `94.0%`) inside the two-regime historical scenario band **[604,533, 662,044]** (`87.2%–95.5%` fill; pooled exact Tobit EV **601,858**, `86.8%`).
- **Matched-Feature TreeSHAP Discovery:** Holding all 19 features and L1 loss identical, Pillar II combined pricing and institutional-tier attribution rises from **2.5%** (`G-19`) to **45.8%** (`QA-19`; `39.8%` in `LGB-QA`; **30.9%** with 10 broad MOET field + 3 region dummies). Pure log tuition $\ln(1+T_{i,t})$ accounts for `11.7%` (XGB) / `5.3%` (LGB).

---

## Quick Synthetic Smoke Test (No Proprietary Data Required)

```bash
pip install -r requirements.txt
python generate_synthetic_data.py --out-dir synthetic_data
python run_analysis.py --data-dir synthetic_data --out-dir synthetic_outputs
python posthoc_ijf_checks.py synthetic_outputs > synthetic_outputs/posthoc_ijf_checks.json
python posthoc_jof_checks.py synthetic_outputs
python make_tables.py --outputs synthetic_outputs --tables synthetic_tables
python make_figures.py --outputs synthetic_outputs --figures synthetic_figures
python make_jof_figures.py --outputs synthetic_outputs --figures synthetic_figures
```

---

## Reproducing the Paper's Exact Tables and Figures

Authorized users with access to the compiled dataset directory can reproduce all LaTeX tables and vector PDF figures directly:

```bash
python run_analysis.py --data-dir /path/to/data
python posthoc_ijf_checks.py outputs > outputs/posthoc_ijf_checks.json
python posthoc_jof_checks.py outputs
python make_tables.py
python make_figures.py
python make_jof_figures.py
```

All stochastic learners, conformal splits, and university-cluster bootstraps use fixed seed `SEED = 42`. Released under the [MIT License](LICENSE).

---

## Post-Hoc Verification Scripts

- **`posthoc_ijf_checks.py`**: Reads `outputs/census_oof_predictions.csv` and `outputs/holdout2025_group_predictions.csv` without refitting models; computes head-to-head QA-Stack vs. H-Soft tests, 2025 pre-quota grain-consistency splits, quantile-consistent asymmetric loss rescaling, equal-wave-weight 2026 calibration, and relative MAE against the quota.
- **`posthoc_jof_checks.py`**: Computes paired MAE differences (Model minus Reference) with 95% university-clustered confidence intervals across all evaluation regimes and exact target-clipping binding frequencies across default and widened bounds (`outputs/posthoc_jof_checks.json`).
- **`make_jof_figures.py`**: Generates the three multi-panel vector PDF figures (`fig_jof_target_mechanism.pdf`, `fig_jof_paired_forest.pdf`, and `fig_jof_loss_and_2026.pdf`) strictly from saved pipeline outputs.
