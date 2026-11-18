<div align="center">

# Higher Education Enrollment Forecasting:<br/>A Hurdle-Stacking Machine Learning Algorithm (POISE)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-1baf7a.svg)](LICENSE)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-2a78d6.svg)](https://github.com/dmai287/poise-enrollment-forecasting/releases/tag/v1.0.0)
[![Methodology](https://img.shields.io/badge/Framework-Hurdle%20%2B%20Stacking%20%2B%20Conformal-eb6834.svg)](#model-architecture)

**Dat Tat Mai** [![ORCID](https://img.shields.io/badge/ORCID-0009--0006--5256--5646-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0006-5256-5646) · **James Jin Kang** [![ORCID](https://img.shields.io/badge/ORCID-0000--0002--0242--4187-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0002-0242-4187)  
*RMIT University — School of Science (Computing Technologies) & School of Science, Engineering & Technology*

[Architecture](#model-architecture) · [Key Benchmarks](#benchmark-results) · [Quick Start (Synthetic Data)](#quick-synthetic-smoke-test-no-proprietary-data-required) · [Full Reproduction](#reproducing-the-papers-exact-tables-and-figures) · [Citation](#citation)

</div>

---

> [!IMPORTANT]
> **Central empirical finding:** In centralized admission systems, **62.8%** of continuing undergraduate programs in the 2024 census (`N = 5,385`, `298` universities) enroll their **exact published quota** to the student. Continuous machine-learning models lose average accuracy by nudging compliant programs away from $S_{i,t}$, whereas the published quota fails sharply in the tail (`50.0%` of total census error comes from the worst `5%` of programs, mostly inflated *"phantom quotas"*).  
> Our two-step **Hurdle Forecast (H)** keeps $S_{i,t}$ by default and routes only classifier-flagged targets (**3.0%** of programs) to the de-biased stacked ensemble **POISE (P1)**—achieving the lowest MAE (**11.46 vs. 12.35**, $p = 0.040$) and lowest RMSE (**32.6 vs. 36.6**, $p = 0.025$) in the census, while matching the audited quota out of time in 2025 (**18.57 vs. 18.50**, $p = 0.848$) after admission-round unification compressed exact-fill rates to **10.5%**.

---

## Model Architecture

```mermaid
flowchart LR
    subgraph P["1. Multi-Level Feature Pillars"]
        P1["Pillar I: Scale, Lagged Fill & Peer Quotas<br/>ln D(t-1), ln S(t), g_S(+), Phi(t-1), peer_S(-)"]
        P2["Pillar II: Price & Selectivity<br/>ln Tuition, Cutoff Tier C_i, Burden B_unsh(-)"]
        P3["Pillar III: Momentum & Labor Signal<br/>g_hist, Job Vacancy Share g_job, Priors alpha_k, beta_k"]
        P4["Pillar IV: Charter & Taxonomy<br/>Flagship, Public, Private, Intl, MOET Tier 1-3"]
    end

    subgraph L["2. Five Diverse Base Learners (Log-Growth Target)"]
        L1["Monotone LightGBM (+)"]
        L2["Monotone XGBoost (Pseudo-Huber)"]
        L3["Random Forest"]
        L4["Extra-Trees"]
        L5["Huber Regression"]
    end

    subgraph S["3. University-Grouped Stacking (298 Unis)"]
        GK["5-Fold GroupKFold OOF<br/>min 0.8 MAE + 0.2 RMSE<br/>Nowcast weights: 0.66 XGB + 0.34 Huber"]
        RL["Rule Layer (P1-P3)<br/>Tier Quota De-Biasing v_tau<br/>Affordability kappa & 1.30 S_t Cap"]
    end

    subgraph H["4. Hurdle Decision (H) & Uncertainty"]
        CLF{"Exact-Fill Classifier<br/>p_hat > tau?"}
        QOUT["Keep Published Quota S_t<br/>(97.0% of Census Programs)"]
        POUT["Switch to De-Biased Stack P1<br/>(3.0% Flagged Programs)"]
        CONF["Split-Conformal 90% Interval<br/>Locally Scaled [L_90, U_90]"]
    end

    P --> L --> GK --> RL
    GK --> CLF
    RL --> CLF
    CLF -- "Yes" --> QOUT --> CONF
    CLF -- "No (Flagged)" --> POUT --> CONF
```

---

## Benchmark Results

### 1. Forecasting Accuracy: 2024 Census vs. 2025 Out-of-Time Holdout

![Figure 2: MAE vs. RMSE on 2024 census (N = 5,385) and 2025 out-of-time holdout (2,180 grain-consistent programs)](assets/fig2_accuracy.png)

*Figure 2 — Lower and further left indicates higher accuracy. Models in panel (b) are trained strictly on 2024 census data with zero look-ahead.*

<details open>
<summary><b>Summary Table — Nowcast & Ex-Ante Accuracy (Audited 2022–2026 National Panel: 26,895 rows, 309 universities)</b></summary>

| Evaluation Set | Model | Horizon | MAE [95% CI] | RMSE | MedAE | $R^2$ | Clustered DM $t$ ($p$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2024 Census** (`N = 5,385`, `298` unis) | Published quota $S_t$ | Nowcast | 12.35 `[9.9, 15.0]` | 36.6 | 0.0 | 0.886 | Reference |
| | $0.95 \times S_t$ | Nowcast | 13.33 `[11.5, 15.4]` | 32.4 | 5.0 | 0.911 | $-2.61$ (`0.009`) |
| | P0: Stacked ensemble (`0.66 XGB + 0.34 Huber`) | Nowcast | 25.57 `[22.9, 28.2]` | 57.2 | 9.2 | 0.723 | $-7.54$ (`<0.001`) |
| | P1: P0 + Tier quota de-biasing | Nowcast | 22.78 `[20.6, 25.0]` | 46.4 | 9.6 | 0.818 | $-6.69$ (`<0.001`) |
| | **H: Hurdle (`Quota unless flagged`)** | **Nowcast** | **11.46 `[9.3, 13.6]`** | **32.6** | **0.0** | **0.910** | **`+2.06` (`0.040`)** |
| | Macro OLS / E0 stack / XGBoost | Ex-ante | 59.62 / 59.00 / 58.77 | 96.9 / 95.9 / 95.9 | 34.8 / 34.4 / 33.9 | 0.205–0.222 | `+1.41`–`+1.85` (vs. OLS) |
| **2025 Holdout — Grain-consistent** (`N = 2,180`, `146` unis) | Published quota $S_{2025}$ | Nowcast | 18.50 `[15.0, 22.2]` | 41.2 | 7.0 | 0.889 | Reference |
| | P0 stack / P1 de-bias / P2 +cliff | Nowcast | 19.93 / 20.53 / 20.79 | 41.0 / 42.0 / 42.2 | 8.4–9.6 | 0.883–0.890 | $-3.16$ to $-3.62$ (`<=0.002`) |
| | **H: Hurdle (`Quota unless flagged`)** | **Nowcast** | **18.57 `[15.3, 22.1]`** | **41.1** | **7.0** | **0.889** | `−0.19` (`0.848`) |
| | Naive $D_{2024}$ / E0 stack / Macro OLS | Ex-ante | 36.40 / 42.75 / 45.68 | 62.0 / 77.7 / 86.4 | 22.0 / 24.9 / 24.6 | 0.748 / 0.604 / 0.511 | E0 vs. OLS: `+3.72` (`<0.001`) |
| **2025 Holdout — All matched** (`N = 3,348`, `158` unis) | Published quota $S_{2025}$ vs. **H** | Nowcast | 20.21 vs. **20.20** | 79.0 vs. **79.0** | 6.0 vs. **6.0** | 0.726 vs. **0.727** | `+0.06` (`0.950`) |
| | Naive $D_{2024}$ / Macro OLS / E0 stack | Ex-ante | 72.84 / 67.47 / **66.05** | 141.5 / 137.2 / **134.0** | 39.0 / 39.1 / **38.6** | 0.122 / 0.175 / **0.213** | E0 vs. OLS: `+2.46` (`0.015`) |

</details>

> [!NOTE]
> *Raw pre-cleaning baseline (`N = 4,434` unsplit multi-campus/track extraction): Quota `MAE = 52.95`, `RMSE = 250.8`, $R^2 = -2.262$.*

---

### 2. Tail Risk, Split-Conformal Coverage & Pooled 2026 Retrain

![Figure 3: Cumulative absolute error in 2025 (worst programs first) and 90% split-conformal coverage across program size quintiles](assets/fig3_tails_intervals.png)

| Diagnostic / Stage | Key Quantitative Finding |
| :--- | :--- |
| **Phantom-Quota Tail Concentration** | Worst `5%` of programs account for **`50.0%`** of total quota error in 2024 (`36.6%` in 2025); on severe phantom targets (`3.0%` of census, MAE `98.8`), H routes flagged subsets (`73.1 -> 42.9` MAE) while preserving `10.5` MAE on unflagged programs. |
| **Feature Drivers (TreeSHAP)** | Four Pillar I variables account for **`94.6%`** of Monotone XGBoost attribution: quota growth $g_{S,i,t}$ (`56.0%`), lagged fill $\Phi_{i,t-1}$ (`15.9%`), lagged intake $\ln(1+D_{i,t-1})$ (`12.4%`), and $\ln(1+S_{i,t})$ (`10.3%`). Job-posting shifts add `0.2%`. |
| **Locally Scaled 90% Conformal Intervals** | **2024 Census:** **`88.5%`** overall coverage (mean width `57.0`; top size quintile `87.8%` vs. `82.8%` for constant width). **2025 Holdout:** `80.0%` local coverage (`53.6` width) after admission reforms compressed exact-fill rates (`62.8% -> 10.5%`). |
| **Pooled `2023–2025` Production Retrain & `2026` Projections** | `N = 8,917` pooled transitions (`5,484` + `3,433`): weights `0.7294 Huber + 0.2706 XGBoost`, affordability $\hat{\kappa} = 0.1422$ (`n = 520`), threshold $\tau = 0.25$, `H MAE = 15.07` (`MedAE = 2.00`, $R^2 = 0.798$). Projects **`673,956`** commencing students vs. **`693,096`** effective seats nationwide in 2026 (**`97.2%`** aggregate fill across `5,755` programs at `257` universities). |

---

## Repository Contents

```text
poise-enrollment-forecasting/
├── assets/                     # Embedded visualization PNGs (Fig. 2 & Fig. 3)
├── generate_synthetic_data.py  # Generates a 40-uni, 1,800-row synthetic panel (zero real data)
├── run_analysis.py             # End-to-end modeling, CV, Hurdle H, conformal & TreeSHAP pipeline
├── make_tables.py              # Writes the 6 publication LaTeX tables (.tex)
├── make_figures.py             # Draws the 2 vector PDF figures + PNG previews
├── crosswalk.example.json      # Schema template for the private occupational crosswalk
├── CITATION.cff                # Software citation metadata (GitHub Cite-this-repo)
├── .zenodo.json                # Zenodo archive metadata
├── requirements.txt            # Pinned Python 3.11+ dependencies
└── LICENSE                     # MIT License
```

---

## Quick Synthetic Smoke Test (No Proprietary Data Required)

> [!TIP]
> Because the raw institutional panel, proprietary curriculum crosswalk, and Lightcast job counts cannot be shared publicly, use [`generate_synthetic_data.py`](generate_synthetic_data.py) to test the complete workflow end-to-end on synthetic data in ~30 seconds:

```bash
pip install -r requirements.txt
python generate_synthetic_data.py --out-dir synthetic_data
python run_analysis.py --data-dir synthetic_data --out-dir synthetic_outputs
python make_tables.py --outputs synthetic_outputs --tables synthetic_tables
python make_figures.py --outputs synthetic_outputs --figures synthetic_figures
```

---

## Reproducing the Paper's Exact Tables and Figures

Authorized users with access to the compiled dataset directory can reproduce all outputs directly:

```bash
python run_analysis.py --data-dir /path/to/data
python make_tables.py
python make_figures.py
```

`run_analysis.py` also accepts explicit overrides (or the `INTAKE_DATA_DIR` environment variable):
- `--panel-xlsx FILE` — cleaned panel workbook (`UG 22-26_cleaned_v2.xlsx`, sheet `Data`)
- `--census-csv FILE` — enriched historical metadata priors (`enriched_program_dataset_phase2.csv`)
- `--jobs-xlsx FILE` — occupational vacancy counts (`Job list in Vietnam.xlsx`, sheet `Combined_Titles`)
- `--crosswalk FILE` — program-to-cluster crosswalk matching [`crosswalk.example.json`](crosswalk.example.json)
- `--out-dir DIR` — destination folder (default: `outputs/`)

<details>
<summary><b>Input File Schema & Generated Artifacts</b></summary>

| File | Sheet / Key | Required Columns / Keys |
| :--- | :--- | :--- |
| Panel workbook (`UG 22-26_cleaned_v2.xlsx`) | `Data` | `Year`, `Uni code`, `Uni name`, `Uni type`, `City`, `Code`, `Program`, `Program type`, `Quota` *(published target)*, `Commence` *(realized intake)*, `HỌC PHÍ/ NĂM` *(annual tuition)*, optional `Predict Quota`, `Predict Enrol` |
| Metadata priors (`enriched_program_dataset_phase2.csv`) | CSV | `University Code`, `MOET Program Code`, `Geographic Region`, `Commence 2022`–`2024`, `Enrolment 2022`–`2024`, `Enriched_Tuition_VND`, `Estimated_Cutoff_Score_30` |
| Job postings (`Job list in Vietnam.xlsx`) | `Combined_Titles` | `Program Code`, `Program Title`, `Lightcast Occupation Postings 2022`–`2025`, `Lightcast Occupation Postings 2026 (Jan-Jun)`, `VNU Postings 2022`–`2025`, `VNU Postings 2026 (YTD)` |
| Crosswalk (`crosswalk.json`) | JSON | `title_to_code`, `clusters` (`IT_Computing`, `Eng_Tech`, `Engineering`, `Business`, `Arch_Const`, `Arts_Design`, `Comm_Media`, `SocSci_Psych`, `Sci_Env`), `keyword_codes`, `international_name_keywords` |

**Outputs written by `run_analysis.py`, `make_tables.py`, and `make_figures.py`:**
- `tables/tab_learners.tex`, `tab_tiers.tex`, `tab_census.tex`, `tab_holdout.tex`, `tab_misses.tex`, `tab_features.tex`
- `figures/fig2_accuracy.pdf`, `fig3_tails_intervals.pdf`
- `outputs/REANALYSIS_RESULTS.md`, `outputs/reanalysis_summary.json` *(all remaining `.csv` files stay untracked under `.gitignore`)*

</details>

---

## Privacy, Determinism & Citation

- **Confidentiality:** Program-level output CSVs, `.xlsx`/`.csv` inputs, and `crosswalk.json` are strictly excluded by [`.gitignore`](.gitignore). Zero proprietary institutional codes appear anywhere in this repository.
- **Reproducibility:** All stochastic learners, conformal splits, and university-cluster bootstraps use fixed seed `SEED = 42`.
- **License:** Released under the [MIT License](LICENSE).

<a id="citation"></a>

```bibtex
@software{mai_kang_2026_poise,
  author       = {Mai, Dat Tat and Kang, James Jin},
  title        = {{Replication code for: Higher Education Enrollment Forecasting: A Hurdle-Stacking Machine Learning Algorithm}},
  year         = {2026},
  version      = {1.0.0},
  publisher    = {GitHub / Zenodo},
  url          = {https://github.com/dmai287/poise-enrollment-forecasting}
}
```
