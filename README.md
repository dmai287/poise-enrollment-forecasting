# Higher Education Enrollment Forecasting: A Hurdle-Stacking Machine Learning Algorithm (POISE)

Replication code for the paper *Higher Education Enrollment Forecasting: A Hurdle-Stacking Machine Learning Algorithm* by Dat Tat Mai and James Jin Kang (RMIT University).

The code asks whether machine learning forecasts first-year intake into Vietnamese university programs better than the admission quota each program publishes before admission. It evaluates three stages on the audited 2022–2026 panel (`26,895` rows across `309` universities):

- **Census:** `5,385` continuing programs at `298` universities (`2023->2024`, with `5,286` positive in all three years `2022–2024`), evaluated by five-fold cross-validation grouped by university (Published quota MAE `12.35`, RMSE `36.6` vs. Hurdle **H** MAE `11.46`, RMSE `32.6`).
- **2025 Holdout (trained on 2024 only):** `2,180` grain-consistent programs (`0.50 <= S_2025 / S_2024 <= 2.00`) across `146` universities (Quota MAE `18.50` vs. **H** `18.57`, $p = 0.848$), alongside all `3,348` matched `2025` programs across `158` universities (`20.21` vs. **H** `20.20`, $p = 0.950$).
- **Pooled 2023–2025 Retrain & 2026 Projections:** `8,917` pooled transitions projecting `673,956` students against `693,096` effective seats (`97.2%` aggregate fill across `5,755` programs at `257` universities in `2026`).

## Contents

| File | What it does |
|---|---|
| `generate_synthetic_data.py` | Generates a self-contained synthetic benchmark dataset (zero real data) for quick end-to-end verification. |
| `run_analysis.py` | Builds the features, fits every model and writes all results to `outputs/`. |
| `make_tables.py` | Writes the paper's six LaTeX tables to `tables/`, using `outputs/`. |
| `make_figures.py` | Draws the paper's two results figures into `figures/`, using `outputs/`. |
| `crosswalk.example.json` | Shows the format of the program-to-cluster crosswalk, with synthetic codes. |
| `CITATION.cff` / `.zenodo.json` | Citation and Zenodo archive metadata. |
| `requirements.txt` | Lists the package versions used for the paper. |

## Data

The data are not included and cannot be shared. The program-level data were compiled from universities' published admission plans. The job-posting counts come from Lightcast, whose data are licensed, and from Vietnam National University enterprise postings.

`run_analysis.py` expects one data folder containing the files below. Only the listed columns are used.

| Path / Flag | Contents | Columns used |
|---|---|---|
| `UG 22-26_cleaned_v2.xlsx`, sheet `Data` (or `--panel-xlsx`) | Audited 2022–2026 program-year panel (`26,895` rows across `309` universities) | `Year`, `Uni code`, `Uni name`, `Uni type`, `City`, `Code`, `Program`, `Program type`, `Quota` (published quota), `Commence` (reported intake), `HỌC PHÍ/ NĂM` (annual tuition), optional `Predict Quota`, `Predict Enrol` |
| `phase2_improved_model/enriched_program_dataset_phase2.csv` (or `--census-csv`) | Historical metadata priors & pre-cleaning comparison baseline | `University Code`, `MOET Program Code`, `Geographic Region`, `Commence 2022`–`Commence 2024`, `Enrolment 2022`–`Enrolment 2024`, `Enriched_Tuition_VND`, `Estimated_Cutoff_Score_30` |
| `Job list in Vietnam.xlsx`, sheet `Combined_Titles` (or `--jobs-xlsx`) | Job postings linked to program codes | `Program Code`, `Program Title`, `Lightcast Occupation Postings 2022`–`2025`, `Lightcast Occupation Postings 2026 (Jan-Jun)`, `VNU Postings 2022`–`2025`, `VNU Postings 2026 (YTD)` |
| `crosswalk.json` (or `--crosswalk`) | Program-to-cluster crosswalk (see below) | all keys |

In the panel workbook and metadata file, `Quota` and `Enrolment` hold the **published quota**, and `Commence` holds the **reported intake**.

### Crosswalk

`crosswalk.json` links the job-posting data to occupational clusters. It has four keys. `crosswalk.example.json` shows the format.

| Key | Contents |
|---|---|
| `title_to_code` | Maps a program title to a program code, for job-posting rows that have no code. |
| `clusters` | Lists, for each of the nine clusters, the program codes whose postings define it. The cluster names must stay as given: `IT_Computing`, `Eng_Tech`, `Engineering`, `Business`, `Arch_Const`, `Arts_Design`, `Comm_Media`, `SocSci_Psych` and `Sci_Env`. |
| `keyword_codes` | Gives the program code whose postings are used for each keyword rule: `semiconductor`, `robotics`, `data_ai_moet73`, `data_ai_other`, `cybersecurity`, `logistics`, `interior_design`, `architecture` and `psychology`. |
| `international_name_keywords` | Lists words in a university's name that mark it as international when its institution type does not. |

## Quick Synthetic Smoke Test (No Proprietary Data Required)

To verify installation and run the complete pipeline (`generate_synthetic_data.py` → `run_analysis.py` → `make_tables.py` → `make_figures.py`) on a synthetic 40-university dataset:

```bash
pip install -r requirements.txt
python generate_synthetic_data.py --out-dir synthetic_data
python run_analysis.py --data-dir synthetic_data --out-dir synthetic_outputs
python make_tables.py --outputs synthetic_outputs --tables synthetic_tables
python make_figures.py --outputs synthetic_outputs --figures synthetic_figures
```

## Reproducing the Paper's Exact Tables and Figures

Authorized users with access to the raw compiled dataset can reproduce the manuscript results directly:

```bash
python run_analysis.py --data-dir /path/to/data
python make_tables.py
python make_figures.py
```

`run_analysis.py` also accepts these options:

- `--panel-xlsx FILE` to point directly to the cleaned panel workbook (`UG 22-26_cleaned_v2.xlsx`);
- `--census-csv FILE` to point directly to `enriched_program_dataset_phase2.csv`;
- `--jobs-xlsx FILE` to point directly to `Job list in Vietnam.xlsx`;
- `--crosswalk FILE` to read the crosswalk from somewhere other than the data folder;
- `--out-dir DIR` to write results somewhere other than `outputs/`.

Instead of `--data-dir`, you can set the environment variable `INTAKE_DATA_DIR`, or supply the four input file flags directly. `make_tables.py` and `make_figures.py` take `--outputs DIR`, plus `--tables DIR` and `--figures DIR` respectively.

## Outputs

| Output | Paper content |
|---|---|
| `tables/tab_learners.tex` | Base learners and their stacking weights |
| `tables/tab_tiers.tex` | Institutional tiers used by the quota de-biasing rule |
| `tables/tab_census.tex` | Accuracy on the 2024 census, nowcast and ex-ante |
| `tables/tab_holdout.tex` | Accuracy on the 2025 holdout |
| `tables/tab_misses.tex` | The ten 2025 programs with the largest quota errors (institutions anonymized) |
| `tables/tab_features.tex` | Feature definitions and TreeSHAP attributions (appendix) |
| `figures/fig2_accuracy.pdf` | Mean absolute error against root mean squared error |
| `figures/fig3_tails_intervals.pdf` | Concentration of the quota's errors; coverage of the prediction intervals |
| `outputs/REANALYSIS_RESULTS.md` | Readable summary of all results |
| `outputs/reanalysis_summary.json` | Machine-readable summary, including the other numbers quoted in the text |

Some files in `outputs/` hold program-level forecasts derived from the data: `census_oof_predictions.csv`, `holdout2025_group_predictions.csv` and `largest_quota_misses_2025.csv`. They must not be shared, and `.gitignore` keeps `outputs/` and synthetic test directories out of the repository.

## Reproducibility

Every model uses random seed 42 (`SEED = 42`). Running this pipeline on the audited panel regenerates the manuscript's six LaTeX tables (`tab_learners.tex` through `tab_features.tex`) and two empirical figures (`fig2_accuracy.pdf` and `fig3_tails_intervals.pdf`) automatically.

## License and citation

The code is released under the MIT License (see `LICENSE`). To cite the software archive, use `CITATION.cff` or `.zenodo.json`.
