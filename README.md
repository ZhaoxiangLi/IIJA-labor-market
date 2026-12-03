# IIJA transportation outlays and local labour markets: replication package

Code and analysis data for

> **Transportation Infrastructure Investment Creates and Redistributes Local Employment Opportunities in the United States**
> (manuscript submitted to *Nature Communications*)

The package reproduces every estimate, main and supplementary figure, and the Source Data workbook from the analysis datasets in `data/`. All paths are relative to the repository root, so the code runs from any location.

## Quick start

```bash
python -m pip install -r requirements.txt
bash run_all.sh          # under 1 minute on a laptop
```

Outputs are written to `output/` (git-ignored):

| Folder | Content |
|---|---|
| `output/tables/` | estimation results (csv) |
| `output/figures/` | Figs. 1–5 and Supplementary Figs. 1–7 (PDF and 600-dpi PNG) |
| `output/figures/submission/` | final-size vector files (PDF, SVG) and 600-dpi TIFF |
| `output/source_data/Source_Data.xlsx` | Source Data, one sheet per figure panel |

## Repository structure

```
data/
  state/   state-year analysis panels (48 contiguous states, 2022–2025), funding series, placebo panel, CES series
  msa/     MSA-quarter job-to-job flow panel and origin–destination aggregates (LEHD J2J)
  firm/    derived firm-level event-study estimates and balance statistics (no firm-level records)
  geo/     state boundaries for the Fig. 1 map
code/
  paths.py            relative paths
  stateiv.py          state-level 2SLS estimator (shared)
  tdist_np.py         t-distribution functions (no SciPy dependency)
  analysis/           estimation scripts (run in numerical order)
  figures/            figure scripts, plotting style and Source Data builder
  firm_restricted/    firm matching and stacked event-study code (requires licensed Revelio Labs data)
  data_construction/  scripts that built the analysis data from raw public downloads (documentation; see below)
run_all.sh
```

## What each script reproduces

| Script | Paper items |
|---|---|
| `code/analysis/01_state_2sls.py` | State 2SLS: Fig. 2c; Supplementary Tables 4–5, Supplementary Fig. 6; main-model control coefficients |
| `code/analysis/02_state_supplementary.py` | CES treatment of suppressed 2025 construction cells (Supplementary Table 6); per-capita specification; descriptive series for Figs. 1–2 and first-stage residuals (Supplementary Fig. 5) |
| `code/analysis/03_placebo.py` | Placebo tests of the formula instrument (Supplementary Note 1, Supplementary Table 1, Supplementary Fig. 4) |
| `code/analysis/04_msa_j2j_2sls.py` | MSA 2SLS of construction job-to-job flows, all workers and by race (Figs. 3b,c and 4; Supplementary Tables 7–8) |
| `code/figures/fig1.py` … `fig5.py`, `supp_fig1_framework.py` … `supp_fig7_covariate_balance.py` | Figures (Supplementary Fig. 1 is the TILT framework schematic; Supplementary Figs. 2 and 3 are state maps of outlays and construction employment growth) |
| `code/figures/make_source_data.py` | `Source_Data.xlsx` |

Figure 5 and Supplementary Fig. 7 are drawn from the derived estimates in `data/firm/`; re-estimating them requires the restricted data described below.

## Models

* **State level.** December QCEW employment of industry or channel *k* in state *s* and year *t* is regressed on DOT IIJA calendar-year outlays (US$ million), instrumented by the state's FHWA federal-aid highway formula apportionment. The models include state and year fixed effects and 11 ACS 5-year controls, standardized after fixed-effect demeaning. Standard errors are clustered by state (48 clusters).
* **MSA level.** Quarterly counts of construction job-to-job transitions are regressed on quarterly DOT IIJA outlays. The instrument is the state apportionment allocated to MSAs with fixed 2010 county population shares. The models include calendar-quarter fixed effects; MSA fixed effects are added in a supplementary specification. Standard errors are CR1, clustered by primary state, with t(G − 1) inference.
* **Firm level.** Recipient firms are matched by propensity score to non-recipient firms. Effects on job postings and advertised salaries are estimated with a stacked event study over eight quarters before and after the first outlay; standard errors are clustered by firm.

See the Methods section of the paper for full definitions.

## Data

| File | Description | Source |
|---|---|---|
| `state/state_year_model_data_48.csv.gz` | Analysis panel: employment by NAICS sector (`industry_code`, `10` = total), outlays, formula apportionment, ACS controls; QCEW suppression corrections applied | USAspending.gov award funding endpoint (DOT, IIJA DEFC codes); BLS QCEW; ACS 5-year; FHWA apportionment notices |
| `state/state_year_model_data_50.csv.gz` | Same for 50 states (robustness) | as above |
| `state/state_year_model_data_48_before_qcew_corrections.csv.gz` | Panel before the QCEW 2025 revision and suppression corrections (used for descriptive series) | as above |
| `state/qcew_2025_disclosed_component_sums.csv` | 2025 sector employment summed over disclosed ownership components (sensitivity specification) | BLS QCEW |
| `state/annual_state_obligation_outlay_long.csv`, `state/annual_mainland48_totals.csv` | Annual DOT IIJA obligations and outlays by state and in total | USAspending.gov |
| `state/state_funding_employment_3d_source.csv` | Map anchors and state attributes for Fig. 1a | derived |
| `state/placebo_*.csv` | December employment 2018–2025 and apportionments for placebo tests | BLS QCEW; FHWA |
| `state/ces_construction_dec_fred.csv` | December CES construction employment by state | BLS CES (via FRED) |
| `state/state_population_acs5y_2022_2024.csv` | State population (per-capita specification) | ACS 5-year |
| `msa/j2j_three_component_model_panel.csv.gz` | MSA-quarter panel: outlays, instrument, baseline 2021Q3 construction employment, published J2J inflows/outflows and their decomposition, by race | LEHD J2J; USAspending.gov; FHWA; Census 2010 |
| `msa/j2j_SxS_construction_aggregates_YYYY.csv` | Origin–destination J2J aggregates into/out of construction (Fig. 3a) | LEHD J2J |
| `msa/entry_exit_by_industry.csv` | Job-to-job entry into and exit from construction by origin/destination industry, 2022Q1–2025Q3 | LEHD J2J |
| `firm/*.csv` | Event-study coefficients, average effects and covariate balance (derived) | Revelio Labs (derived statistics only) |
| `geo/us_mainland_state.*` | State boundaries, contiguous United States | US Census Bureau cartographic boundary files |

Monetary values are nominal US dollars.

## Restricted data

Firm-level job-posting and salary records are proprietary and are available under licence from Revelio Labs (https://www.reveliolabs.com). The code in `code/firm_restricted/` documents the matching and estimation. To run it, set the environment variable `IIJA_REVELIO_ROOT` to the licensed data directory. Without that data, run only the figure scripts, which use the derived estimates in `data/firm/`.

## Data construction

`code/data_construction/` contains the scripts that built the analysis files from raw public downloads:

* the USAspending funding records, QCEW, ACS, FHWA and LEHD J2J files;
* the correction of fiscal-period timing and cumulative outlay balances (Supplementary Note 2);
* the QCEW 2025 revision and suppression rules;
* the J2J origin–destination aggregation.

These scripts are provided for transparency and are not run by `run_all.sh`. They expect the raw downloads under `raw/`, or under the directory set in `IIJA_RAW_DIR`. Run them from inside `code/data_construction/`.

## Software

Python 3.10 with the packages in `requirements.txt`. Figures use Arial or Helvetica when installed and fall back to Liberation Sans or DejaVu Sans otherwise.

## Licence and citation

Add a licence file (for example MIT for code and CC BY 4.0 for data) and the paper citation and DOI before making the repository public.
