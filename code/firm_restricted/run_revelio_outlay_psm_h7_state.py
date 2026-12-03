#!/usr/bin/env python3
"""Exact-state outlay PSM stacked DiD with eight post quarters, h=0,...,7."""

from pathlib import Path
import os
import warnings

import numpy as np
import pandas as pd
from linearmodels.iv import AbsorbingLS
from scipy.stats import chi2, norm

import run_revelio_matched_did as base
import run_revelio_psm_employee_size_h8 as model
import run_revelio_psm_employee_size_h8_outlay as outlay


OUT = Path("outputs/iija_revelio_state_psm_cem_final/outlay_psm_h7")
EVENTS = list(range(-8, 8))
REFERENCE_EVENT = -1


def prepare_inputs():
    metadata = pd.read_csv(outlay.RAW / "treated_us_firms.csv", low_memory=False)
    metadata["year_founded_num"] = pd.to_numeric(metadata.year_founded, errors="coerce")
    metadata["census_region"] = metadata.hq_state.map(base.census_region)

    panel = pd.read_csv(
        outlay.PANEL,
        usecols=["rcid", "year_quarter", "dot_iija_outlay", "jp_new_postings"],
        low_memory=False,
    )
    panel = panel[panel.rcid.isin(metadata.rcid)].copy()
    panel["q"] = pd.PeriodIndex(panel.year_quarter.astype(str), freq="Q")
    panel["dot_iija_outlay"] = pd.to_numeric(panel.dot_iija_outlay, errors="coerce").fillna(0)
    first_outlay = (
        panel[panel.dot_iija_outlay.gt(0)].groupby("rcid", as_index=False).q.min()
        .rename(columns={"q": "event_q"})
    )
    treated_all = metadata.merge(first_outlay, on="rcid", how="inner", validate="one_to_one")
    # Data end in 2026Q2. A 2024Q3 event has h=7 in 2026Q2.
    treated = treated_all[treated_all.event_q <= pd.Period("2024Q3", freq="Q")].copy()

    links = pd.read_csv(outlay.RAW / "treated_candidate_shortlist.csv.gz", low_memory=False)
    links = links[links.treated_rcid.isin(treated.rcid)].copy()
    links["treated_first_q"] = links.treated_rcid.map(treated.set_index("rcid").event_q)

    controls = pd.read_csv(outlay.RAW / "candidate_company_pool.csv", low_memory=False)
    controls["year_founded_num"] = pd.to_numeric(controls.year_founded, errors="coerce")
    controls["census_region"] = controls.hq_state.map(base.census_region)

    panel["new_postings"] = pd.to_numeric(panel.jp_new_postings, errors="coerce").fillna(0).clip(lower=0)
    treated_posts = panel[panel.rcid.isin(treated.rcid)][["rcid", "q", "new_postings"]].copy()
    control_posts = pd.read_csv(outlay.RAW / "candidate_job_postings_quarter.csv.gz", low_memory=False)
    control_posts["q"] = pd.PeriodIndex(pd.to_datetime(control_posts.quarter_date), freq="Q")
    control_posts["new_postings"] = pd.to_numeric(control_posts.new_postings, errors="coerce").fillna(0).clip(lower=0)
    return metadata, treated_all, treated, links, controls, treated_posts, control_posts[["rcid", "q", "new_postings"]]


def estimate(panel):
    xvars = [f"event_{k}" for k in EVENTS if k != REFERENCE_EVENT]
    result = AbsorbingLS(
        panel.ln1p_new_postings,
        panel[xvars],
        absorb=panel[["stack_firm", "stack_quarter"]],
        weights=panel.weight,
    ).fit(cov_type="clustered", clusters=panel[["unit_rcid"]], debiased=True)

    rows = []
    for k in EVENTS:
        if k == REFERENCE_EVENT:
            rows.append({"event_time": k, "coefficient": 0.0, "std_error": np.nan,
                         "p_value": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                         "reference_period": 1})
        else:
            term = f"event_{k}"; coefficient = result.params[term]; se = result.std_errors[term]
            rows.append({"event_time": k, "coefficient": coefficient, "std_error": se,
                         "p_value": result.pvalues[term], "ci_low": coefficient - 1.96 * se,
                         "ci_high": coefficient + 1.96 * se, "reference_period": 0})

    def average(start, end, label):
        terms = [f"event_{k}" for k in range(start, end + 1)]
        weights = np.zeros(len(result.params))
        for term in terms:
            weights[list(result.params.index).index(term)] = 1 / len(terms)
        coefficient = float(weights @ result.params.values)
        se = float(np.sqrt(weights @ result.cov.values @ weights))
        return {"window": label, "average_effect": coefficient, "std_error": se,
                "p_value": float(2 * norm.sf(abs(coefficient / se))),
                "ci_low": coefficient - 1.96 * se, "ci_high": coefficient + 1.96 * se,
                "percent_effect": np.expm1(coefficient)}

    pre_terms = [f"event_{k}" for k in range(-8, -1)]
    idx = [list(result.params.index).index(term) for term in pre_terms]
    b = result.params.values[idx]; v = result.cov.values[np.ix_(idx, idx)]
    wald = float(b @ np.linalg.pinv(v) @ b)
    summaries = []
    for item in [average(0, 3, "h=0 to h=3 (Year 1)"),
                 average(0, 7, "h=0 to h=7 (Two years)"),
                 average(4, 7, "h=4 to h=7 (Year 2)")]:
        item.update({"pretrend_joint_chi2": wald, "pretrend_joint_df": len(idx),
                     "pretrend_joint_p_value": float(chi2.sf(wald, len(idx))),
                     "n_stacks": panel["stack"].nunique(), "n_unique_firms": panel.unit_rcid.nunique(),
                     "n_observations": len(panel)})
        summaries.append(item)
    return pd.DataFrame(rows), pd.DataFrame(summaries)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    metadata, treated_all, treated, links, controls, treated_posts, control_posts = prepare_inputs()
    base.MATCH_VARS = model.MATCH_VARS[:-1]
    base.EVENTS = EVENTS
    base.REFERENCE_EVENT = REFERENCE_EVENT
    tlookup = base.posting_lookup(treated_posts); clookup = base.posting_lookup(control_posts)
    tb, cb = base.build_baselines(treated, links, controls, tlookup, clookup)
    tm, cm = model.merge_employee_size(tb, cb)
    tm["census_region_original"] = tm.census_region; cm["census_region_original"] = cm.census_region
    tm["census_region"] = tm.hq_state; cm["census_region"] = cm.hq_state
    base.MATCH_VARS = model.MATCH_VARS
    valid_links = links[links.treated_rcid.isin(tm.rcid) & links.rcid.isin(cm.rcid)].copy()
    pairs, psbase = base.psm_pairs(tm, cm, valid_links, n_neighbors=3)
    caliper = float(pairs.caliper.iloc[0]) * 0.8
    pairs = pairs[pairs.ps_logit_distance.le(caliper)].copy(); pairs["caliper"] = caliper
    balance = base.matched_balance(tm, cm, pairs, "PSM exact state first outlay h=7")
    stacked = base.build_stacked_panel(pairs, tlookup, clookup)
    event, summary = estimate(stacked)
    linked, exact, supported, _ = model.matching_diagnostics(tm, cm, valid_links, psbase, pairs)
    sample = pd.DataFrame([
        {"stage": "Initial U.S. IIJA-Revelio firms", "value": metadata.rcid.nunique()},
        {"stage": "Firms with any positive DOT IIJA outlay", "value": treated_all.rcid.nunique()},
        {"stage": "First positive outlay through 2024Q3 for complete h=7 window", "value": treated.rcid.nunique()},
        {"stage": "Complete state, age, pre-period trajectory and activity", "value": tb.rcid.nunique()},
        {"stage": "Complete employee size at t-1", "value": tm.rcid.nunique()},
        {"stage": "At least one linked control with complete covariates", "value": linked},
        {"stage": "At least one same-state, industry and age-bin control", "value": exact},
        {"stage": "At least one control within propensity caliper", "value": supported},
        {"stage": "Final matched treated firms", "value": pairs.treated_rcid.nunique()},
        {"stage": "Final unique matched control firms", "value": pairs.control_rcid.nunique()},
    ])
    tm.to_csv(OUT / "treated_pre_match_covariates.csv", index=False)
    cm.to_csv(OUT / "control_pre_match_covariates.csv.gz", index=False, compression="gzip")
    pairs.to_csv(OUT / "psm_matched_pairs.csv", index=False)
    psbase.to_csv(OUT / "psm_propensity_scores.csv.gz", index=False, compression="gzip")
    balance.to_csv(OUT / "psm_matched_balance.csv", index=False)
    stacked.to_csv(OUT / "psm_stacked_event_panel_h7.csv.gz", index=False, compression="gzip")
    event.to_csv(OUT / "psm_event_study_h7.csv", index=False)
    summary.to_csv(OUT / "psm_average_effects_h7.csv", index=False)
    sample.to_csv(OUT / "sample_construction.csv", index=False)
    pd.DataFrame([{"treatment_event": "first calendar quarter with dot_iija_outlay > 0",
                   "geography_requirement": "exact same headquarters state",
                   "caliper_ps_logit": caliper, "matching_variables": "; ".join(model.MATCH_VARS),
                   "exact_or_categorical_variables": "outlay event cohort; rics_k50; headquarters state; company-age bin",
                   "event_window": "h=-8 to h=7; h=-1 reference",
                   "post_windows": "h=0 to 3 (Year 1); h=0 to 7 (two years); h=4 to 7 (Year 2)"}]).to_csv(OUT / "model_specification.csv", index=False)
    print("SAMPLE\n", sample.to_string(index=False))
    print("\nBALANCE\n", balance.to_string(index=False))
    print("\nEVENT STUDY\n", event.to_string(index=False))
    print("\nAVERAGE EFFECTS\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
