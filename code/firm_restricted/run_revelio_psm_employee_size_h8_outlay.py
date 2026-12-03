#!/usr/bin/env python3
"""PSM stacked DiD using first positive DOT IIJA outlay as treatment time."""

from pathlib import Path
import os
import warnings

import numpy as np
import pandas as pd

import run_revelio_matched_did as base
import run_revelio_psm_employee_size_h8 as model


ROOT = Path(os.environ.get('IIJA_REVELIO_ROOT', Path(__file__).resolve().parents[2] / 'restricted_revelio'))
PANEL = ROOT / "outputs/revelio/iija_firm_quarter/iija_revelio_firm_quarter_balanced_2018q1_2026q2.csv.gz"
BASE = Path("outputs/iija_revelio_matched_did")
RAW = BASE / "raw"
OUT = BASE / "results_psm_employee_size_h8_outlay"


def prepare_outlay_inputs():
    metadata = pd.read_csv(RAW / "treated_us_firms.csv", low_memory=False)
    metadata["year_founded_num"] = pd.to_numeric(metadata.year_founded, errors="coerce")
    metadata["census_region"] = metadata.hq_state.map(base.census_region)

    panel = pd.read_csv(
        PANEL,
        usecols=["rcid", "year_quarter", "dot_iija_outlay", "jp_new_postings"],
        low_memory=False,
    )
    panel = panel[panel.rcid.isin(metadata.rcid)].copy()
    panel["q"] = pd.PeriodIndex(panel.year_quarter.astype(str), freq="Q")
    panel["dot_iija_outlay"] = pd.to_numeric(panel.dot_iija_outlay, errors="coerce").fillna(0)
    first_outlay = (
        panel[panel.dot_iija_outlay.gt(0)]
        .groupby("rcid", as_index=False).q.min()
        .rename(columns={"q": "event_q"})
    )
    treated_all = metadata.merge(first_outlay, on="rcid", how="inner", validate="one_to_one")
    treated = treated_all[treated_all.event_q <= pd.Period("2024Q2", freq="Q")].copy()

    links = pd.read_csv(RAW / "treated_candidate_shortlist.csv.gz", low_memory=False)
    event_map = treated.set_index("rcid").event_q
    links = links[links.treated_rcid.isin(treated.rcid)].copy()
    links["treated_first_q"] = links.treated_rcid.map(event_map)

    controls = pd.read_csv(RAW / "candidate_company_pool.csv", low_memory=False)
    controls["year_founded_num"] = pd.to_numeric(controls.year_founded, errors="coerce")
    controls["census_region"] = controls.hq_state.map(base.census_region)

    panel["new_postings"] = pd.to_numeric(panel.jp_new_postings, errors="coerce").fillna(0).clip(lower=0)
    treated_posts = panel[panel.rcid.isin(treated.rcid)][["rcid", "q", "new_postings"]].copy()

    control_posts = pd.read_csv(RAW / "candidate_job_postings_quarter.csv.gz", low_memory=False)
    control_posts["q"] = pd.PeriodIndex(pd.to_datetime(control_posts.quarter_date), freq="Q")
    control_posts["new_postings"] = pd.to_numeric(control_posts.new_postings, errors="coerce").fillna(0).clip(lower=0)
    control_posts = control_posts[["rcid", "q", "new_postings"]]
    return metadata, treated_all, treated, links, controls, treated_posts, control_posts


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    metadata, treated_all, treated, links, controls, treated_posts, control_posts = prepare_outlay_inputs()

    base.MATCH_VARS = model.MATCH_VARS[:-1]
    base.EVENTS = model.EVENTS
    base.REFERENCE_EVENT = model.REFERENCE_EVENT
    treated_lookup = base.posting_lookup(treated_posts)
    control_lookup = base.posting_lookup(control_posts)
    treated_baseline, control_baseline = base.build_baselines(
        treated, links, controls, treated_lookup, control_lookup
    )
    treated_match, control_match = model.merge_employee_size(treated_baseline, control_baseline)

    base.MATCH_VARS = model.MATCH_VARS
    valid_links = links[
        links.treated_rcid.isin(treated_match.rcid) & links.rcid.isin(control_match.rcid)
    ].copy()
    pairs, psbase = base.psm_pairs(treated_match, control_match, valid_links, n_neighbors=3)
    # Tighten the standard 0.10-SD propensity-logit caliper to 0.08 SD.
    # The standard caliper left the pre-period posting slope at |SMD|=0.107;
    # 0.08 SD is the widest tested caliper that brings every |SMD| below 0.10.
    tighter_caliper = float(pairs.caliper.iloc[0]) * 0.8
    pairs = pairs[pairs.ps_logit_distance.le(tighter_caliper)].copy()
    pairs["caliper"] = tighter_caliper
    balance = base.matched_balance(treated_match, control_match, pairs, "PSM first positive outlay h=8")
    stacked = base.build_stacked_panel(pairs, treated_lookup, control_lookup)
    event, summary = model.estimate_event_study(stacked)
    linked, exact, supported, caliper = model.matching_diagnostics(
        treated_match, control_match, valid_links, psbase, pairs
    )

    sample = pd.DataFrame([
        {"stage": "Initial U.S. IIJA-Revelio firms", "value": metadata.rcid.nunique()},
        {"stage": "Firms with any positive DOT IIJA outlay", "value": treated_all.rcid.nunique()},
        {"stage": "First positive outlay through 2024Q2 for complete h=8 window", "value": treated.rcid.nunique()},
        {"stage": "Complete geography, age, pre-period trajectory and pre-period activity", "value": treated_baseline.rcid.nunique()},
        {"stage": "Complete employee size at quarter before first positive outlay", "value": treated_match.rcid.nunique()},
        {"stage": "At least one linked control with complete covariates", "value": linked},
        {"stage": "At least one control in same industry, region and age bin", "value": exact},
        {"stage": "At least one exact-stratum control within propensity caliper", "value": supported},
        {"stage": "Final matched treated firms", "value": pairs.treated_rcid.nunique()},
        {"stage": "Final unique matched control firms", "value": pairs.control_rcid.nunique()},
    ])

    # Describe the delay between the two alternative treatment dates among the common firms.
    obligation = metadata[["rcid", "first_treat_quarter"]].copy()
    obligation["first_obligation_q"] = pd.PeriodIndex(obligation.first_treat_quarter.astype(str), freq="Q")
    timing = treated_all[["rcid", "event_q"]].merge(obligation[["rcid", "first_obligation_q"]], on="rcid")
    timing = timing.rename(columns={"event_q": "first_positive_outlay_q"})
    timing["outlay_minus_obligation_quarters"] = (
        timing.first_positive_outlay_q.astype(int) - timing.first_obligation_q.astype(int)
    )
    timing["first_positive_outlay_q"] = timing.first_positive_outlay_q.astype(str)
    timing["first_obligation_q"] = timing.first_obligation_q.astype(str)

    treated_match.to_csv(OUT / "treated_pre_match_covariates.csv", index=False)
    control_match.to_csv(OUT / "control_pre_match_covariates.csv.gz", index=False, compression="gzip")
    pairs.to_csv(OUT / "psm_matched_pairs.csv", index=False)
    psbase.to_csv(OUT / "psm_propensity_scores.csv.gz", index=False, compression="gzip")
    balance.to_csv(OUT / "psm_matched_balance.csv", index=False)
    stacked.to_csv(OUT / "psm_stacked_event_panel_h8.csv.gz", index=False, compression="gzip")
    event.to_csv(OUT / "psm_event_study_h8.csv", index=False)
    summary.to_csv(OUT / "psm_average_effects.csv", index=False)
    sample.to_csv(OUT / "sample_construction.csv", index=False)
    timing.to_csv(OUT / "obligation_outlay_timing_comparison.csv", index=False)
    pd.DataFrame([{
        "treatment_event": "first calendar quarter with dot_iija_outlay > 0",
        "caliper_ps_logit": caliper,
        "matching_variables": "; ".join(model.MATCH_VARS),
        "exact_or_categorical_variables": "outlay event cohort; rics_k50; Census region; company-age bin",
        "event_window": "h=-8 to h=8; h=-1 reference",
    }]).to_csv(OUT / "model_specification.csv", index=False)

    print("SAMPLE\n", sample.to_string(index=False))
    print("\nTIMING LAG\n", timing.outlay_minus_obligation_quarters.describe().to_string())
    print("\nBALANCE\n", balance.to_string(index=False))
    print("\nEVENT STUDY\n", event.to_string(index=False))
    print("\nAVERAGE EFFECTS\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
