#!/usr/bin/env python3
"""PSM stacked DiD through h=8 using posting history and employee size."""

from pathlib import Path
import os
import warnings

import numpy as np
import pandas as pd
from linearmodels.iv import AbsorbingLS
from scipy.stats import chi2, norm

import run_revelio_matched_did as base


BASE = Path("outputs/iija_revelio_matched_did")
OUT = BASE / "results_psm_employee_size_h8"
IND = BASE / "individual_controls/individual_firm_baseline_metrics_raw.csv.gz"
EVENTS = list(range(-8, 9))
REFERENCE_EVENT = -1
MATCH_VARS = [
    "pre_mean_log_postings", "pre_posting_slope", "pre_zero_share",
    "pre_early_mean", "pre_late_mean",
    *[f"pre_log_m{j}" for j in range(8, 0, -1)],
    "ln_employee_size",
]


def merge_employee_size(tb, cb):
    metrics = pd.read_csv(IND, usecols=["rcid", "snapshot_q", "weighted_employee_stock"])
    metrics["snapshot_q"] = pd.PeriodIndex(metrics.snapshot_q.astype(str), freq="Q")
    metrics["event_q"] = metrics.snapshot_q + 1
    metrics["ln_employee_size"] = np.log1p(
        pd.to_numeric(metrics.weighted_employee_stock, errors="coerce").clip(lower=0)
    )
    metrics = metrics[["rcid", "event_q", "weighted_employee_stock", "ln_employee_size"]].drop_duplicates(
        ["rcid", "event_q"]
    )
    t = tb.merge(metrics, on=["rcid", "event_q"], how="left", validate="one_to_one")
    c = cb.merge(metrics, on=["rcid", "event_q"], how="left", validate="one_to_one")
    return t.dropna(subset=["ln_employee_size"]).copy(), c.dropna(subset=["ln_employee_size"]).copy()


def estimate_event_study(panel):
    xvars = [f"event_{k}" for k in EVENTS if k != REFERENCE_EVENT]
    model = AbsorbingLS(
        panel.ln1p_new_postings,
        panel[xvars],
        absorb=panel[["stack_firm", "stack_quarter"]],
        weights=panel.weight,
    )
    result = model.fit(cov_type="clustered", clusters=panel[["unit_rcid"]], debiased=True)
    rows = []
    for k in EVENTS:
        if k == REFERENCE_EVENT:
            rows.append({
                "event_time": k, "coefficient": 0.0, "std_error": np.nan,
                "p_value": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "reference_period": 1,
            })
        else:
            term = f"event_{k}"
            coefficient = result.params[term]
            std_error = result.std_errors[term]
            rows.append({
                "event_time": k, "coefficient": coefficient, "std_error": std_error,
                "p_value": result.pvalues[term],
                "ci_low": coefficient - 1.96 * std_error,
                "ci_high": coefficient + 1.96 * std_error,
                "reference_period": 0,
            })

    def linear_average(start, end):
        terms = [f"event_{k}" for k in range(start, end + 1)]
        weights = np.zeros(len(result.params))
        for term in terms:
            weights[list(result.params.index).index(term)] = 1 / len(terms)
        coefficient = float(weights @ result.params.values)
        std_error = float(np.sqrt(weights @ result.cov.values @ weights))
        return {
            "window": f"h={start} to h={end}",
            "average_effect": coefficient,
            "std_error": std_error,
            "p_value": float(2 * norm.sf(abs(coefficient / std_error))),
            "ci_low": coefficient - 1.96 * std_error,
            "ci_high": coefficient + 1.96 * std_error,
            "percent_effect": np.expm1(coefficient),
        }

    pre_terms = [f"event_{k}" for k in range(-8, -1)]
    pre_idx = [list(result.params.index).index(term) for term in pre_terms]
    pre_b = result.params.values[pre_idx]
    pre_v = result.cov.values[np.ix_(pre_idx, pre_idx)]
    pre_wald = float(pre_b @ np.linalg.pinv(pre_v) @ pre_b)
    summaries = []
    for summary in [linear_average(0, 4), linear_average(0, 8), linear_average(5, 8)]:
        summary.update({
            "pretrend_joint_chi2": pre_wald,
            "pretrend_joint_df": len(pre_idx),
            "pretrend_joint_p_value": float(chi2.sf(pre_wald, len(pre_idx))),
            "n_stacks": panel["stack"].nunique(),
            "n_unique_firms": panel.unit_rcid.nunique(),
            "n_observations": len(panel),
        })
        summaries.append(summary)
    return pd.DataFrame(rows), pd.DataFrame(summaries)


def matching_diagnostics(tb, cb, links, psbase, pairs):
    treatment = psbase[psbase.treated.eq(1)].drop_duplicates("rcid").set_index("rcid")
    control = psbase[psbase.treated.eq(0)].drop_duplicates(["rcid", "event_q"]).set_index(["rcid", "event_q"])
    caliper = float(pairs.caliper.iloc[0]) if len(pairs) else np.nan
    linked, exact, supported = 0, 0, 0
    for treated_rcid in tb.rcid:
        if treated_rcid not in treatment.index:
            continue
        row = treatment.loc[treated_rcid]
        candidate_ids = links.loc[links.treated_rcid.eq(treated_rcid), "rcid"].drop_duplicates()
        complete = []
        exact_rows = []
        for control_rcid in candidate_ids:
            key = (control_rcid, row.event_q)
            if key not in control.index:
                continue
            comparison = control.loc[key]
            complete.append(comparison)
            if (comparison.rics_k50 == row.rics_k50
                    and comparison.census_region == row.census_region
                    and comparison.age_bin == row.age_bin):
                exact_rows.append(comparison)
        linked += bool(complete)
        exact += bool(exact_rows)
        supported += any(abs(comparison.ps_logit - row.ps_logit) <= caliper for comparison in exact_rows)
    return linked, exact, supported, caliper


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)

    # A complete h=8 window with data through 2026Q2 requires treatment by 2024Q2.
    treated, links, controls, treated_posts, control_posts = base.prepare_inputs()
    treated = treated[treated.event_q <= pd.Period("2024Q2", freq="Q")].copy()
    links = links[links.treated_rcid.isin(treated.rcid)].copy()
    treated_posts = treated_posts[treated_posts.rcid.isin(treated.rcid)].copy()

    base.MATCH_VARS = MATCH_VARS[:-1]
    base.EVENTS = EVENTS
    base.REFERENCE_EVENT = REFERENCE_EVENT
    treated_lookup = base.posting_lookup(treated_posts)
    control_lookup = base.posting_lookup(control_posts)
    treated_baseline, control_baseline = base.build_baselines(
        treated, links, controls, treated_lookup, control_lookup
    )
    treated_match, control_match = merge_employee_size(treated_baseline, control_baseline)

    base.MATCH_VARS = MATCH_VARS
    valid_links = links[
        links.treated_rcid.isin(treated_match.rcid) & links.rcid.isin(control_match.rcid)
    ].copy()
    pairs, psbase = base.psm_pairs(treated_match, control_match, valid_links, n_neighbors=3)
    balance = base.matched_balance(treated_match, control_match, pairs, "PSM employee size h=8")
    panel = base.build_stacked_panel(pairs, treated_lookup, control_lookup)
    event, summary = estimate_event_study(panel)

    linked, exact, supported, caliper = matching_diagnostics(
        treated_match, control_match, valid_links, psbase, pairs
    )
    sample = pd.DataFrame([
        {"stage": "Initial U.S. treated firms", "value": 538},
        {"stage": "Treatment cohorts through 2024Q2 for complete h=8 window", "value": treated.rcid.nunique()},
        {"stage": "Complete geography, age, pre-period trajectory and pre-period activity", "value": treated_baseline.rcid.nunique()},
        {"stage": "Complete baseline employee size", "value": treated_match.rcid.nunique()},
        {"stage": "At least one linked control with complete covariates", "value": linked},
        {"stage": "At least one control in same industry, region and age bin", "value": exact},
        {"stage": "At least one exact-stratum control within propensity caliper", "value": supported},
        {"stage": "Final matched treated firms", "value": pairs.treated_rcid.nunique()},
        {"stage": "Final unique matched control firms", "value": pairs.control_rcid.nunique()},
    ])

    treated_match.to_csv(OUT / "treated_pre_match_covariates.csv", index=False)
    control_match.to_csv(OUT / "control_pre_match_covariates.csv.gz", index=False, compression="gzip")
    pairs.to_csv(OUT / "psm_matched_pairs.csv", index=False)
    psbase.to_csv(OUT / "psm_propensity_scores.csv.gz", index=False, compression="gzip")
    balance.to_csv(OUT / "psm_matched_balance.csv", index=False)
    panel.to_csv(OUT / "psm_stacked_event_panel_h8.csv.gz", index=False, compression="gzip")
    event.to_csv(OUT / "psm_event_study_h8.csv", index=False)
    summary.to_csv(OUT / "psm_average_effects.csv", index=False)
    sample.to_csv(OUT / "sample_construction.csv", index=False)
    pd.DataFrame([{
        "caliper_ps_logit": caliper,
        "matching_variables": "; ".join(MATCH_VARS),
        "exact_or_categorical_variables": "event cohort; rics_k50; Census region; company-age bin",
        "event_window": "h=-8 to h=8; h=-1 reference",
    }]).to_csv(OUT / "model_specification.csv", index=False)

    print("SAMPLE\n", sample.to_string(index=False))
    print("\nBALANCE\n", balance.to_string(index=False))
    print("\nEVENT STUDY\n", event.to_string(index=False))
    print("\nAVERAGE EFFECTS\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
