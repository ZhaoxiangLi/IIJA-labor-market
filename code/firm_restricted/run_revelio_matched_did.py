#!/usr/bin/env python3
"""CEM/PSM matched stacked-DiD of DOT IIJA receipt on quarterly New Postings."""

from pathlib import Path
import os
import json
import warnings

import numpy as np
import pandas as pd
from linearmodels.iv import AbsorbingLS
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(os.environ.get('IIJA_REVELIO_ROOT', Path(__file__).resolve().parents[2] / 'restricted_revelio'))
PANEL = ROOT / "outputs/revelio/iija_firm_quarter/iija_revelio_firm_quarter_balanced_2018q1_2026q2.csv.gz"
RAW = Path("outputs/iija_revelio_matched_did/raw")
OUT = Path("outputs/iija_revelio_matched_did/results")
EVENTS = list(range(-8, 5))
REFERENCE_EVENT = -1
CORE_MATCH_VARS = ["company_age", "pre_mean_log_postings", "pre_posting_slope", "pre_zero_share"]
PATH_VARS = [f"pre_log_m{j}" for j in range(8, 0, -1)]
MATCH_VARS = CORE_MATCH_VARS + ["pre_early_mean", "pre_late_mean", *PATH_VARS]


def census_region(state):
    northeast = {"Connecticut", "Maine", "Massachusetts", "New Hampshire", "Rhode Island", "Vermont", "New Jersey", "New York", "Pennsylvania"}
    midwest = {"Illinois", "Indiana", "Michigan", "Ohio", "Wisconsin", "Iowa", "Kansas", "Minnesota", "Missouri", "Nebraska", "North Dakota", "South Dakota"}
    south = {"Delaware", "District of Columbia", "Florida", "Georgia", "Maryland", "North Carolina", "South Carolina", "Virginia", "West Virginia", "Alabama", "Kentucky", "Mississippi", "Tennessee", "Arkansas", "Louisiana", "Oklahoma", "Texas"}
    west = {"Arizona", "Colorado", "Idaho", "Montana", "Nevada", "New Mexico", "Utah", "Wyoming", "Alaska", "California", "Hawaii", "Oregon", "Washington"}
    if state in northeast: return "Northeast"
    if state in midwest: return "Midwest"
    if state in south: return "South"
    if state in west: return "West"
    return np.nan


def period_index(series):
    return pd.PeriodIndex(series.astype(str), freq="Q")


def prepare_inputs():
    treated = pd.read_csv(RAW / "treated_us_firms.csv", low_memory=False)
    treated["event_q"] = period_index(treated.first_treat_quarter)
    treated = treated[treated.event_q <= pd.Period("2025Q2", freq="Q")].copy()
    treated["year_founded_num"] = pd.to_numeric(treated.year_founded, errors="coerce")
    treated["census_region"] = treated.hq_state.map(census_region)

    links = pd.read_csv(RAW / "treated_candidate_shortlist.csv.gz", low_memory=False)
    links["treated_first_q"] = period_index(links.treated_first_quarter)
    links = links[links.treated_rcid.isin(treated.rcid)].copy()
    controls = pd.read_csv(RAW / "candidate_company_pool.csv", low_memory=False)
    controls["year_founded_num"] = pd.to_numeric(controls.year_founded, errors="coerce")
    controls["census_region"] = controls.hq_state.map(census_region)

    panel = pd.read_csv(PANEL, low_memory=False)
    panel = panel[panel.rcid.isin(treated.rcid)].copy()
    panel["q"] = period_index(panel.year_quarter)
    treated_posts = panel[["rcid", "q", "jp_new_postings"]].copy()
    treated_posts["new_postings"] = treated_posts.jp_new_postings.fillna(0).clip(lower=0)
    treated_posts = treated_posts[["rcid", "q", "new_postings"]]

    cp = pd.read_csv(RAW / "candidate_job_postings_quarter.csv.gz", low_memory=False)
    cp["q"] = pd.PeriodIndex(pd.to_datetime(cp.quarter_date), freq="Q")
    cp["new_postings"] = pd.to_numeric(cp.new_postings, errors="coerce").fillna(0).clip(lower=0)
    control_posts = cp[["rcid", "q", "new_postings"]]
    return treated, links, controls, treated_posts, control_posts


def posting_lookup(posts):
    return posts.set_index(["rcid", "q"]).new_postings.to_dict()


def covariates(rcid, event_q, founded, lookup):
    qs = [event_q + k for k in range(-8, 0)]
    vals = np.array([lookup.get((rcid, q), 0.0) for q in qs], dtype=float)
    logv = np.log1p(vals)
    slope = np.polyfit(np.arange(8), logv, 1)[0]
    out = {
        "company_age": event_q.year - founded if pd.notna(founded) else np.nan,
        "pre_mean_log_postings": logv.mean(),
        "pre_posting_slope": slope,
        "pre_zero_share": np.mean(vals == 0),
        "pre_positive_quarters": int(np.sum(vals > 0)),
        "pre_early_mean": logv[:4].mean(),
        "pre_late_mean": logv[4:].mean(),
    }
    out.update({f"pre_log_m{8-i}": logv[i] for i in range(8)})
    return out


def build_baselines(treated, links, controls, tlookup, clookup):
    trows = []
    for t in treated.itertuples(index=False):
        d = {"rcid": int(t.rcid), "event_q": t.event_q, "treated": 1,
             "rics_k50": t.rics_k50, "hq_state": t.hq_state,
             "census_region": t.census_region, "year_founded": t.year_founded_num}
        d.update(covariates(int(t.rcid), t.event_q, t.year_founded_num, tlookup))
        trows.append(d)
    tb = pd.DataFrame(trows)

    meta = controls.drop_duplicates("rcid").set_index("rcid")
    crows = []
    for r in links[["rcid", "treated_first_q"]].drop_duplicates().itertuples(index=False):
        if r.rcid not in meta.index:
            continue
        m = meta.loc[r.rcid]
        d = {"rcid": int(r.rcid), "event_q": r.treated_first_q, "treated": 0,
             "rics_k50": m.rics_k50, "hq_state": m.hq_state,
             "census_region": m.census_region, "year_founded": m.year_founded_num}
        d.update(covariates(int(r.rcid), r.treated_first_q, m.year_founded_num, clookup))
        crows.append(d)
    cb = pd.DataFrame(crows).drop_duplicates(["rcid", "event_q"])
    required = ["rics_k50", "census_region", *MATCH_VARS]
    tb = tb.dropna(subset=required)
    cb = cb.dropna(subset=required)
    tb = tb[tb.pre_positive_quarters.ge(1)].copy()
    cb = cb[cb.pre_positive_quarters.ge(1)].copy()
    return tb, cb


def age_bin(s):
    return pd.cut(s, [-np.inf, 10, 25, 50, 100, np.inf], labels=False, include_lowest=True)


def treated_quantile_edges(s, n=5):
    e = np.unique(np.quantile(s, np.linspace(0, 1, n + 1)))
    e[0], e[-1] = -np.inf, np.inf
    return e


def add_cem_bins(df, mean_edges):
    x = df.copy()
    x["age_bin"] = age_bin(x.company_age)
    x["mean_bin"] = pd.cut(x.pre_mean_log_postings, mean_edges, labels=False, include_lowest=True)
    x["slope_bin"] = pd.cut(x.pre_posting_slope, [-np.inf, -0.05, 0.05, np.inf], labels=False)
    x["zero_bin"] = pd.cut(x.pre_zero_share, [-0.001, 0.25, 0.5, 0.75, 1.001], labels=False)
    x["cem_stratum"] = x[["rics_k50", "census_region", "age_bin", "mean_bin", "slope_bin", "zero_bin"]].astype(str).agg("|".join, axis=1)
    return x


def cem_pairs(tb, cb, links, max_controls=5):
    edges = treated_quantile_edges(tb.pre_mean_log_postings)
    t = add_cem_bins(tb, edges).set_index("rcid")
    c = add_cem_bins(cb, edges).set_index(["rcid", "event_q"])
    zmean = tb[MATCH_VARS].mean()
    zsd = tb[MATCH_VARS].std().replace(0, 1)
    out = []
    for tr in links.treated_rcid.drop_duplicates():
        if tr not in t.index:
            continue
        tt = t.loc[tr]
        cand_ids = links.loc[links.treated_rcid.eq(tr), "rcid"].drop_duplicates()
        available = []
        for cid in cand_ids:
            key = (cid, tt.event_q)
            if key in c.index:
                cc = c.loc[key]
                if cc.cem_stratum == tt.cem_stratum:
                    dist = np.sqrt(np.sum(((cc[MATCH_VARS] - tt[MATCH_VARS]) / zsd) ** 2))
                    available.append((int(cid), float(dist)))
        available.sort(key=lambda x: (x[1], x[0]))
        for cid, dist in available[:max_controls]:
            out.append({"treated_rcid": int(tr), "control_rcid": cid,
                        "event_q": str(tt.event_q), "distance": dist})
    return pd.DataFrame(out)


def psm_pairs(tb, cb, links, n_neighbors=3):
    base = pd.concat([tb, cb], ignore_index=True)
    base["event_q_str"] = base.event_q.astype(str)
    base["age_bin"] = age_bin(base.company_age).astype(str)
    nums = MATCH_VARS
    cats = ["event_q_str", "rics_k50", "census_region", "age_bin"]
    prep = ColumnTransformer([("num", StandardScaler(), nums),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cats)])
    model = Pipeline([("prep", prep), ("logit", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))])
    model.fit(base[nums + cats], base.treated)
    base["propensity"] = model.predict_proba(base[nums + cats])[:, 1]
    eps = 1e-6
    base["ps_logit"] = np.log(np.clip(base.propensity, eps, 1-eps) / np.clip(1-base.propensity, eps, 1-eps))
    caliper = 0.1 * base.ps_logit.std()
    t = base[base.treated.eq(1)].set_index("rcid")
    c = base[base.treated.eq(0)].set_index(["rcid", "event_q"])
    out = []
    for tr in links.treated_rcid.drop_duplicates():
        if tr not in t.index:
            continue
        tt = t.loc[tr]
        possible = []
        for cid in links.loc[links.treated_rcid.eq(tr), "rcid"].drop_duplicates():
            key = (cid, tt.event_q)
            if key not in c.index:
                continue
            cc = c.loc[key]
            if (cc.rics_k50 != tt.rics_k50 or cc.census_region != tt.census_region
                    or cc.age_bin != tt.age_bin):
                continue
            gap = abs(cc.ps_logit - tt.ps_logit)
            if gap <= caliper:
                possible.append((int(cid), float(gap)))
        possible.sort(key=lambda x: (x[1], x[0]))
        for cid, gap in possible[:n_neighbors]:
            out.append({"treated_rcid": int(tr), "control_rcid": cid,
                        "event_q": str(tt.event_q), "ps_logit_distance": gap,
                        "treated_propensity": float(tt.propensity),
                        "control_propensity": float(c.loc[(cid, tt.event_q)].propensity),
                        "caliper": caliper})
    return pd.DataFrame(out), base


def matched_balance(tb, cb, pairs, method):
    t = tb.set_index("rcid")
    c = cb.set_index(["rcid", "event_q"])
    rows = []
    for var in MATCH_VARS:
        tv, cv, cw = [], [], []
        for tr, g in pairs.groupby("treated_rcid"):
            if tr not in t.index: continue
            tq = t.loc[tr].event_q
            tv.append(float(t.loc[tr, var]))
            m = len(g)
            for cid in g.control_rcid:
                if (cid, tq) in c.index:
                    cv.append(float(c.loc[(cid, tq), var])); cw.append(1/m)
        mt = np.mean(tv); mc = np.average(cv, weights=cw)
        vt = np.var(tv, ddof=1); vc = np.average((np.array(cv)-mc)**2, weights=cw)
        smd = (mt-mc) / np.sqrt((vt+vc)/2) if (vt+vc)>0 else 0
        rows.append({"method": method, "variable": var, "treated_mean": mt,
                     "control_mean": mc, "standardized_mean_difference": smd,
                     "abs_smd": abs(smd), "matched_treated_firms": len(set(pairs.treated_rcid)),
                     "matched_control_firms": pairs.control_rcid.nunique()})
    return pd.DataFrame(rows)


def build_stacked_panel(pairs, tlookup, clookup):
    rows = []
    for tr, g in pairs.groupby("treated_rcid"):
        event_q = pd.Period(g.event_q.iloc[0], freq="Q")
        controls = g.control_rcid.drop_duplicates().tolist()
        for k in EVENTS:
            q = event_q + k
            rows.append({"stack": int(tr), "unit_rcid": int(tr), "treated_unit": 1,
                         "event_time": k, "calendar_q": str(q),
                         "new_postings": tlookup.get((tr, q), 0.0), "weight": 1.0})
            w = 1.0 / len(controls)
            for cid in controls:
                rows.append({"stack": int(tr), "unit_rcid": int(cid), "treated_unit": 0,
                             "event_time": k, "calendar_q": str(q),
                             "new_postings": clookup.get((cid, q), 0.0), "weight": w})
    d = pd.DataFrame(rows)
    d["ln1p_new_postings"] = np.log1p(d.new_postings)
    d["stack_firm"] = (d["stack"].astype(str) + "_" + d.unit_rcid.astype(str)).astype("category")
    d["stack_quarter"] = (d["stack"].astype(str) + "_" + d.calendar_q).astype("category")
    for k in EVENTS:
        if k != REFERENCE_EVENT:
            d[f"event_{k}"] = ((d.event_time == k) & d.treated_unit.eq(1)).astype(int)
    return d


def estimate_event_study(d, method):
    xvars = [f"event_{k}" for k in EVENTS if k != REFERENCE_EVENT]
    mod = AbsorbingLS(d.ln1p_new_postings, d[xvars], absorb=d[["stack_firm", "stack_quarter"]], weights=d.weight)
    res = mod.fit(cov_type="clustered", clusters=d[["unit_rcid"]], debiased=True)
    rows = []
    for k in EVENTS:
        if k == REFERENCE_EVENT:
            rows.append({"method": method, "event_time": k, "coefficient": 0.0,
                         "std_error": np.nan, "p_value": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                         "reference_period": 1})
        else:
            term = f"event_{k}"; b=res.params[term]; se=res.std_errors[term]; p=res.pvalues[term]
            rows.append({"method": method, "event_time": k, "coefficient": b,
                         "std_error": se, "p_value": p, "ci_low": b-1.96*se,
                         "ci_high": b+1.96*se, "reference_period": 0})
    # Average post-treatment coefficient h=0,...,4.
    terms = [f"event_{k}" for k in range(0,5)]
    a = np.zeros(len(res.params))
    for term in terms: a[list(res.params.index).index(term)] = 1/5
    bavg = float(a @ res.params.values)
    seavg = float(np.sqrt(a @ res.cov.values @ a))
    from scipy.stats import norm, chi2
    pavg = float(2 * norm.sf(abs(bavg/seavg)))
    pre_terms = [f"event_{k}" for k in range(-8, -1)]
    pre_idx = [list(res.params.index).index(term) for term in pre_terms]
    pre_b = res.params.values[pre_idx]
    pre_v = res.cov.values[np.ix_(pre_idx, pre_idx)]
    pre_wald = float(pre_b @ np.linalg.pinv(pre_v) @ pre_b)
    pre_p = float(chi2.sf(pre_wald, len(pre_idx)))
    summary = {"method": method, "avg_effect_h0_h4": bavg, "std_error": seavg,
               "p_value": pavg, "ci_low": bavg-1.96*seavg, "ci_high": bavg+1.96*seavg,
               "pretrend_joint_chi2": pre_wald, "pretrend_joint_df": len(pre_idx),
               "pretrend_joint_p_value": pre_p,
               "n_stacks": d["stack"].nunique(), "n_unique_firms": d.unit_rcid.nunique(),
               "n_observations": len(d)}
    return pd.DataFrame(rows), pd.DataFrame([summary])


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    treated, links, controls, tposts, cposts = prepare_inputs()
    tlookup, clookup = posting_lookup(tposts), posting_lookup(cposts)
    tb, cb = build_baselines(treated, links, controls, tlookup, clookup)
    tb.to_csv(OUT / "treated_pre_match_covariates.csv", index=False)
    cb.to_csv(OUT / "control_cohort_pre_match_covariates.csv.gz", index=False, compression="gzip")

    cem = cem_pairs(tb, cb, links, max_controls=5)
    psm, psbase = psm_pairs(tb, cb, links, n_neighbors=3)
    cem.to_csv(OUT / "cem_matched_pairs.csv", index=False)
    psm.to_csv(OUT / "psm_matched_pairs.csv", index=False)
    psbase.to_csv(OUT / "psm_propensity_scores.csv.gz", index=False, compression="gzip")

    balance = pd.concat([matched_balance(tb, cb, cem, "CEM"),
                         matched_balance(tb, cb, psm, "PSM")], ignore_index=True)
    balance.to_csv(OUT / "matched_balance_table.csv", index=False)

    all_est, all_sum = [], []
    for method, pairs in [("CEM", cem), ("PSM", psm)]:
        stack = build_stacked_panel(pairs, tlookup, clookup)
        stack.to_csv(OUT / f"{method.lower()}_stacked_event_panel.csv.gz", index=False, compression="gzip")
        est, summ = estimate_event_study(stack, method)
        all_est.append(est); all_sum.append(summ)
    estimates = pd.concat(all_est, ignore_index=True)
    summaries = pd.concat(all_sum, ignore_index=True)
    estimates.to_csv(OUT / "matched_did_event_study_results.csv", index=False)
    summaries.to_csv(OUT / "matched_did_average_effect_h0_h4.csv", index=False)

    sample = pd.DataFrame([
        {"metric": "initial_US_treated_firms", "value": 538},
        {"metric": "treated_cohorts_through_2025Q2", "value": treated.rcid.nunique()},
        {"metric": "treated_with_complete_matching_covariates_and_pre_activity", "value": tb.rcid.nunique()},
        {"metric": "eligible_control_firm_cohort_rows", "value": len(cb)},
        {"metric": "eligible_unique_control_firms", "value": cb.rcid.nunique()},
        {"metric": "CEM_matched_treated_firms", "value": cem.treated_rcid.nunique()},
        {"metric": "CEM_unique_controls", "value": cem.control_rcid.nunique()},
        {"metric": "PSM_matched_treated_firms", "value": psm.treated_rcid.nunique()},
        {"metric": "PSM_unique_controls", "value": psm.control_rcid.nunique()},
    ])
    sample.to_csv(OUT / "sample_construction_summary.csv", index=False)
    print("SAMPLE")
    print(sample.to_string(index=False))
    print("\nBALANCE")
    print(balance.to_string(index=False))
    print("\nEVENT STUDY")
    print(estimates.to_string(index=False))
    print("\nAVERAGE EFFECT")
    print(summaries.to_string(index=False))


if __name__ == "__main__":
    main()
