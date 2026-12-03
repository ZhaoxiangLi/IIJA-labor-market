"""State-level 2SLS estimator shared by the state analyses.

Employment_st = beta * Outlays_st + Gamma * Controls_st + alpha_s + delta_t + e_st,
Outlays instrumented by FHWA formula apportionment. Fixed effects are partialled out,
controls are standardized after demeaning, and standard errors are clustered by state
(CR0 with normal inference; optional CR1 with t(G-1) inference).
"""
import math
import numpy as np
import pandas as pd
from paths import STATE
from tdist_np import t_sf, t_ppf

C = ['working_age_share', 'edu_ba_plus_share', 'mobility_same_county', 'mobility_diff_county_same_state',
     'inc_median_household', 'poverty_rate', 'in_labor_force_share', 'unemployed_share',
     'homeownership_rate', 'commute_work_from_home_share', 'race_white_share']
GR = {'DIRECT': ['23'], 'INDIRECT': ['22', '42', '48-49'], 'INDUCED': ['44-45', '71', '72', '81']}
INDUSTRIES = ['10', '23', '22', '42', '48-49', '44-45', '71', '72', '81', '31-33', '54']
Y, X, Z = 'employment', 'outlay_funding_annual_million', 'state_highway_formula_apportionment_million'


def load(name='state_year_model_data_48.csv.gz'):
    return pd.read_csv(STATE / name, dtype={'state_fips': str, 'industry_code': str})


def _design(q, y, x, z, ctrls):
    q = q.dropna(subset=[y, x, z] + ctrls).sort_values(['state_fips', 'year'])
    a = q[[y, x, z] + ctrls].to_numpy(float)
    fe = pd.concat([pd.get_dummies(q.state_fips, dtype=float), pd.get_dummies(q.year, dtype=float)], axis=1).to_numpy()
    a = a - fe @ np.linalg.lstsq(fe, a, rcond=None)[0]
    ctr = a[:, 3:] / a[:, 3:].std(axis=0)
    return q, a[:, 0], a[:, 1], a[:, 2], ctr


def tsls(q, y=Y, x=X, z=Z, cr1=False, ctrls=C):
    """Coefficient on outlays with SE, P, 95% CI, first-stage F, N and number of states."""
    q, Yv, Xv, Zv, ctr = _design(q, y, x, z, ctrls)
    XX = np.column_stack([ctr, Xv]); W = np.column_stack([ctr, Zv])
    Xh = W @ np.linalg.lstsq(W, XX, rcond=None)[0]
    br = np.linalg.inv(Xh.T @ XX); b = br @ Xh.T @ Yv; e = Yv - XX @ b
    g = q.state_fips.to_numpy(); G = len(set(g)); n = len(q)
    S = np.array([Xh[g == s].T @ e[g == s] for s in np.unique(g)]); V = br @ (S.T @ S) @ br.T
    k = XX.shape[1] + G + q.year.nunique() - 1
    corr = G / (G - 1) * (n - 1) / (n - k) if cr1 else 1.0
    se = math.sqrt(V[-1, -1] * corr); bb = float(b[-1])
    fs = np.linalg.lstsq(W, Xv, rcond=None)[0]; u = Xv - W @ fs; fw = np.linalg.inv(W.T @ W)
    SS = np.array([W[g == s].T @ u[g == s] for s in np.unique(g)]); fc = fw @ (SS.T @ SS) @ fw
    F = fs[-1] ** 2 / (fc[-1, -1] * corr)
    p = math.erfc(abs(bb / se) / math.sqrt(2)) if not cr1 else 2 * t_sf(abs(bb / se), G - 1)
    crit = 1.959964 if not cr1 else t_ppf(.975, G - 1)
    rf = np.linalg.lstsq(W, Yv, rcond=None)[0][-1]
    return dict(coef=bb, se=se, p=p, ci_low=bb - crit * se, ci_high=bb + crit * se, F=F,
                fs_coef=fs[-1], rf_coef=rf, n=n, states=G)


def full_coefficients(q, y=Y, x=X, z=Z, ctrls=C):
    """All second-stage coefficients (controls are per 1 s.d.), CR0 clustered SEs."""
    q, Yv, Xv, Zv, ctr = _design(q, y, x, z, ctrls)
    XX = np.column_stack([ctr, Xv]); W = np.column_stack([ctr, Zv])
    Xh = W @ np.linalg.lstsq(W, XX, rcond=None)[0]
    br = np.linalg.inv(Xh.T @ XX); b = br @ Xh.T @ Yv; e = Yv - XX @ b; g = q.state_fips.to_numpy()
    S = np.array([Xh[g == s].T @ e[g == s] for s in np.unique(g)]); se = np.sqrt(np.diag(br @ (S.T @ S) @ br.T))
    p = [math.erfc(abs(bi / si) / math.sqrt(2)) for bi, si in zip(b, se)]
    return pd.DataFrame({'variable': ctrls + ['outlays'], 'coef': b, 'se': se, 'p': p})


def grouped(m, col=Y):
    """Channel outcomes: sum of member industries; missing if any member is suppressed."""
    out = {}
    base = m[m.industry_code == '10'].drop(columns=[c for c in ['industry_code', 'employment', 'private_employment'] if c in m]).set_index(['state_fips', 'year'])
    for k, codes in GR.items():
        g = m[m.industry_code.isin(codes)]
        agg = g.groupby(['state_fips', 'year'])[col].sum(min_count=1).rename(col)
        cnt = g.groupby(['state_fips', 'year'])[col].count()
        agg[cnt < len(codes)] = np.nan
        out[k] = base.join(agg).reset_index()
    return out


def outcome_frames(m, col=Y):
    fr = {ind: m[m.industry_code == ind] for ind in INDUSTRIES}
    fr.update(grouped(m, col))
    return fr
