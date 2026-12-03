"""State-level supplementary analyses: CES treatment of suppressed 2025 construction cells (Supplementary Table 7),
per-capita specification (Supplementary Note 3), descriptive series used in Fig. 1-2 and Supplementary Fig. 4."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from paths import STATE, TAB
from stateiv import load, tsls, C, GR

m = load('state_year_model_data_48.csv.gz')

# ---- CES treatment of suppressed 2025 construction cells
ces = pd.read_csv(STATE / 'ces_construction_dec_fred.csv')
ab = m[['state_fips', 'state_abbr']].drop_duplicates()
c = ces.melt(id_vars='abbr', var_name='y', value_name='ces_k'); c['year'] = c.y.str[1:].astype(int); c['ces'] = c.ces_k * 1000
c = c.merge(ab, left_on='abbr', right_on='state_abbr')[['state_fips', 'year', 'ces']]
con = m[m.industry_code == '23'][['state_fips', 'state_abbr', 'year', 'employment']].merge(c, on=['state_fips', 'year'], how='left')
w = con.pivot(index='state_abbr', columns='year', values='employment'); wc = con.pivot(index='state_abbr', columns='year', values='ces')
pred = w[2024] * wc[2025] / wc[2024]; ok = w[2025].notna() & pred.notna(); err = (pred[ok] / w[2025][ok] - 1) * 100
print('CES validation: states', ok.sum(), 'mean abs % error', round(err.abs().mean(), 2))
imp = (w[2024] * wc[2025] / wc[2024]).loc[w.index[w[2025].isna()]]
m2 = m.copy()
for s, v in imp.items():
    f = ab[ab.state_abbr == s].state_fips.iloc[0]
    m2.loc[(m2.state_fips == f) & (m2.year == 2025) & (m2.industry_code == '23'), 'employment'] = v
res = []
for lab, mm, cr1 in [('Imputed (CES-benchmarked), CR0', m2, False), ('Imputed, CR1', m2, True)]:
    r = tsls(mm[mm.industry_code == '23'], cr1=cr1); r.update(spec=lab, outcome='23'); res.append(r)
mc = m[m.industry_code == '23'].drop(columns='employment').merge(c, on=['state_fips', 'year'], how='inner').rename(columns={'ces': 'employment'})
for lab, cr1 in [('CES outcome, CR0', False), ('CES outcome, CR1', True)]:
    r = tsls(mc, cr1=cr1); r.update(spec=lab, outcome='23'); res.append(r)
pd.DataFrame(res).to_csv(TAB / 'state_2sls_construction_ces.csv', index=False)
imp.rename('imputed_qcew_construction_2025').to_csv(TAB / 'ces_imputed_construction_2025.csv')

# ---- per-capita specification (fixed 2022 population)
pop = pd.read_csv(STATE / 'state_population_acs5y_2022_2024.csv', dtype={'state_fips': str})
p22 = pop[pop.year == 2022][['state_fips', 'pop_total']].rename(columns={'pop_total': 'pop2022'})
mp = m.merge(p22, on='state_fips')
mp['emp_pc'] = mp.employment / mp.pop2022 * 1000
mp['outlay_pc'] = mp.outlay_funding_annual_million * 1e6 / mp.pop2022
mp['iv_pc'] = mp.state_highway_formula_apportionment_million * 1e6 / mp.pop2022
rows = []
frames = {ind: mp[mp.industry_code == ind] for ind in ['10', '23', '22', '42', '48-49', '44-45', '71', '72', '81']}
for k, codes in GR.items():
    g = mp[mp.industry_code.isin(codes)].groupby(['state_fips', 'year']).agg(employment=('employment', lambda x: x.sum(min_count=len(codes)))).reset_index()
    b = mp[mp.industry_code == '10'].drop(columns=['industry_code', 'employment']).merge(g, on=['state_fips', 'year'])
    b['emp_pc'] = b.employment / b.pop2022 * 1000; frames[k] = b
for k, q in frames.items():
    for cr1 in (False, True):
        r = tsls(q, y='emp_pc', x='outlay_pc', z='iv_pc', cr1=cr1); r.update(outcome=k + ('_CR1' if cr1 else '')); rows.append(r)
pc = pd.DataFrame(rows)
pc['jobs_per_usd_million'] = pc.coef * 1000; pc['ci_low_jobs'] = pc.ci_low * 1000; pc['ci_high_jobs'] = pc.ci_high * 1000
pc.to_csv(TAB / 'state_2sls_per_capita.csv', index=False)

# ---- descriptive series (uses the panel as constructed, before QCEW suppression corrections, as in the paper)
m0 = load('state_year_model_data_48_before_qcew_corrections.csv.gz')
tot = m0[m0.industry_code == '10'][['state_fips', 'state_abbr', 'state', 'year', 'outlay_funding_annual_million', 'state_highway_formula_apportionment_million', 'employment'] + C]
st = tot.groupby(['state_fips', 'state_abbr', 'state'], as_index=False).agg(cum_outlay=('outlay_funding_annual_million', 'sum'), cum_formula=('state_highway_formula_apportionment_million', 'sum'), emp2022=('employment', 'first'))
st = st.merge(m0[(m0.industry_code == '23') & (m0.year == 2022)][['state_fips', 'employment']].rename(columns={'employment': 'construction_emp2022'}))
st['outlay_per_construction_worker_usd'] = st.cum_outlay * 1e6 / st.construction_emp2022
st.to_csv(TAB / 'state_cumulative.csv', index=False)
print('top-10 share of cumulative outlays', round(st.nlargest(10, 'cum_outlay').cum_outlay.sum() / st.cum_outlay.sum() * 100, 1))
G2 = {'Direct (23)': ['23'], 'Indirect (22, 42, 48-49)': ['22', '42', '48-49'], 'Induced (44-45, 71, 72, 81)': ['44-45', '71', '72', '81']}
rows = []
for k, cc in G2.items():
    g = m0[m0.industry_code.isin(cc)].groupby(['state_fips', 'year']).employment.sum(min_count=len(cc)).reset_index()
    okk = g.groupby('state_fips').employment.apply(lambda s: s.notna().all()); g = g[g.state_fips.isin(okk[okk].index)]
    s = g.groupby('year').employment.sum()
    rows += [dict(group=k, year=y, employment=v, index_2022=100 * v / s.loc[2022], n_states=g.state_fips.nunique()) for y, v in s.items()]
pd.DataFrame(rows).to_csv(TAB / 'group_employment_index.csv', index=False)
q = tot.dropna().sort_values(['state_fips', 'year'])
a = q[['outlay_funding_annual_million', 'state_highway_formula_apportionment_million'] + C].to_numpy(float)
fe = pd.concat([pd.get_dummies(q.state_fips, dtype=float), pd.get_dummies(q.year, dtype=float)], axis=1).to_numpy()
a = a - fe @ np.linalg.lstsq(fe, a, rcond=None)[0]; ctr = a[:, 2:]
rx = a[:, 0] - ctr @ np.linalg.lstsq(ctr, a[:, 0], rcond=None)[0]; rz = a[:, 1] - ctr @ np.linalg.lstsq(ctr, a[:, 1], rcond=None)[0]
pd.DataFrame({'state_abbr': q.state_abbr.values, 'year': q.year.values, 'resid_formula': rz, 'resid_outlay': rx}).to_csv(TAB / 'first_stage_partial_residuals.csv', index=False)
print('done')
