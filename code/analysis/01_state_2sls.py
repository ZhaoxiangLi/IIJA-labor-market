"""State 2SLS: main estimates and robustness specifications (main text Fig. 2c; Supplementary Tables 1-2, Supplementary Fig. 1).

Outputs
  output/tables/state_2sls_all_specs.csv          outlay coefficient for every outcome x specification
  output/tables/state_2sls_main_full_coefficients.csv   all control coefficients, main model, 2022-2025 and 2022-2024
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from paths import STATE, TAB
from stateiv import load, tsls, full_coefficients, outcome_frames, C

m48 = load('state_year_model_data_48.csv.gz')
m50 = load('state_year_model_data_50.csv.gz')
res = []


def run(label, m, col='employment', cr1=False, years=None, x='outlay_funding_annual_million'):
    mm = m if years is None else m[m.year.isin(years)]
    for out, q in outcome_frames(mm, col).items():
        r = tsls(q, y=col, cr1=cr1, x=x); r.update(spec=label, outcome=out); res.append(r)


run('Main (corrected): 48 states, CR0', m48)
run('Corrected, CR1 + t(G-1)', m48, cr1=True)
run('Corrected, 2022-2024 only', m48, years=[2022, 2023, 2024])
run('Corrected, 2023-2025 only', m48, years=[2023, 2024, 2025])
run('Corrected, private employment', m48, col='private_employment')
run('Corrected, exact-row dedup outlay', m48, x='outlay_exact_row_dedup_sensitivity_million')
run('Corrected, 50 states', m50[~m50.state_fips.eq('11')])
# Sensitivity: 2025 cells filled with the sum of disclosed ownership components (ignoring suppressed private components)
sec = pd.read_csv(STATE / 'qcew_2025_disclosed_component_sums.csv', dtype={'state_fips': str, 'industry_code': str})
sec = sec.set_index(['state_fips', 'industry_code']).employment_disclosed_components_sum
m48n = m48.copy(); k = (m48n.year == 2025) & m48n.industry_code.ne('10')
m48n.loc[k, 'employment'] = [sec.get((s, i)) for s, i in zip(m48n.loc[k, 'state_fips'], m48n.loc[k, 'industry_code'])]
m48n['employment'] = pd.to_numeric(m48n.employment)
run('Uncorrected (published), 48 states', m48n)
R = pd.DataFrame(res); R.to_csv(TAB / 'state_2sls_all_specs.csv', index=False)

# Full coefficient tables for the main model
rows = []
for per, yrs in [('2022-2025', [2022, 2023, 2024, 2025]), ('2022-2024', [2022, 2023, 2024])]:
    for out, q in outcome_frames(m48[m48.year.isin(yrs)]).items():
        t = full_coefficients(q); t.insert(0, 'outcome', out); t.insert(0, 'period', per); rows.append(t)
pd.concat(rows).to_csv(TAB / 'state_2sls_main_full_coefficients.csv', index=False)

main = R[R.spec.str.startswith('Main')].set_index('outcome')
print(main.loc[['10', '23', 'DIRECT', 'INDIRECT', 'INDUCED'], ['coef', 'se', 'p', 'F', 'n']].round(3).to_string())
