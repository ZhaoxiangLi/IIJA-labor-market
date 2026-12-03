import os
from pathlib import Path
import pandas as pd, numpy as np, glob, os
B=str(Path(os.environ.get('IIJA_RAW_DIR', Path(__file__).resolve().parents[2] / 'raw')) / 'Data/CPS')+'/'
m=pd.read_csv('state_year_model_data_48_corrected.csv.gz',dtype={'state_fips':str,'industry_code':str})
S=set(m.state_fips); IND=['10','23','22','42','48-49','44-45','71','72','81']
rows=[]
for y in [2018,2019,2020,2021]:
    for f in glob.glob(B+f'{y}.q1-q4.by_area/{y}.q1-q4 *000 *Statewide.csv'):
        if os.path.basename(f).startswith('._'): continue
        d=pd.read_csv(f,dtype=str,usecols=['area_fips','own_code','industry_code','agglvl_code','qtr','disclosure_code','month3_emplvl'])
        d=d[d.qtr=='4']; st=d.area_fips.iloc[0][:2]
        if st not in S: continue
        t=d[(d.own_code=='0')&(d.industry_code=='10')&(d.agglvl_code=='50')]
        rows.append(dict(state_fips=st,year=y,industry_code='10',employment=float(t.month3_emplvl.iloc[0])))
        s=d[(d.agglvl_code=='54')&d.own_code.isin(['1','2','3','5'])]
        for ic in IND[1:]:
            q=s[s.industry_code==ic]
            if q.empty: continue
            priv=q[q.own_code=='5']
            if (not priv.empty) and priv.disclosure_code.fillna('').eq('N').any(): emp=np.nan
            elif priv.empty: emp=np.nan
            else: emp=pd.to_numeric(q[~q.disclosure_code.fillna('').eq('N')].month3_emplvl).sum()
            rows.append(dict(state_fips=st,year=y,industry_code=ic,employment=emp))
pre=pd.DataFrame(rows)
post=m[m.industry_code.isin(IND)][['state_fips','year','industry_code','employment']]
ap=m[m.industry_code=='10'][['state_fips','year','state_highway_formula_apportionment_million','outlay_funding_annual_million']].rename(columns={'state_highway_formula_apportionment_million':'ap','outlay_funding_annual_million':'outlay'})
pan=pd.concat([pre,post]); pan.to_csv('placebo_state_year_employment_2018_2025.csv',index=False)
print(pre.groupby(['year']).state_fips.nunique(), pre.employment.isna().sum()); ap.to_csv('placebo_apportionment.csv',index=False)
