import os
from pathlib import Path
import pandas as pd, numpy as np, os
H=str(Path(os.environ.get('IIJA_RAW_DIR', Path(__file__).resolve().parents[2] / 'raw')) / 'j2j_raw')+'/'; msa=set(pd.read_csv(H+'msa_list.csv',dtype=str).CBSAFP)
acc=[]
for y in [2022,2023,2024,2025]:
    for c in pd.read_csv(H+f'ss{y}.csv',dtype={'geography':str,'geography_orig':str,'industry':str,'industry_orig':str,'race':str,'periodicity':str,'seasonadj':str},usecols=['geography','geography_orig','industry','industry_orig','race','year','quarter','agg_level','J2J','periodicity','seasonadj'],chunksize=800000):
        c=c[(c.agg_level==642305)&c.periodicity.eq('Q')&c.seasonadj.eq('U')&c.race.eq('A0')]
        c['J2J']=pd.to_numeric(c.J2J,errors='coerce')
        i=c[c.industry.eq('23')&c.geography.isin(msa)&c.industry_orig.ne('23')].groupby('industry_orig').J2J.sum().rename('entry_from')
        o=c[c.industry_orig.eq('23')&c.geography_orig.isin(msa)&c.industry.ne('23')].groupby('industry').J2J.sum().rename('exit_to')
        acc.append(pd.concat([i,o],axis=1))
r=pd.concat(acc).groupby(level=0).sum()
r['entry_share']=r.entry_from/r.entry_from.sum(); r['exit_share']=r.exit_to/r.exit_to.sum(); r['net']=r.entry_from-r.exit_to
r.index.name='naics2'; r=r.sort_values('entry_from',ascending=False); r.to_csv(str(Path(__file__).resolve().parents[2]/'data'/'msa'/'entry_exit_by_industry.csv'))
print(r.round(3).to_string())
