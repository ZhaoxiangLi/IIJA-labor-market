import os
from pathlib import Path
import pandas as pd, numpy as np, os, sys
H=str(Path(os.environ.get('IIJA_RAW_DIR', Path(__file__).resolve().parents[2] / 'raw')) / 'j2j_raw')+'/'; y=int(sys.argv[1])
msa=set(pd.read_csv(H+'msa_list.csv',dtype=str).CBSAFP)
k=['msa','year','quarter','race','dir','rel','other23']
res=[]
for c in pd.read_csv(H+f'ss{y}.csv',dtype={'geography':str,'geography_orig':str,'industry':str,'industry_orig':str,'race':str,'periodicity':str,'seasonadj':str},usecols=['geography','geography_orig','industry','industry_orig','race','year','quarter','agg_level','J2J','periodicity','seasonadj'],chunksize=800000):
    c=c[c.agg_level.isin([642305,642309])&c.periodicity.eq('Q')&c.seasonadj.eq('U')&c.race.isin(['A0','A1','A2','A3','A4','A5','A7'])]
    c['J2J']=pd.to_numeric(c.J2J,errors='coerce')
    for d,dir_,me,ot,oi,mi in [(c[c.industry.eq('23')],'in','geography','geography_orig','industry_orig','industry'),(c[c.industry_orig.eq('23')],'out','geography_orig','geography','industry','industry_orig')]:
        d=d[d[me].isin(msa)].copy()
        d['msa']=d[me]; d['dir']=dir_
        d['rel']=np.where(d[ot]==d[me],'same',np.where(d[ot].isin(msa),'other_msa','nonmetro'))
        d['other23']=d[oi].eq('23')
        d['n_suppressed']=d.J2J.isna().astype(int)
        res.append(d.groupby(k,as_index=False).agg(J2J=('J2J',lambda s:s.sum(min_count=1)),cells=('J2J','size'),suppressed=('n_suppressed','sum')))
r=pd.concat(res).groupby(k,as_index=False).agg(J2J=('J2J',lambda s:s.sum(min_count=1)),cells=('cells','sum'),suppressed=('suppressed','sum'))
r.to_csv(H+f'ss_agg_{y}.csv',index=False); print(y,len(r))
