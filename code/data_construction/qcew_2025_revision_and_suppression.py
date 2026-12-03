import os
from pathlib import Path
import pandas as pd, numpy as np, glob, os
exec(open('k_state.py').read().split("rows=[]")[0])
B=str(Path(os.environ.get('IIJA_RAW_DIR', Path(__file__).resolve().parents[2] / 'raw')) / 'Data/CPS/2025.q1-q4.by_area 2')+'/'
rows=[];tot={}
for f in glob.glob(B+'2025.q1-q4 *000 *Statewide.csv'):
    if os.path.basename(f).startswith('._'): continue
    d=pd.read_csv(f,dtype=str,usecols=['area_fips','own_code','industry_code','agglvl_code','qtr','disclosure_code','month3_emplvl'])
    d=d[d.qtr=='4']; st=d.area_fips.iloc[0][:2]
    t=d[(d.own_code=='0')&(d.industry_code=='10')&(d.agglvl_code=='50')]; pv=d[(d.own_code=='5')&(d.industry_code=='10')&(d.agglvl_code=='51')]
    tot[st]=(float(t.month3_emplvl.iloc[0]),float(pv.month3_emplvl.iloc[0]) if len(pv) else np.nan)
    rows.append(d[(d.agglvl_code=='54')&d.own_code.isin(['1','2','3','5'])].assign(state_fips=st))
n=pd.concat(rows); n['emp']=pd.to_numeric(n.month3_emplvl); n['supp']=n.disclosure_code.fillna('').eq('N')
sec=n[~n.supp].groupby(['state_fips','industry_code']).emp.sum()
priv=n[(~n.supp)&n.own_code.eq('5')].set_index(['state_fips','industry_code']).emp
psup=set(map(tuple,n[n.supp&n.own_code.eq('5')][['state_fips','industry_code']].values))
q=pd.read_pickle(str(Path(os.environ.get('IIJA_RAW_DIR', Path(__file__).resolve().parents[2] / 'raw')) / 'qcew_components_2022_2024.pkl'))   # 2022-2024 flags from earlier
old_flags=set(map(tuple,q[q.supp&q.own_code.eq('5')&q.year.isin([2022,2023,2024])][['state_fips','year','industry_code']].values))
def revise(m):
    m=m.copy()
    for i,r in m[m.year==2025].iterrows():
        k=(r.state_fips,r.industry_code)
        if r.industry_code=='10': m.at[i,'employment'],m.at[i,'private_employment']=tot.get(r.state_fips,(np.nan,np.nan))
        elif k in psup: m.at[i,'employment']=np.nan; m.at[i,'private_employment']=np.nan
        else: m.at[i,'employment']=sec.get(k,np.nan); m.at[i,'private_employment']=priv.get(k,np.nan)
    bad=m.apply(lambda r:(r.state_fips,r.year,r.industry_code) in old_flags,axis=1)
    m.loc[bad,['employment','private_employment']]=np.nan
    return m
m48r=revise(m48); m50r=revise(m50)
m48r.to_csv(O+'state_year_model_data_48_corrected.csv.gz',index=False,compression='gzip')
m50r.to_csv(O+'state_year_model_data_50_corrected.csv.gz',index=False,compression='gzip')
pd.DataFrame(sorted(list(psup)),columns=['state_fips','industry_code']).assign(year=2025).to_csv(O+'private_suppressed_2025_newvintage.csv',index=False)
res=[]
def run(label,m,col='employment',cr1=False,years=None,x='outlay_funding_annual_million'):
    mm=m if years is None else m[m.year.isin(years)]
    for ind in ['10','23','22','42','48-49','44-45','71','72','81','31-33','54']:
        r=tsls(mm[mm.industry_code==ind],y=col,cr1=cr1,x=x); r.update(spec=label,outcome=ind); res.append(r)
    for k,g in grouped(mm,col).items():
        r=tsls(g,y=col,cr1=cr1,x=x); r.update(spec=label,outcome=k); res.append(r)
run('Main (corrected): 48 states, CR0',m48r)
run('Corrected, CR1 + t(G-1)',m48r,cr1=True)
run('Corrected, 2022-2024 only',m48r,years=[2022,2023,2024])
run('Corrected, 2023-2025 only',m48r,years=[2023,2024,2025])
run('Corrected, private employment',m48r,col='private_employment')
run('Corrected, exact-row dedup outlay',m48r,x='outlay_exact_row_dedup_sensitivity_million')
run('Corrected, 50 states',m50r[~m50r.state_fips.eq('11')])
# "suppressed cells included": new vintage 2025 with naive disclosed sums
m48n=m48r.copy()
for i,r in m48n[(m48n.year==2025)&m48n.industry_code.ne('10')].iterrows(): m48n.at[i,'employment']=sec.get((r.state_fips,r.industry_code),np.nan)
run('Uncorrected (published), 48 states',m48n)
R=pd.DataFrame(res); R.to_csv(O+'state_2sls_all_specs_corrected.csv',index=False)
pd.set_option('display.width',250)
t=R.copy(); t['c']=t.apply(lambda r:f"{r.coef:.2f}({r.se:.2f})p{r.p:.3f}",axis=1)
print(t[t.outcome.isin(['10','23','DIRECT','INDIRECT','INDUCED'])].pivot(index='spec',columns='outcome',values='c').to_string())
print(R[R.spec.str.startswith('Main')][['outcome','coef','se','p','ci_low','ci_high','n','F']].round(3).to_string())
