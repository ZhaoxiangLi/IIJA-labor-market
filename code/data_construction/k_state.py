import os
from pathlib import Path
import pandas as pd, numpy as np, os, math, json
from sys import path; path.insert(0,str(Path(__file__).resolve().parents[1])); from tdist_np import t_sf,t_ppf
R=str(Path(os.environ.get('IIJA_RAW_DIR', Path(__file__).resolve().parents[2] / 'raw')) / 'Results')+'/'; O=str(Path(__file__).resolve().parents[2] / 'data' / 'state')+'/'
C=['working_age_share','edu_ba_plus_share','mobility_same_county','mobility_diff_county_same_state','inc_median_household','poverty_rate','in_labor_force_share','unemployed_share','homeownership_rate','commute_work_from_home_share','race_white_share']
GR={'DIRECT':['23'],'INDIRECT':['22','42','48-49'],'INDUCED':['44-45','71','72','81']}
def tsls(q,y='employment',x='outlay_funding_annual_million',z='state_highway_formula_apportionment_million',cr1=False):
    q=q.dropna(subset=[y,x,z]+C).sort_values(['state_fips','year'])
    a=q[[y,x,z]+C].to_numpy(float)
    fe=pd.concat([pd.get_dummies(q.state_fips,dtype=float),pd.get_dummies(q.year,dtype=float)],axis=1).to_numpy()
    a=a-fe@np.linalg.lstsq(fe,a,rcond=None)[0]
    ctr=a[:,3:]; ctr=ctr/ctr.std(axis=0); Y,X,Z=a[:,0],a[:,1],a[:,2]
    XX=np.column_stack([ctr,X]); W=np.column_stack([ctr,Z]); Xh=W@np.linalg.lstsq(W,XX,rcond=None)[0]
    br=np.linalg.inv(Xh.T@XX); b=br@Xh.T@Y; e=Y-XX@b; g=q.state_fips.to_numpy(); G=len(set(g)); n=len(q)
    S=np.array([Xh[g==s].T@e[g==s] for s in np.unique(g)]); V=br@(S.T@S)@br.T
    k=XX.shape[1]+len(set(g))+q.year.nunique()-1
    corr=G/(G-1)*(n-1)/(n-k) if cr1 else 1.0
    se=math.sqrt(V[-1,-1]*corr); bb=float(b[-1])
    fs=np.linalg.lstsq(W,X,rcond=None)[0]; u=X-W@fs; fw=np.linalg.inv(W.T@W); SS=np.array([W[g==s].T@u[g==s] for s in np.unique(g)]); fc=fw@(SS.T@SS)@fw
    F=fs[-1]**2/(fc[-1,-1]*corr)
    p=math.erfc(abs(bb/se)/math.sqrt(2)) if not cr1 else 2*t_sf(abs(bb/se),G-1)
    crit=1.959964 if not cr1 else t_ppf(.975,G-1)
    # reduced form
    rf=np.linalg.lstsq(W,Y,rcond=None)[0][-1]
    return dict(coef=bb,se=se,p=p,ci_low=bb-crit*se,ci_high=bb+crit*se,F=F,fs_coef=fs[-1],rf_coef=rf,n=n,states=G)
def panel(path_): 
    m=pd.read_csv(path_,dtype={'state_fips':str,'industry_code':str}); return m
m48=panel(R+'IIJA_State_Mainland48_NewGroups_20261007/data/state_year_model_data.csv.gz')
m50=panel(R+'IIJA_State_Raw_Rebuild_20261007/data/state_year_model_data.csv.gz')
def grouped(m,col='employment'):
    out={}
    for k,codes in GR.items():
        g=m[m.industry_code.isin(codes)]
        agg=g.groupby(['state_fips','year'])[col].sum(min_count=1).rename(col)
        cnt=g.groupby(['state_fips','year'])[col].count()
        agg[cnt<len(codes)]=np.nan
        base=m[m.industry_code=='10'].drop(columns=['industry_code','employment','private_employment']).set_index(['state_fips','year'])
        out[k]=base.join(agg).reset_index()
    return out
rows=[]
def run(label,m,col='employment',cr1=False,years=None,x='outlay_funding_annual_million'):
    mm=m if years is None else m[m.year.isin(years)]
    for ind in ['10','23','22','42','48-49','44-45','71','72','81','31-33','54']:
        r=tsls(mm[mm.industry_code==ind],y=col,cr1=cr1,x=x); r.update(spec=label,outcome=ind); rows.append(r)
    for k,g in grouped(mm,col).items():
        r=tsls(g,y=col,cr1=cr1,x=x); r.update(spec=label,outcome=k); rows.append(r)
run('Main: 48 states, CR0',m48)
run('48 states, CR1 + t(G-1)',m48,cr1=True)
run('48 states, 2023-2025 only',m48,years=[2023,2024,2025])
run('48 states, private employment',m48,col='private_employment')
run('48 states, exact-row dedup outlay',m48,x='outlay_exact_row_dedup_sensitivity_million')
run('50 states (incl. AK, HI)',m50[~m50.state_fips.eq('11')])
res=pd.DataFrame(rows); res.to_csv(O+'state_2sls_all_specs.csv',index=False)
pd.set_option('display.width',250)
t=res[res.outcome.isin(['23','DIRECT','INDIRECT','INDUCED','10'])]
t['cell']=t.apply(lambda r:f"{r.coef:.2f} ({r.se:.2f}) p={r.p:.3f}",axis=1)
print(t.pivot(index='spec',columns='outcome',values='cell').to_string())
print(res.groupby('spec').F.first().round(1))
