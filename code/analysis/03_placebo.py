"""Placebo tests of the formula instrument (Supplementary Note 4, Supplementary Table 8, Supplementary Fig. 3)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd, numpy as np
import tdist_np as T
from paths import STATE, TAB
pan=pd.read_csv(STATE/'placebo_state_year_employment_2018_2025.csv',dtype={'state_fips':str,'industry_code':str})
ap=pd.read_csv(STATE/'placebo_apportionment.csv',dtype={'state_fips':str})
G={'TOTAL':['10'],'DIRECT':['23'],'INDIRECT':['22','42','48-49'],'INDUCED':['44-45','71','72','81']}
def grp(codes):
    x=pan[pan.industry_code.isin(codes)].groupby(['state_fips','year']).employment.sum(min_count=len(codes))
    # require all members present
    n=pan[pan.industry_code.isin(codes)].dropna(subset=['employment']).groupby(['state_fips','year']).size()
    return x[n.reindex(x.index).fillna(0)==len(codes)].rename('emp').reset_index()
def fe_ols(df,y,x):
    df=df.dropna(subset=[y,x]).copy()
    X=pd.get_dummies(df[['state_fips','year']].astype(str),drop_first=True).astype(float)
    X.insert(0,'const',1.0); X.insert(1,x,df[x].values)
    b,*_=np.linalg.lstsq(X.values,df[y].values,rcond=None); e=df[y].values-X.values@b
    XtXi=np.linalg.pinv(X.values.T@X.values); G_=df.state_fips.values; meat=np.zeros((X.shape[1],)*2)
    for g in np.unique(G_):
        s=X.values[G_==g].T@e[G_==g]; meat+=np.outer(s,s)
    nG=len(np.unique(G_)); n,k=X.shape; c=nG/(nG-1)*(n-1)/(n-k)
    V=c*XtXi@meat@XtXi; se=np.sqrt(V[1,1]); t=b[1]/se
    p=2*T.t_sf(abs(t),nG-1) if hasattr(T,'t_sf') else np.nan
    q=T.t_ppf(0.975,nG-1) if hasattr(T,'t_ppf') else 1.96
    return b[1],se,p,b[1]-q*se,b[1]+q*se,n,nG
rows=[]
for g,codes in G.items():
    e=grp(codes)
    # actual reduced form 2022-2025: emp_t on apportionment_t
    a=e[e.year>=2022].merge(ap,on=['state_fips','year'])
    r=fe_ols(a,'emp','ap'); rows.append(dict(channel=g,test='Reduced form, 2022–2025 (apportionment in year t)',coef=r[0],se=r[1],p=r[2],ci_low=r[3],ci_high=r[4],n=r[5],states=r[6]))
    # placebo: emp 2018-2021 on apportionment of year t+4
    b=e[e.year<=2021].copy(); b['yr_ap']=b.year+4
    b=b.merge(ap.rename(columns={'year':'yr_ap'}),on=['state_fips','yr_ap'])
    r=fe_ols(b,'emp','ap'); rows.append(dict(channel=g,test='Placebo, 2018–2021 (apportionment in year t+4)',coef=r[0],se=r[1],p=r[2],ci_low=r[3],ci_high=r[4],n=r[5],states=r[6]))
    # placebo excluding 2020 (pandemic)
    r=fe_ols(b[b.year!=2020],'emp','ap'); rows.append(dict(channel=g,test='Placebo, 2018, 2019, 2021 (excluding 2020)',coef=r[0],se=r[1],p=r[2],ci_low=r[3],ci_high=r[4],n=r[5],states=r[6]))
    # cross-section: pre growth 2019->2021 (%) vs cumulative FY22-25 apportionment per 2019 worker
    w=e.pivot(index='state_fips',columns='year',values='emp'); cap=ap.groupby('state_fips').ap.sum()
    cs=pd.DataFrame({'g_pre':(w[2021]/w[2019]-1)*100,'g_post':(w[2025]/w[2022]-1)*100,'apw':cap/w[2019]*1e3}).dropna()
    for lab,yv in [('Cross-section: growth 2019–2021 (%) on apportionment per worker','g_pre'),('Cross-section: growth 2022–2025 (%) on apportionment per worker','g_post')]:
        X=np.c_[np.ones(len(cs)),cs.apw]; bb,*_=np.linalg.lstsq(X,cs[yv],rcond=None); ee=cs[yv]-X@bb
        XtXi=np.linalg.inv(X.T@X); V=XtXi@(X.T*(ee.values**2))@X@XtXi*len(cs)/(len(cs)-2); se=np.sqrt(V[1,1])
        q=T.t_ppf(0.975,len(cs)-2); rows.append(dict(channel=g,test=lab,coef=bb[1],se=se,p=2*T.t_sf(abs(bb[1]/se),len(cs)-2),ci_low=bb[1]-q*se,ci_high=bb[1]+q*se,n=len(cs),states=len(cs)))
    if g=='DIRECT': cs.to_csv(TAB/'placebo_cross_section_construction.csv')
R=pd.DataFrame(rows); R.to_csv(TAB/'placebo_results.csv',index=False)
pd.set_option('display.width',250); print(R.round(3).to_string())
