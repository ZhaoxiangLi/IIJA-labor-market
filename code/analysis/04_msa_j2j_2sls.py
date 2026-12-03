"""MSA-level 2SLS of construction job-to-job flows on quarterly outlays (Fig. 3b-c, Fig. 4, Supplementary Tables 3-4).

Outcome families: published inflows/outflows, entry from/exit to other industries, switches between construction employers;
all races (A0) and race groups A1-A7. Calendar-quarter FE (main) and MSA + quarter FE (Supplementary Table 3).
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd, numpy as np
from tdist_np import t_sf, t_ppf
from paths import MSA, TAB
m=pd.read_csv(MSA/'j2j_three_component_model_panel.csv.gz',dtype={'cbsa_code':str,'primary_state':str})
def absorb(q,cols,fe):
    a=q[cols].to_numpy(float).copy()
    keys=['period'] if fe=='quarter' else ['cbsa_code','period']
    codes=[pd.Categorical(q[k]).codes for k in keys]
    for _ in range(1000):
        prev=a.copy()
        for c in codes:
            cnt=np.bincount(c)
            for j in range(a.shape[1]): a[:,j]-= (np.bincount(c,weights=a[:,j])/cnt)[c]
        if len(keys)==1 or np.max(np.abs(a-prev))<1e-10: break
    return a
def rank(q,fe):
    if fe=='quarter': return q.period.nunique()+1
    mc=pd.Categorical(q.cbsa_code).codes; pc=pd.Categorical(q.period).codes; nm=mc.max()+1; npd=pc.max()+1
    par=list(range(nm+npd))
    def root(i):
        while par[i]!=i: par[i]=par[par[i]]; i=par[i]
        return i
    for a,b in zip(mc,pc): par[root(a)]=root(nm+b)
    return nm+npd-len({root(i) for i in range(nm+npd)})+1
def fit(q,fe):
    a=absorb(q,['y','outlay_million','iv_million'],fe); y,x,z=a[:,0],a[:,1],a[:,2]
    b=np.sum(z*y)/np.sum(z*x); e=y-b*x
    g=q.primary_state.to_numpy(); G=len(set(g)); n=len(q); kk=rank(q,fe)
    corr=G/(G-1)*(n-1)/(n-kk)
    s=pd.Series(z*e).groupby(g).sum(); se=np.sqrt((s**2).sum())/abs(np.sum(z*x))*np.sqrt(corr)
    pi=np.sum(z*x)/np.sum(z*z); u=x-pi*z; sf=pd.Series(z*u).groupby(g).sum(); sep=np.sqrt((sf**2).sum())/np.sum(z*z)
    F=(pi/sep)**2/corr; crit=t_ppf(.975,G-1)
    return dict(coefficient=b,se_CR1=se,p_t_CR1=2*t_sf(abs(b/se),G-1),ci_low=b-crit*se,ci_high=b+crit*se,first_stage_coef=pi,first_stage_F_CR1=F,observations=n,msas=q.cbsa_code.nunique(),clusters=G)
def sample(d,cols):
    q=d.dropna(subset=cols+['outlay_million','iv_million','primary_state'])
    c=q.groupby('cbsa_code').size(); return q[q.cbsa_code.isin(c[c>=4].index)]
# replication check
ref=sample(m[m.race=='A0'],['inflow_all_published','outflow_all_published','netflow_all_published'])
print('replicate published A0 all inflow (expect 54.39, n=2786, 313 MSA):',{k:round(v,4) if isinstance(v,float) else v for k,v in fit(ref.assign(y=ref.inflow_all_published),'quarter').items() if k in['coefficient','observations','msas','first_stage_F_CR1']})
families={
 'industry_entry_exit_all':['entry_other_industries_all','exit_other_industries_all','net_entry_all'],
 'construction_switching_all':['switch_within_construction_same_msa','switch_in_from_outside_msa_all','switch_out_to_outside_msa_all','net_switch_all'],
 'industry_entry_exit_cross_msa':['entry_other_industries_cross_msa','exit_other_industries_cross_msa','net_entry_cross_msa'],
 'construction_switching_cross_msa':['switch_in_cross_msa','switch_out_cross_msa','net_switch_cross_msa'],
 'published_totals_all':['inflow_all_published','outflow_all_published','netflow_all_published'],
}
m['netflow_cross_published']=m.inflow_cross_published-m.outflow_cross_published
families['published_totals_cross_msa']=['inflow_cross_published','outflow_cross_published','netflow_cross_published']
rows=[]
for race,d in m.groupby('race'):
    for fam,cols in families.items():
        q0=sample(d,cols)
        den=q0.drop_duplicates('cbsa_code').baseline_employment_2021Q3.sum()
        for col in cols:
            for fe in ['quarter','msa_quarter']:
                r=fit(q0.assign(y=q0[col]),fe)
                r.update(race=race,family=fam,outcome=col,fixed_effects='calendar quarter FE only' if fe=='quarter' else 'MSA FE + calendar quarter FE',
                         sample_baseline_construction_employment_2021Q3=den,coef_per_million_baseline_workers=r['coefficient']/den*1e6,
                         ci_low_per_million=r['ci_low']/den*1e6,ci_high_per_million=r['ci_high']/den*1e6)
                rows.append(r)
res=pd.DataFrame(rows); res.to_csv(TAB/'j2j_2sls_results.csv',index=False)
a=res[res.race=='A0']
pd.set_option('display.width',250)
print(a.pivot_table(index=['family','outcome'],columns='fixed_effects',values=['coefficient','p_t_CR1'],sort=False).round(3).to_string())
print(a.groupby('fixed_effects').first_stage_F_CR1.agg(['min','max']).round(1))
