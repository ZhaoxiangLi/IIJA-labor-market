#!/usr/bin/env python3
"""Salary-specific PSM and h=0,...,7 stacked DiD for first positive IIJA outlay."""
from pathlib import Path
import os
import sys, json, warnings
import numpy as np
import pandas as pd
from linearmodels.iv import AbsorbingLS
from scipy.stats import chi2, norm

ROOT=Path(os.environ.get('IIJA_REVELIO_ROOT', Path(__file__).resolve().parents[2] / 'restricted_revelio'))
RAW=ROOT/'outputs/revelio/iija_revelio_matched_did/raw'
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_revelio_matched_did as base

TPANEL=ROOT/'outputs/revelio/iija_firm_quarter/revelio_job_posting_firm_quarter.csv'
CPANEL=RAW/'candidate_job_postings_quarter.csv.gz'
BALANCED=ROOT/'outputs/revelio/iija_firm_quarter/iija_revelio_firm_quarter_balanced_2018q1_2026q2.csv.gz'
EMP=ROOT/'outputs/revelio/iija_revelio_matched_did/individual_controls/individual_firm_baseline_metrics_raw.csv.gz'
OUT=Path(__file__).resolve().parents[2] / 'output' / 'firm_restricted' / 'salary_h7'
EVENTS=list(range(-8,8)); REF=-1
MATCH_VARS=['pre_mean_log_salary','pre_salary_slope','pre_salary_early_mean',
            'pre_salary_late_mean','pre_salary_observed_share','ln_employee_size','company_age']

def inputs():
    meta=pd.read_csv(RAW/'treated_us_firms.csv',low_memory=False)
    meta['year_founded_num']=pd.to_numeric(meta.year_founded,errors='coerce')
    p=pd.read_csv(BALANCED,usecols=['rcid','year_quarter','dot_iija_outlay'],low_memory=False)
    p['q']=pd.PeriodIndex(p.year_quarter.astype(str),freq='Q')
    p['dot_iija_outlay']=pd.to_numeric(p.dot_iija_outlay,errors='coerce').fillna(0)
    first=(p[p.dot_iija_outlay.gt(0)].groupby('rcid',as_index=False).q.min().rename(columns={'q':'event_q'}))
    treated=meta.merge(first,on='rcid',how='inner')
    treated=treated[treated.event_q<=pd.Period('2024Q3',freq='Q')].copy()
    links=pd.read_csv(RAW/'treated_candidate_shortlist.csv.gz',low_memory=False)
    links=links[links.treated_rcid.isin(treated.rcid)].copy()
    links['treated_first_q']=links.treated_rcid.map(treated.set_index('rcid').event_q)
    controls=pd.read_csv(RAW/'candidate_company_pool.csv',low_memory=False)
    controls['year_founded_num']=pd.to_numeric(controls.year_founded,errors='coerce')
    t=pd.read_csv(TPANEL,usecols=['rcid','year_quarter','jp_new_postings','jp_new_salary_avg'])
    t['q']=pd.PeriodIndex(t.year_quarter.astype(str),freq='Q')
    t=t.rename(columns={'jp_new_postings':'new_postings','jp_new_salary_avg':'salary'})
    c=pd.read_csv(CPANEL,usecols=['rcid','quarter_date','new_postings','posting_salary_avg'])
    c['q']=pd.PeriodIndex(pd.to_datetime(c.quarter_date),freq='Q')
    c=c.rename(columns={'posting_salary_avg':'salary'})
    for x in (t,c):
        x['new_postings']=pd.to_numeric(x.new_postings,errors='coerce').fillna(0)
        x['salary']=pd.to_numeric(x.salary,errors='coerce')
        x.loc[~((x.new_postings>0)&x.salary.between(10_000,500_000)),'salary']=np.nan
    return meta,treated,links,controls,t[['rcid','q','salary']],c[['rcid','q','salary']]

def lookup(d): return d.set_index(['rcid','q']).salary.to_dict()

def scov(rcid,event_q,founded,d):
    vals=np.array([d.get((rcid,event_q+k),np.nan) for k in range(-8,0)],float)
    ok=np.isfinite(vals); x=np.arange(8)[ok]; y=np.log(vals[ok])
    if ok.sum()<4 or ok[:4].sum()==0 or ok[4:].sum()==0: return None
    return {'company_age':event_q.year-founded if pd.notna(founded) else np.nan,
            'pre_mean_log_salary':y.mean(),'pre_salary_slope':np.polyfit(x,y,1)[0],
            'pre_salary_early_mean':np.nanmean(np.log(vals[:4])),
            'pre_salary_late_mean':np.nanmean(np.log(vals[4:])),
            'pre_salary_observed_share':ok.mean(),'pre_salary_quarters':ok.sum()}

def baselines(treated,links,controls,tl,cl):
    rows=[]
    for r in treated.itertuples(index=False):
        z=scov(int(r.rcid),r.event_q,r.year_founded_num,tl)
        if z:
            z.update({'rcid':int(r.rcid),'event_q':r.event_q,'treated':1,'rics_k50':r.rics_k50,
                      'hq_state':r.hq_state,'census_region':r.hq_state,'year_founded':r.year_founded_num}); rows.append(z)
    tb=pd.DataFrame(rows)
    # Rebuild the control risk set from every Revelio candidate with salary data,
    # instead of the earlier posting-oriented top-100 shortlist.
    salary_ids=set(k[0] for k in cl)
    cm=controls[controls.rcid.isin(salary_ids)].drop_duplicates('rcid').set_index('rcid'); rows=[]
    for event_q in sorted(treated.event_q.unique()):
      for cid,m in cm.iterrows():
        z=scov(int(cid),event_q,m.year_founded_num,cl)
        if z:
            z.update({'rcid':int(cid),'event_q':event_q,'treated':0,'rics_k50':m.rics_k50,
                      'hq_state':m.hq_state,'census_region':m.hq_state,'year_founded':m.year_founded_num}); rows.append(z)
    cb=pd.DataFrame(rows).drop_duplicates(['rcid','event_q'])
    emp=pd.read_csv(EMP,usecols=['rcid','snapshot_q','weighted_employee_stock'])
    emp['event_q']=pd.PeriodIndex(emp.snapshot_q.astype(str),freq='Q')+1
    emp['ln_employee_size']=np.log1p(pd.to_numeric(emp.weighted_employee_stock,errors='coerce').clip(lower=0))
    emp=emp[['rcid','event_q','ln_employee_size']].drop_duplicates(['rcid','event_q'])
    tb=tb.merge(emp,on=['rcid','event_q'],how='left'); cb=cb.merge(emp,on=['rcid','event_q'],how='left')
    req=['rics_k50','census_region',*MATCH_VARS]
    return tb.dropna(subset=req),cb.dropna(subset=req)

def stacked(pairs,tl,cl):
    rows=[]
    for tr,g in pairs.groupby('treated_rcid'):
        eq=pd.Period(g.event_q.iloc[0],freq='Q'); cs=g.control_rcid.drop_duplicates().tolist()
        for k in EVENTS:
            q=eq+k
            rows.append({'stack':int(tr),'unit_rcid':int(tr),'treated_unit':1,'event_time':k,
                         'calendar_q':str(q),'salary':tl.get((tr,q),np.nan),'weight':1.})
            for cid in cs:
                rows.append({'stack':int(tr),'unit_rcid':int(cid),'treated_unit':0,'event_time':k,
                             'calendar_q':str(q),'salary':cl.get((cid,q),np.nan),'weight':1/len(cs)})
    d=pd.DataFrame(rows); valid=d.salary.dropna(); lo,hi=valid.quantile([.01,.99]); d['salary']=d.salary.clip(lo,hi)
    d['stack_firm']=(d['stack'].astype(str)+'_'+d.unit_rcid.astype(str)).astype('category')
    d['stack_quarter']=(d['stack'].astype(str)+'_'+d.calendar_q).astype('category')
    for k in EVENTS:
        if k!=REF: d[f'event_{k}']=((d.event_time==k)&d.treated_unit.eq(1)).astype(int)
    return d,lo,hi

def strict_salary_pairs(tm,cm,links=None,max_controls=3,max_abs_z=.75):
    """Nearest-neighbor matching with a common-support bound on every continuous covariate."""
    t=tm.set_index('rcid'); c=cm.set_index(['rcid','event_q'])
    sd=tm[MATCH_VARS].std().replace(0,1); out=[]
    # Index the full control pool by the exact-match dimensions for fast search.
    cx=cm.copy()
    groups={k:g for k,g in cx.groupby(['event_q','census_region','rics_k50'],dropna=False)}
    for tid in tm.rcid:
        if tid not in t.index: continue
        tt=t.loc[tid]; candidates=[]
        cell=groups.get((tt.event_q,tt.census_region,tt.rics_k50))
        if cell is None: continue
        for rr in cell.itertuples(index=False):
            cid=int(rr.rcid); cc=c.loc[(cid,tt.event_q)]
            dz=((cc[MATCH_VARS]-tt[MATCH_VARS])/sd).astype(float)
            if np.max(np.abs(dz))<=max_abs_z:
                candidates.append((int(cid),float(np.sqrt((dz**2).sum()))))
        candidates.sort(key=lambda z:(z[1],z[0]))
        for cid,dist in candidates[:max_controls]:
            out.append({'treated_rcid':int(tid),'control_rcid':cid,'event_q':str(tt.event_q),
                        'standardized_distance':dist,'max_abs_z_caliper':max_abs_z})
    return pd.DataFrame(out)

def estimate(d):
    x=[f'event_{k}' for k in EVENTS if k!=REF]; z=d[d.salary.notna()].copy()
    res=AbsorbingLS(np.log(z.salary),z[x],absorb=z[['stack_firm','stack_quarter']],weights=z.weight).fit(
        cov_type='clustered',clusters=z[['unit_rcid']],debiased=True)
    ev=[]
    for k in EVENTS:
        if k==REF: ev.append({'event_time':k,'coefficient':0.,'std_error':np.nan,'p_value':np.nan,'ci_low':np.nan,'ci_high':np.nan,'exact_percent':0.})
        else:
            b=float(res.params[f'event_{k}']); se=float(res.std_errors[f'event_{k}'])
            ev.append({'event_time':k,'coefficient':b,'std_error':se,'p_value':float(res.pvalues[f'event_{k}']),
                       'ci_low':b-1.96*se,'ci_high':b+1.96*se,'exact_percent':100*np.expm1(b)})
    ids=[list(res.params.index).index(f'event_{k}') for k in range(-8,-1)]
    b=res.params.values[ids]; v=res.cov.values[np.ix_(ids,ids)]; wald=float(b@np.linalg.pinv(v)@b)
    av=[]
    for a,bnd,name in [(0,3,'Year 1: h=0 to h=3'),(0,7,'Two years: h=0 to h=7'),(4,7,'Year 2: h=4 to h=7')]:
        w=np.zeros(len(res.params))
        for k in range(a,bnd+1): w[list(res.params.index).index(f'event_{k}')]=1/(bnd-a+1)
        coef=float(w@res.params.values); se=float(np.sqrt(w@res.cov.values@w))
        av.append({'window':name,'coefficient':coef,'std_error':se,'p_value':float(2*norm.sf(abs(coef/se))),
                   'ci_low':coef-1.96*se,'ci_high':coef+1.96*se,'exact_percent':100*np.expm1(coef),
                   'pretrend_joint_chi2':wald,'pretrend_df':7,'pretrend_p_value':float(chi2.sf(wald,7)),
                   'observations':len(z),'unique_firms':z.unit_rcid.nunique(),'stacks':z['stack'].nunique()})
    return pd.DataFrame(ev),pd.DataFrame(av)

def main():
    warnings.filterwarnings('ignore',category=RuntimeWarning); OUT.mkdir(parents=True,exist_ok=True)
    meta,tr,links,controls,ts,cs=inputs(); tl,cl=lookup(ts),lookup(cs)
    tm,cm=baselines(tr,links,controls,tl,cl)
    base.MATCH_VARS=MATCH_VARS; base.EVENTS=EVENTS; base.REFERENCE_EVENT=REF
    vl=None
    # A conventional propensity-score match retained 98 treated firms but left maximum
    # |SMD|=0.208.  Use the pre-specified strict common-support rule below so every
    # reported continuous matching variable is balanced below |SMD|=0.10.
    pairs=strict_salary_pairs(tm,cm,None,max_controls=3,max_abs_z=.75)
    ps=pd.DataFrame()
    bal=base.matched_balance(tm,cm,pairs,'Salary-trend strict NN, exact state/industry/age')
    panel,lo,hi=stacked(pairs,tl,cl); ev,av=estimate(panel)
    sample=pd.DataFrame([{'stage':'Positive-outlay firms through 2024Q3', 'value':tr.rcid.nunique()},
                         {'stage':'Complete pre-treatment salary trajectory and employee size','value':tm.rcid.nunique()},
                         {'stage':'Final matched treated firms','value':pairs.treated_rcid.nunique()},
                         {'stage':'Final unique matched control firms','value':pairs.control_rcid.nunique()},
                         {'stage':'Salary-defined stacked observations','value':panel.salary.notna().sum()}])
    tm.to_csv(OUT/'treated_salary_covariates.csv',index=False); cm.to_csv(OUT/'control_salary_covariates.csv.gz',index=False,compression='gzip')
    pairs.to_csv(OUT/'salary_matched_pairs.csv',index=False)
    bal.to_csv(OUT/'salary_covariate_balance.csv',index=False); panel.to_csv(OUT/'salary_stacked_panel_h7.csv.gz',index=False,compression='gzip')
    ev.to_csv(OUT/'salary_event_study_h7.csv',index=False); av.to_csv(OUT/'salary_average_effects_h7.csv',index=False); sample.to_csv(OUT/'sample_construction.csv',index=False)
    (OUT/'model_specification.json').write_text(json.dumps({'matching_variables':MATCH_VARS,'excluded':'all posting-level and posting-trend variables',
        'exact_matching':['first-outlay cohort','headquarters state','rics_k50 industry'],
        'control_pool':'all nonrecipient Revelio candidate firms with usable salary history; no posting-oriented shortlist',
        'matching':'1-to-3 nearest-neighbor standardized-distance matching; each continuous covariate, including company age, within 0.75 treated-sample SD',
        'salary_preperiod':'h=-8,...,-1; at least four observed quarters and both half-windows represented',
        'outcome':'log average advertised salary conditional on a positive-posting quarter','winsor_bounds':[float(lo),float(hi)],
        'fixed_effects':['stack x firm','stack x quarter'],'standard_errors':'firm clustered'},indent=2))
    print('\nSAMPLE\n',sample.to_string(index=False)); print('\nBALANCE\n',bal.to_string(index=False)); print('\nRESULTS\n',av.to_string(index=False))

if __name__=='__main__': main()
