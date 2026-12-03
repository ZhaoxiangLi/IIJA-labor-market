import os
from pathlib import Path
import pandas as pd, numpy as np, os
H=str(Path(os.environ.get('IIJA_RAW_DIR', Path(__file__).resolve().parents[2] / 'raw')) / 'j2j_raw')+'/'; R=str(Path(os.environ.get('IIJA_RAW_DIR', Path(__file__).resolve().parents[2] / 'raw')))+'/'
r=pd.concat([pd.read_csv(H+f'ss_agg_{y}.csv',dtype={'msa':str,'race':str}) for y in [2022,2023,2024,2025]])
k=['msa','year','quarter','race']
def comp(mask,name):
    g=r[mask].groupby(k).agg(v=('J2J',lambda s:s.sum(min_count=1)),sup=('suppressed','sum'))
    return g.v.rename(name), g.sup.rename(name+'_suppressed_cells')
spec={
 'entry_other_industries_all':(r.dir.eq('in')&~r.other23),
 'exit_other_industries_all':(r.dir.eq('out')&~r.other23),
 'switch_within_construction_same_msa':(r.dir.eq('in')&r.other23&r.rel.eq('same')),
 'switch_in_from_outside_msa_all':(r.dir.eq('in')&r.other23&r.rel.ne('same')),
 'switch_out_to_outside_msa_all':(r.dir.eq('out')&r.other23&r.rel.ne('same')),
 'entry_other_industries_cross_msa':(r.dir.eq('in')&~r.other23&r.rel.eq('other_msa')),
 'exit_other_industries_cross_msa':(r.dir.eq('out')&~r.other23&r.rel.eq('other_msa')),
 'switch_in_cross_msa':(r.dir.eq('in')&r.other23&r.rel.eq('other_msa')),
 'switch_out_cross_msa':(r.dir.eq('out')&r.other23&r.rel.eq('other_msa')),
 'inflow_all_from_SxS':r.dir.eq('in'),'outflow_all_from_SxS':r.dir.eq('out'),
 'inflow_cross_from_SxS':r.dir.eq('in')&r.rel.eq('other_msa'),'outflow_cross_from_SxS':r.dir.eq('out')&r.rel.eq('other_msa')}
cols=[]
for n,mk in spec.items():
    v,s=comp(mk,n); cols+= [v,s]
out=pd.concat(cols,axis=1).reset_index().rename(columns={'msa':'cbsa_code'})
out['net_entry_all']=out.entry_other_industries_all-out.exit_other_industries_all
out['net_entry_cross_msa']=out.entry_other_industries_cross_msa-out.exit_other_industries_cross_msa
out['net_switch_all']=out.switch_in_from_outside_msa_all-out.switch_out_to_outside_msa_all
out['net_switch_cross_msa']=out.switch_in_cross_msa-out.switch_out_cross_msa
out['period']=out.year.astype(str)+'Q'+out.quarter.astype(str)
p=pd.read_csv(R+'Results/J2J_QuarterFE_Only_Through2025Q3_20261022/data/model_panel.csv.gz',dtype={'cbsa_code':str,'primary_state':str})
base=p[p.scope=='all'][['cbsa_code','year','quarter','period','race','msa_name','primary_state','outlay_million','iv_million','baseline_employment_2021Q3','inflow','outflow','netflow']].rename(columns={'inflow':'inflow_all_published','outflow':'outflow_all_published','netflow':'netflow_all_published'})
cm=p[p.scope=='cross_msa'][['cbsa_code','period','race','inflow','outflow']].rename(columns={'inflow':'inflow_cross_published','outflow':'outflow_cross_published'})
m=base.merge(cm,how='left').merge(out.drop(columns=['year','quarter']),on=['cbsa_code','period','race'],how='left')
m.to_csv(H+'j2j_three_component_model_panel.csv.gz',index=False,compression='gzip')
a=m[m.race=='A0']
for x,y in [('inflow_all_from_SxS','inflow_all_published'),('outflow_all_from_SxS','outflow_all_published'),('inflow_cross_from_SxS','inflow_cross_published'),('outflow_cross_from_SxS','outflow_cross_published')]:
    ok=a[x].notna()&a[y].notna(); print(f'{x:24s} SxS/published total {a.loc[ok,x].sum()/a.loc[ok,y].sum():.4f}  cells {ok.sum()}  cell-level median ratio {(a.loc[ok,x]/a.loc[ok,y]).median():.3f}')
s=a.dropna(subset=['inflow_all_from_SxS','entry_other_industries_all','switch_within_construction_same_msa','switch_in_from_outside_msa_all'])
T=s.inflow_all_from_SxS.sum()
print('A0 inflow composition: entry from other industries %.3f | same-MSA construction switch %.3f | construction switch from outside MSA %.3f'%(s.entry_other_industries_all.sum()/T,s.switch_within_construction_same_msa.sum()/T,s.switch_in_from_outside_msa_all.sum()/T))
print(m.shape)
