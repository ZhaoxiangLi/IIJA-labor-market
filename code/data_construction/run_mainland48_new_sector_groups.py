"""User-specified groups, unchanged existing 48-state annual 2SLS specification."""
from pathlib import Path
import os
import shutil,json
import pandas as pd
import rebuild_iija_state_raw_20261007 as model
HERE=Path(__file__).resolve().parent
OUT=HERE.parent if HERE.name=='code' else HERE/'IIJA_State_Mainland48_NewGroups_20261007'
SOURCE=OUT.parent/'IIJA_State_Mainland48_20261007/data/state_year_model_data.csv.gz'
GROUPS={'DIRECT':['23'],'INDIRECT':['22','42','48-49'],'INDUCED':['44-45','71','72','81']}
SELECTED=[c for group in GROUPS.values() for c in group]
for name in ['data','results','audit','code','figures']:(OUT/name).mkdir(parents=True,exist_ok=True)
panel=pd.read_csv(SOURCE,dtype={'state_fips':str,'industry_code':str})
assert panel.state_fips.nunique()==48 and not panel.state_fips.isin(['02','15','11']).any()
model.GROUPS=GROUPS
model.run_models(panel,OUT,scopes=['48_contiguous_states'])
r=pd.read_csv(OUT/'results/state_year_2sls_results.csv',dtype={'industry_code':str})
r[r.industry_code.isin(SELECTED+list(GROUPS))].to_csv(OUT/'results/selected_sectors_and_groups.csv',index=False)
panel.to_csv(OUT/'data/state_year_model_data.csv.gz',index=False,compression='gzip')
base=panel.drop_duplicates(['state_fips','year']).drop(columns=['employment','industry_code','industry_title','private_employment','suppressed_ownership_cells','employment_definition'])
rows=[]
for name,codes in GROUPS.items():
 s=panel[panel.industry_code.isin(codes)].groupby(['state_fips','year'],as_index=False).agg(employment=('employment',lambda x:x.sum(min_count=len(codes))),observed_industries=('employment','count'),suppressed_ownership_cells=('suppressed_ownership_cells','sum'))
 s['industry_code']=name;s['constituent_naics']=';'.join(codes)
 rows.append(s.merge(base,on=['state_fips','year'],validate='one_to_one'))
pd.concat(rows).to_csv(OUT/'data/group_state_year_model_data.csv',index=False)
pd.DataFrame([{'group':k,'naics':';'.join(v)} for k,v in GROUPS.items()]).to_csv(OUT/'audit/sector_classification.csv',index=False)
(OUT/'audit/model_specification.json').write_text(json.dumps({'source_panel':str(SOURCE),'years':[2022,2023,2024,2025],'scope':'48 contiguous states, excluding AK, HI and DC','groups':GROUPS,'outcome':'December QCEW employment; groups sum constituent employment before estimation','endogenous':'annual nominal outlay in USD millions','iv':'unchanged FHWA FY formula apportionment amount','fe':['state','calendar year'],'controls':model.CONTROLS,'se':'state-clustered, unadjusted','funding_status':'Provisional; geography coverage unresolved. No new funding corrections made in this run.'},indent=2))
for name in ['run_mainland48_new_sector_groups.py','rebuild_iija_state_raw_20261007.py']:
 if (HERE/name).resolve()!=(OUT/'code'/name).resolve():shutil.copy2(HERE/name,OUT/'code'/name)
print(r[r.industry_code.isin(SELECTED+list(GROUPS))][['industry_code','coefficient','std_error','pvalue','nobs','n_states']].to_string(index=False))
