"""Rebuild state-year IIJA data from raw award funding, statewide QCEW and ACS.

Never overwrite source files. Annual outlay uses fiscal endpoints, not period sums.
Identical flattened funding rows are NOT automatically deduplicated: the endpoint
omits Treasury-account IDs. An explicitly labelled deduplication sensitivity is saved.
"""
from pathlib import Path
import os
import argparse, json, re, urllib.request, urllib.parse, time, math
import pandas as pd
import numpy as np

ROOT=Path(os.environ.get('IIJA_RAW_DIR', Path(__file__).resolve().parents[2] / 'raw'))
RAW=ROOT/'Data/ira_bil_project/IIJA_private_inve/usaspending_iija_full'
OLD=ROOT/'Results/IIJA_Research_Archive_2026/02_employment_effects/02_analysis_package/QCEW_Outlay_Flow_Corrected_All_Updated_2026'
STATE_ROWS='''01 AL Alabama
02 AK Alaska
04 AZ Arizona
05 AR Arkansas
06 CA California
08 CO Colorado
09 CT Connecticut
10 DE Delaware
11 DC District of Columbia
12 FL Florida
13 GA Georgia
15 HI Hawaii
16 ID Idaho
17 IL Illinois
18 IN Indiana
19 IA Iowa
20 KS Kansas
21 KY Kentucky
22 LA Louisiana
23 ME Maine
24 MD Maryland
25 MA Massachusetts
26 MI Michigan
27 MN Minnesota
28 MS Mississippi
29 MO Missouri
30 MT Montana
31 NE Nebraska
32 NV Nevada
33 NH New Hampshire
34 NJ New Jersey
35 NM New Mexico
36 NY New York
37 NC North Carolina
38 ND North Dakota
39 OH Ohio
40 OK Oklahoma
41 OR Oregon
42 PA Pennsylvania
44 RI Rhode Island
45 SC South Carolina
46 SD South Dakota
47 TN Tennessee
48 TX Texas
49 UT Utah
50 VT Vermont
51 VA Virginia
53 WA Washington
54 WV West Virginia
55 WI Wisconsin
56 WY Wyoming
60 AS American Samoa
66 GU Guam
69 MP Northern Mariana Islands
72 PR Puerto Rico
78 VI Virgin Islands'''
STATES=pd.DataFrame([x.split(' ',2) for x in STATE_ROWS.splitlines()],columns=['state_fips','state_abbr','state'])
LOOKUP={k:r.state_fips for r in STATES.itertuples() for k in [r.state_fips,r.state_abbr,r.state.upper()]}
FIFTY=set(STATES.loc[~STATES.state_fips.isin(['11','60','66','69','72','78']),'state_fips'])
CONTROLS=['working_age_share','edu_ba_plus_share','mobility_same_county','mobility_diff_county_same_state','inc_median_household','poverty_rate','in_labor_force_share','unemployed_share','homeownership_rate','commute_work_from_home_share','race_white_share']
NAICS={'10':'Total employment','11':'Agriculture, forestry, fishing and hunting','21':'Mining, quarrying, oil and gas','22':'Utilities','23':'Construction','31-33':'Manufacturing','42':'Wholesale trade','44-45':'Retail trade','48-49':'Transportation and warehousing','51':'Information','52':'Finance and insurance','53':'Real estate, rental and leasing','54':'Professional, scientific and technical services','55':'Management of companies','56':'Administrative, support and waste services','61':'Educational services','62':'Health care and social assistance','71':'Arts, entertainment and recreation','72':'Accommodation and food services','81':'Other services','92':'Public administration','99':'Unclassified'}
GROUPS={'DIRECT':['23'],'INDIRECT':['31-33','48-49','54'],'INDUCED':['44-45','71','81']}

def save(d,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    d.to_csv(path,index=False,compression='gzip' if str(path).endswith('.gz') else None)

def statecode(v):
    if pd.isna(v): return None
    s=str(v).strip().upper()
    if re.fullmatch(r'\d+(\.0)?',s): s=str(int(float(s))).zfill(2)
    return LOOKUP.get(s)

def build_funding(out):
    geo=pd.read_csv(RAW/'iija_project_detail.csv',dtype=str,low_memory=False)
    supplement=ROOT/'Data/ira_bil_project/IIJA_private_inve/iija_award_recipient_detail_all.csv'
    extra=pd.read_csv(supplement,dtype=str,low_memory=False)
    extra=extra[~extra.generated_unique_award_id.isin(geo.generated_unique_award_id)]
    geo=pd.concat([geo,extra],ignore_index=True)
    assert not geo.generated_unique_award_id.duplicated().any(), 'Award detail is not one-to-one'
    geo['place_state_fips']=geo.place_state.map(statecode).fillna(geo.place_state_name.map(statecode))
    geo['recipient_state_fips']=geo.recipient_state.map(statecode).fillna(geo.recipient_state_name.map(statecode))
    # Explicit state takes precedence. County prefix is only a supplementary lookup.
    for side in ['place','recipient']:
        county=geo[side+'_county_fips'].str.extract(r'^(\d+)')[0].str.zfill(5)
        geo[side+'_state_fips']=geo[side+'_state_fips'].fillna(county.str[:2].map(statecode))
    geo['state_fips']=geo.place_state_fips.fillna(geo.recipient_state_fips)
    geo['geography_source']=np.select([geo.place_state_fips.notna(),geo.recipient_state_fips.notna()],['place_state','recipient_state_fallback'],default='unresolved')
    # Latest official summaries supplement geography only, never monetary values.
    official=[]
    for p in (out/'raw_inputs').glob('*.csv'):
        header=pd.read_csv(p,nrows=0).columns
        key=next((x for x in ['contract_award_unique_key','assistance_award_unique_key'] if x in header),None)
        if not key:continue
        cols=[x for x in [key,'primary_place_of_performance_state_code','recipient_state_code'] if x in header]
        a=pd.read_csv(p,usecols=cols,dtype=str)
        a['generated_unique_award_id']=a[key]
        a['official_state']=a.get('primary_place_of_performance_state_code',pd.Series(index=a.index,dtype=str)).map(statecode).fillna(a.get('recipient_state_code',pd.Series(index=a.index,dtype=str)).map(statecode))
        official.append(a[['generated_unique_award_id','official_state']])
    if official:
        a=pd.concat(official).dropna(subset=['official_state']).drop_duplicates('generated_unique_award_id')
        geo=geo.merge(a,on='generated_unique_award_id',how='outer',validate='one_to_one')
        fill=geo.state_fips.isna() & geo.official_state.notna()
        geo.loc[fill,'state_fips']=geo.loc[fill,'official_state']
        geo.loc[fill,'geography_source']='official_summary_geography_20261007'
    geo['county_missing']=geo.place_county_fips.isna() & geo.recipient_county_fips.isna()
    save(geo[['generated_unique_award_id','state_fips','geography_source','county_missing','place_state_fips','recipient_state_fips']],out/'audit/award_state_crosswalk.csv.gz')
    parts=[]; nraw=0
    for c in pd.read_csv(RAW/'iija_project_funding_raw.csv',chunksize=250000,low_memory=False):
        nraw+=len(c)
        c=c[c.funding_agency_name.eq('Department of Transportation') & c.disaster_emergency_fund_code.astype(str).isin(['1','Z'])].copy()
        parts.append(c)
    raw=pd.concat(parts,ignore_index=True)
    duplicated=raw.duplicated()
    save(raw.loc[raw.duplicated(keep=False)],out/'audit/identical_flattened_rows.csv.gz')
    raw['is_duplicate_flat_row']=duplicated
    d=raw.merge(geo[['generated_unique_award_id','state_fips','geography_source','county_missing']],on='generated_unique_award_id',how='left',validate='many_to_one')
    d['state_fips']=d.state_fips.fillna('UNRESOLVED')
    d['geography_source']=d.geography_source.fillna('missing_award_detail')
    for c in ['reporting_fiscal_year','reporting_fiscal_month','gross_outlay_amount','transaction_obligated_amount']:
        d[c]=pd.to_numeric(d[c],errors='coerce')
    bad=d.reporting_fiscal_year.isna()|~d.reporting_fiscal_month.between(1,12)
    save(d[bad],out/'audit/invalid_reporting_periods.csv.gz')
    d=d[~bad].copy()
    d['reporting_fiscal_year']=d.reporting_fiscal_year.astype(int)
    d['reporting_fiscal_month']=d.reporting_fiscal_month.astype(int)
    # Use state-period snapshots directly. No award or account history is filled forward.
    snapshots=d.groupby(['state_fips','reporting_fiscal_year','reporting_fiscal_month'],as_index=False).agg(
        cumulative_outlay=('gross_outlay_amount',lambda s:s.sum(min_count=1)),
        rows=('gross_outlay_amount','size'),awards=('generated_unique_award_id','nunique'))
    save(snapshots,out/'data/state_fiscal_period_snapshots.csv')
    # Explicit annual endpoint identity, valid for fiscal-year cumulative gross outlay.
    endpoint=snapshots.set_index(['state_fips','reporting_fiscal_year','reporting_fiscal_month'])
    dedup=d[~d.is_duplicate_flat_row].groupby(['state_fips','reporting_fiscal_year','reporting_fiscal_month']).gross_outlay_amount.sum(min_count=1)
    states=sorted(set(d.state_fips)|set(STATES.state_fips)); annual=[]
    for st in states:
        for year in range(2022,2026):
            keys=[(st,year,12),(st,year,3),(st,year+1,3)]
            vals=[endpoint.cumulative_outlay.get(k,np.nan) for k in keys]
            # An absent zero-activity state endpoint is not blindly imputed.
            dd=[dedup.get(k,np.nan) for k in keys]
            # In this saved IIJA extract, every observed FY2022 Dec CPE is zero.
            # Missing state cells at this pre-outlay baseline therefore represent
            # no reported IIJA outlay, not interpolated later expenditure.
            baseline=snapshots[(snapshots.reporting_fiscal_year==2022)&(snapshots.reporting_fiscal_month==3)].cumulative_outlay
            if year==2022 and len(baseline)>0 and baseline.fillna(0).eq(0).all():
                if pd.isna(vals[1]):vals[1]=0.
                if pd.isna(dd[1]):dd[1]=0.
            annual.append(dict(state_fips=st,year=year,baseline_no_reported_outlay_assumed_zero=year==2022,september_fy_balance=vals[0],previous_december_balance=vals[1],current_december_balance=vals[2],outlay_funding_annual_million=(vals[0]-vals[1]+vals[2])/1e6,
                outlay_exact_row_dedup_sensitivity_million=(dd[0]-dd[1]+dd[2])/1e6,endpoint_complete=all(pd.notna(v) for v in vals)))
    annual=pd.DataFrame(annual).merge(STATES,on='state_fips',how='left',validate='many_to_one')
    # Obligation is a period transaction measure and can be summed across periods.
    d['year']=d.reporting_fiscal_year-(d.reporting_fiscal_month.le(3)).astype(int)
    oblig=d[d.year.between(2022,2025)].groupby(['state_fips','year'],as_index=False).transaction_obligated_amount.sum(min_count=1).rename(columns={'transaction_obligated_amount':'obligation_annual_dollars'})
    annual=annual.merge(oblig,on=['state_fips','year'],how='left',validate='one_to_one')
    save(annual,out/'data/state_year_funding.csv')
    scope=d.groupby(['reporting_fiscal_year','reporting_fiscal_month','geography_source','county_missing'],dropna=False,as_index=False).gross_outlay_amount.sum(min_count=1)
    save(scope,out/'audit/geography_coverage_by_period.csv')
    # Fiscal endpoint totals reconcile to the raw observations, not to constructed flows.
    rec=d[d.reporting_fiscal_month.eq(12)].groupby('reporting_fiscal_year').gross_outlay_amount.sum(min_count=1).rename('raw_fy_end_dollars').reset_index()
    allocated=snapshots[snapshots.reporting_fiscal_month.eq(12)].groupby('reporting_fiscal_year').cumulative_outlay.sum().rename('all_geography_snapshots_dollars')
    rec=rec.merge(allocated,on='reporting_fiscal_year');rec['difference']=rec.raw_fy_end_dollars-rec.all_geography_snapshots_dollars
    assert rec.difference.abs().max()<.01
    save(rec,out/'audit/fiscal_endpoint_reconciliation.csv')
    status=pd.read_csv(RAW/'iija_usaspending_award_funding_status.csv',dtype={'generated_unique_award_id':str})
    status_last=status.drop_duplicates('generated_unique_award_id',keep='last')
    observed=d.groupby('generated_unique_award_id').size().rename('dot_iija_observed_rows')
    coverage=geo[['generated_unique_award_id','funding_toptier_agency','state_fips']].merge(status_last,on='generated_unique_award_id',how='left',validate='one_to_one').merge(observed,on='generated_unique_award_id',how='left')
    save(coverage[coverage.funding_toptier_agency.eq('Department of Transportation')],out/'audit/dot_award_crawl_coverage.csv.gz')
    info={'raw_rows':nraw,'dot_iija_rows':len(raw),'identical_flattened_extra_rows':int(duplicated.sum()),'duplicate_policy':'Retain: distinct Treasury accounts can collapse to identical exported rows. Exact-row removal is sensitivity only. No full TAS or submission IDs were saved.',
          'all_monthly_submissions':bool(raw.is_quarterly_submission.eq(False).all()),'invalid_period_rows':int(bad.sum()),'geography_missing_rows':int(d.state_fips.eq('UNRESOLVED').sum()),
          'dot_awards_in_detail':int(coverage.funding_toptier_agency.eq('Department of Transportation').sum()),'dot_awards_status':coverage.loc[coverage.funding_toptier_agency.eq('Department of Transportation'),'status'].fillna('no_status').value_counts().to_dict(),
          'method':'Annual CY t = CPE(FY t, month 12) - CPE(FY t, month 3) + CPE(FY t+1, month 3). No interpolation of intermediate months.',
          'known_limitation':'Input is the saved award crawl, not a certified complete agency spending universe. Unresolved geography remains explicit; no national/local distribution is inferred.'}
    (out/'audit/funding_audit.json').write_text(json.dumps(info,indent=2))
    print('FUNDING AUDIT',info,flush=True)
    return annual

def build_employment(out):
    allrows=[]; source=[]
    for year in range(2022,2026):
        directory=ROOT/f'Data/CPS/{year}.q1-q4.by_area'
        for st in sorted(FIFTY|{'11'}):
            matches=list(directory.glob(f'{year}.q1-q4 {st}000 *.csv'))
            if len(matches)!=1: raise ValueError(f'Missing/ambiguous statewide QCEW {year} {st}: {matches}')
            p=matches[0]; source.append({'year':year,'state_fips':st,'path':str(p)})
            d=pd.read_csv(p,dtype={'area_fips':str,'industry_code':str},low_memory=False)
            d=d[d.qtr.eq(4)].copy()
            total=d[d.own_code.eq(0)&d.agglvl_code.eq(50)&d.industry_code.eq('10')].copy()
            assert len(total)==1
            allrows.append(dict(state_fips=st,year=year,industry_code='10',employment=float(total.month3_emplvl.iloc[0]),private_employment=float(d.loc[d.own_code.eq(5)&d.industry_code.eq('10')&d.agglvl_code.eq(51),'month3_emplvl'].iloc[0]),suppressed_ownership_cells=0,employment_definition='Official statewide total, December'))
            sector=d[d.own_code.isin([1,2,3,5])&d.agglvl_code.eq(54)&d.industry_code.isin(NAICS)].copy()
            sector['suppressed']=sector.disclosure_code.fillna('').ne('')
            for code in NAICS:
                if code=='10':continue
                g=sector[sector.industry_code.eq(code)]
                if g.empty: continue
                v=g.loc[~g.suppressed,'month3_emplvl']
                priv=g[g.own_code.eq(5)&~g.suppressed]
                allrows.append(dict(state_fips=st,year=year,industry_code=code,employment=float(v.sum(min_count=1)),private_employment=float(priv.month3_emplvl.iloc[0]) if len(priv)==1 else np.nan,suppressed_ownership_cells=int(g.suppressed.sum()),employment_definition='Sum of disclosed statewide ownership components; suppressed components not observed'))
    emp=pd.DataFrame(allrows).merge(STATES,on='state_fips',how='left',validate='many_to_one')
    emp['industry_title']=emp.industry_code.map(NAICS)
    assert not emp.duplicated(['state_fips','year','industry_code']).any()
    save(emp,out/'data/state_year_qcew_december.csv')
    save(pd.DataFrame(source),out/'audit/qcew_source_files.csv')
    save(emp[emp.suppressed_ownership_cells.gt(0)],out/'audit/qcew_suppression_flags.csv')
    return emp

def download_acs(out):
    # Preserve the existing eleven county-derived ACS measures. The official
    # state API now requires a key, so use the user's saved original ACS extract,
    # with fixed 2022 population weights, not unlabelled fabricated state medians.
    source=ROOT/'Data/Socio/socio_sel.csv'
    s=pd.read_csv(source,dtype={'state_fips':str,'county_fips':str},low_memory=False)
    s['state_fips']=s.state_fips.str.zfill(2);s['county_fips']=s.county_fips.str.zfill(5)
    assert not s.duplicated(['county_fips','year']).any()
    baseline=s[s.year.eq(2022)][['county_fips','pop_total']].rename(columns={'pop_total':'baseline_population_2022'})
    s=s[s.year.between(2022,2024)&s.state_fips.isin(FIFTY|{'11'})].merge(baseline,on='county_fips',how='left',validate='many_to_one')
    for c in CONTROLS:s[c]=pd.to_numeric(s[c],errors='coerce').mask(lambda x:x<0)
    rows=[]
    for (st,year),g in s.groupby(['state_fips','year']):
        row={'state_fips':st,'year':year,'acs_source_year':year}
        for c in CONTROLS:
            ok=g[c].notna()&g.baseline_population_2022.notna()&g.baseline_population_2022.gt(0)
            row[c]=np.average(g.loc[ok,c],weights=g.loc[ok,'baseline_population_2022']) if ok.any() else np.nan
        rows.append(row)
    acs=pd.DataFrame(rows);carry=acs[acs.year.eq(2024)].copy();carry['year']=2025
    acs=pd.concat([acs,carry],ignore_index=True)
    assert len(acs)==204 and acs[CONTROLS].notna().all().all()
    save(acs,out/'data/state_year_acs_controls.csv')
    save(s,out/'raw_inputs/acs_county_source_and_baseline_weights.csv.gz')
    (out/'audit/acs_method.json').write_text(json.dumps({'source':str(source),'aggregation':'fixed 2022 county population-weighted means of the existing 11 county-derived measures','carry_forward':'2025 uses 2024 ACS5','median_income_warning':'weighted average of county household medians, NOT the statewide household median','mobility_warning':'weighted average of county counts, preserving original variable definition; NOT statewide total movers','reason':'Official Census state API returned Missing Key; no Census API key configured. No county controls imputed to manufacture states.'},indent=2))
    return acs

def download_acs_direct_state_with_key(out):
    age=[f'B01001_{i:03d}E' for i in list(range(7,20))+list(range(31,44))]
    other=['B01001_001E','B15003_001E','B15003_022E','B15003_023E','B15003_024E','B15003_025E','B07001_033E','B07001_049E','B19013_001E','B17001_001E','B17001_002E','B23025_001E','B23025_002E','B23025_005E','B25003_001E','B25003_002E','B08006_001E','B08006_017E','B02001_001E','B02001_002E']
    vars=age+other; rows=[]; urls=[]
    for year in [2022,2023,2024]:
        p=out/f'raw_inputs/acs5_state_{year}.json'
        url=f'https://api.census.gov/data/{year}/acs/acs5?'+urllib.parse.urlencode({'get':','.join(['NAME',*vars]),'for':'state:*'})
        urls.append(url)
        if p.exists(): data=json.loads(p.read_text())
        else:
            last=None
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url,timeout=45) as r:data=json.load(r)
                    break
                except Exception as ex:last=ex;time.sleep(1)
            else:raise RuntimeError(f'ACS retrieval failed {url}: {last}')
            p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data))
        d=pd.DataFrame(data[1:],columns=data[0]);d['year']=year;d['acs_source_year']=year
        d=d.rename(columns={'state':'state_fips'});d=d[d.state_fips.isin(FIFTY|{'11'})].copy()
        for v in vars:d[v]=pd.to_numeric(d[v],errors='coerce').mask(lambda s:s<0)
        d['working_age_share']=d[age].sum(axis=1,min_count=len(age))/d.B01001_001E
        d['edu_ba_plus_share']=d[['B15003_022E','B15003_023E','B15003_024E','B15003_025E']].sum(axis=1,min_count=4)/d.B15003_001E
        for name,v in [('mobility_same_county','B07001_033E'),('mobility_diff_county_same_state','B07001_049E'),('inc_median_household','B19013_001E')]: d[name]=d[v]
        for name,num,den in [('poverty_rate','B17001_002E','B17001_001E'),('in_labor_force_share','B23025_002E','B23025_001E'),('unemployed_share','B23025_005E','B23025_001E'),('homeownership_rate','B25003_002E','B25003_001E'),('commute_work_from_home_share','B08006_017E','B08006_001E'),('race_white_share','B02001_002E','B02001_001E')]:d[name]=d[num]/d[den].replace(0,np.nan)
        rows.append(d[['state_fips','year','acs_source_year',*CONTROLS]])
    acs=pd.concat(rows,ignore_index=True)
    carry=acs[acs.year.eq(2024)].copy();carry['year']=2025
    acs=pd.concat([acs,carry],ignore_index=True)
    assert len(acs)==204 and acs[CONTROLS].notna().all().all()
    save(acs,out/'data/state_year_acs_controls.csv')
    (out/'audit/acs_urls.json').write_text(json.dumps(urls,indent=2))
    return acs

def build_iv(out):
    p=ROOT/'Reference/IIJA Apportionment/Est_FY_2022-2026_Apportionments_Infrastructure_0.xlsx'
    a=pd.read_excel(p,sheet_name='Sheet1').rename(columns={'State':'state'})
    a['state']=a.state.replace({'Dist. of Col.':'District of Columbia'})
    a['state_fips']=a.state.str.strip().str.upper().map(LOOKUP)
    a=a[a.state_fips.isin(FIFTY|{'11'})]
    d=a.melt(id_vars=['state_fips'],value_vars=[f'FY {y}' for y in range(2022,2026)],var_name='fy',value_name='formula_dollars')
    d['year']=d.fy.str[-4:].astype(int);d['state_highway_formula_apportionment_million']=pd.to_numeric(d.formula_dollars)/1e6
    assert len(d)==204 and not d.duplicated(['state_fips','year']).any()
    save(d,out/'data/state_year_formula_iv.csv')
    return d[['state_fips','year','state_highway_formula_apportionment_million']]

def run_models(panel,out,scopes=None):
    # Bundled runtime lacks linearmodels: transparent numpy 2SLS + unadjusted
    # state-cluster sandwich, independently verified against linearmodels afterwards.
    results=[]
    def fit(frame,code,scope,measure='employment'):
        allowed=FIFTY-{'02','15'} if scope=='48_contiguous_states' else FIFTY if scope=='50_states' else FIFTY|{'11'}
        q=frame[frame.state_fips.isin(allowed)].copy()
        cols=[measure,'outlay_funding_annual_million','state_highway_formula_apportionment_million',*CONTROLS]
        q=q.dropna(subset=cols).sort_values(['state_fips','year'])
        a=q[cols].to_numpy(float)
        fe=pd.concat([pd.get_dummies(q.state_fips,dtype=float),pd.get_dummies(q.year,dtype=float)],axis=1).to_numpy()
        a=a-fe@np.linalg.lstsq(fe,a,rcond=None)[0]
        controls=a[:,3:];sc=controls.std(axis=0);controls=controls/sc
        y,x,z=a[:,0],a[:,1],a[:,2]
        X=np.column_stack([controls,x]);W=np.column_stack([controls,z]);Xhat=W@np.linalg.lstsq(W,X,rcond=None)[0]
        bread=np.linalg.inv(Xhat.T@X)
        beta=bread@Xhat.T@y;err=y-X@beta
        scores=np.array([Xhat[q.state_fips.to_numpy()==st].T@err[q.state_fips.to_numpy()==st] for st in q.state_fips.unique()])
        cov=bread@(scores.T@scores)@bread.T
        b=float(beta[-1]);se=float(np.sqrt(cov[-1,-1]));pv=math.erfc(abs(b/se)/math.sqrt(2))
        # Full first stage after FE and controls; robust t-squared Wald diagnostic.
        fs=np.linalg.lstsq(W,x,rcond=None)[0];e=x-W@fs;fw=np.linalg.inv(W.T@W)
        ss=np.array([W[q.state_fips.to_numpy()==st].T@e[q.state_fips.to_numpy()==st] for st in q.state_fips.unique()])
        fc=fw@(ss.T@ss)@fw
        fse=np.sqrt(fc[-1,-1]);xr=x-controls@np.linalg.lstsq(controls,x,rcond=None)[0];zr=z-controls@np.linalg.lstsq(controls,z,rcond=None)[0]
        partial=(xr@zr)**2/((xr@xr)*(zr@zr))
        results.append(dict(scope=scope,industry_code=code,employment_measure=measure,coefficient=b,std_error=se,pvalue=pv,ci_low=b-1.95996398454*se,ci_high=b+1.95996398454*se,nobs=len(q),n_states=q.state_fips.nunique(),first_stage_coefficient=fs[-1],first_stage_cluster_wald_t2=float((fs[-1]/fse)**2),first_stage_partial_r2=partial,fe='State and calendar year',se_type='State-clustered, unadjusted',controls='11 county-derived ACS controls, fixed 2022 population-weighted state means; 2025 carries 2024',significance='***' if pv<.01 else '**' if pv<.05 else '*' if pv<.1 else ''))
    scopes=scopes or ['50_states','50_states_plus_DC']
    for scope in scopes:
        for code,g in panel.groupby('industry_code'):fit(g,code,scope)
        for code,codes in GROUPS.items():
            g=panel[panel.industry_code.isin(codes)]
            emp=g.groupby(['state_fips','year'],as_index=False).agg(employment=('employment',lambda s:s.sum(min_count=len(codes))))
            ex=panel.drop_duplicates(['state_fips','year']).drop(columns=['employment','industry_code','industry_title','private_employment','suppressed_ownership_cells','employment_definition'])
            fit(emp.merge(ex,on=['state_fips','year'],validate='one_to_one'),code,scope)
    res=pd.DataFrame(results);save(res,out/'results/state_year_2sls_results.csv')
    selected=res[(res.scope==scopes[0])&res.industry_code.isin(['23','31-33','48-49','54','44-45','71','81','DIRECT','INDIRECT','INDUCED'])]
    save(selected,out/'results/selected_sectors_and_groups.csv')
    print(selected[['industry_code','coefficient','std_error','pvalue','nobs','n_states','first_stage_cluster_wald_t2']].to_string(index=False),flush=True)

def main():
    here=Path(__file__).resolve().parent
    default=here.parent if here.name=='code' else here/'IIJA_State_Raw_Rebuild_20261007'
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=default);args=parser.parse_args();out=args.output
    for name in ['data','audit','results','raw_inputs']: (out/name).mkdir(parents=True,exist_ok=True)
    fund=build_funding(out);emp=build_employment(out);acs=download_acs(out);iv=build_iv(out)
    panel=emp.merge(fund[['state_fips','year','outlay_funding_annual_million','outlay_exact_row_dedup_sensitivity_million','endpoint_complete']],on=['state_fips','year'],how='left',validate='many_to_one').merge(acs,on=['state_fips','year'],how='left',validate='many_to_one').merge(iv,on=['state_fips','year'],how='left',validate='many_to_one')
    missing=panel[panel[['outlay_funding_annual_million',*CONTROLS,'state_highway_formula_apportionment_million']].isna().any(axis=1)]
    save(missing,out/'audit/missing_model_inputs.csv')
    assert missing.empty, 'Stop: missing state model inputs'
    save(panel,out/'data/state_year_model_data.csv.gz')
    old=pd.read_csv(OLD/'01_total_and_industries/state_year_all_naics2_model_data_corrected_outlay.csv.gz',dtype={'state_fips':str,'industry_code':str})
    old['fips_normalized']=old.state_fips.str.zfill(2)
    audit=old[old.industry_code.eq('23')].groupby(['fips_normalized','state'],as_index=False).agg(old_fips=('state_fips','first'),old_observations=('year','size'),missing_funding=('outlay_funding_annual_million',lambda s:int(s.isna().sum())),missing_control=('working_age_share',lambda s:int(s.isna().sum())))
    audit['reason']=np.where(audit.old_fips.str.len().eq(1),'One-digit FIPS failed join against two-digit FIPS','Previously retained')
    save(audit,out/'audit/why_old_model_had_42_states.csv')
    national=fund[fund.state_fips.isin(FIFTY)].groupby('year',as_index=False).agg(outlay_million=('outlay_funding_annual_million','sum'),dedup_sensitivity_million=('outlay_exact_row_dedup_sensitivity_million','sum'),states=('state_fips','nunique'))
    save(national,out/'audit/annual_50_state_funding_totals.csv')
    run_models(panel,out)
    paths={'funding_raw':str(RAW/'iija_project_funding_raw.csv'),'award_detail':str(RAW/'iija_project_detail.csv'),'qcew_state_files':str(ROOT/'Data/CPS'),'formula_iv_workbook':str(ROOT/'Reference/IIJA Apportionment/Est_FY_2022-2026_Apportionments_Infrastructure_0.xlsx'),'acs':str(ROOT/'Data/Socio/socio_sel.csv'),'acs_aggregation':'Fixed 2022 county population weights; weighted county medians are not official state medians. 2025 carries 2024.','old_results_comparator':str(OLD)}
    (out/'audit/source_paths.json').write_text(json.dumps(paths,indent=2))
    print('50-STATE FUNDING',national.to_string(index=False),flush=True)

if __name__=='__main__':main()
