import os; os.environ['FIGFONT']='1.0'
import sys,os; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); sys.path.insert(0,str(Path(__file__).resolve().parent)); from paths import *
from style import *; from dbf import read_dbf
import pandas as pd, numpy as np
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib.collections import PatchCollection
import matplotlib.colors as mcolors
OUT=str(FIG); SD={}
S=str(GEO)+'/'
st=pd.read_csv(TAB/'state_cumulative.csv',dtype={'state_fips':str})
st['k_per_worker']=st.outlay_per_construction_worker_usd/1e3
ann=pd.read_csv(STATE/'annual_mainland48_totals.csv')
fs=pd.read_csv(TAB/'first_stage_partial_residuals.csv'); fs['resid_formula']/=1e3; fs['resid_outlay']/=1e3
import spikes
stt={k:v for k,v in spikes.load_states(S,read_shp).items() if k in set(st.state_fips)}
bins=[0,15,20,25,30,40,60]; cmap=mcolors.ListedColormap(['#eef1f7','#d3dbeb','#b1bfdb','#8798c3','#5d73a8','#3C5488']); norm=mcolors.BoundaryNorm(bins,cmap.N)
fill={r.state_fips:cmap(norm(r.k_per_worker)) for r in st.itertuples()}
mm=pd.read_csv(STATE/'state_year_model_data_48.csv.gz',dtype={'state_fips':str,'industry_code':str})
cc=mm[mm.industry_code=='23']; emp={(r.state_fips,r.year):r.employment for r in cc.itertuples()}
src3d=pd.read_csv(STATE/'state_funding_employment_3d_source.csv',dtype={'state_fips':str})
anch={r.state_fips:(r.anchor_x,r.anchor_y) for r in src3d.itertuples()}
# --- figure size follows the map's own aspect ratio so the map spans the full width with no side margins
fig=plt.figure(figsize=(180*MM,150*MM)); ax=fig.add_axes([0,0.4,1,0.6]); ax.set_axis_off()
import bars3d
lo,hi=bars3d.draw(ax,stt,fill,emp,anch)
X0,X1,Y0,Y1=lo[0]-0.012,hi[0]+0.004,lo[1]-0.004,hi[1]+0.004; ax.set_xlim(X0,X1); ax.set_ylim(Y0,Y1); ax.set_aspect('equal')
WMM=180; MAPH=WMM*(Y1-Y0)/(X1-X0); BOT=56; H=MAPH+BOT; fig.set_size_inches(WMM*MM,H*MM)
ax.set_position([0,BOT/H,1,MAPH/H]); TOPB=BOT/H-0.035
fx=lambda f:X0+f*(X1-X0); fy=lambda f:Y0+f*(Y1-Y0)
# spike ruler + year legend in the empty Atlantic area (lower right), drawn in data units so the ruler is exact
RV=250; rx=fx(0.87); ry=fy(0.06); rr=RV*spikes.Z_SCALE
ax.plot([rx,rx],[ry,ry+rr],c='#555555',lw=0.6,clip_on=False)
for v in [0,125,250]:
    yy=ry+rr*v/RV; ax.plot([rx-0.004,rx+0.004],[yy,yy],c='#555555',lw=0.6,clip_on=False); ax.text(rx-0.012,yy,f'{v}',fontsize=6,va='center',ha='right')
ax.text(fx(0.995),ry+rr+0.05,'Construction employment\n(thousand jobs, December)',fontsize=6.5,va='bottom',ha='right')
ax.legend(handles=[Line2D([],[],marker='s',ls='none',color=c,ms=5,mew=0,label=str(y)) for y,c in zip(spikes.YEARS,bars3d.YEAR_COLORS)],
          loc='lower left',bbox_to_anchor=((rx+0.015-X0)/(X1-X0),0.05),ncol=1,fontsize=6.5,handlelength=1,labelspacing=0.35,borderaxespad=0)
# colour bar in the empty Pacific / Mexico area (lower left)
p=ax.get_position(); cax=fig.add_axes([p.x0+0.025*p.width,p.y0+0.07*p.height,0.27*p.width,0.012])
cb=mpl.colorbar.ColorbarBase(cax,cmap=cmap,norm=norm,orientation='horizontal',ticks=bins,spacing='uniform')
cb.outline.set_linewidth(0.4); cax.tick_params(labelsize=6,length=1.5,width=0.4)
cax.set_title('Cumulative IIJA outlays per construction worker,\n2022–2025 (US$ thousand)',fontsize=6.5,pad=3,loc='left')
fig.text(0,1,'a',fontsize=8,fontweight='bold',va='top',ha='left')
rows=[]
for r in st.itertuples():
    d_=dict(state_fips=r.state_fips,state_abbr=r.state_abbr,cumulative_outlay_2022_2025_usd_million=r.cum_outlay,outlay_per_construction_worker_usd_thousand=r.k_per_worker)
    for yv in spikes.YEARS: d_[f'construction_employment_dec{yv}']=emp.get((r.state_fips,yv),np.nan)
    rows.append(d_)
SD['Fig1a']=pd.DataFrame(rows)
AXB=[]
# b annual
# b annual
ax=fig.add_axes([0.1,0.1,0.2,0.2]); AXB.append(ax); yrs=ann.year.values; w=0.34; dx=0.21
ax.bar(yrs-dx,ann.obligation_million/1e3,w,color='#F2CC8F',edgecolor='none',lw=0,label='Obligations')
ax.bar(yrs+dx,ann.outlay_million/1e3,w,color='#3C5488',label='Outlays')
for x,v in zip(yrs,ann.obligation_million/1e3): ax.text(x-dx,v+1.2,f'{v:.1f}',ha='center',va='bottom',fontsize=6,color='#A8752A')
for x,v in zip(yrs,ann.outlay_million/1e3): ax.text(x+dx,v+1.2,f'{v:.1f}',ha='center',va='bottom',fontsize=6,color='#3C5488')
ax.set_xticks(yrs); ax.set_ylabel('DOT IIJA funding, 48 states\n(US$ billion, nominal)'); ax.set_ylim(0,100); ax.legend(frameon=False,loc='upper left',handlelength=1)
SD['Fig1b']=ann
# c cumulative outlay vs formula
ax=fig.add_axes([0.1,0.1,0.2,0.2]); AXB.append(ax)
sz=st.construction_emp2022/st.construction_emp2022.max()*90+4
ax.scatter(st.cum_formula/1e3,st.cum_outlay/1e3,s=sz,c='#3C5488',alpha=0.7,edgecolors='white',linewidths=0.5)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.6,25); ax.set_ylim(0.15,25)
ax.set_xticks([1,2,5,10,20]); ax.set_xticklabels(['1','2','5','10','20']); ax.set_yticks([0.2,0.5,1,2,5,10,20]); ax.set_yticklabels(['0.2','0.5','1','2','5','10','20'])
for _,r in st[st.state_abbr.isin(['CA','TX','NY','FL','IL','PA'])].iterrows():
    off={'PA':(3,-7),'CA':(-3,2),'TX':(3,-6),'IL':(-4,1),'FL':(4,-1)}.get(r.state_abbr,(3,-1))
    ax.annotate(r.state_abbr,(r.cum_formula/1e3,r.cum_outlay/1e3),xytext=off,ha='right' if off[0]<0 else 'left',textcoords='offset points',fontsize=6)
r_=np.corrcoef(np.log(st.cum_formula),np.log(st.cum_outlay))[0,1]
bb_,aa_=np.polyfit(np.log(st.cum_formula/1e3),np.log(st.cum_outlay/1e3),1); xx_=np.array([0.7,23]); ax.plot(xx_,np.exp(aa_)*xx_**bb_,c=C['dark'],lw=0.8,zorder=1)
ax.text(0.04,0.93,f'Log–log slope = {bb_:.2f}\n$r$ = {r_:.2f}',transform=ax.transAxes,fontsize=6,va='top')
ax.set_xlabel('Cumulative formula apportionment,\nFY2022–2025 (US$ billion)'); ax.set_ylabel('Cumulative outlays,\n2022–2025 (US$ billion)')
SD['Fig1c']=st[['state_abbr','cum_formula','cum_outlay','construction_emp2022']].rename(columns={'cum_formula':'cumulative_formula_usd_million','cum_outlay':'cumulative_outlay_usd_million'})
# d execution: cumulative outlays / cumulative obligations (same DOT IIJA awards)
obl=pd.read_csv(STATE/'annual_state_obligation_outlay_long.csv',dtype={'state_fips':str})
cob=obl[obl.state_fips.isin(st.state_fips)].groupby('state_fips')[['obligation_million','outlay_million']].sum()
cob=cob.join(st.set_index('state_fips')[['state_abbr']]); cob['ratio']=cob.outlay_million/cob.obligation_million
ax=fig.add_axes([0.1,0.1,0.2,0.2]); AXB.append(ax); ratio=cob.ratio
ax.hist(ratio,bins=np.arange(0.25,1.0,0.05),color='#8EA1CC',alpha=0.85,edgecolor='white',lw=0.5)
med=ratio.median(); ax.axvline(med,c='#3C5488',lw=0.8)
ax.set_ylim(0,14); ax.text(med-0.02,13.4,f'Median {med*100:.1f}%',fontsize=6,color='#3C5488',ha='right',va='center')
for s_,yt,ha_ in [(ratio.idxmin(),3.2,'left'),(ratio.idxmax(),8.8,'right')]:
    nm={'MD':'Maryland','SD':'South Dakota'}.get(cob.loc[s_,'state_abbr'],cob.loc[s_,'state_abbr'])
    ax.annotate(f'{nm}\n{ratio[s_]*100:.1f}%',(ratio[s_],1.05),xytext=(max(ratio[s_],0.31),yt),textcoords='data',ha='center',va='bottom',fontsize=6,color=C['dark'],
                arrowprops=dict(arrowstyle='-',color=C['grey'],lw=0.5,shrinkA=0,shrinkB=1))
ax.set_xlim(0.2,1.05); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,p:f'{v*100:.0f}')); ax.set_xlabel('Cumulative outlays as share of\nobligations, 2022–2025 (%)'); ax.set_ylabel('Number of states')
SD['Fig1d']=cob.reset_index()[['state_fips','state_abbr','obligation_million','outlay_million','ratio']].rename(columns={'obligation_million':'cumulative_obligation_usd_million','outlay_million':'cumulative_outlay_usd_million','ratio':'outlay_to_obligation_ratio'})
AXB=[AXB[0],AXB[2],AXB[1]]; SD['Fig1c'],SD['Fig1d']=SD['Fig1d'],SD['Fig1c']
bx=fit_row_equal(fig,AXB,0.0,1.0,0.0,TOPB-0.022,gap=0.05)
# align the axes frames (not the outer label boxes) so that the x axes of b-d sit on one baseline
ps=[a_.get_position() for a_ in AXB]; y0_=max(p_.y0 for p_ in ps); y1_=min(p_.y1 for p_ in ps)
for a_,p_ in zip(AXB,ps): a_.set_position([p_.x0,y0_,p_.width,y1_-y0_])
for k,b_ in zip('bcd',bx): fig.text(b_[0],TOPB,k,fontsize=8,fontweight='bold',va='top',ha='left')
fig.canvas.draw(); rr_=fig.canvas.get_renderer()
for a_ in (AXB[0],AXB[1]):
    for t_ in a_.texts:
        tb_=t_.get_window_extent(rr_)
        for p_ in a_.patches:
            if tb_.overlaps(p_.get_window_extent(rr_)): print('TEXT-BAR OVERLAP',t_.get_text().replace(chr(10),' '))
print(check_layout(fig)); save(fig,OUT,'Fig1_funding_execution_identification')
import pickle; pickle.dump(SD,open(SDIR/'sd_fig1.pkl','wb')); print('ok', st.k_per_worker.describe().round(1).to_dict())
