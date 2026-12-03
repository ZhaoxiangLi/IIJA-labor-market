import os; os.environ['FIGFONT']='1.0'
import sys,os; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); sys.path.insert(0,str(Path(__file__).resolve().parent)); from paths import *
from style import *; import pandas as pd, numpy as np, pickle
from matplotlib.lines import Line2D
OUT=str(FIG); SD={}
jr=pd.read_csv(TAB/'j2j_2sls_results.csv'); jr=jr[jr.fixed_effects=='calendar quarter FE only']
# published inflow/outflow/net inflow by race, scaled per million baseline (2021Q3) construction workers of the estimation sample
d=jr[jr.family=='published_totals_all'].copy(); d['outcome']=d.outcome.str.replace('_all_published','')
d=d.rename(columns={'coef_per_million_baseline_workers':'coefficient_employment_scaled','ci_low_per_million':'ci_low_employment_scaled','ci_high_per_million':'ci_high_employment_scaled','sample_baseline_construction_employment_2021Q3':'sample_baseline_construction_employed'})
dec=jr
panel=pd.read_csv(MSA/'j2j_three_component_model_panel.csv.gz',dtype={'cbsa_code':str})
races=['A1','A2','A4','A7','A3','A5']; lab=lambda r:RACE[r][0].replace('\n',' '); col=lambda r:RACE[r][1]
base=panel[panel.race.isin(races)].drop_duplicates(['cbsa_code','race']).groupby('race').baseline_employment_2021Q3.sum()
bs=(base/base.sum()).reindex(races)*100
cnet=d[d.outcome=='netflow'].set_index('race').reindex(races); sn=cnet.coefficient/cnet.coefficient.sum()*100
ratio=sn/bs; pnet=cnet.p_t_CR1
from matplotlib.patches import Polygon as Poly
RC={'A1':'#9A9A9A','A2':'#7E3F98','A4':'#C9A227','A7':'#4DA3C9','A3':'#A0522D','A5':'#D97A93'}
SHORT={'A1':'White','A2':'Black','A4':'Asian','A7':'Two or more races','A3':'American Indian or Alaska Native','A5':'Native Hawaiian or Pacific Islander'}
sig={r_:pnet[r_]<0.1 for r_ in races}; y=np.arange(len(races))[::-1]
fig=plt.figure(figsize=(180*MM,116*MM))
# ---------- a: composition of the baseline workforce vs the net-inflow response (100% stacked bars with ribbons)
axa=fig.add_axes([0.17,0.68,0.82,0.29]); axa.axis('off')
Yb,Yn,hb=1.0,0.0,0.36
def stackbar(yc,sh,lab):
    x=0; pos={}
    for r_ in races:
        w=sh[r_]; axa.add_patch(plt.Rectangle((x,yc-hb/2),w,hb,fc=RC[r_],ec='white',lw=0.8,alpha=1 if (sig[r_] or lab=='b') else 0.45,zorder=3))
        pos[r_]=(x,x+w); x+=w
    return pos
pb=stackbar(Yb,bs,'b'); pn=stackbar(Yn,sn,'n')
for r_ in races:
    (b0,b1),(n0,n1)=pb[r_],pn[r_]
    axa.add_patch(Poly([[b0,Yb-hb/2],[b1,Yb-hb/2],[n1,Yn+hb/2],[n0,Yn+hb/2]],closed=True,fc=RC[r_],ec='none',alpha=0.16,zorder=1))
for r_ in races:
    for (p,yc,sh) in [(pb,Yb,bs),(pn,Yn,sn)]:
        x0,x1=p[r_]
        if x1-x0>4.2: axa.text((x0+x1)/2,yc,f'{sh[r_]:.1f}%',ha='center',va='center',fontsize=6.5,color='white' if (sig[r_] or yc==Yb) else RC[r_],fontweight='bold',zorder=4)
axa.text(-1,Yb,'Baseline construction\nworkforce, 2021Q3',ha='right',va='center',fontsize=6.5,linespacing=1.15)
axa.text(-1,Yn,'Net inflow induced\nby IIJA outlays',ha='right',va='center',fontsize=6.5,linespacing=1.15)
# legend instead of leader-line callouts; ratio = net-inflow share / baseline share
from matplotlib.patches import Patch
hs=[Patch(fc=RC[r_],ec='none',label=SHORT[r_]) for r_ in races]
axa.legend(handles=hs,loc='upper center',bbox_to_anchor=(0.5,0.0),ncol=3,fontsize=6.5,handlelength=1.2,handleheight=0.9,columnspacing=1.8,handletextpad=0.5,frameon=False)
axa.set_xlim(-1,101); axa.set_ylim(-0.3,1.3)
SD['Fig4a']=pd.DataFrame([dict(race=lab(r_),baseline_workforce_share_pct=bs[r_],net_inflow_response_share_pct=sn[r_],representation_ratio=ratio[r_],net_inflow_p=pnet[r_]) for r_ in races])
# ---------- b: scaled net inflow and net entry
axb=fig.add_axes([0.1,0.08,0.35,0.4]); rows=[]
for r_,yy in zip(races,y):
    q=cnet.loc[r_]; e=dec[(dec.race==r_)&(dec.outcome=='net_entry_all')].iloc[0]; c=RC[r_]
    axb.plot([q.ci_low_employment_scaled,q.ci_high_employment_scaled],[yy+0.16]*2,c=c,lw=1.5,solid_capstyle='round')
    axb.plot(q.coefficient_employment_scaled,yy+0.16,'D',ms=5,c=c,mec='white',mew=0.6)
    axb.plot([e.ci_low_per_million,e.ci_high_per_million],[yy-0.16]*2,c=c,lw=1.1,alpha=0.55,solid_capstyle='round')
    axb.plot(e.coef_per_million_baseline_workers,yy-0.16,'D',ms=4.4,mfc='white',mec=c,mew=1.0)
    rows+=[dict(race=lab(r_),measure='net inflow',coef_per_million=q.coefficient_employment_scaled,ci_low=q.ci_low_employment_scaled,ci_high=q.ci_high_employment_scaled,p=q.p_t_CR1),
           dict(race=lab(r_),measure='net entry from other industries',coef_per_million=e.coef_per_million_baseline_workers,ci_low=e.ci_low_per_million,ci_high=e.ci_high_per_million,p=e.p_t_CR1)]
    axb.axhspan(yy-0.45,yy+0.45,color=c,alpha=0.07,lw=0,zorder=0)
axb.axvline(0,c=C['grey'],lw=0.6,ls=(0,(3,2))); axb.set_yticks(y); axb.set_yticklabels([SHORT[r] for r in races]); axb.set_ylim(-0.6,len(races)-0.4); axb.tick_params(axis='y',length=0)
for t,r_ in zip(axb.get_yticklabels(),races): t.set_color(RC[r_])
axb.set_xlabel('Net transitions per US$1 million of outlays\n(per million baseline workers)')
axb.legend(handles=[Line2D([],[],marker='D',ls='',c=C['dark'],ms=4.5,label='Net inflow'),Line2D([],[],marker='D',ls='',mfc='white',mec=C['dark'],ms=4.5,label='Net entry from other industries')],loc='lower left',bbox_to_anchor=(0.0,1.0),ncol=2,fontsize=6.5,columnspacing=1.0,handletextpad=0.3,borderaxespad=0.2)
SD['Fig4b']=pd.DataFrame(rows)
# ---------- c: scaled gross inflow and outflow
axc=fig.add_axes([0.6,0.08,0.35,0.4]); axc.set_ylim(-0.6,len(races)-0.4); rows=[]
for r_,yy in zip(races,y):
    c=RC[r_]
    for off,o,mf in [(0.16,'inflow',True),(-0.16,'outflow',False)]:
        q=d[(d.race==r_)&(d.outcome==o)].iloc[0]
        axc.plot([q.ci_low_employment_scaled,q.ci_high_employment_scaled],[yy+off]*2,c=c,lw=1.4 if mf else 1.1,alpha=1 if mf else 0.55,solid_capstyle='round')
        axc.plot(q.coefficient_employment_scaled,yy+off,'o',ms=4.6,c=c if mf else 'white',mec=c if not mf else 'white',mew=1.0 if not mf else 0.5)
        rows.append(dict(race=lab(r_),outcome=o,coef_per_million_baseline=q.coefficient_employment_scaled,ci_low=q.ci_low_employment_scaled,ci_high=q.ci_high_employment_scaled,baseline_construction_employment=q.sample_baseline_construction_employed,p=q.p_t_CR1))
    axc.axhspan(yy-0.45,yy+0.45,color=c,alpha=0.07,lw=0,zorder=0)
a0=d[(d.race=='A0')&(d.outcome=='inflow')].iloc[0].coefficient_employment_scaled
axc.tick_params(axis='y',labelleft=False,length=0); axc.set_xlim(0,35)
axc.set_xlabel('Gross transitions per US$1 million of outlays\n(per million baseline workers)')
axc.legend(handles=[Line2D([],[],marker='o',ls='',c=C['dark'],ms=4.6,label='Inflow'),Line2D([],[],marker='o',ls='',mfc='white',mec=C['dark'],ms=4.6,label='Outflow')],loc='lower left',bbox_to_anchor=(0.0,1.0),ncol=2,fontsize=6.5,columnspacing=1.0,handletextpad=0.3,borderaxespad=0.2)
SD['Fig4c']=pd.DataFrame(rows)
BOX={'a':(0,0.63,1,1),'b':(0,0,0.6,0.56),'c':(0.64,0,1,0.56)}
fit(fig,[(axb,BOX['b']),(axc,(0.665,0,1,0.56))])
for k in 'abc': plabel(fig,BOX[k],k)
print(check_layout(fig)); save(fig,OUT,'Fig4_racial_equity'); pickle.dump(SD,open(SDIR/'sd_fig4.pkl','wb'))
