import os; os.environ['FIGFONT']='1.0'
import sys,os; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); sys.path.insert(0,str(Path(__file__).resolve().parent)); from paths import *
from style import *; import pandas as pd, numpy as np, pickle
OUT=str(FIG); SD={}
res=pd.read_csv(TAB/'state_2sls_all_specs.csv',dtype={'outcome':str})
COL={'Direct':'#3C5488','Indirect':'#D9943A','Induced':'#00A087'}
specs=[('Main (corrected): 48 states, CR0','Main specification'),('Corrected, CR1 + t(G-1)','CR1, t(47) inference'),
       ('Corrected, private employment','Private employment only'),('Corrected, 50 states','All 50 states'),
       ('Corrected, exact-row dedup outlay','Excluding identical exported rows'),('Corrected, 2022-2024 only','2022–2024'),('Corrected, 2023-2025 only','2023–2025')]
fig=plt.figure(figsize=(180*MM,72*MM)); axs=[fig.add_axes([0.1+i*0.3,0.15,0.25,0.7]) for i in range(3)]
y=np.arange(len(specs))[::-1].astype(float); rows=[]
for ax,(code,g,title) in zip(axs,[('DIRECT','Direct','Direct · construction'),('INDIRECT','Indirect','Indirect · local suppliers'),('INDUCED','Induced','Induced · consumer services')]):
    for (sp,lab),yy in zip(specs,y):
        r=res[(res.spec==sp)&(res.outcome==code)].iloc[0]; main=sp.startswith('Main')
        ax.plot([r.ci_low,r.ci_high],[yy,yy],c=COL[g],lw=1.6 if main else 1.1,alpha=1 if main else 0.75,solid_capstyle='round')
        ax.plot(r.coef,yy,'D' if main else 'o',ms=5 if main else 4,c=COL[g] if main else 'white',mec=COL[g],mew=1.0)
        ax.text(1.02,yy,f'{r.coef:.1f}'.replace('-','−')+star(r.p),transform=ax.get_yaxis_transform(),fontsize=6.2,va='center',color=COL[g],fontweight='bold' if main else 'normal')
        rows.append(dict(channel=g,specification=lab,coef=r.coef,se=r.se,p=r.p,ci_low=r.ci_low,ci_high=r.ci_high,n=r.n,first_stage_F=r.F))
    ax.axvline(0,c=C['grey'],lw=0.6,ls=(0,(3,2))); ax.set_ylim(-0.6,len(specs)-0.4)
    ax.axhspan(y[0]-0.45,y[0]+0.45,color=COL[g],alpha=0.08,lw=0,zorder=0)
    ax.set_title(title,loc='left',fontsize=7,color=COL[g],fontweight='bold')
    ax.annotate('abc'[list(axs).index(ax)],xy=(0,1),xycoords='axes fraction',xytext=(-6,6),textcoords='offset points',fontsize=8,fontweight='bold',ha='right',va='baseline')
    ax.set_yticks(y); ax.set_yticklabels([s[1] for s in specs] if ax is axs[0] else []); ax.tick_params(axis='y',length=0)
SD['SuppFig6']=pd.DataFrame(rows)
fit_row_equal(fig,axs,0.0,1.0,0.085,1.0,gap=0.04)
fig.text(0.5,0.0,'Jobs per US$1 million of annual outlays',ha='center',va='bottom',fontsize=7)
print(check_layout(fig)); save(fig,OUT,'SuppFig6_state_robustness'); pickle.dump(SD,open(SDIR/'sd_suppfig6.pkl','wb'))
print(SD['SuppFig6'].round(2).to_string())
