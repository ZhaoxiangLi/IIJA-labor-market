import os; os.environ['FIGFONT']='1.0'
import sys,os; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); sys.path.insert(0,str(Path(__file__).resolve().parent)); from paths import *
from style import *; import pandas as pd, numpy as np
from matplotlib.lines import Line2D
OUT=str(FIG)
R=pd.read_csv(TAB/'placebo_results.csv')
COL={'TOTAL':'#333333','DIRECT':'#3C5488','INDIRECT':'#D9943A','INDUCED':'#00A087'}
NAME={'TOTAL':'Total employment','DIRECT':'Direct · construction','INDIRECT':'Indirect · local suppliers','INDUCED':'Induced · consumer services'}
tests=[('Reduced form, 2022–2025 (apportionment in year t)','IIJA period, 2022–2025','D'),('Placebo, 2018–2021 (apportionment in year t+4)','Placebo, 2018–2021','o'),('Placebo, 2018, 2019, 2021 (excluding 2020)','Placebo, excluding 2020','s')]
fig=plt.figure(figsize=(180*MM,105*MM)); axs=[fig.add_axes([0.1,0.1,0.3,0.3]) for i in range(4)]
y=np.arange(3)[::-1]
for ax,g in zip(axs,['TOTAL','DIRECT','INDIRECT','INDUCED']):
    for (t,lab,mk),yy in zip(tests,y):
        r=R[(R.channel==g)&(R.test==t)].iloc[0]; main=mk=='D'
        ax.plot([r.ci_low,r.ci_high],[yy,yy],c=COL[g],lw=1.4 if main else 1.1,solid_capstyle='round')
        ax.plot(r.coef,yy,mk,ms=5,c=COL[g] if main else 'white',mec=COL[g],mew=1.0)
    ax.axvline(0,c=C['grey'],lw=0.6,ls=(0,(3,2))); ax.set_ylim(-0.6,2.6); ax.tick_params(axis='y',length=0)
    ax.set_yticks(y); ax.set_yticklabels([t[1] for t in tests] if ax in (axs[0],axs[2]) else [])
    ax.set_title(NAME[g],loc='left',fontsize=7,color=COL[g],fontweight='bold'); ax.annotate('abcd'[list(axs).index(ax)],xy=(0,1),xycoords='axes fraction',xytext=(-6,6),textcoords='offset points',fontsize=8,fontweight='bold',ha='right',va='baseline'); ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3,symmetric=True)); ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v,p:f'{v/1000:g}k'.replace('-','−') if abs(v)>=1000 else f'{v:g}'.replace('-','−')))
fit_row_equal(fig,axs[:2],0.0,1.0,0.56,1.0,gap=0.05); fit_row_equal(fig,axs[2:],0.0,1.0,0.06,0.48,gap=0.05)
fig.text(0.5,0.0,'Change in December employment per US$1 million of highway formula apportionment (reduced form)',ha='center',va='bottom',fontsize=7)
print(check_layout(fig)); save(fig,OUT,'SuppFig4_placebo')
