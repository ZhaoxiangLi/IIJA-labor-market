import os; os.environ['FIGFONT']='1.0'
import sys,os; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); sys.path.insert(0,str(Path(__file__).resolve().parent)); from paths import *
from style import *; import pandas as pd, numpy as np, pickle
OUT=str(FIG)
P=str(FIRM)+'/'
bal=pd.read_csv(P+'balance_before_after.csv'); sal=pd.read_csv(P+'salary_covariate_balance.csv')
NM={'pre_mean_log_postings':'Mean log postings','pre_posting_slope':'Posting trend','pre_zero_share':'Zero-posting share','pre_early_mean':'Early pre-period mean','pre_late_mean':'Late pre-period mean','ln_employee_size':'Log employee size'}
for k in range(1,9): NM[f'pre_log_m{k}']=f'Log postings, t−{k}'
order=['ln_employee_size','pre_mean_log_postings','pre_posting_slope','pre_zero_share','pre_early_mean','pre_late_mean']+[f'pre_log_m{k}' for k in range(8,0,-1)]
bb=bal.pivot(index='variable',columns='sample',values='abs_smd').reindex(order)
fig=plt.figure(figsize=(120*MM,90*MM)); ax=fig.add_axes([0.35,0.12,0.6,0.75]); yy=np.arange(len(order))[::-1]
for (v,r),y_ in zip(bb.iterrows(),yy): ax.plot([r['After PSM'],r['Before matching']],[y_,y_],c=C['light'],lw=0.8,zorder=1)
ax.scatter(bb['Before matching'],yy,s=16,facecolors='white',edgecolors='#D2593C',linewidths=0.9,label='Before matching',zorder=2)
ax.scatter(bb['After PSM'],yy,s=16,c='#3C5488',label='After matching',zorder=3)
ax.axvline(0.1,c=C['grey'],lw=0.6,ls=(0,(3,2)))
ax.set_yticks(yy); ax.set_yticklabels([NM[v] for v in order]); ax.tick_params(axis='y',length=0); ax.set_xlabel('Absolute standardized mean difference'); ax.set_xlim(0,1.0)
ax.legend(loc='lower left',bbox_to_anchor=(0,1.0),ncol=2,fontsize=6.5,handletextpad=0.2,columnspacing=1.0,borderaxespad=0.2)
fit(fig,[(ax,(0,0,1,1))])
print(check_layout(fig)); save(fig,OUT,'SuppFig5_covariate_balance'); bb.reset_index().to_csv(SDIR/'sd_suppfig5.csv',index=False)
print(sal.head(3).to_string()[:400])
