import os; os.environ['FIGFONT']='1.0'
import sys,os; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); sys.path.insert(0,str(Path(__file__).resolve().parent)); from paths import *
from style import *; import pandas as pd, numpy as np
OUT=str(FIG)
fs=pd.read_csv(TAB/'first_stage_partial_residuals.csv'); fs['x']=fs.resid_formula/1e3; fs['y']=fs.resid_outlay/1e3
fig=plt.figure(figsize=(100*MM,80*MM)); ax=fig.add_axes([0.2,0.2,0.7,0.7])
ax.scatter(fs.x,fs.y,s=12,c='#8EA1CC',alpha=0.7,edgecolors='white',linewidths=0.4)
fs['bin']=pd.qcut(fs.x,20,labels=False); b=fs.groupby('bin')[['x','y']].mean()
ax.scatter(b.x,b.y,s=20,c='#3C5488',edgecolors='white',linewidths=0.5,zorder=3,label='Binned means (20 bins)')
sl=np.sum(fs.x*fs.y)/np.sum(fs.x**2); xs=np.linspace(fs.x.min(),fs.x.max(),10); ax.plot(xs,sl*xs,c='#3C5488',lw=1)
ax.axhline(0,c=C['light'],lw=0.5,zorder=0); ax.axvline(0,c=C['light'],lw=0.5,zorder=0)
ax.set_xlabel('Highway formula apportionment, residualized\n(US$ billion)'); ax.set_ylabel('Annual outlays, residualized\n(US$ billion)')
ax.text(0.04,0.95,'F = 74.5; partial R² = 0.52',transform=ax.transAxes,va='top',fontsize=6.5)
ax.legend(loc='lower right',fontsize=6.2,frameon=False)
fit(fig,[(ax,(0,0,1,1))]); print(check_layout(fig)); save(fig,OUT,'SuppFig3_first_stage'); print(sl)
