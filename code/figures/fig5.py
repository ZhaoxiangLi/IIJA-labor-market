import os; os.environ['FIGFONT']='1.0'
import sys,os; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); sys.path.insert(0,str(Path(__file__).resolve().parent)); from paths import *
from style import *; import pandas as pd, numpy as np, pickle
from matplotlib.lines import Line2D
OUT=str(FIG); SD={}
P=str(FIRM)+'/'
ep=pd.read_csv(P+'psm_event_study_h7.csv'); es=pd.read_csv(P+'salary_event_study_h7.csv')
ap=pd.read_csv(P+'psm_average_effects_h7.csv'); asl=pd.read_csv(P+'salary_average_effects_h7.csv')
CP,CW='#3C5488','#D2593C'
fig=plt.figure(figsize=(120*MM,150*MM)); AX={}
newax=lambda k:AX.setdefault(k,fig.add_axes([0.2,0.2,0.3,0.3]))
f=lambda v:(np.exp(v)-1)*100
def es_plot(ax,d,c,ylab):
    x=d.event_time.values; b=d.coefficient.values; lo=np.where(np.isnan(d.ci_low.values),b,d.ci_low.values); hi=np.where(np.isnan(d.ci_high.values),b,d.ci_high.values)
    ax.axhline(0,c=C['grey'],lw=0.6,zorder=0)
    ax.axvspan(-0.5,7.5,color=c,alpha=0.05,lw=0,zorder=0)
    ax.fill_between(x,f(lo),f(hi),color=c,alpha=0.18,lw=0)
    ax.plot(x,f(b),'-',c=c,lw=1.4,zorder=2)
    ax.plot(x[x<0],f(b[x<0]),'o',ms=3.6,mfc='white',mec=c,mew=0.9,zorder=3); ax.plot(x[x>=0],f(b[x>=0]),'o',ms=3.8,c=c,mec='white',mew=0.5,zorder=3)
    ax.axvline(-0.5,c=C['dark'],lw=0.7,ls=(0,(3,2)),zorder=1)
    ax.text(-0.3,0.97,'First IIJA outlay',transform=ax.get_xaxis_transform(),fontsize=6.2,va='top',ha='left',color=C['dark'])
    ax.set_xticks(range(-8,8,2)); ax.set_xlim(-8.5,7.5); ax.set_xlabel('Quarters relative to first IIJA outlay'); ax.set_ylabel(ylab)
    return pd.DataFrame({'event_time':x,'coef_log':d.coefficient.values,'ci_low_log':d.ci_low.values,'ci_high_log':d.ci_high.values,'pct':f(b),'pct_ci_low':f(d.ci_low.values),'pct_ci_high':f(d.ci_high.values)})
SD['Fig5a']=es_plot(newax('a'),ep,CP,'New job postings,\ndifference from controls (%)'); AX['a'].set_xlabel('')
SD['Fig5b']=es_plot(newax('b'),es,CW,'Advertised salary,\ndifference from controls (%)')
# c average effects by window
ax=newax('c'); rows=[]
wins=[('Year 1',0,0),('Year 2',2,2),('Two years',1,1)]
for i,(lab,ip,isal) in enumerate(wins):
    for off,(df,ccol,cname,c) in zip([-0.2,0.2],[(ap,'average_effect','postings',CP),(asl,'coefficient','salary',CW)]):
        r=df.iloc[ip if cname=='postings' else isal]; b=r[ccol]; lo=r.ci_low; hi=r.ci_high
        ax.bar(i+off,f(b),0.34,color=c,alpha=0.85,lw=0,zorder=2)
        ax.plot([i+off]*2,[f(lo),f(hi)],c=C['dark'],lw=0.8,zorder=3)
        ax.text(i+off,f(hi)+2.2,f'{f(b):.1f}%'+star(r.p_value),ha='center',va='bottom',fontsize=6.2,color=c)
        rows.append(dict(window=lab,outcome=cname,pct=f(b),pct_ci_low=f(lo),pct_ci_high=f(hi),p=r.p_value))
ax.axhline(0,c=C['grey'],lw=0.6); ax.set_xticks(range(3)); ax.set_xticklabels(['Year 1\n(h = 0–3)','Year 2\n(h = 4–7)','Two years\n(h = 0–7)']); ax.set_xlim(-0.6,2.6); ax.set_ylim(-5,64)
ax.set_ylabel('Difference from\nmatched controls (%)')
ax.legend(handles=[plt.Rectangle((0,0),1,1,color=CP),plt.Rectangle((0,0),1,1,color=CW)],labels=['New job postings','Advertised salary'],loc='lower left',bbox_to_anchor=(0.0,1.0),ncol=2,fontsize=6.5,handlelength=1.1,columnspacing=1.2,frameon=False,borderaxespad=0.2)
SD['Fig5c']=pd.DataFrame(rows)
# three rows, one column: a, b and c share the same left and right edges
fit(fig,[(AX['a'],(0,0.695,1,0.965)),(AX['b'],(0,0.365,1,0.625)),(AX['c'],(0,0.0,1,0.295))])
ps=[AX[k].get_position() for k in 'abc']; x0=max(p.x0 for p in ps); x1=min(p.x1 for p in ps)
for k,p in zip('abc',ps): AX[k].set_position([x0,p.y0,x1-x0,p.height])
plabel(fig,(0,0,0,1),'a'); plabel(fig,(0,0,0,0.66),'b'); plabel(fig,(0,0,0,0.33),'c')
print(check_layout(fig)); save(fig,OUT,'Fig5_private_firms'); pickle.dump(SD,open(SDIR/'sd_fig5.pkl','wb'))
print([round(AX[k].get_position().width,4) for k in 'abc'])
