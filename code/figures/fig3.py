import os; os.environ['FIGFONT']='1.0'
import sys,os; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); sys.path.insert(0,str(Path(__file__).resolve().parent)); from paths import *
from style import *; import pandas as pd, numpy as np, pickle
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Rectangle
OUT=str(FIG); SD={}
D=str(MSA)+'/'
agg=pd.concat([pd.read_csv(D+f'j2j_SxS_construction_aggregates_{y}.csv',dtype={'msa':str,'race':str}) for y in [2022,2023,2024,2025]])
agg=agg[agg.race=='A0']
ind=pd.read_csv(MSA/'entry_exit_by_industry.csv',dtype={'naics2':str}).set_index('naics2')
res=pd.read_csv(TAB/'j2j_2sls_results.csv'); res=res[(res.race=='A0')&(res.fixed_effects=='calendar quarter FE only')].set_index('outcome')
g=lambda d,o,r: agg[(agg.dir==d)&(agg.other23==o)&agg.rel.isin(r)].J2J.sum()
same_in=g('in',True,['same']); far_in=g('in',True,['other_msa','nonmetro']); same_out=g('out',True,['same']); far_out=g('out',True,['other_msa','nonmetro'])
assert abs(ind.entry_from.sum()-g('in',False,['same','other_msa','nonmetro']))<1 and abs(ind.exit_to.sum()-g('out',False,['same','other_msa','nonmetro']))<1
TOP=['56','44-45','31-33','72','54','48-49','42']
NM={'56':'Admin. support & staffing','44-45':'Retail trade','31-33':'Manufacturing','72':'Accommodation & food','54':'Professional services','48-49':'Transport & warehousing','42':'Wholesale trade'}
CON='#3C5488'  # construction, same colour as the direct channel in Fig. 2
CS,CF,CI,CN=CON,'#8EA1CC','#E3876B','#1F2F57'
def nodes(side):
    col='entry_from' if side=='L' else 'exit_to'
    n=[('Construction employer,\nsame MSA',same_in if side=='L' else same_out,CS),('Construction employer,\nother area',far_in if side=='L' else far_out,CF)]
    n+=[(NM[k],ind.loc[k,col],CI) for k in TOP]+[('All other industries',ind[col].sum()-ind.loc[TOP,col].sum(),CI)]
    return n
L=nodes('L'); Rn=nodes('R'); tin=sum(v for _,v,_ in L); tout=sum(v for _,v,_ in Rn); net=tin-tout
Rn.append(('Net gain to\nconstruction',net,CN))
fig=plt.figure(figsize=(180*MM,160*MM))
ax=fig.add_axes([0.2,0.4,0.6,0.56]); ax.axis('off')
S=1/tin*0.86; GAP=0.012; NW=0.018; XL,XM0,XM1,XR=0.0,0.47,0.53,1.0-NW
def stack(nodes,top=1.0,gap=GAP):
    pos=[]; y=top
    for name,v,c in nodes:
        h=v*S; pos.append((y,y-h)); y-=h+gap
    return pos
PL=stack(L); PR=stack(Rn)
mid_top=1.0-(GAP*(len(L)-1))/2; mid_bot=mid_top-tin*S
def ribbon(x0,a0,b0,x1,a1,b1,c,al):
    xm=(x0+x1)/2
    v=[(x0,a0),(xm,a0),(xm,a1),(x1,a1),(x1,b1),(xm,b1),(xm,b0),(x0,b0),(x0,a0)]
    cd=[Path.MOVETO,Path.CURVE4,Path.CURVE4,Path.CURVE4,Path.LINETO,Path.CURVE4,Path.CURVE4,Path.CURVE4,Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(v,cd),fc=c,ec='none',alpha=al,zorder=1))
links=[]; y=mid_top
for (name,v,c),(a,b) in zip(L,PL):
    h=v*S; ribbon(XL+NW,a,b,XM0,y,y-h,c,0.42 if c==CI else 0.55); y-=h
    ax.add_patch(Rectangle((XL,b),NW,a-b,fc=c,ec='none',zorder=2))
    ax.text(XL-0.008,(a+b)/2,f'{name}  {v/1e3:,.0f}',ha='right',va='center',fontsize=6.2,color=(c if c!=CF else '#6F84B8') if c!=CI else '#1a1a1a')
    links.append(dict(side='into construction (hires)',node=name.replace('\n',' '),transitions=v,share=v/tin))
y=mid_top
for (name,v,c),(a,b) in zip(Rn,PR):
    h=v*S; ribbon(XM1,y,y-h,XR,a,b,c,0.42 if c==CI else (0.55 if c!=CN else 0.75)); y-=h
    ax.add_patch(Rectangle((XR,b),NW,a-b,fc=c,ec='none',zorder=2))
    lab=f'{name}  {v/1e3:,.0f}' if c!=CN else f'Net gain to\nconstruction  +{v/1e3:,.0f}'
    ax.text(XR+NW+0.008,(a+b)/2,lab,ha='left',va='center',fontsize=6.2,color=(c if c!=CF else '#6F84B8') if c!=CI else '#1a1a1a',fontweight='bold' if c==CN else 'normal')
    links.append(dict(side='out of construction (separations)' if c!=CN else 'net',node=name.replace('\n',' '),transitions=v,share=v/tin))
ax.add_patch(Rectangle((XM0,mid_bot),XM1-XM0,mid_top-mid_bot,fc=CON,ec='none',zorder=3))
ax.text((XM0+XM1)/2,mid_top+0.02,'Construction',ha='center',va='bottom',fontsize=7,fontweight='bold',color=CON)
ax.text(XL+NW/2,1.03,f'Hires into construction\n{tin/1e3:,.0f} thousand',ha='left',va='bottom',fontsize=6.5)
ax.text(XR+NW,1.03,f'Separations from construction\n{tout/1e3:,.0f} thousand',ha='right',va='bottom',fontsize=6.5)
# churn annotation on the same-MSA ribbons
a,b=PL[0]; ax.text(0.235,(a+b)/2-0.012,'Moves between construction\nemployers in the same MSA',ha='center',va='center',fontsize=6.2,color='white',fontweight='bold')
a,b=PL[1]; ax.text(0.235,(a+b)/2-0.03,'Moves between construction\nemployers in different areas',ha='center',va='center',fontsize=6.2,color='#1a1a1a')
ax.set_xlim(0,1); ax.set_ylim(mid_bot-0.02 if mid_bot<PL[-1][1] else PL[-1][1]-0.02,1.1)
None
SD['Fig3a']=pd.DataFrame(links)
SD['Fig3a']=pd.DataFrame(links)
# ---------- b: all 2SLS flow estimates in one panel, grouped by flow family
LT={'all':'#EEEEEE','ind':'#FBEAE4','con':'#E4E9F3'}
blocks=[('all','All job-to-job transitions','#333333',[('inflow_all_published','Hires into construction',False),('outflow_all_published','Departures from construction',False),('netflow_all_published','Net inflow',True)]),
        ('ind','With other industries',CI,[('entry_other_industries_all','Entry from other industries',False),('exit_other_industries_all','Exit to other industries',False),('net_entry_all','Net entry',True)]),
        ('con','Between construction employers',CON,[('switch_within_construction_same_msa','Within the same MSA',False),('switch_in_from_outside_msa_all','In from other areas',False),('switch_out_to_outside_msa_all','Out to other areas',False),('net_switch_all','Net, other areas',True)])]
axb=fig.add_axes([0.1,0.05,0.5,0.25]); yy=0; ys=[]; labs=[]; cols=[]; bold=[]; out=[]
for key,title,c,items in blocks:
    y0=yy
    for k,lab,isnet in items:
        r=res.loc[k]; cc=(CF if k.startswith('switch_in') or k.startswith('switch_out') or k=='net_switch_all' else c)
        axb.plot([r.ci_low,r.ci_high],[yy,yy],c=cc,lw=1.1,solid_capstyle='butt',zorder=2)
        axb.plot([r.ci_low,r.ci_high],[yy,yy],ls='',marker='|',ms=3.2,mew=1.0,c=cc,zorder=4)
        axb.plot(r.coefficient,yy,'D' if isnet else 'o',ms=3.6 if isnet else 3.4,c=cc,mec='white',mew=0.4,zorder=3)
        axb.text(1.01,yy,f'{r.coefficient:.1f}'.replace('-','−')+star(r.p_t_CR1),transform=axb.get_yaxis_transform(),fontsize=6.2,va='center',color=cc,fontweight='bold' if isnet else 'normal')
        ys.append(yy); labs.append(lab); cols.append(cc); bold.append(isnet)
        out.append(dict(block=title,flow=lab,coef=r.coefficient,se_CR1=r.se_CR1,p=r.p_t_CR1,ci_low=r.ci_low,ci_high=r.ci_high,first_stage_F=r.first_stage_F_CR1,obs=r.observations,msas=r.msas))
        yy-=1
    axb.axhspan(yy+0.5,y0+0.5,color=LT[key],lw=0,zorder=0)
    axb.text(-0.02,y0+0.6,title,transform=axb.get_yaxis_transform(),ha='right',va='bottom',fontsize=6.5,fontweight='bold',color=c)
    yy-=1.15
axb.set_yticks(ys); axb.set_yticklabels(labs); axb.tick_params(axis='y',length=0)
for t,c,bd in zip(axb.get_yticklabels(),cols,bold): t.set_color(c); t.set_fontweight('bold' if bd else 'normal')
axb.axvline(0,c=C['grey'],lw=0.6,ls=(0,(3,2))); axb.set_ylim(yy+0.5,1.2)
axb.set_xlabel('Job-to-job transitions per US$1 million of outlays')
SD['Fig3b']=pd.DataFrame(out)
# ---------- c: how much of the construction job gain came through job-to-job moves
st2=pd.read_csv(TAB/'state_2sls_all_specs.csv',dtype={'outcome':str})
emp=st2[(st2.spec=='Main (corrected): 48 states, CR0')&(st2.outcome=='23')].iloc[0].coef
hin,hout,hnet=res.loc['inflow_all_published'].coefficient,res.loc['outflow_all_published'].coefficient,res.loc['netflow_all_published'].coefficient
axc=fig.add_axes([0.7,0.05,0.25,0.25]); bh=0.62
Y=[3,2,1,0]
axc.barh(3,hin,bh,color=CON,alpha=0.35,lw=0)
axc.barh(2,hout,bh,left=hnet,color=CI,alpha=0.6,lw=0)
axc.barh(1,hnet,bh,color=CON,lw=0)
axc.barh(0,hnet,bh,color=CON,lw=0); axc.barh(0,emp-hnet,bh,left=hnet,fc='white',ec=CON,hatch='////',lw=0.8)
for y0,y1,xv in [(3,2,hin),(2,1,hnet),(1,0,hnet)]: axc.plot([xv,xv],[y0-bh/2,y1+bh/2],c=C['grey'],lw=0.6,ls=(0,(2,1.5)))
axc.text(hin+1,3,f'{hin:.1f}',va='center',ha='left',fontsize=6.5,color=CON)
axc.text(hin+1,2,f'−{hout:.1f}',va='center',ha='left',fontsize=6.5,color=CI)
axc.text(hnet+1,1,f'{hnet:.1f}',va='center',ha='left',fontsize=6.5,color=CON,fontweight='bold')
axc.text(emp+1,0,f'{emp:.1f}',va='center',ha='left',fontsize=6.5,color=CON,fontweight='bold')
axc.text(emp+11,0.0,f'{hnet/emp*100:.1f}% via job-to-job\nmoves; {100-hnet/emp*100:.1f}% from\nother hiring',va='center',ha='left',fontsize=6.2,color=CON,linespacing=1.15)
axc.set_yticks(Y); axc.set_yticklabels(['Job-to-job hires','Job-to-job departures','Net job-to-job inflow','Net construction jobs']); axc.tick_params(axis='y',length=0)
for t,c_ in zip(axc.get_yticklabels(),[CON,CI,CON,CON]): t.set_color(c_)
axc.get_yticklabels()[3].set_fontweight('bold')
axc.set_ylim(-0.6,3.6); axc.set_xlim(0,62); axc.set_xlabel('Workers per US$1 million of outlays')
SD['Fig3c']=pd.DataFrame({'component':['J2J hires into construction (MSA)','J2J departures from construction (MSA)','Net J2J inflow (MSA)','Net construction employment (state)','Net construction employment not accounted for by net J2J'],
                          'per_usd1m':[hin,hout,hnet,emp,emp-hnet]})
BOX={'a':(0,0.40,1,1),'b':(0,0,0.54,0.355),'c':(0.58,0,1,0.355)}
fit(fig,[(ax,(0.03,0.40,1,0.985)),(axb,BOX['b']),(axc,(0.58,0,1,0.355))])
for k in 'abc': plabel(fig,BOX[k],k)
print(check_layout(fig)); save(fig,OUT,'Fig3_worker_reallocation'); pickle.dump(SD,open(SDIR/'sd_fig3.pkl','wb'))
print('in',tin,'out',tout,'net',tin-tout, 'share',hnet/emp)
