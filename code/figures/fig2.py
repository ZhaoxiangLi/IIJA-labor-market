import os; os.environ['FIGFONT']='1.0'
import sys,os; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); sys.path.insert(0,str(Path(__file__).resolve().parent)); from paths import *
from style import *; import pandas as pd, numpy as np, pickle
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
from matplotlib.lines import Line2D
OUT=str(FIG); SD={}
m=pd.read_csv(STATE/'state_year_model_data_48.csv.gz',dtype={'state_fips':str,'industry_code':str})
res=pd.read_csv(TAB/'state_2sls_all_specs.csv',dtype={'outcome':str})
main=res[res.spec=='Main (corrected): 48 states, CR0'].set_index('outcome')
GR={'Direct':['23'],'Indirect':['22','42','48-49'],'Induced':['44-45','71','72','81']}
COL={'Direct':'#3C5488','Indirect':'#D9943A','Induced':'#00A087'}
LIGHT={'Direct':'#E4E9F3','Indirect':'#F8EBD9','Induced':'#DDF1EC'}
GREY='#9A9A9A'
FW,FH=180,138
fig=plt.figure(figsize=(FW*MM,FH*MM))
BOX={'a':(0,0.555,1,1),'b':(0,0,0.43,0.5),'c':(0.48,0,1,0.5)}
# ================= a: mechanism schematic (flat, icon-based) =================
from matplotlib.patches import Rectangle, Polygon as Poly, Arc, Wedge
pa=[BOX['a'][0],BOX['a'][1],BOX['a'][2]-BOX['a'][0],BOX['a'][3]-BOX['a'][1]-0.035]
ax=fig.add_axes(pa); ax.axis('off'); XM=FW*pa[2]; YM=FH*pa[3]; ax.set_xlim(0,XM); ax.set_ylim(0,YM); ax.set_aspect('equal')
Z=5
def badge(cx,cy,r,g):
    ax.add_patch(Circle((cx,cy),r,fc=LIGHT[g] if g in LIGHT else '#EEEEEE',ec=COL.get(g,GREY),lw=1.1,zorder=Z))
def bridge(cx,cy,s,c):
    dk=cy+0.12*s
    ax.add_patch(Rectangle((cx-0.9*s,dk),1.8*s,0.17*s,fc=c,ec='none',zorder=Z+3))
    for xx in np.linspace(-0.7,0.6,6): ax.add_patch(Rectangle((cx+xx*s,dk+0.07*s),0.12*s,0.03*s,fc='white',ec='none',zorder=Z+4))
    R0=0.62*s; ccy=dk-0.62*s
    ax.add_patch(Arc((cx,ccy),2*R0,2*R0*0.95,theta1=0,theta2=180,ec=c,lw=1.8,zorder=Z+3))
    for xx in (-0.42,-0.21,0,0.21,0.42):
        yb=ccy+np.sqrt(max(0,R0**2-(xx*s)**2))*0.95
        ax.plot([cx+xx*s,cx+xx*s],[yb,dk],c=c,lw=0.8,zorder=Z+3)
    for xx in (-0.78,0.78): ax.add_patch(Rectangle((cx+xx*s-0.08*s,ccy-0.05*s),0.16*s,dk-ccy+0.05*s,fc=c,ec='none',zorder=Z+3))
    ax.add_patch(FancyBboxPatch((cx-0.98*s,ccy-0.13*s),1.96*s,0.08*s,boxstyle='round,pad=0,rounding_size=0.03',fc=c,ec='none',alpha=0.35,zorder=Z+2))
    # small crane above deck
    ax.plot([cx+0.45*s,cx+0.45*s],[dk+0.17*s,dk+0.75*s],c='#F2B134',lw=1.4,zorder=Z+3,solid_capstyle='round')
    ax.plot([cx+0.05*s,cx+0.7*s],[dk+0.75*s,dk+0.75*s],c='#F2B134',lw=1.4,zorder=Z+3,solid_capstyle='round')
    ax.plot([cx+0.12*s,cx+0.12*s],[dk+0.75*s,dk+0.52*s],c='#F2B134',lw=0.7,zorder=Z+3)
    ax.add_patch(Rectangle((cx+0.04*s,dk+0.42*s),0.16*s,0.1*s,fc='#F2B134',ec='none',zorder=Z+3))
def truck(cx,cy,s,c):
    ax.add_patch(FancyBboxPatch((cx-0.85*s,cy-0.22*s),1.0*s,0.62*s,boxstyle='round,pad=0,rounding_size=0.06',fc=c,ec='none',zorder=Z+2))
    ax.add_patch(Poly([[cx+0.2*s,cy-0.22*s],[cx+0.2*s,cy+0.28*s],[cx+0.55*s,cy+0.28*s],[cx+0.78*s,cy+0.02*s],[cx+0.78*s,cy-0.22*s]],closed=True,fc=c,ec='none',zorder=Z+2))
    ax.add_patch(Poly([[cx+0.28*s,cy+0.05*s],[cx+0.28*s,cy+0.21*s],[cx+0.52*s,cy+0.21*s],[cx+0.66*s,cy+0.05*s]],closed=True,fc='white',ec='none',zorder=Z+3))
    for xx in (-0.55,-0.2,0.5): ax.add_patch(Circle((cx+xx*s,cy-0.27*s),0.14*s,fc='white',ec=c,lw=1.3,zorder=Z+3))
    for i in range(3): ax.add_patch(Rectangle((cx-0.75*s+i*0.28*s,cy-0.05*s),0.2*s,0.3*s,fc='white',ec='none',alpha=0.35,zorder=Z+3))
def store(cx,cy,s,c):
    ax.add_patch(Rectangle((cx-0.7*s,cy-0.6*s),1.4*s,0.78*s,fc='white',ec=c,lw=1.1,zorder=Z+2))
    n=6; w=1.56*s/n
    for i in range(n):
        x0=cx-0.78*s+i*w
        ax.add_patch(Rectangle((x0,cy+0.18*s),w,0.26*s,fc=c if i%2==0 else 'white',ec=c,lw=0.6,zorder=Z+3))
        ax.add_patch(Wedge((x0+w/2,cy+0.18*s),w/2,180,360,fc=c if i%2==0 else 'white',ec=c,lw=0.6,zorder=Z+3))
    ax.add_patch(Poly([[cx-0.86*s,cy+0.44*s],[cx+0.86*s,cy+0.44*s],[cx+0.7*s,cy+0.6*s],[cx-0.7*s,cy+0.6*s]],closed=True,fc=c,ec='none',zorder=Z+3))
    ax.add_patch(Rectangle((cx+0.12*s,cy-0.6*s),0.34*s,0.5*s,fc=c,ec='none',alpha=0.85,zorder=Z+3))
    ax.add_patch(Rectangle((cx-0.55*s,cy-0.32*s),0.5*s,0.28*s,fc=c,ec='none',alpha=0.35,zorder=Z+3))
def factory(cx,cy,s,c):
    ax.add_patch(Rectangle((cx-0.75*s,cy-0.55*s),1.5*s,0.55*s,fc=c,ec='none',zorder=Z+2))
    pts=[[cx-0.75*s,cy]]; 
    for i in range(3):
        x0=cx-0.75*s+i*0.5*s; pts+=[[x0,cy+0.35*s],[x0+0.5*s,cy]]
    ax.add_patch(Poly(pts+[[cx+0.75*s,cy]],closed=True,fc=c,ec='none',zorder=Z+2))
    ax.add_patch(Rectangle((cx+0.42*s,cy),0.18*s,0.75*s,fc=c,ec='none',zorder=Z+2))
    for i,(dx,dy,r) in enumerate([(0.55,0.95,0.11),(0.72,1.12,0.14)]): ax.add_patch(Circle((cx+dx*s,cy+dy*s),r*s,fc=c,ec='none',alpha=0.4,zorder=Z+2))
    for i in range(3): ax.add_patch(Rectangle((cx-0.6*s+i*0.45*s,cy-0.38*s),0.25*s,0.2*s,fc='white',ec='none',zorder=Z+3))
def coin(cx,cy,r):
    for k,dy in enumerate([-0.18,-0.09,0.0]): ax.add_patch(Circle((cx,cy+dy*r*3),r,fc='#2B2B2B' if k==2 else '#555555',ec='white',lw=0.8,zorder=Z+2+k))
    ax.text(cx,cy,'$',ha='center',va='center',color='white',fontsize=11,fontweight='bold',zorder=Z+6)
def person(cx,cy,s,c):
    ax.add_patch(Circle((cx,cy+0.42*s),0.17*s,fc=c,ec='white',lw=0.6,zorder=Z+4))
    ax.add_patch(FancyBboxPatch((cx-0.24*s,cy-0.28*s),0.48*s,0.5*s,boxstyle='round,pad=0,rounding_size=0.2',mutation_aspect=1,fc=c,ec='white',lw=0.6,zorder=Z+4))
def flow(p0,p1,c,lw=2.2,rad=0.0,ls='-'):
    ax.add_patch(FancyArrowPatch(p0,p1,arrowstyle='-|>,head_length=3.2,head_width=2.2',mutation_scale=1,color=c,lw=lw,ls=ls,
                 connectionstyle=f'arc3,rad={rad}',shrinkA=0,shrinkB=0,capstyle='round',joinstyle='round',zorder=3))
# state boundary
L,R_,B,T=29,XM-25,2.5,YM-2.5
ax.add_patch(FancyBboxPatch((L,B),R_-L,T-B,boxstyle='round,pad=0,rounding_size=4',fc='#F5F6F8',ec='#B8BEC6',lw=0.9,ls=(0,(4,2.5)),zorder=1))
ax.text(L+3,T-3.2,'STATE LABOR MARKET',fontsize=6.2,color='#7A818A',fontweight='bold',va='center',ha='left')
r=8.2
# nodes
P0=(13,YM/2); PD=(L+24,YM/2); PI=(L+73,YM-17); PU=(L+73,17); PX=(XM-12,YM-17)
coin(*P0,5.4)
ax.text(P0[0],P0[1]-10.5,'IIJA outlays',ha='center',va='center',fontsize=7,fontweight='bold',color='#2B2B2B')
ax.text(P0[0],P0[1]-15.6,'federal payments\nto contractors',ha='center',va='center',fontsize=6.2,color='#555555',linespacing=1.15)
badge(*PD,r+1.5,'Direct'); bridge(PD[0],PD[1]-0.6,6.6,COL['Direct'])
badge(*PI,r,'Indirect'); truck(PI[0],PI[1]+0.3,6.2,COL['Indirect'])
badge(*PU,r,'Induced'); store(PU[0],PU[1]+0.4,6.0,COL['Induced'])
ax.add_patch(Circle(PX,r,fc='white',ec=GREY,lw=0.9,ls=(0,(3,2)),zorder=Z)); factory(PX[0],PX[1]-0.6,5.6,GREY)
# node labels
def nlabel(p,dy,title,sub,c,ha='center',dx=0):
    ax.text(p[0]+dx,p[1]+dy,title,ha=ha,va='center',fontsize=7,fontweight='bold',color=c,zorder=Z+5)
    ax.text(p[0]+dx,p[1]+dy-4.9,sub,ha=ha,va='center',fontsize=6.2,color='#4A4A4A',zorder=Z+5,linespacing=1.15)
nlabel(PD,-(r+1.5)-3.6,'Direct · construction','project delivery on site',COL['Direct'])
nlabel(PI,1.6,'Indirect · local suppliers','utilities, wholesale trade,\ntransportation & warehousing',COL['Indirect'],ha='left',dx=r+2.2)
nlabel(PU,1.6,'Induced · consumer services','retail, food & lodging,\nrecreation, personal services',COL['Induced'],ha='left',dx=r+2.2)
ax.text(PX[0],PX[1]-r-3.4,'Out-of-state\nmanufacturers',ha='center',va='center',fontsize=6.2,color='#6E6E6E',linespacing=1.15)
# flows
flow((P0[0]+6.2,P0[1]),(PD[0]-r-2.4,PD[1]),'#2B2B2B',lw=2.6)
flow((PD[0]+r*0.85,PD[1]+r*0.75),(PI[0]-r-0.8,PI[1]-1.0),COL['Indirect'],rad=-0.18)
flow((PD[0]+r*0.85,PD[1]-r*0.75),(PU[0]-r-0.8,PU[1]+1.0),COL['Induced'],rad=0.18)
flow((PI[0]+r*0.6,PI[1]+r*0.85),(PX[0]-r*0.75,PX[1]+r*0.7),GREY,lw=1.3,ls=(0,(3,2)),rad=-0.22)
# flow annotations
mx=(PD[0]+PI[0])/2-2
ax.text(mx,PI[1]+5.6,'input purchases',ha='center',va='center',fontsize=6.2,color=COL['Indirect'],fontstyle='italic')
ax.text(mx+5.5,PU[1]-6.6,'wages spent locally',ha='center',va='center',fontsize=6.2,color=COL['Induced'],fontstyle='italic')

ax.text((PI[0]+PX[0])/2+2,PX[1]+15.8,'spending on imported inputs leaks out of state',ha='center',va='center',fontsize=6.2,color='#6E6E6E',fontstyle='italic',linespacing=1.15)
SD['Fig2a']=pd.DataFrame({'channel':['Direct','Indirect','Induced'],'industries':['Construction (23)','Utilities (22); Wholesale trade (42); Transportation and warehousing (48–49)','Retail trade (44–45); Arts, entertainment and recreation (71); Accommodation and food services (72); Other services (81)']})
# ================= b: employment index by channel =================
axb=fig.add_axes([0.1,0.1,0.3,0.3]); rows=[]
for k,codes in GR.items():
    g=m[m.industry_code.isin(codes)].groupby(['state_fips','year']).employment.sum(min_count=len(codes)).unstack().dropna()
    s=g.sum(); idx=100*s/s[2022]
    axb.plot(idx.index,idx.values,'-',c=COL[k],lw=1.4,zorder=2); axb.plot(idx.index,idx.values,'o',ms=3.6,c=COL[k],mec='white',mew=0.6,zorder=3)
    axb.text(2025.12,idx.values[-1]+{'Direct':0,'Induced':0.3,'Indirect':-0.3}[k],f'{k}\n+{idx.values[-1]-100:.1f}%',fontsize=6.5,color=COL[k],va='center',ha='left',fontweight='bold',linespacing=1.1)
    rows+=[dict(group=k,year=y,employment=s[y],index_2022_100=idx[y],n_states=g.shape[0]) for y in s.index]
axb.axhline(100,c=C['light'],lw=0.6,zorder=0); axb.set_xticks([2022,2023,2024,2025]); axb.set_xlim(2021.8,2025.15)
axb.set_ylabel('Employment index (2022 = 100)'); axb.set_ylim(99.5,107)
SD['Fig2b']=pd.DataFrame(rows)
# ================= c: 2SLS coefficients, channels and industries =================
axc=fig.add_axes([0.6,0.1,0.3,0.3])
items=[('Direct','DIRECT','Construction (direct)',True),
       ('Indirect','INDIRECT','Indirect channel',True),('Indirect','22','Utilities',False),('Indirect','42','Wholesale trade',False),('Indirect','48-49','Transportation & warehousing',False),
       ('Induced','INDUCED','Induced channel',True),('Induced','44-45','Retail trade',False),('Induced','71','Arts & recreation',False),('Induced','72','Accommodation & food',False),('Induced','81','Other services',False)]
y=[]; yy=0
for i,(g,code,lab,tot) in enumerate(items):
    if tot and i>0: yy-=0.7
    y.append(yy); yy-=1
y=np.array(y)
for g0 in ['Indirect','Induced']:
    ys=[yv for (g,_,_,_),yv in zip(items,y) if g==g0]
    axc.axhspan(min(ys)-0.45,max(ys)+0.45,color=LIGHT[g0],alpha=0.55,lw=0,zorder=0)
axc.axhspan(y[0]-0.45,y[0]+0.45,color=LIGHT['Direct'],alpha=0.55,lw=0,zorder=0)
for (g,code,lab,tot),yv in zip(items,y):
    r=main.loc[code]
    axc.plot([r.ci_low,r.ci_high],[yv,yv],c=COL[g],lw=1.6 if tot else 1.1,solid_capstyle='round',zorder=2)
    axc.plot(r.coef,yv,'D' if tot else 'o',ms=5 if tot else 4,c=COL[g],mec='white',mew=0.6,zorder=3)
    axc.text(1.02,yv,f'{r.coef:.1f}'.replace('-','−')+star(r.p),transform=axc.get_yaxis_transform(),fontsize=6.5,va='center',color=COL[g],fontweight='bold' if tot else 'normal')
axc.set_yticks(y); axc.set_yticklabels([it[2] for it in items])
for t,(g,_,_,tot) in zip(axc.get_yticklabels(),items): t.set_color(COL[g]); t.set_fontweight('bold' if tot else 'normal')
axc.axvline(0,c=C['grey'],lw=0.6,ls=(0,(3,2))); axc.set_ylim(y.min()-0.6,y.max()+0.6); axc.tick_params(axis='y',length=0)
axc.set_xlabel('Jobs per US$1 million of annual outlays')
axc.legend(handles=[Line2D([],[],marker='D',ls='',c=C['dark'],ms=4.5,label='Channel total'),Line2D([],[],marker='o',ls='',c=C['dark'],ms=4,label='Industry')],
           loc='lower left',bbox_to_anchor=(0.0,1.0),ncol=2,fontsize=6.5,handletextpad=0.3,columnspacing=1.2,borderaxespad=0.2)
SD['Fig2c']=main.loc[[i[1] for i in items],['coef','se','p','ci_low','ci_high','n','F']].reset_index()
fit(fig,[(axb,BOX['b']),(axc,BOX['c'])])
for k in 'abc': plabel(fig,BOX[k],k)
print(check_layout(fig)); save(fig,OUT,'Fig2_employment_effects'); pickle.dump(SD,open(SDIR/'sd_fig2.pkl','wb'))
