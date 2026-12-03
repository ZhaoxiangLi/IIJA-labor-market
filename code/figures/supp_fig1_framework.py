import os; os.environ['FIGFONT']='1.0'
import sys,os; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); sys.path.insert(0,str(Path(__file__).resolve().parent)); from paths import *
from style import *; import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Ellipse
OUT=str(FIG)
W,H=180,160; Y0=-17
fig=plt.figure(figsize=(W*MM,(H-Y0)*MM)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(Y0,H); ax.axis('off')
DK='#1a1a1a'; GR='#5f5f5f'; RED='#C0392B'
CS={'create':'#3C5488','realloc':'#E3876B','include':'#7E3F98','respond':'#00A087','treat':'#333333'}
def tint(c,a):
    import matplotlib.colors as mc; r=np.array(mc.to_rgb(c)); return tuple(1-(1-r)*a)
T=lambda x,y,s,**k: ax.text(x,y,s,**{**dict(fontsize=6,color=DK,va='center',ha='center',linespacing=1.18,zorder=6),**k})
def box(x0,y0,x1,y1,fc='white',ec='#9A9A9A',lw=0.6,r=1.4,z=3):
    ax.add_patch(FancyBboxPatch((x0,y0),x1-x0,y1-y0,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc,ec=ec,lw=lw,zorder=z))
def line(xs,ys,c='#2F5FA7',lw=0.9,ls='-',z=2): ax.plot(xs,ys,c=c,lw=lw,ls=ls,zorder=z,solid_capstyle='butt')
def arr(p0,p1,c='#2F5FA7',lw=0.9,ls='-',rad=0,ms=6,z=2):
    ax.add_patch(FancyArrowPatch(p0,p1,arrowstyle='-|>',mutation_scale=ms,color=c,lw=lw,ls=ls,zorder=z,shrinkA=0,shrinkB=0,connectionstyle=f'arc3,rad={rad}'))
LC='#2F5FA7'   # flow colour (as in the IFEPP schematic)
# ---------------- bands
BANDS=[('Data',128,152,'#F4F4F4'),('Measurement',101,128,'#EAEAEA'),('Causal\ndesign',64,101,'#DCDCDC'),('Transmission\nframework',22,64,'#CCCCCC'),('Policy\ninsights',Y0,22,'#C2C2C2')]
for name,y0,y1,c in BANDS:
    ax.add_patch(Rectangle((0,y0),W,y1-y0,fc=c,ec='none',zorder=0))
    T(5.2,(y0+y1)/2,name,rotation=90,fontsize=7,fontweight='bold')
T(W/2,H-4.0,'Transportation Infrastructure–Labor Transmission (TILT) framework',fontsize=8.5,fontweight='bold')
# ---------------- columns
TC=(12,52); cw=26; gap=(178-54-4*cw)/3
CX=[54+cw/2+i*(cw+gap) for i in range(4)]
K=['create','realloc','include','respond']
# ---------------- data icons (database cylinders)
def db(x,y,c,s=1.0):
    w,h,e=7.0*s,6.2*s,1.7*s
    ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,fc=c,ec='none',zorder=4))
    ax.add_patch(Ellipse((x,y-h/2),w,e*2,fc=c,ec='none',zorder=4))
    for yy in (y-h/2+h*0.36,y-h/2+h*0.72): ax.add_patch(Ellipse((x,yy),w,e*2,fc='none',ec='white',lw=0.6,zorder=5,theta1=180,theta2=360) if False else Ellipse((x,yy),w,e*2,fc='none',ec='none',zorder=5))
    for yy in (y-h/2+h*0.36,y-h/2+h*0.72):
        t=np.linspace(np.pi,2*np.pi,30); ax.plot(x+w/2*np.cos(t),yy+e*np.sin(t),c='white',lw=0.6,zorder=5)
    ax.add_patch(Ellipse((x,y+h/2),w,e*2,fc=tint(c,0.55),ec=c,lw=0.6,zorder=5))
SRC=[(22,'USAspending','IIJA award\nfunding records','#4A4A4A'),(42,'FHWA','apportionment\nnotices','#4A4A4A'),
     (CX[0]-6.5,'BLS QCEW','state industry\nemployment',CS['create']),(CX[0]+7.5,'Census ACS','county\ncovariates',CS['create']),
     ((CX[1]+CX[2])/2,'LEHD J2J','job-to-job flows\nby origin and race',CS['realloc']),(CX[3],'Revelio Labs','job postings\nand salaries',CS['respond'])]
iy=140.0
for x,n,sub,c in SRC:
    db(x,iy,c); T(x,iy+7.4,n,fontsize=6.2,fontweight='bold',color=c); T(x,iy-7.2,sub,fontsize=5.2,color=GR,va='top')
# ---------------- measurement boxes
my0,my1=102.5,116
MB=[((13,31),'Realized\noutlays','payments made,\nnot committed'),((33,51),'Formula\napportionment','statutory\nhighway formula')]
for (x0,x1),t1,t2 in MB:
    box(x0,my0,x1,my1); T((x0+x1)/2,my1-3.6,t1,fontsize=5.8,fontweight='bold'); T((x0+x1)/2,my0+3.6,t2,fontsize=5.0,color=GR)
MC=[('Employment by\nindustry + controls','employment and\nsocioeconomic controls'),('Construction\nhires and departures','entry vs switching\nbetween employers'),
    ('Flows by race','race-specific hires\nand departures'),('Firm–quarter\npanel','recipients and\nnon-recipients')]
for x,(t1,t2),k in zip(CX,MC,K):
    box(x-cw/2,my0,x+cw/2,my1,ec=tint(CS[k],0.6),lw=0.7); T(x,my1-3.8,t1,fontsize=5.8,fontweight='bold',color=CS[k]); T(x,my0+3.7,t2,fontsize=5.0,color=GR)
# data -> measurement arrows with red method labels
top=iy-12.0   # below source sub-label
def red(x,y,s,ha='left'): T(x,y,s,fontsize=5.2,color=RED,fontweight='bold',ha=ha)
arr((22,top),(22,my1)); arr((42,top),(42,my1))
red(23.2,(top+my1)/2,'timing\ncorrection'); red(43.2,(top+my1)/2,'FY2021\nshares')
x1,x2=SRC[2][0],SRC[3][0]; sp=top-4.0
line([x1,x1],[top,sp],c=LC); line([x2,x2],[top,sp],c=LC); line([x1,x2],[sp,sp],c=LC); arr((CX[0],sp),(CX[0],my1))
red(CX[0]+1.2,(sp+my1)/2,'suppression rules',ha='left')
xl=SRC[4][0]; line([xl,xl],[top,sp],c=LC); line([CX[1],CX[2]],[sp,sp],c=LC); arr((CX[1],sp),(CX[1],my1)); arr((CX[2],sp),(CX[2],my1))
red(xl,(sp+my1)/2,'origin–destination decomposition',ha='center')
arr((CX[3],top),(CX[3],my1)); red(CX[3]+1.2,(top+my1)/2,'award–firm\nlinkage')
# ---------------- causal design: identification bar with the four estimations attached below
by0,by1=89.5,98.5
box(12,by0,178,by1,fc='white',ec='#333333',lw=0.8,r=1.6)
T(32,(by0+by1)/2,'Identification',fontsize=6.4,fontweight='bold')
T(115,(by0+by1)/2,'realized outlays instrumented by statutory formula apportionments; firm analysis uses the timing of the first outlay',fontsize=5.6,style='italic')
for x in (22,42): arr((x,my0),(x,by1))
for x in CX: arr((x,my0),(x,by1))
ey0,ey1=71,87.5
box(13,ey0,51,ey1,fc='white',ec='#9A9A9A'); T(32,ey1-4.0,'Validity checks',fontsize=5.9,fontweight='bold'); T(32,ey0+5.0,'instrument strength;\nplacebo tests on\npre-IIJA trends',fontsize=5.1,color=GR)
arr((32,by0),(32,ey1))
EB=[('State 2SLS','employment response\nby channel'),('MSA 2SLS','decomposition of\njob-to-job flows'),('MSA 2SLS by race','flows relative to\ngroup size'),('Matched stacked DiD','recipients vs matched\nfirms around first outlay')]
for x,(t1,t2),k in zip(CX,EB,K):
    box(x-cw/2,ey0,x+cw/2,ey1,fc='#8E8E8E',ec='#7a7a7a',lw=0.6); T(x,ey1-4.0,t1,fontsize=6,fontweight='bold',color='white'); T(x,ey0+4.6,t2,fontsize=5.1,color='white')
    arr((x,by0),(x,ey1))
# ---------------- concept icons
def person(x,y,sc,c):
    ax.add_patch(Circle((x,y+1.5*sc),1.0*sc,fc=c,ec='none',zorder=7)); ax.add_patch(Ellipse((x,y-0.8*sc),3.0*sc,2.8*sc,fc=c,ec='none',zorder=7))
def icon(k,x,y,c,r=4.3):
    ax.add_patch(Circle((x,y),r,fc=tint(c,0.15),ec='none',zorder=5)); g=r/5.2
    if k=='create':
        for dx,h in [(-2.4,3.2),(0,5.2),(2.4,4.0)]: ax.add_patch(Rectangle((x+(dx-0.9)*g,y-2.8*g),1.8*g,h*g,fc=c,ec='none',zorder=7))
        ax.plot([x-3.8*g,x+3.8*g],[y-2.9*g]*2,c=c,lw=0.6,zorder=7)
    elif k=='realloc':
        for dx in (-2.9,2.9): ax.add_patch(Rectangle((x+(dx-1.3)*g,y+0.5*g),2.6*g,2.4*g,fc=c,ec='none',zorder=7))
        ax.add_patch(FancyArrowPatch((x-1.4*g,y+1.7*g),(x+1.4*g,y+1.7*g),arrowstyle='<|-|>',mutation_scale=3,color=c,lw=0.5,zorder=7))
        ax.add_patch(Circle((x-2.2*g,y-2.3*g),1.1*g,fc='none',ec=c,lw=0.5,ls=(0,(1.2,0.8)),zorder=7))
        ax.add_patch(FancyArrowPatch((x-1.0*g,y-2.3*g),(x+2.4*g,y-0.2*g),arrowstyle='-|>',mutation_scale=3,color=c,lw=0.6,zorder=7))
    elif k=='include':
        person(x-2.5*g,y-0.7*g,0.7*g,tint(c,0.6)); person(x+2.5*g,y-0.7*g,0.7*g,tint(c,0.6)); person(x,y+0.1*g,0.9*g,c)
    else:
        ax.add_patch(Rectangle((x-3.6*g,y-3.0*g),3.4*g,5.6*g,fc=c,ec='none',zorder=7))
        for wy in (-1.9,-0.3,1.3):
            for wx in (-3.0,-1.6): ax.add_patch(Rectangle((x+wx*g,y+wy*g),0.8*g,0.7*g,fc='white',ec='none',zorder=8))
        ax.plot([x+0.5*g,x+1.7*g,x+2.6*g,x+3.8*g],[y-2.6*g,y-1.4*g,y-1.9*g,y+1.0*g],c=c,lw=0.7,zorder=7,solid_capstyle='round')
# ---------------- transmission framework: four linked stages
sy0,sy1=32,61
ST=[('1  Job creation','Where do new jobs\nappear?','direct · indirect · induced'),('2  Reallocation','How much of job creation\ncomes from job-to-job moves?','moves vs other hiring'),
    ('3  Inclusion','Which workers enter\nconstruction?','net inflows by race'),('4  Private response','How do recipient firms\nrecruit and set wages?','postings · salaries')]
for x,(t1,t2,t3),k in zip(CX,ST,K):
    c=CS[k]; box(x-cw/2-1,sy0,x+cw/2+1,sy1,fc='white',ec=c,lw=0.9)
    ax.add_patch(FancyBboxPatch((x-cw/2-1,sy1-5.6),cw+2,5.6,boxstyle='round,pad=0,rounding_size=1.4',fc=c,ec='none',zorder=4))
    ax.add_patch(Rectangle((x-cw/2-1,sy1-5.6),cw+2,2.0,fc=c,ec='none',zorder=4))
    T(x,sy1-2.8,t1,fontsize=6.2,fontweight='bold',color='white')
    icon(k,x,sy1-11.6,c)
    T(x,sy0+10.0,t2,fontsize=5.4,color=DK)
    T(x,sy0+3.0,t3,fontsize=5.0,color=c,style='italic')
    arr((x,ey0),(x,sy1))
T(32,sy0+17,'From payment to\nlabor market\nadjustment',fontsize=6.4,fontweight='bold',color=DK)
arr((46.5,sy0+17),(CX[0]-cw/2-1.6,sy0+17),c=DK,lw=1.0)
T(32,sy0+3,'one causal design\nacross three scales',fontsize=5.4,color=GR)
LK='#444444'
arr((CX[0]+3,sy0),(CX[1]-3,sy0),c=LK,rad=0.32,lw=0.9); T((CX[0]+CX[1])/2,sy0-1.6,'decompose new jobs',fontsize=5.1,style='italic',color=LK)
arr((CX[1]+3,sy0),(CX[2]-3,sy0),c=LK,rad=0.32,lw=0.9); T((CX[1]+CX[2])/2,sy0-1.6,'who fills them?',fontsize=5.1,style='italic',color=LK)
fy=24.6; FC=CS['respond']
line([CX[3],CX[3]],[sy0,fy],c=FC,ls=(0,(2.5,1.5))); line([CX[3],CX[1]],[fy,fy],c=FC,ls=(0,(2.5,1.5))); arr((CX[1],fy),(CX[1],sy0-0.2),c=FC,ls=(0,(2.5,1.5)),ms=5.5)
T((CX[2]+CX[3])/2+2,fy+1.6,'vacancies and wage offers',fontsize=5.1,style='italic',color=FC)
# ---------------- policy insights
iy0,iy1=4.5,18.5
def chips(x,y,ks):
    for j,kk in enumerate(ks): ax.add_patch(Circle((x-j*3.4,y),1.35,fc=CS[kk],ec='white',lw=0.4,zorder=7)); T(x-j*3.4,y,str(K.index(kk)+1),fontsize=4.6,color='white',fontweight='bold',zorder=8)
INS=[((53,113.7),'Net job yield','jobs added by public outlays once\nreallocation among employers is netted out',['realloc','create']),
     ((118.3,146.3),'Inclusive access','who new demand draws\ninto infrastructure work',['include','realloc']),
     ((151,179),'Firm follow-through','how recipient firms adjust\nhiring and wage offers',['respond'])]
for (x0,x1),t1,t2,ks in INS:
    box(x0,iy0,x1,iy1,fc='white',ec='#333333',lw=0.7)
    T(x0+2.4,iy1-3.4,t1,fontsize=6.2,fontweight='bold',ha='left')
    T((x0+x1)/2,iy0+4.6,t2,fontsize=5.1,color=GR)
    chips(x1-2.6,iy1-3.4,ks)
    arr(((x0+x1)/2,iy0),((x0+x1)/2,iy0-4.4),c='#333333',lw=0.9,ms=5.5)
gy0,gy1=Y0+2.5,0.1
box(53,gy0,179,gy1,fc='#2B3550',ec='none',r=1.6)
T(116,gy1-4.3,'Designing and pacing public infrastructure investment',fontsize=6.6,fontweight='bold',color='white')
T(116,gy0+4.3,'evaluate programs by realized outlays and net labor absorption; align disbursement with local labor supply and workforce pathways',fontsize=5.2,color='#DDE2EE')
T(32,(iy0+iy1)/2,'What the framework\ninforms',fontsize=6.2,fontweight='bold',color=DK)
arr((45.5,(iy0+iy1)/2),(52.4,(iy0+iy1)/2),c=DK,lw=1.0)
print(check_layout(fig)); save(fig,OUT,'SuppFig1_framework')
