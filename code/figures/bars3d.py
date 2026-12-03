"""3D square-prism bars on the oblique state map (replaces the spike/cone version).
Four bars per state (2022-2025) with a line linking the bar tops."""
import numpy as np
from matplotlib import colors
from matplotlib.collections import PolyCollection
from spikes import project, YEARS, Z_SCALE, rot
import os as _os
YEAR_COLORS=_os.environ.get('YEARCOL','#81B29A,#F2CC8F,#E07A5F,#9C6B98').split(',')
BAR_WIDTH=0.026; BAR_GAP=0.011; LINE_LIFT=0.012
def _shade(c,f): return np.clip(np.array(colors.to_rgb(c))*f,0,1)
def draw(ax,states,fill,employment,anchors,line_color='#111111'):
    verts,fills,ext=[],[],[]
    for fips,(ab,rings) in states.items():
        for ring in rings:
            v=project(ring[:,0],ring[:,1]); verts.append(v); fills.append(fill.get(fips,'#f2f2f2'))
    ax.add_collection(PolyCollection(verts,facecolors=fills,edgecolors='white',linewidths=0.35,zorder=1)); ext+=verts
    depth=lambda x,y: x*np.sin(rot)+y*np.cos(rot)
    order=sorted(anchors.items(),key=lambda kv: depth(*kv[1]),reverse=True)   # far states first
    z=2
    for fips,(ax_,ay_) in order:
        tops=[]
        polys,cols=[],[]
        for i,(yr,col) in enumerate(zip(YEARS,YEAR_COLORS)):
            h=employment.get((fips,yr),np.nan)
            if not np.isfinite(h): continue
            h=h/1000; w=BAR_WIDTH
            x0=ax_+(i-1.5)*(w+BAR_GAP)-w/2; y0=ay_-w/2
            c=np.array([[x0,y0],[x0+w,y0],[x0+w,y0+w],[x0,y0+w]])
            sides=[]
            for k in range(4):
                a,b=c[k],c[(k+1)%4]; xx=[a[0],b[0],b[0],a[0]]; yy=[a[1],b[1],b[1],a[1]]
                f=project(xx,yy,[0,0,h,h]); nrm=np.array([b[1]-a[1],-(b[0]-a[0])])
                sides.append((depth(np.mean(xx),np.mean(yy)),f,0.80 if abs(nrm[0])>abs(nrm[1]) else 1.0))
            sides.sort(key=lambda t:t[0],reverse=True)
            for _,f,s in sides: polys.append(f); cols.append(_shade(col,s))
            top=project(c[:,0],c[:,1],[h]*4); polys.append(top); cols.append(_shade(col,1.0)+(1-_shade(col,1.0))*0.35)
            tops.append(project([x0+w/2],[y0+w/2],[h])[0])
        if not polys: continue
        ax.add_collection(PolyCollection(polys,facecolors=cols,edgecolors=[_shade(c_,0.7) for c_ in cols],linewidths=0.12,zorder=z)); ext+=polys
        if len(tops)>1:
            import matplotlib.patheffects as pe
            t=np.array(tops); t[:,1]+=LINE_LIFT   # float the line just above the bar tops so it does not cover them
            ax.plot(t[:,0],t[:,1],c=line_color,lw=0.8,zorder=z+0.5,solid_capstyle='round',
                    path_effects=[pe.Stroke(linewidth=1.4,foreground='white'),pe.Normal()])
            ax.scatter(t[:,0],t[:,1],s=3,c=line_color,zorder=z+0.6,edgecolors='white',linewidths=0.3)
        z+=1
    allc=np.concatenate(ext); return allc.min(axis=0),allc.max(axis=0)
