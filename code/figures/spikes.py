"""3D spike map helper (orthographic oblique view, EPSG:5070 equal-area Albers).
Adapted from the authors' plot_state_funding_employment_spikes.py without geopandas."""
import numpy as np, pandas as pd, os
from matplotlib import colors
from matplotlib.collections import PolyCollection
from dbf import read_dbf
A=6378137.0; E2=0.00669438002290; E=np.sqrt(E2)
def _q(ph): s=np.sin(ph); return (1-E2)*(s/(1-E2*s*s)-(1/(2*E))*np.log((1-E*s)/(1+E*s)))
def _m(ph): s=np.sin(ph); return np.cos(ph)/np.sqrt(1-E2*s*s)
P1,P2,P0,L0=np.radians(29.5),np.radians(45.5),np.radians(23.0),np.radians(-96.0)
_n=(_m(P1)**2-_m(P2)**2)/(_q(P2)-_q(P1)); _C=_m(P1)**2+_n*_q(P1); _r0=A*np.sqrt(_C-_n*_q(P0))/_n
def albers5070(lon,lat):
    rho=A*np.sqrt(_C-_n*_q(np.radians(lat)))/_n; th=_n*(np.radians(lon)-L0)
    return rho*np.sin(th), _r0-rho*np.cos(th)
def inside(pt,ring):
    x,y=pt; xs,ys=ring[:,0],ring[:,1]; xj,yj=np.roll(xs,1),np.roll(ys,1)
    c=((ys>y)!=(yj>y))&(x<(xj-xs)*(y-ys)/(yj-ys+1e-30)+xs); return c.sum()%2==1
YEARS=[2022,2023,2024,2025]
YEAR_COLORS=['#F7B05B','#E8861F','#C4500B','#7A2E0B']
ELEVATION=35; ROT=-9; BAR_WIDTH=0.036; BAR_GAP=0.005; Z_SCALE=0.00125
rot=np.deg2rad(ROT); elev=np.deg2rad(ELEVATION)
def project(x,y,z=0):
    x,y,z=np.asarray(x,float),np.asarray(y,float),np.asarray(z,float)
    xr=x*np.cos(rot)-y*np.sin(rot); yr=x*np.sin(rot)+y*np.cos(rot)
    return np.column_stack([np.ravel(xr),np.ravel(yr*np.sin(elev)+z*Z_SCALE)])
def load_states(shp_dir,read_shp):
    dbf=read_dbf(shp_dir+'us_mainland_state.dbf'); shp=read_shp(shp_dir+'us_mainland_state.shp')
    out={}
    for (i,r),parts in zip(dbf.iterrows(),shp):
        rings=[]
        for p in parts:
            if len(p)<4: continue
            step=max(1,len(p)//400)
            q=p[::step]; x,y=albers5070(q[:,0],q[:,1]); rings.append(np.column_stack([x,y])/1e6)
        out[r.STATEFP]=(r.STUSPS,rings)
    return out
def draw(ax,states,fill,employment,anchors,missing_color=None):
    verts,fills,extents=[],[],[]
    for fips,(ab,rings) in states.items():
        for ring in rings:
            v=project(ring[:,0],ring[:,1]); verts.append(v); fills.append(fill.get(fips,'#f2f2f2'))
    ax.add_collection(PolyCollection(verts,facecolors=fills,edgecolors='white',linewidths=0.35)); extents+=verts
    bars=[]
    for fips,(ax_,ay_) in anchors.items():
        for i,(yr,col) in enumerate(zip(YEARS,YEAR_COLORS)):
            h=employment.get((fips,yr),np.nan)
            if not np.isfinite(h): continue
            dx=(i-1.5)*(BAR_WIDTH+BAR_GAP); x=ax_+dx-BAR_WIDTH/2; y=ay_-BAR_WIDTH/2
            bars.append((x*np.sin(rot)+y*np.cos(rot),x,y,h/1000,col))
    for _,x,y,h,col in sorted(bars,reverse=True):
        cx,cy,r=x+BAR_WIDTH/2,y+BAR_WIDTH/2,BAR_WIDTH/2; th=np.linspace(0,2*np.pi,19); rgb=np.array(colors.to_rgb(col)); seg=[]
        for a,b in zip(th[:-1],th[1:]):
            xx=[cx+r*np.cos(a),cx+r*np.cos(b),cx]; yy=[cy+r*np.sin(a),cy+r*np.sin(b),cy]
            face=project(xx,yy,[0,0,h]); light=.80+.20*np.cos((a+b)/2-2.2)
            seg.append((np.sin(rot)*np.mean(xx)+np.cos(rot)*np.mean(yy),face,np.clip(rgb*light,0,1)))
        seg.sort(key=lambda t:t[0],reverse=True)
        ax.add_collection(PolyCollection([s[1] for s in seg],facecolors=[s[2] for s in seg],edgecolors='none',linewidths=0)); extents+=[s[1] for s in seg]
    allc=np.concatenate(extents); return allc.min(axis=0),allc.max(axis=0)
