import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np, struct, os
import logging; logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
mpl.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','Liberation Sans','DejaVu Sans'],
 'font.size':7,'axes.titlesize':7,'axes.labelsize':7,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.5,
 'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.major.size':2.5,'ytick.major.size':2.5,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','figure.dpi':150,'savefig.dpi':600,
 'axes.edgecolor':'#333333','xtick.color':'#333333','ytick.color':'#333333','axes.labelcolor':'#1a1a1a','text.color':'#1a1a1a','lines.linewidth':1,
 'legend.frameon':False,
 'mathtext.fontset':'custom','mathtext.rm':'sans','mathtext.it':'sans:italic','mathtext.bf':'sans:bold'})
MM=1/25.4
# ---- global font enlargement: every explicit or default font size is multiplied by FONT_SCALE
FONT_SCALE=float(os.environ.get('FIGFONT','1.0'))
import matplotlib.text as _mt, matplotlib.legend as _ml
_orig_sfs=_mt.Text.set_fontsize
def _sfs(self,fs):
    if isinstance(fs,(int,float)): fs=fs*FONT_SCALE
    return _orig_sfs(self,fs)
_mt.Text.set_fontsize=_sfs; _mt.Text.set_size=_sfs
_orig_li=_ml.Legend.__init__
def _li(self,*a,**k):
    fs=k.get('fontsize',None)
    if fs is None and k.get('prop') is None: fs=mpl.rcParams['legend.fontsize']
    if isinstance(fs,(int,float)): k['fontsize']=fs*FONT_SCALE
    return _orig_li(self,*a,**k)
_ml.Legend.__init__=_li
mpl.rcParams['font.size']=7*FONT_SCALE
# Okabe-Ito colour-blind-safe palette
OI={'black':'#000000','orange':'#E69F00','sky':'#56B4E9','green':'#009E73','yellow':'#F0E442','blue':'#0072B2','vermillion':'#D55E00','purple':'#CC79A7'}
C={'direct':OI['blue'],'indirect':OI['orange'],'induced':OI['green'],'grey':'#8c8c8c','light':'#d9d9d9','dark':'#333333','red':OI['vermillion'],'blue2':OI['sky'],'purple':OI['purple']}
RACE={'A1':('White',OI['blue']),'A2':('Black',OI['vermillion']),'A3':('American Indian\nor Alaska Native',OI['purple']),'A4':('Asian',OI['orange']),'A5':('Native Hawaiian or\nPacific Islander',OI['sky']),'A7':('Two or more races',OI['green'])}
def panel_label(ax,l,x=-0.16,y=1.06):
    ax.text(x,y,l,transform=ax.transAxes,fontsize=8,fontweight='bold',va='bottom',ha='left')
def star(p): return '***' if p<.01 else '**' if p<.05 else '*' if p<.1 else ''
SCALE=2.0   # uniform enlargement of the exported figures (layout, fonts and lines scale together)
def save(fig,out,name):
    os.makedirs(out,exist_ok=True)
    pdf=f'{out}/{name}.pdf'; fig.savefig(pdf,bbox_inches='tight')
    if SCALE!=1:
        import pypdf
        w=pypdf.PdfWriter(clone_from=pdf)
        for pg in w.pages: pg.scale_by(SCALE)
        with open(pdf,'wb') as f: w.write(f)
    png=f'{out}/{name}.png'; fig.savefig(png,dpi=600*SCALE,bbox_inches='tight')
    from PIL import Image
    im=Image.open(png); im.load(); im.save(png,dpi=(600,600))
    # ---- submission set at final print size (nature-figure skill): SVG (editable text), PDF (TrueType), TIFF 600 dpi
    sub=f'{out}/submission'; os.makedirs(sub,exist_ok=True)
    fig.savefig(f'{sub}/{name}.pdf',bbox_inches='tight',pad_inches=0)
    svg=f'{sub}/{name}.svg'; fig.savefig(svg,bbox_inches='tight',pad_inches=0)
    t=open(svg,encoding='utf8').read()
    import re as _re
    t=_re.sub(r"font-family:\s*'?Liberation Sans'?",'font-family:Arial, Helvetica, sans-serif',t)
    t=t.replace('font-family="Liberation Sans"','font-family="Arial, Helvetica, sans-serif"')
    open(svg,'w',encoding='utf8').write(t)
    tif=f'{sub}/{name}.tiff'; fig.savefig(tif,dpi=600,bbox_inches='tight',pad_inches=0,pil_kwargs={'compression':'tiff_lzw'})
    # font-size audit at final size
    import json
    fig.canvas.draw()
    fs=[round(x.get_fontsize(),2) for x in fig.findobj(mpl.text.Text) if x.get_visible() and x.get_text().strip()]
    wmm=fig.get_size_inches()[0]*25.4
    json.dump({'width_mm':round(wmm,1),'font_min':min(fs),'font_max':max(fs),'n_text':len(fs),
               'over7':sorted(set(f for f in fs if f>7)),'under5':sorted(set(f for f in fs if f<5))},open(f'{sub}/{name}_audit.json','w'))
def read_shp(path):
    with open(path,'rb') as f: b=f.read()
    pos=100; shapes=[]
    while pos<len(b):
        rl=struct.unpack('>i',b[pos+4:pos+8])[0]*2; rec=b[pos+8:pos+8+rl]; pos+=8+rl
        st=struct.unpack('<i',rec[:4])[0]
        if st==0: shapes.append([]); continue
        npart,npt=struct.unpack('<2i',rec[36:44]); parts=list(struct.unpack(f'<{npart}i',rec[44:44+4*npart]))
        pts=np.frombuffer(rec[44+4*npart:44+4*npart+16*npt],dtype='<f8').reshape(-1,2)
        parts.append(npt); shapes.append([pts[parts[i]:parts[i+1]] for i in range(npart)])
    return shapes
def albers(lon,lat,lat1=29.5,lat2=45.5,lat0=37.5,lon0=-96):
    r=np.radians; n=(np.sin(r(lat1))+np.sin(r(lat2)))/2; Cc=np.cos(r(lat1))**2+2*n*np.sin(r(lat1))
    rho0=np.sqrt(Cc-2*n*np.sin(r(lat0)))/n; rho=np.sqrt(Cc-2*n*np.sin(r(lat)))/n; th=n*r(lon-lon0)
    return rho*np.sin(th), rho0-rho*np.cos(th)
def check_layout(fig):
    fig.canvas.draw(); r=fig.canvas.get_renderer(); W,H=fig.bbox.width,fig.bbox.height
    texts=[t for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip()]
    small=[(t.get_text()[:20],t.get_fontsize()) for t in texts if t.get_fontsize()<6*FONT_SCALE-1e-6]
    boxes=[(t,t.get_window_extent(r)) for t in texts]
    issues=[]
    for i in range(len(boxes)):
        t,b=boxes[i]
        if b.x0<-2 or b.y0<-2 or b.x1>W+2 or b.y1>H+2: issues.append(('OUTSIDE',t.get_text()[:30]))
        for j in range(i+1,len(boxes)):
            t2,b2=boxes[j]
            if b.overlaps(b2):
                ov=(min(b.x1,b2.x1)-max(b.x0,b2.x0))*(min(b.y1,b2.y1)-max(b.y0,b2.y0))
                if ov>4: issues.append(('OVERLAP',t.get_text()[:25],t2.get_text()[:25],round(ov)))
    if small: issues.append(('FONT<6pt',small[:6]))
    fams=set(t.get_fontname() for t in texts)
    if fams-{'Liberation Sans','Arial','Helvetica'}: issues.append(('FONT',fams))
    return issues
# ---- layout helpers: align panels by their outer (tight) bounding box rather than by axes frames
def fit(fig,groups,n=5):
    """groups: list of (ax or [axes], (x0,y0,x1,y1) in figure fraction). Moves/resizes axes so that the
    tight bbox of each group (tick labels, labels, titles, legends included) fills its box."""
    from matplotlib.transforms import Bbox
    for _ in range(n):
        fig.canvas.draw(); r=fig.canvas.get_renderer(); inv=fig.transFigure.inverted()
        for axs,box in groups:
            axs=list(axs) if isinstance(axs,(list,tuple)) else [axs]
            tb=Bbox.union([a.get_tightbbox(r) for a in axs]).transformed(inv)
            ps=[a.get_position() for a in axs]; P=Bbox.union(ps)
            l=P.x0-tb.x0; rr=tb.x1-P.x1; b=P.y0-tb.y0; t=tb.y1-P.y1
            nx0,ny0,nx1,ny1=box[0]+l,box[1]+b,box[2]-rr,box[3]-t
            sx=(nx1-nx0)/P.width; sy=(ny1-ny0)/P.height
            for a,p in zip(axs,ps):
                a.set_position([nx0+(p.x0-P.x0)*sx,ny0+(p.y0-P.y0)*sy,p.width*sx,p.height*sy])
def plabel(fig,box,l,dx=0.0,dy=0.0):
    fig.text(box[0]+dx,box[3]+dy,l,fontsize=8,fontweight='bold',va='top',ha='left')
def fit_row_equal(fig,axes,x0,x1,y0,y1,gap=0.03):
    """Fit a row of axes into [x0,x1]x[y0,y1] so that the outer bboxes tile the row AND all axes frames have equal width."""
    k=len(axes); w=(x1-x0-gap*(k-1))/k; boxes=[(x0+i*(w+gap),y0,x0+i*(w+gap)+w,y1) for i in range(k)]
    fit(fig,list(zip(axes,boxes)),n=3)
    for _ in range(3):
        ext=[(a.get_position().x0-b[0],b[2]-a.get_position().x1) for a,b in zip(axes,boxes)]
        A=(x1-x0-gap*(k-1)-sum(l+r for l,r in ext))/k; xs=x0; boxes=[]
        for l,r in ext: boxes.append((xs,y0,xs+l+A+r,y1)); xs+=l+A+r+gap
        fit(fig,list(zip(axes,boxes)),n=2)
    return boxes
