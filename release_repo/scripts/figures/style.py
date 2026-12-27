"""Shared publication styles, read-only data binding and figure preflight."""
from pathlib import Path
import sys, os, json, hashlib, warnings
import xml.etree.ElementTree as ET
sys.dont_write_bytecode=True
REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'results' / 'figures'
WORK = OUT / 'preview'
INPUT = REPO / 'results'
os.environ['SOURCE_DATE_EPOCH']='1798329600'
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Polygon, Patch
from matplotlib.lines import Line2D
from PIL import Image
warnings.filterwarnings('error',message=r'Glyph .* missing.*')
INK='#152C3B'; SUB='#395265'; LIGHT='#DAE3EA'; EDGE='#738492'
BLUE='#005E9E'; TEAL='#007865'; ORANGE='#BF5015'; PURPLE='#7B5198'
GOLD='#AB7300'; SKY='#3B89B4'; RED='#A43A55'
W=504
H=[1,4,16,32,96]; HL=['15 min','1 h','4 h','8 h','24 h']
MONTHS=['Mar','Apr','May','Jun','Jul']
LABEL='Fusion model'
FILES=['','fig1_architecture','fig2_baseline_rmse','fig3_ablation','fig4_error_window',
       'fig5_training_window','fig6_monthly_rolling','fig7_conformal_intervals','fig8_diagnostics']
T1='t01_metrics_by_horizon'
families = {x.name for x in font_manager.fontManager.ttflist}
FONT = next((f for f in ('Arial','Liberation Sans','DejaVu Sans') if f in families),'DejaVu Sans')
mpl.rcParams.update({
 'font.family':FONT,'font.size':9.5,'text.color':INK,'axes.labelcolor':INK,'axes.titlecolor':INK,
 'mathtext.fontset':'custom','mathtext.rm':FONT,'mathtext.it':FONT+':italic','mathtext.bf':FONT+':bold',
 'mathtext.sf':FONT,'mathtext.cal':FONT,'mathtext.tt':FONT,'mathtext.default':'it',
 'axes.labelsize':10.5,'axes.labelpad':6,'axes.edgecolor':EDGE,'axes.linewidth':.65,
 'axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':9.5,'ytick.labelsize':9.5,
 'xtick.color':SUB,'ytick.color':SUB,'xtick.major.width':.65,'ytick.major.width':.65,
 'xtick.major.size':3,'ytick.major.size':3,'xtick.major.pad':4,'ytick.major.pad':4,
 'legend.fontsize':9.5,'legend.frameon':False,'legend.borderaxespad':0,
 'lines.solid_capstyle':'round','lines.solid_joinstyle':'round','path.simplify':False,
 'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'path','svg.hashsalt':'processes-4778298-revision','pdf.compression':8})
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name):
    if name == 't08_week_20220718_24':
        frame = pd.read_csv(INPUT / 'conformal_points.csv.gz', float_precision='round_trip')
        target = pd.to_datetime(frame.target_time)
        return frame[(target >= '2022-07-18') & (target < '2022-07-25')]
    if name == 't08_conformal_metrics':
        return pd.read_csv(INPUT / 'conformal_metrics.csv', float_precision='round_trip')
    aggregate = json.loads((REPO / 'reference' / 'figure_aggregates.json').read_text(encoding='utf8'))
    return pd.DataFrame(aggregate[name])

def matrix(df,key='method',value='RMSE (kW)'):
    out=df.pivot(index=key,columns='horizon',values=value).loc[:,H]
    assert np.isfinite(out.to_numpy()).all()
    return out
def canvas(height):
    f=plt.figure(figsize=(W/72,height/72),dpi=180)
    f.ht=height
    return f
def axes(f,l,t,r,b):
    return f.add_axes([l/W,1-b/f.ht,(r-l)/W,(b-t)/f.ht])
def txt(f,x,y,text,size=9.5,bold=False,color=INK,ha='left',**kw):
    return f.text(x/W,1-y/f.ht,text,ha=ha,va='center',fontsize=size,
                  fontweight='bold' if bold else 'regular',color=color,**kw)
def line(f,x1,y1,x2,y2,c=LIGHT,lw=.65,**kw):
    f.add_artist(Line2D([x1/W,x2/W],[1-y1/f.ht,1-y2/f.ht],color=c,linewidth=lw,transform=f.transFigure,**kw))
def rect(f,l,t,r,b,fc,ec='none',lw=.65,radius=0,z=0,**kw):
    xy=(l/W,1-b/f.ht)
    args=dict(transform=f.transFigure,facecolor=fc,edgecolor=ec,lw=lw,zorder=z,**kw)
    artist=FancyBboxPatch(xy,(r-l)/W,(b-t)/f.ht,boxstyle=f'round,pad=0,rounding_size={radius/W}',mutation_aspect=W/f.ht,**args) if radius else Rectangle(xy,(r-l)/W,(b-t)/f.ht,**args)
    f.add_artist(artist)
def polish(ax,xv,xlabel,ylabel='RMSE (kW)',xt=None,ylim=None,yt=None,xlim=None):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=LIGHT,lw=.58)
    ax.set_xticks(xv,xt if xt else [str(x) for x in xv])
    if xlim:ax.set_xlim(*xlim)
    if ylim:ax.set_ylim(*ylim)
    if yt is not None:ax.set_yticks(yt)
    if xlabel:ax.set_xlabel(xlabel)
    if ylabel:ax.set_ylabel(ylabel)
def key(f,handles,x,y,ncol=None,fontsize=9.5,gap=1.45,align='center',**kwargs):
    return f.legend(handles=handles,loc=align,bbox_to_anchor=(x/W,1-y/f.ht),bbox_transform=f.transFigure,
            ncol=ncol or len(handles),borderpad=0,handletextpad=.5,handlelength=2.0,
            columnspacing=gap,fontsize=fontsize,labelspacing=.70,**kwargs)
STYLE={'fusion':(BLUE,'o','-',1.9),'linear':(TEAL,'D','-',1.4),
       'direct':(ORANGE,'s','-',1.4),'residual':(PURPLE,'^','-',1.5),
       'adapt':(ORANGE,'o',(0,(4,2)),1.4),'patch':(PURPLE,'^','-',1.4),
       'it':(GOLD,'s',(0,(3,1.8)),1.4),'tn':(TEAL,'D','-',1.4),
       'ets':(RED,'s','-',1.5),'equal':(PURPLE,'^',(0,(4,2)),1.4)}
def plot(ax,x,y,tag,name,**kwargs):
    c,m,ls,lw=STYLE[tag]
    open_=tag in ['adapt','it','equal']
    spec=dict(color=c,marker=m,ms=(7.6 if tag=='adapt' else 5.3 if tag=='fusion' else 5),
              mec=c if open_ else 'white',mew=1.05 if open_ else .7,mfc='none' if tag=='adapt' else 'white' if open_ else c,
              lw=lw,ls=ls,zorder=5 if tag=='adapt' else 4 if tag=='fusion' else 3,label=name)
    spec.update(kwargs)
    return ax.plot(x,y,**spec)[0]
def preflight(f):
    f.canvas.draw()
    renderer=f.canvas.get_renderer()
    all_text=[]
    for t in f.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():continue
        bbox=t.get_window_extent(renderer)
        if bbox.width<1 or bbox.height<1:continue
        if t.axes and not t.axes.get_visible():continue
        all_text.append((t.get_text(),np.array(bbox.extents)*72/f.dpi))
    errs=[]; minmargin=100.
    for i,(name,(x,y,X,Y)) in enumerate(all_text):
        margin=min(x,y,W-X,f.ht-Y); minmargin=min(minmargin,margin)
        if margin<1:errs.append((name,'margin',round(margin,2)))
        if 'Proposed' in name:errs.append((name,'naming'))
        for b,(u,v,U,V) in all_text[:i]:
            a1=min(X,U)-max(x,u);a2=min(Y,V)-max(y,v)
            if min(a1,a2)>.45:errs.append((name,b,round(a1,2),round(a2,2)))
    for legend in f.legends:
        box=legend.get_window_extent(renderer)
        for a in f.axes:
            if a.get_visible() and a.axison and a.bbox.overlaps(box):errs.append(('Legend overlaps plot',legend.get_texts()[0].get_text()))
    return dict(text_objects=len(all_text),margin_pt=round(minmargin,2),issues=errs)
def export(n,f,preview):
    tag=FILES[n]
    WORK.mkdir(parents=True,exist_ok=True)
    test=preflight(f)
    print(tag,test,flush=True)
    if preview or test['issues']:
        f.savefig(WORK/(tag+'.png'),dpi=162)
    if not preview:
        if test['issues']:
            print('Check typography before submission. Font used:', FONT)
        for ext in ['pdf','svg','png']:
            filename=OUT/(tag+'.'+ext)
            f.savefig(filename,dpi=600,format=ext)
        with Image.open(OUT/(tag+'.png')) as img:
            wh=img.size
            assert wh==(4200,round(f.ht*600/72)),wh
            assert max(abs(i-600) for i in img.info['dpi'])<.01
        svg=ET.parse(OUT/(tag+'.svg'))
        assert len(svg.findall('.//{*}image'))==0 and len(svg.findall('.//{*}path'))>10
        assert b'/Subtype /Image' not in (OUT/(tag+'.pdf')).read_bytes()
        test.update(figure=n,width_pt=W,height_pt=f.ht,pixels=wh,dpi=600,
            files={e:sha(OUT/(tag+'.'+e)) for e in ['png','pdf','svg']})
        (WORK/(tag+'.json')).write_text(json.dumps(test,ensure_ascii=False,indent=2),encoding='utf-8')
    plt.close(f)

