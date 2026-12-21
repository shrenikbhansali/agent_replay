"""Figures for the audit manuscript. Rebuild with intervals/certificates, never raster input."""
import csv,sys,math
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results';PAPER=ROOT/'paper'
INK='#192f43';RED='#b24620';TEAL='#007266';BLUE='#286497';GRAY='#526375'
STEEL='#d8dee3';LIGHT='#eceff2';PURPLE='#704081'
matplotlib.rcParams.update({
    'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8.5,
    'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':STEEL,
    'axes.linewidth':.6,'axes.axisbelow':True,'axes.labelcolor':INK,'text.color':INK,
    'xtick.labelsize':7.4,'ytick.labelsize':7.4,'ytick.color':GRAY,'xtick.color':GRAY,
    'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':3.1,'ytick.major.pad':3.1,
    'pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'dejavusans',
    'savefig.facecolor':'white','legend.frameon':False,'legend.fontsize':7.6,
    'lines.solid_capstyle':'round','lines.solid_joinstyle':'round','path.simplify':False})


def table(path):
    with (RES/path).open() as f:return list(csv.DictReader(f))


def save(fig,name):
    (PAPER/'figures').mkdir(exist_ok=True)
    (PAPER/'build').mkdir(exist_ok=True)
    fig.savefig(PAPER/f'figures/{name}.pdf',metadata=dict(CreationDate=None,ModDate=None,Creator='Matplotlib'))
    fig.savefig(PAPER/f'build/{name}.png',dpi=175)
    plt.close(fig)


def grid(ax):
    ax.yaxis.grid(True,color=LIGHT,lw=.65)
    for side in ('left','bottom'):ax.spines[side].set_visible(False)


def separation():
    rows=table('floor/summary.csv')
    tau=np.array([float(F(r['tau'])) for r in rows])
    y=np.sqrt([float(F(r['lower'])) for r in rows])
    top=math.sqrt(1.046957)
    fig,ax=plt.subplots(figsize=(3.28,1.83))
    fig.subplots_adjust(left=.149,right=.965,bottom=.233,top=.962)
    grid(ax)
    ax.set(ylabel='Worst RMSE ratio',xlim=(-.019,1.025),ylim=(.96,1.646))
    ax.set_xticks([0,.25,.5,.75,1],['0','.25','.50','.75','1'])
    ax.set_yticks([1,1.2,1.4,1.6],['1.0','1.2','1.4','1.6'])
    ax.set_xlabel(r'Allowed error floor  $\tau$',labelpad=1.5)
    ax.set_ylabel('Worst RMSE ratio',labelpad=2.5)
    ax.fill_between(tau,top,y,step='pre',color='#e4f1ee',alpha=.82)
    ax.step(tau,y,where='pre',lw=1.15,color=RED)
    ax.scatter(tau,y,color=RED,s=13,edgecolors='white',lw=.48,zorder=4)
    ax.axhline(1,color=GRAY,lw=.7,ls=(0,(2,2)))
    ax.plot([0,1],[top,top],color=TEAL,lw=1.65)
    ax.text(.31,1.581,'Any 3 batches',fontsize=8,fontweight='bold',ha='left',color=RED)
    ax.text(.31,1.517,'Lower bound',fontsize=7.15,ha='left',color=RED)
    ax.text(.043,1.127,'Our 4 batches',fontsize=8,fontweight='bold',ha='left',color=TEAL)
    ax.text(.043,1.059,'Upper bound of 1.024',fontsize=7.15,ha='left',color=TEAL)
    ax.text(.98,1.202,'1.164',fontsize=7.25,ha='right',color=RED)
    ax.text(.023,1.391,'1.592',fontsize=7.25,ha='left',color=RED)
    ax.plot([.014,.014],[1.445,1.549],lw=.65,color=RED)
    save(fig,'separation')


def certificate():
    # Upper bounds only, retain the maximum within each equal log-width bin.
    rows=table('pilot/signed/second.csv')
    count=np.array([int(r['m']) for r in rows])
    assert np.array_equal(count,np.arange(1,50001))
    idx=np.unique(np.rint(np.geomspace(2,50001,135))).astype(int)
    fig,ax=plt.subplots(figsize=(3.28,1.84))
    fig.subplots_adjust(left=.174,right=.971,bottom=.232,top=.95)
    grid(ax)
    ax.set_xscale('log')
    ax.set(xlim=(1.75,57000),ylim=(.9965,1.056))
    ax.set_yticks([1.,1.015,1.03,1.045],['1.000','1.015','1.030','1.045'])
    ax.set_xticks([2,10,100,1000,10000,50000],['2','10','100','1k','10k','50k'])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel('Current errors  $m$',labelpad=2)
    ax.set_ylabel('Upper MSE ratio',labelpad=2)
    ax.axhline(1,color=GRAY,lw=.7,ls=(0,(2,2)))
    for key,label,col,style in [('quota_Q','Total',BLUE,'--'),('quota_contrast','Contrast',TEAL,'-')]:
        vals=np.array([float(F(r[key])) for r in rows])
        yy=[max(vals[l-1:r-1]) for l,r in zip(idx,idx[1:])]
        xx=np.sqrt(idx[1:]*idx[:-1])
        ax.plot(xx,yy,color=col,lw=1.15,ls=style)
        peak=int(vals.argmax())
        ax.scatter(count[peak],vals[peak],color=col,edgecolors='white',lw=.35,s=14,zorder=8)
    ax.text(72,1.0492,'Contrast, 46 errors',color=TEAL,va='center',fontsize=7.55,fontweight='bold')
    ax.text(930,1.0348,'Total, 673',color=BLUE,va='center',fontsize=7.55,fontweight='bold')
    save(fig,'certificate')


if __name__=='__main__':
    for name in sys.argv[1:]:globals()[name]()

