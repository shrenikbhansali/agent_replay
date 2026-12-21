"""Vector manuscript figures from verified experiments. No model dependency."""
import os,sys,csv,tempfile
from pathlib import Path
os.environ['MPLCONFIGDIR']=tempfile.mkdtemp()
os.environ['SOURCE_DATE_EPOCH']='1797379200'
import numpy as np, matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results/skills';P=ROOT/'paper';F=P/'figures'
INK='#14253B';SEAM='#d6e0e5';SLATE='#415870';B='#116C91';R='#B5411C';T='#087866'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':7.2,'font.family':'DejaVu Sans','text.color':INK,
  'axes.labelcolor':INK,'axes.edgecolor':SEAM,'xtick.color':SLATE,'ytick.color':SLATE,'axes.linewidth':.7,
  'xtick.labelsize':6.8,'ytick.labelsize':6.8,'xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False,
  'figure.facecolor':'white','savefig.facecolor':'white','axes.grid':False})
def save(f,name):
    f.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.025,metadata={'Creator':'matplotlib'})
    f.savefig(P/'build'/(name+'.png'),bbox_inches='tight',pad_inches=.025,dpi=180)
    plt.close(f);print(name,flush=True)
def read(area,name):
    with (D/area/(name+'.csv')).open()as fp:return list(csv.DictReader(fp))
def take(rows,**kw):
    hit=[r for r in rows if all(r[k]==v for k,v in kw.items())]
    assert len(hit)==1,(kw,len(hit))
    return hit[0]
def panel(ax,title,note,dx=0):
    ax.text(dx,1.19,title,fontsize=8.2,fontweight='bold',transform=ax.transAxes)
    ax.text(dx,1.065,note,color=SLATE,fontsize=7,transform=ax.transAxes)
def floating(ax):
    for s in ax.spines.values():s.set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(pad=3)
def forest(ax,rows,labels,xlim,ticks):
    floating(ax);ax.grid(axis='x',color=SEAM,linewidth=.6)
    ax.axvline(0,color=INK,lw=1,ls=(0,(2.5,2)),zorder=0)
    for y,r in enumerate(rows[::-1]):
        v,lo,hi=[100*float(r[k]) for k in ('gap','lo','hi')]
        c=B if v>0 else R
        ax.plot([lo,hi],[y,y],lw=1.3,color=c,solid_capstyle='round')
        ax.plot([v],[y],marker='o'if v>0 else 's',ms=5.2,mfc=c,mec='white',mew=.55)
        ax.text(xlim[1]+.08,y,f'{v:+.1f}'.replace('-','−'),fontweight='bold',ha='left',va='center',color=c)
    ax.set_yticks(np.arange(len(rows)),labels=labels[::-1])
    ax.set_xticks(ticks);ax.set_xlim(*xlim);ax.set_ylim(-.55,len(rows)-.45)
def effects():
    f=plt.figure(figsize=(6.75,1.99))
    left=f.add_axes([.137,.15,.275,.66]);right=f.add_axes([.625,.15,.318,.66])
    s=read('spider','follow264_small/follow264_scores')
    panel(left,'A    Can the next solver fill a gap?','SQL execution gap (percentage points)',-.486)
    rows=[take(s,group='two',metric='closed',model=m)for m in ('none','random','olmo1','learn1','olmo7')]
    forest(left,rows,['No extra call','Random call','1B planner','Updated 1B','7B planner'],(-5.1,6.1),[-5,-2.5,0,2.5,5])
    panel(right,'B    Does experience change the gap?','Two-call plan accuracy gap (percentage points)',-.36)
    data=read('api','factor267_dev_arms')
    configs=['base','page','pairpage','pair','pairbare']
    rows=[take(data,model='olmo7',guide='olmo7',variant=m,subset='all')for m in configs]
    rows=[dict(gap=r['delta'],lo=r['delta_lo'],hi=r['delta_hi'])for r in rows]
    forest(right,rows,['Initial 7B','Single, full','Paired, full','Paired, half','Paired, none'],(-1.45,14),[0,4,8,12])
    save(f,'skill_effects')
def illustration():
    f=plt.figure(figsize=(6.75,1.85))
    ax=f.add_axes([0,.04,.54,.76]);ax.set_xlim(-.05,6.35);ax.set_ylim(-.28,2.37);ax.axis('off')
    ax.set_aspect('auto')
    panel(ax,'A    Same page rates, different combinations','Eight APIs. Each needed page is seen half the time.')
    for k,s in enumerate(['Neither','Only B','Only C','Both']):
        x=1.94+k*1.25
        ax.text(x,2.03,s,ha='center',va='center',fontweight='bold')
    for y,label,nums,color in ((1.32,'Together',[7,1,1,7],B),(.39,'Apart',[3,5,5,3],R)):
        ax.text(0,y,label,va='center',fontweight='bold',color=color,fontsize=7.5)
        for k,v in enumerate(nums):
            x=1.94+k*1.25
            ax.add_patch(FancyBboxPatch((x-.56,y-.4),1.12,.80,boxstyle='round,pad=0.0,rounding_size=0.07',
                       linewidth=0,fc=mpl.colors.to_rgba(color,.06+.83*v/7.)))
            ax.text(x,y,f'{v}/16',ha='center',va='center',fontweight='bold',fontsize=8.5,
                     color='white'if v>=5 else INK)
    r=f.add_axes([.646,.19,.333,.61]);floating(r)
    panel(r,'B    Which memory helps more?','Probability of solving the next task (%)',-.126)
    r.set_xlim(0,1);r.set_ylim(10,90)
    r.set_yticks([20,50,80]);r.set_xticks([0,.5,1],labels=['0','½','1'])
    r.grid(axis='y',color=SEAM,lw=.55)
    r.axvline(.5,color=SLATE,ls=(0,(2,1.5)),lw=.65)
    x=np.array([0,.5,1.])
    for c,l,u,v,m in [(B,'Together',7,2,'o'),(R,'Apart',3,10,'s')]:
        r.plot(x,100*(u+v*x)/16,c=c,lw=1.6,marker=m,markersize=3.6,mew=.4,mec='white',clip_on=False)
    r.text(.005,49,'Together',ha='left',color=B,fontweight='bold')
    r.text(.99,63,'Apart',ha='right',color=R,fontweight='bold')
    r.set_xlabel('Chance of filling a single gap',labelpad=2)
    save(f,'skill_story')
def doses():
    f,ax=plt.subplots(1,2,figsize=(6.7,2.02))
    f.subplots_adjust(left=.07,right=.986,wspace=.23,bottom=.19,top=.82)
    data=read('api','factor267_dev_arms')
    for j,m in enumerate(('olmo1','olmo7')):
        a=ax[j];floating(a)
        a.grid(axis='y',color=SEAM,lw=.6)
        a.set_title(('1B writer','7B writer')[j],loc='left',fontsize=8.5,fontweight='bold')
        for v,name,col in [('nodoc','No pages',R),('alldoc','Both pages',B)]:
            for n,ms,ls,variants in [('Single','s','--',['bare','mix','page']),('Paired','o','-',['pairbare','pair','pairpage'])]:
                pts=[take(data,model=m,guide='olmo7',variant=k,subset='all')for k in variants]
                vals=[float(z[v])*100 for z in pts]
                a.plot([0,1,2],vals,label=f'{n}, {name.lower()}',color=col,ls=ls,marker=ms,mew=.5,mec='white',ms=4.3,lw=1.4)
        a.set_xticks([0,1,2],labels=['Never','Half','Always'])
        a.set_xlabel('Page shown during practice',labelpad=3)
        a.set_xlim(-.1,2.1);a.set_ylim(-3,85);a.set_yticks([0,20,40,60,80])
    ax[0].set_ylabel('Whole plans correct (%)')
    f.legend(*ax[1].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.51,1.115),ncol=4,fontsize=7)
    save(f,'skill_doses')
if __name__=='__main__':illustration();effects();doses()
