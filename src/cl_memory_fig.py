"""All geometry and annotations from audited history data. Run as a Slurm CPU job."""
import os,csv
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',os.path.join(os.getenv('TMPDIR','/tmp'),'memfig-'+os.getenv('SLURM_JOB_ID','local')))
os.environ.setdefault('SOURCE_DATE_EPOCH','1797292800')
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/cl';OUT=ROOT/'paper/figures'
PREVIEW=ROOT/'paper/build'
INK='#132B3C';SUB='#4D6472';TEAL='#007865';RUST='#AC451D';INDIGO='#355584';GRID='#DCE4E8';GOLD='#EFA75E'
LABEL=['#136C79','#F1D6A5','#6552A6']
mpl.rcParams.update({'font.family':'DejaVu Sans','axes.unicode_minus':True,'pdf.fonttype':42,'font.size':8,
    'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.6,'text.color':INK,
    'xtick.color':SUB,'ytick.color':SUB,'axes.edgecolor':SUB,'axes.labelcolor':INK,
    'mathtext.fontset':'dejavusans','font.weight':'normal','axes.titleweight':'bold','savefig.facecolor':'white'})
def read(tag):
    return list(csv.DictReader(open(DATA/(tag+'.csv'))))
def write(fig,key):
    OUT.mkdir(parents=True,exist_ok=True);PREVIEW.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT/(key+'.pdf'),bbox_inches='tight',pad_inches=.03)
    fig.savefig(PREVIEW/(key+'.png'),dpi=184,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)
    print('written',key,flush=True)
def text(a,x,y,t,sz=8,col=INK,bold=False,ha='left',**kwargs):
    return a.text(x,y,t,fontsize=sz,color=col,weight='bold'if bold else 'normal',ha=ha,va='center',**kwargs)
def illustration():
    choices=read('illustration/choices')
    numbers=read('illustration/scores')
    assert len(numbers)==4 and len(choices)==4*81
    order=[q['name']for q in numbers]
    assert ''.join(order)=='ONML'
    f=plt.figure(figsize=(6.75,1.95))
    ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,675),ylim=(0,195));ax.set_axis_off()
    text(ax,0,184,'“tell me today’s date”',10,bold=True)
    text(ax,198,184,'Same request and menus for each history',7.7,SUB)
    for i,v in enumerate('ABC'):
        xx=574+i*36;ax.add_patch(Rectangle((xx,179),10,10,fc=LABEL[i],ec='none'))
        text(ax,xx+14,184,v,7.4)
    ax.plot([0,675],[168,168],lw=.65,color=GRID)
    for xx,w,title,sub in [(0,63,'History','Old entry'),(68,196,'Before the update','Greedy choices on all 81 menus'),
                            (281,196,'After the update','Always B on the same 81 menus'),
                            (495,180,'Three score probes','Estimated weight of each entry')]:
        text(ax,xx,154,title,8.1,bold=True)
        text(ax,xx,138,sub,6.9,SUB)
    for h in range(4):
        yy=102-25*h
        text(ax,0,yy,str(h+1),8.0,SUB)
        text(ax,27,yy,order[h],8.7,bold=True)
    for tag,start in [('before',68),('after',281)]:
        for t in choices:
            h=int(t['h']);x=int(t['row']);y=102-25*h
            left=start+x*196/81
            if tag=='before':assert t[tag]==t['expected']
            else:assert t[tag]=='1'
            ax.add_patch(Rectangle((left,y-9.5),196/81+.008,19,facecolor=LABEL[int(t[tag])],ec='none',antialiased=False))
        for j in (0,26,53,80):
            text(ax,start+(j+.5)*196/81,8,str(j+1),6.3,SUB,ha='center')
    for i,title in enumerate(order):
        xx=495+45*i
        text(ax,xx+21,122,title,7.0,ha='center',bold=True)
        for h,fitted in enumerate(numbers):
            yy=102-25*h
            z=float(fitted[title]);winner=h==i
            assert winner==(z==max(float(fitted[u])for u in order))
            ax.add_patch(Rectangle((xx,yy-9.5),42,19,fc=TEAL if winner else '#EFF3F5',ec='none'))
            text(ax,xx+21,yy,format(z,'.2f').replace('-','−'),7.2,'white'if winner else SUB,
                 bold=winner,ha='center')
    text(ax,495,8,'Row maximum selects the entry',7,TEAL,bold=True)
    write(f,'memory_example')
def role():
    d=[read('roles_'+m+'/rates')for m in ('olmo1','olmo7')]
    cuts=['MU','UU','VU']
    desc=['Right subject','Shuffled report','Correct value only']
    f,axs=plt.subplots(1,2,figsize=(6.78,2.19),sharey=True)
    f.subplots_adjust(left=.16,right=.99,bottom=.205,top=.793,wspace=.15)
    f.legend(handles=[Line2D([],[],color=col,marker=mark,ls='none',ms=5,markerfacecolor='white'if mark=='o'else col,label=name)
                     for col,mark,name in [(INDIGO,'D','Ordinary'),(TEAL,'D','Future update (matched)'),(RUST,'D','Future update (controls)'),(SUB,'o','One run')]],
             loc='upper center',bbox_to_anchor=(.54,1.065),ncol=4,handletextpad=.25,columnspacing=1.1,
             frameon=False,fontsize=7.0)
    for col,z in enumerate(d):
        ax=axs[col];ax.set(xlim=(-3,105),ylim=(-.64,2.47),xticks=np.arange(0,101,25))
        ax.set_yticks([2,1,0],desc);ax.tick_params(axis='y',length=0,labelcolor=INK,pad=5)
        ax.tick_params(axis='x',length=2)
        for v in ('top','left','right'):ax.spines[v].set_visible(False)
        ax.grid(axis='x',color=GRID,lw=.52,zorder=0)
        for i,w in enumerate(cuts):
            y=2-i
            tab=sorted([a for a in z if a['style']=='familiar'and a['rule']=='direct'and a['method']==w],key=lambda v:v['seed'])
            for key,offset,color in [('D',.115,INDIGO),('E',-.115,TEAL if i==0 else RUST)]:
                vals=np.array([100*float(t[key])for t in tab])
                assert len(vals)==3
                y0=y+offset
                ax.plot([vals.min(),vals.max()],[y0,y0],lw=1.15,c=color,zorder=2,alpha=.85)
                ax.scatter(vals,[y0]*3,s=17,marker='o',edgecolors=color,linewidth=.8,facecolors='white',zorder=3)
                ax.scatter([vals.mean()],[y0],marker='D',s=23,c=color,edgecolors=color,lw=.3,zorder=4)
                if key=='E':
                    coord=vals.mean()
                    text(ax,coord-1 if coord>92 else coord,y0-.265,format(coord+1e-9,'.1f'),6.7,color,True,
                         ha='right'if coord>92 else 'center',bbox={'pad':.1,'facecolor':'white','edgecolor':'none','alpha':.95})
        ax.set_title('OLMo 2 '+('1B'if col==0 else '7B'),fontsize=8.5,pad=2)
        ax.set_xlabel('Correct answers (%)',fontsize=7.4,labelpad=2)
    write(f,'memory_roles')
if __name__=='__main__':
    illustration()
    role()
