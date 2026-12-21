"""All manuscript numbers are read from the paired results, never fitted to digitized plots."""
from pathlib import Path
import csv,os,sys
os.environ.setdefault('MPLCONFIGDIR',os.path.join(os.getenv('TMPDIR','/tmp'),'auto-cl-mpl-'+os.getenv('SLURM_JOB_ID','tmp')))
os.environ.setdefault('SOURCE_DATE_EPOCH','1797292800')
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'paper/figures'
TXT=ROOT/'paper/continual'
DATA=ROOT/'results/cl'
MODELS=['replay_olmo1','cross_smol17','cross_olmo7']
NAME=['OLMo 2 1B','SmolLM2 1.7B','OLMo 2 7B']
COL=['#006495','#B53F22']
DSETS=['clinc','bank']
SEEDS=['11','23','47']
INK='#132B39';GR='#647984'
mpl.rcParams.update({'font.family':'DejaVu Sans','axes.unicode_minus':True,'pdf.fonttype':42,
 'font.size':8,'axes.titlesize':9.2,'axes.titleweight':'bold','axes.edgecolor':'#899DA6',
 'text.color':INK,'axes.labelcolor':INK,'xtick.color':GR,'ytick.color':INK,'axes.labelsize':8,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'xtick.labelsize':7,'ytick.labelsize':7.8,'xtick.major.size':0,'ytick.major.size':0,'axes.linewidth':.7,
 'legend.frameon':False,'legend.fontsize':7.4})
def savefig(fig,name):
    fig.savefig(OUT/(name+'.pdf'),facecolor='white',metadata={'Creator':'Matplotlib'})
    fig.savefig(ROOT/'paper/build'/(name+'.png'),facecolor='white',dpi=194)
    plt.close(fig)
    print('saved',name)
def records(path,**filters):
    with (DATA/(path+'.csv')).open()as f:
        return [r for r in csv.DictReader(f)if all(r[k]==str(v)for k,v in filters.items())]
def get(rows,**spec):
    r,=[v for v in rows if all(v[k]==str(w) for k,w in spec.items())]
    return r
def val(r,k):return float(r[k])*100.
def pos(v):
    if v<0:return '$-$'+f'{-v:.1f}'
    return f'{v:.1f}'

def first():
    data=[records(g+'/paired',arm='other16')for g in MODELS]
    fig=plt.figure(figsize=(6.75,2.51))
    fig.subplots_adjust(left=.156,right=.99,top=.796,bottom=.19,wspace=.482)
    axes=fig.subplots(1,2)
    shapes=['o','^','s']
    xnames=['Old default','Old correction','Old joint','New default','New correction']
    terms=[('old','ordinary'),('old','F'),('old','all5'),('new','ordinary'),('new','F')]
    extra=[('old','F'),('new','ordinary'),('new','F'),('new','R'),('new','all5')]
    xother=['Old correction','New default','New correction','New resistance','New joint']
    for j,(labels,keys,title,ref)in enumerate([(xnames,terms,'a    Change during learning','warm0'),
                                (xother,extra,'b    Effect of unrelated lists','empty16')]):
        ax=axes[j]
        ax.set_title(title,loc='left',pad=7)
        ax.set_xlim(-88,78)
        ax.set_xticks([-80,-40,0,40])
        ax.set_ylim(4.57,-.6)
        ax.set_yticks(range(5),labels)
        ax.grid(axis='x',color='#DEE5E8',lw=.6,zorder=-2)
        for k in range(5):
            if k%2==0:ax.axhspan(k-.5,k+.5,color='#F1F5F6',zorder=-3)
        ax.axvline(0,color='#68808C',lw=.9,zorder=1)
        for i,(c,field)in enumerate(keys):
            if c=='new'and field=='F':
                ax.get_yticklabels()[i].set_weight('bold')
            values=[]
            for mi,ds in enumerate(data):
                for di,d in enumerate(DSETS):
                    offset=(mi*2+di-2.5)*.125
                    v=np.array([val(get(ds,ds=d,cohort=c,control=ref,seed=seed),field)for seed in SEEDS])
                    values.extend(v)
                    ax.scatter(v,i+offset+np.array([-.024,0,.024]),s=13,marker=shapes[mi],
                               color=COL[di],lw=.32,edgecolors='white',zorder=4,alpha=.92)
            print(ref,c,field,round(min(values),2),round(max(values),2))
        ax.tick_params(axis='y',pad=3.5);ax.tick_params(axis='x',pad=2.5)
        ax.set_xlabel('Percentage points',labelpad=1)
    handles=[Line2D([],[],ls='',marker='o',ms=5,mec='none',mfc=COL[i],label=name)
             for i,name in enumerate(['CLINC150','BANKING77'])]
    handles+=[Line2D([],[],ls='',marker=shapes[i],ms=4.8,mec=INK,mew=.6,mfc='white',label=name)
              for i,name in enumerate(NAME)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.505,1.009),ncol=5,
               handletextpad=.19,handlelength=1.2,columnspacing=2.)
    savefig(fig,'cl_effects')
    tab=[];details=[]
    for w,name in zip(MODELS,NAME):
        runs=records(w+'/runs')
        for ds,label in zip(DSETS,['CLINC','BANKING']):
            vals=[]
            for a in ['warm0','empty16','other16']:
                cells=[get(runs,arm=a,ds=ds,seed=s,cohort=c)for s in SEEDS for c in ('old','new')]
                v=[sum(val(r,k)for r in cells[t::2])/3 for t,k in [(0,'F'),(0,'all5'),(1,'ordinary'),(1,'edited'),(1,'F'),(1,'R'),(1,'all5')]]
                vals.append(v)
                details.append(f'{name} & {label} & '+dict(warm0='Before',empty16='Blank',other16='Unrelated')[a]+' & '+
                     ' & '.join(f'{x:.1f}' for x in v)+r' \\')
            a,b,c=vals
            title=name if ds=='clinc'else''
            tab.append(f'{title} & {label} & '+ ' & '.join(f'{x:.1f}'for x in [a[0],c[0],c[2],a[4],b[4],c[4],c[5]])+r' \\')
        tab.append(r'\addlinespace[2pt]')
        details.append(r'\midrule')
    (TXT/'table_scale.tex').write_text('\n'.join(tab[:-1])+'\n')
    (TXT/'table_full.tex').write_text('\n'.join(details[:-1])+'\n')

if __name__=='__main__':
    funcs={'effects':first}
    for name in sys.argv[1:]or list(funcs):funcs[name]()
