"""Plot two different comparisons from 439 and 458 for internal review."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]
folder=R/'results/skills/spider/learn348/refresh363/reps373/sharing439'
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
one={(r['train'],r['policy']):100*float(r['chosen']) for r in rows(folder/'pooled_7/scores.csv') if r['source']=='near'}
two={r['contrast']:100*float(r['mean']) for r in rows(folder/'cross458/7_near.csv')}
dark='#16283E'
fig,axes=plt.subplots(1,2,figsize=(11,4.8))
fig.subplots_adjust(left=.067,right=.965,bottom=.24,top=.655,wspace=.31)
fig.text(.033,.898,'How much does a different memory help the next call?',fontsize=18,color=dark,weight='bold')
fig.text(.034,.82,'OLMo-2 7B    /    Spider development    /    1,244 questions across 28 databases    /    Three calls per question',fontsize=11,color='#41566d')
for i,ax in enumerate(axes):
    ax.set_title(['A    Submitted answer correct (%)','B    At least one answer correct (%)'][i],loc='left',color=dark,weight='bold',fontsize=12,pad=35)
    ax.set_xticks([0,1],['Shared examples','Different examples'])
    ax.set_xlim(-.09,1.3)
    ax.set_ylim([(50.4,56.1),(55.5,62.2)][i])
    ax.tick_params(length=0,pad=8,color=dark,labelcolor=dark)
    ax.grid(axis='y',color='#DFE7EE',zorder=0)
    for spine in ax.spines.values():spine.set_visible(False)
    for j,c in enumerate(['#036F78','#AB4620']):
        if i==0:
            vals=[one['DM'[j],key] for key in ('shared','different')]
            label=['Direct training','With examples'][j]
        else:
            vals=[two[['same','mixed'][j]+'_'+h+'_reach'] for h in ('shared','split')]
            label=['Matched training','Mixed training'][j]
        ax.plot([0,1],vals,color=c,lw=2.6,marker='o',ms=7,zorder=3)
        ax.text(.01+.50*j,1.05,'●  '+label,transform=ax.transAxes,color=c,fontsize=10,weight='bold')
        for x,y in enumerate(vals):
            ax.text(x+.047,y-(.34 if x==0 else .18),f'{y:.2f}',color=c,fontsize=11,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=.3))
fig.text(.033,.074,'A uses one adapter and a fitted selector. B uses two independent training runs and measures coverage before selection.',fontsize=10.1,color=dark)
fig.text(.033,.025,'In each panel, changing how examples are shared preserves the distribution of every individual call for each question.',fontsize=10.1,color=dark)
fig.savefig(R/'notes'/'458_comparison.png',dpi=150)

