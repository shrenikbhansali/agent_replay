"""Manuscript figure from the verified WMT development records."""
import os,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def load(k):return json.loads((ROOT/f'rank2/evidence/{k}.json').read_text())
a=load('price_main')
b=load('route_main')['panels']
c=load('mt_filters')['panels']

def rows():
    for k,x in a['panels'].items():
        r=x['Pair']['T']
        d=b[k];j=d['names'].index('Pair')
        delta=r['grade']-r['history']
        assert abs(d['mean'][j][1]-delta)<1.e-9
        lo,hi=[q[j][1] for q in d['ci']]
        filtered=c[k]['rules']['conservative']['value'][1]-r['history']
        yield d['year'],d['lp'],delta,lo,hi,r['upper']-r['history'],filtered

def plot(target):
    plt.rcParams.update({'font.size':7.7,'axes.labelsize':8,'font.family':'DejaVu Sans',
        'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.5,'xtick.labelsize':7.2})
    ink='#172c40'; muted='#577083'; teal='#08756d'; red='#b74427'
    data=list(rows())
    assert len(data)==23 and sum(x[2]<0 for x in data)==14 and sum(x[5]<0 for x in data)==1
    years=['wmt24','wmt25']
    fig=plt.figure(figsize=(7.05,4.92),facecolor='white')
    ax=fig.add_axes([.18,.101,.65,.785])
    ax.set_xlim(-47,21);ax.set_ylim(-.8,23.45)
    ax.tick_params(axis='both',length=0,colors=ink)
    ax.set_yticks([]);ax.set_xticks([-40,-30,-20,-10,0,10,20])
    ax.set_xticklabels(['−40','−30','−20','−10','0','+10','+20'])
    ax.set_xlabel('Difference from the historical system   (human grade points)',color=ink)
    ax.grid(axis='x',linewidth=.45,color='#d4dfe3',zorder=0)
    ax.axvline(0,lw=1.05,color=muted)
    for a0 in ax.spines.values():a0.set_visible(False)
    for x,label in [(26.5,'Pair'),(34.6,'Filtered')]:
        ax.text(x,23.56,label,fontsize=7.35,fontweight='bold',ha='right',color=ink)
    ax.text(-.02,1.005,'Direction',va='bottom',ha='right',transform=ax.transAxes,
        color=ink,fontweight='bold',fontsize=7.35)
    ax.plot([-.254,1.218],[.995,.995],lw=.65,color=ink,transform=ax.transAxes,clip_on=False)
    ax.plot([-.254,1.218],[.006,.006],lw=.65,color=ink,transform=ax.transAxes,clip_on=False)
    row=22.55
    for k,year in enumerate(years):
        subset=sorted([x for x in data if x[0]==year],key=lambda p:p[2])
        for ix,(_,label,d,lo,hi,opt,gate) in enumerate(subset):
            if ix==0:
                mid=row-(len(subset)-1)/2
                ax.text(-61.3,mid,year.upper(),rotation=90,fontsize=8.1,color=ink,ha='center',va='center',weight='bold')
            lab=label.replace('sr_Cyrl_RS','sr').split('_')[0].replace('-',' → ')
            if 'ar_EG' in label:lab='en → ar-EG'
            if ix%2==0:
                ax.fill_between([-58.65,35.2],row-.447,row+.447,color='#f1f5f6',ec='none',clip_on=False,zorder=-1)
            ax.text(-48.4,row,lab,fontsize=7.25,ha='right',va='center',color=ink)
            assert opt>=d and lo>-47 and hi<21
            ax.plot([d,opt],[row]*2,color='#a4c8c5',lw=1.25,zorder=2)
            ax.plot([lo,hi],[row]*2,color=ink,lw=.87,zorder=3)
            ax.plot(d,row,'o',color=ink,ms=3.6,zorder=4)
            ax.plot(opt,row,'D',mfc='white',mec=teal,ms=3.65,mew=1.0,zorder=4)
            for pos,val in [(26.5,d),(34.6,gate)]:
                ax.text(pos,row,f'{val:+.1f}'.replace('-','−'),ha='right',va='center',
                        fontsize=7.05,fontfamily='DejaVu Sans Mono',color=red if val< -5 else ink)
            row-=1
        if k==0:
            ax.plot([-58.64,35.2],[row+.20]*2,color=muted,lw=.45,clip_on=False)
            row-=.62
    handles=[Line2D([0],[0],marker='o',color=ink,lw=.9,ms=4),
             Line2D([0],[0],marker='D',mfc='white',color=teal,lw=0,ms=4),
             Line2D([0],[0],marker='|',color=muted,lw=0,ms=8,mew=1.1)]
    fig.legend(handles,['Pair and 95% interval','Best possible at the same system shares','Historical system'],
        loc='upper center',bbox_to_anchor=(.505,.993),ncol=3,frameon=False,fontsize=7.8,handlelength=1.75,
        handletextpad=.47,columnspacing=1.65)
    target.mkdir(exist_ok=True,parents=True)
    fig.savefig(target/'capacity.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(target/'capacity.png',dpi=184)
    plt.close(fig)
    print('PASS',len(data))
if __name__=='__main__':plot(Path(os.environ.get('RANK_PRIVATE','rank2/figures')))
