"""Rebuild manuscript figures from checked training-source aggregates. No access to pending labels."""
import os
from pathlib import Path
import json,csv,hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'results'/'program'
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'build'/'cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
ink='#17243B'
muted='#485970'
cool='#12618D'
warm='#BB4C21'
line='#D9E1E9'
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'font.size':8.4,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                     'text.color':ink,'xtick.color':ink,'ytick.color':muted,'axes.labelcolor':ink,'axes.titleweight':'bold',
                     'axes.titlesize':9.4,'figure.dpi':125,'axes.labelsize':8.0})
provenance={}
def rows(path):
    f=ROOT/path
    provenance[str(path)]=hashlib.sha256(f.read_bytes()).hexdigest()
    ch=f.parent/'checked.json'
    if ch.exists():
        entry=json.loads(ch.read_bytes())
        for table in ('tables','files'):
            if table in entry and f.stem in entry[table]:assert entry[table][f.stem]==provenance[str(path)]
    with f.open()as fp:return list(csv.DictReader(fp))
def item(data,**where):
    out=[q for q in data if all(q[k]==v for k,v in where.items())]
    assert len(out)==1,(where,len(out))
    return out[0]
def save(fig,name):
    fig.savefig(HERE/'figures'/(name+'.pdf'),facecolor='white',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(HERE/'build'/(name+'.png'),dpi=158,facecolor='white')
    plt.close(fig)
def slope():
    fig=plt.figure(figsize=(6.33,2.22))
    a=fig.add_axes([.008,.06,.374,.9])
    a.set_axis_off()
    a.set_xlim(0,1);a.set_ylim(0,1)
    def label(x,y,s,w='normal',size=8.2,color=ink,align='left'):
        a.text(x,y,s,fontsize=size,weight=w,color=color,ha=align,va='center')
    label(.0,.935,'Training a pair of tools','bold',9.2)
    label(.0,.77,'Both tools start with both views.',size=8)
    label(.0,.63,'Replay',w='bold',size=7.8,color=muted)
    for x,i in [(.53,'Tool A'),(.84,'Tool B')]:label(x,.63,i,'bold',7.8,muted,'center')
    for y,v,swap in [(.49,'Fit X',0),(.32,'Fit Y',1)]:
        label(.02,y,v,w='bold',size=8)
        for x,k in [(.53,swap),(.84,1-swap)]:
            a.add_patch(FancyBboxPatch((x-.123,y-.052),.246,.104,boxstyle='round,pad=0.01,rounding_size=0.02',
                                       facecolor=['#E1EFF6','#FBEAE2'][k],linewidth=0))
            label(x,y,['List','No list'][k],'bold',7.65,[cool,warm][k],'center')
    label(.0,.16,'The requests, answers and number',size=7.85)
    label(.0,.065,'of lists per batch stay fixed.',size=7.85)
    for j,b in enumerate(('7','1')):
        path=Path('729')/b/'X1_Y1_X2_Y2_X3_Y3_B'
        data=rows(path/'cells.csv');contrasts=rows(path/'contrasts.csv')
        ax=fig.add_axes([.442+j*.293,.235,.252,.617])
        ax.set_title('OLMo 2 '+b+'B',loc='center',pad=5)
        for rehearsal,color,mark in [('full',cool,'o'),('blank',warm,'s')]:
            v=[100*float(item(data,panel='all',rep='mean',cell=rehearsal+'_'+dep)['joint'])for dep in ['full','blank']]
            ax.plot([0,1],v,marker=mark,ms=5,lw=1.75,color=color,zorder=4)
            for x,y in enumerate(v):
                ax.annotate(f'{y:.1f}',(x,y),xytext=(0,6 if y>40 else -12),textcoords='offset points',ha='center',
                            color=color,fontweight='bold',fontsize=8.1)
        ax.set_xlim(-.34,1.34);ax.set_ylim(0,66)
        ax.set_xticks([0,1],['List','No list'])
        ax.set_yticks([0,20,40,60],['0','20','40','60']if not j else ['']*4)
        ax.tick_params(length=0,pad=2,labelsize=7.8)
        ax.grid(axis='y',color=line,lw=.62)
        if j==0:ax.set_ylabel('Exact calls (%)',labelpad=1)
        val=float(item(contrasts,panel='all',rep='mean',contrast='D',metric='joint')['estimate'])
        assert round(val*100,2)==(28.99 if b=='7'else 31.16)
    fig.text(.712,.092,'Display at evaluation',fontsize=8.2,ha='center',va='center')
    fig.legend(handles=[Line2D([],[],label=s,color=c,lw=1.6,marker=marker,ms=4)for s,c,marker in [
        ('Rehearsed with list',cool,'o'),('Without list',warm,'s')]],loc='lower center',bbox_to_anchor=(.708,-.021),
        frameon=False,ncol=2,handlelength=1.65,handletextpad=.45,columnspacing=1.15,fontsize=7.5,borderpad=.05)
    save(fig,'crossover')
def forest():
    fig,ax=plt.subplots(figsize=(3.12,1.72))
    fig.subplots_adjust(left=.237,bottom=.235,right=.935,top=.83)
    a=rows('675/all/effects.csv');s=rows('693/7/12345/main/effects.csv');t=rows('712/7/A_M_N/effects.csv')
    ax.axvline(0,color=ink,lw=.8,alpha=.6)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=line,lw=.5)
    for k,(title,source,criteria,periods,val)in enumerate([
        ('ALFWorld',a,dict(model='7',subset='whole',contrast='VM- vs VA-'),[('panel','new'),('panel','end')],'estimate'),
        ('SGD',s,dict(subset='all',contrast='M-A',metric='joint'),[('panel','arrive'),('panel','end')],'delta'),
        ('STE',t,dict(contrast='M-A',metric='joint'),[('group','arrival'),('group','end_early')],'delta')]):
        for u,(k0,p)in enumerate(periods):
            row=item(source,**criteria,**{k0:p});v,lo,hi=[100*float(row[m])for m in [val,'lo','hi']]
            y=2-k+(.14 if not u else -.14)
            ax.errorbar(v,y,xerr=np.array([[v-lo],[hi-v]]),fmt=('s'if not u else'o'),color=(warm if not u else cool),
                        ms=4,capsize=2,lw=1.25,label=('Arrival'if not u else'Final')if not k else None)
            ax.text(hi+1.8,y,format(v,'+.1f'),ha='left',va='center',fontsize=7.3,color=warm if not u else cool)
    ax.legend(loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.42,1.0),borderaxespad=.05,fontsize=7.7)
    ax.set_xlim(-6,66);ax.set_ylim(-.45,2.45)
    ax.set_xticks([0,20,40,60]);ax.set_yticks([2,1,0],['ALFWorld','SGD','STE'])
    ax.tick_params(length=0,pad=2,labelsize=7.7)
    ax.set_xlabel('Effect of refreshing replay (points)',fontsize=7.8,labelpad=3)
    save(fig,'refresh')
if __name__=='__main__':
    slope();forest()
    import dialogue
    dialogue.build(rows,item)
    import readout
    readout.build(rows,item)
    import preference
    preference.build(rows,item)
    import pairing
    pairing.build(plt,(cool,warm,ink,muted,line),rows,item,save)
    import selection
    selection.make(rows,item)
    import games
    games.table(rows,item)
    import support
    support.update(plt,(cool,warm,ink,muted,line),rows,item,save,provenance)
    support.replicate(rows,item)
    import extensions
    extensions.build(rows,item)
    import identification
    identification.build(plt,(cool,warm,ink,muted,line),rows,item,save)
    import access
    access.build(plt,(cool,warm,ink,muted,line),rows,item,save)
    import spotlight
    spotlight.build(plt,(cool,warm,ink,muted,line),rows,item,save)
    (HERE/'figures'/'data_hashes.json').write_text(json.dumps(provenance,indent=2,sort_keys=True)+'\n')
