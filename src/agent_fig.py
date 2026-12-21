"""Plots and exact decimal tables for the independent agent draft."""
from skills_fig import np,D,P,F,INK,SEAM,SLATE,B,T,R,plt,save,mpl,Line2D
from collections import defaultdict
from pathlib import Path
from statistics import median
import csv,sys
G=D/'graphs'
def read(p):
    with p.open()as f:return list(csv.DictReader(f))
def get(rows,**kw):
    r=[x for x in rows if all(x[k]==str(v)for k,v in kw.items())]
    assert len(r)==1,(kw,len(r))
    return r[0]
def emit(name,rows):
    s='\n'.join(' & '.join(str(x)for x in row)+r' \\'for row in rows)+'\n'
    (P/'agent'/f'gen_{name}.tex').write_text(s)
def small(x):return f'{float(x)*100:.2f}'
def compact(x):return f'{float(x)*100:.1f}'
def pretty(x):return f'{float(x):.1f}'
def clean(ax):
    for s in ['top','left','right']:ax.spines[s].set_visible(False)
    ax.grid(True,axis='y',linewidth=.45,color=SEAM,zorder=-5)
    ax.set_axisbelow(True)
def title(ax,letter,text):
    ax.text(0,1.072,letter+'   '+text,ha='left',va='bottom',fontsize=8.3,weight='bold',transform=ax.transAxes)
order=['1m','1h','7m','7h']
names=['1B / M','1B / H','7B / M','7B / H']
def load(tag,suffix):
    files=sorted(G.glob(f'{tag}_{suffix}'))
    assert len(files)==4,(tag,files)
    return {p.name.split('_')[1]+p.name.split('_')[2]:read(p)for p in files}
def transfer():
    data=read(D/'mms'/'trial289_summary.csv')
    fig,ax=plt.subplots(1,2,figsize=(6.65,1.89),gridspec_kw={'width_ratios':[1.04,1]})
    fig.subplots_adjust(wspace=.53,bottom=.19,top=.8)
    rows=[]
    for j,m in enumerate('17'):
        def entry(arm,learner='static',metric='joint',view='full',wording='human'):
            return get(data,model=m,wording=wording,learner=learner,arm=arm,metric=metric,subset='all',view=view)
        for k,(a,label) in enumerate(zip(['model','mixed','code','both','all'],['Model','+ lexical','Rules only','+ rules','+ rules, store'])):
            r=entry(a);x,l,h=[float(r[key])*100 for key in ('avg','low','high')]
            y=4-k+.13*(-1 if j==0 else 1);color=[B,T][j]
            ax[0].errorbar(x,y,xerr=[[x-l],[h-x]],fmt=['o','s'][j],ms=4,color=color,lw=1.2,capsize=1.6,zorder=3)

        for k,(a,xlabel) in enumerate(zip(['m','h'],['Multimedia','Hugging Face'])):
            r=entry('both_vs_uniform',a+'-draw')
            x,l,h=[float(r[key])*100 for key in ('avg','low','high')]
            y=1-k+.12*(-1 if j==0 else 1)
            ax[1].errorbar(x,y,xerr=[[x-l],[h-x]],fmt=['o','s'][j],ms=4,color=[B,T][j],lw=1.2,capsize=1.6,zorder=3)
            ax[1].text(x,y+.09 if j else y-.09,f'{x:+.1f}',fontsize=6.9,weight='bold',ha='center',
                       va='bottom'if j else'top',color=[B,T][j])
        for view,word in [('full','human'),('three','human'),('short','human'),('full','raw')]:
            z=[entry(s,wording=word,view=view)for s in ['model','lex','mixed','code','both','all','both_vs_model']]
            d=z[-1]
            rows.append([m+'B',{'full':'Full','three':'Fixed three','short':'Shortlist'}[view],word.title()]+
                [small(u['avg'])for u in z]+['['+small(d['low'])+', '+small(d['high'])+']'])
    fig.legend([Line2D([],[],marker='o',color=B,ls='',ms=4),Line2D([],[],marker='s',color=T,ls='',ms=4)],['OLMo 2 1B','OLMo 2 7B'],ncol=2,loc='upper center',bbox_to_anchor=(.5,1.14),handletextpad=.3,fontsize=7.2)
    emit('transfer',rows)
    for a in ax:
        for k in ['top','left','right']:a.spines[k].set_visible(False)
        a.grid(axis='x',color=SEAM,lw=.45);a.set_axisbelow(True)
    ax[0].set(yticks=[4,3,2,1,0],yticklabels=['Model','+ lexical','Rules only','+ rules','+ rules, store'],ylim=(-.6,4.52),xlim=(-.5,31),
       xticks=[0,10,20,30],xlabel='Exact workflow (%)')
    ax[1].axvline(0,color=SLATE,lw=.7)
    ax[1].set(yticks=[1,0],yticklabels=['Multimedia','Hugging Face'],ylim=(-.53,1.53),xlim=(-10.6,10.6),xticks=[-10,-5,0,5,10],
       xlabel='Change from uniform practice (points)')
    title(ax[0],'A','Rules on an unfamiliar inventory')
    title(ax[1],'B','Effect of practice by source')
    save(fig,'agent_transfer')
def controls():
    data=load('ctrl300','*main_summary.csv')
    p=load('port298','*core_summary.csv')
    rows=[];grid=[]
    for key,n in zip(order,names):
        q=data[key]
        assert len(q)==53
        for price in ['0.0','0.01','0.05','0.2']:
            sel=[get(q,price=price,method=k)for k in ['live','view_duplicate','rule','memory','sum','residual','portable']]
            if price=='0.05':
                rows.append([n]+[compact(u['joint'])for u in sel]+[compact(sel[-1]['act_frac'])])
            grid.append([n,price]+[small(u['joint'])for u in sel]+[compact(u['act_frac'])for u in [sel[0],sel[5],sel[6]]])
        for price in ['0.05','0.2']:
            for method,a in [('live',0.),('portable',1.)]:
                assert get(p[key],beta=.2,rate=price,gain=a,probe='portable')['joint']==get(q,price=price,method=method)['joint']
    emit('controls',rows);emit('grid',grid)
    fig,ax=plt.subplots(1,3,figsize=(6.65,1.78))
    fig.subplots_adjust(wspace=.32,bottom=.24,top=.8)
    for j,(metric,text,limits)in enumerate([('support','Scores with a gradient',(-4,64)),('joint','Exact plan',(40,70)),('act_frac','Scores for acting',(8,52))]):
        clean(ax[j]);title(ax[j],chr(65+j),text)
        ax[j].set_xticks(range(4),names,fontsize=6.4,rotation=21,ha='right')
        ax[j].set_ylim(*limits)
        for k,key in enumerate(order):
            z=[float(get(p[key],beta=.2,rate=.2,gain=g,probe='portable')[metric])*100 for g in [0.,1.]]
            ax[j].plot([k-.1,k+.1],z,lw=1.35,color=SLATE,zorder=2)
            ax[j].scatter([k-.1],[z[0]],s=20,ec=R,fc='white',lw=1.2,zorder=4)
            ax[j].scatter([k+.1],[z[1]],s=18,ec=T,fc=T,marker='s',zorder=4)
        ax[j].set_xlim(-.53,3.53)
        ax[j].yaxis.set_major_formatter(mpl.ticker.PercentFormatter(100,decimals=0))
    fig.legend([Line2D([],[],marker='o',color=R,ls='',mfc='white',ms=4),Line2D([],[],marker='s',color=T,ls='',ms=4)],
       ['Local replay','Also practice without the store'],ncol=2,loc='upper center',bbox_to_anchor=(.5,1.14),handletextpad=.3,fontsize=7.2)
    save(fig,'agent_prices')
def timing():
    rows=[];extra=[]
    files=list((G/'budget').glob('calls296_*summary.csv'))
    data=[r for p in files for r in read(p)]
    assert len(files)==8 and len(data)==192
    for key,n in zip(order,names):
        for shape in ['fixed','fast']:
            for variant in ['small','medium','wide']:
                r=[x for x in data if x['size']+x['area']==key and x['variant']==variant and x['schedule']==shape]
                def sel(arm):return [x for x in r if x['arm']==arm]
                def value(arm,k):return median(float(x[k])for x in sel(arm))
                def total(arm,k):return sum(int(x[k])for x in sel(arm))
                assert len(r)==(12 if key[0]=='1'else 4)
                arms=['dense','struct','act','teach']
                if shape=='fixed':assert all(x['flips']==x['mismatch']=='0'for x in r)
                times=[pretty(value(k,'wall'))for k in arms]
                calls=[int(value(k,'queries'))for k in arms]
                flips=[total(k,'flips')for k in arms]
                nerr=sum(int(x['mismatch'])for x in r)
                q=[n,shape,variant,small(value('dense','joint')),small(value('dense','alone'))]+times
                extra.append(q+[str(c)for c in calls]+[sum(flips),nerr])
                if variant=='small'and shape=='fixed':rows.append([n]+times+[calls[0],calls[2],calls[3]])
    emit('timing',rows);emit('device',extra)
    for shape in ('fixed','fast'):
        z=[r for r in data if r['schedule']==shape and r['arm']!='dense']
        print(shape,len(z),sum(int(r['overlap'])for r in z),sum(int(r['mismatch'])for r in z),
              sum(int(r['flips'])for r in z),max(float(r['maxdiff'])for r in z))
def fresh():
    rows=[]
    table=load('fresh295','*summary.csv')
    for k,n in zip(order,names):
        for label,method in [('.05','gate5t'),('.20','gate20t')]:
            x,y=[get(table[k],method=method,strategy=s)for s in ['adverse','reduced']]
            assert x['flips']==y['flips']=='0' and x['joint']==y['joint']
            rows.append([n,label,x['n'],x['calibration'],x['lower'],x['conditioned'],x['total'],y['total'],small(x['joint']),
                         pretty(x['dense_time']),pretty(x['ftime']),pretty(y['ftime'])])
    emit('fresh',rows)
if __name__=='__main__':
    for func in [transfer,controls,timing,fresh]:func()

