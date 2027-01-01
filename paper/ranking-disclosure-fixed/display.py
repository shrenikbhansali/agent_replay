"""Build manuscript displays and check each against the public evidence."""
from pathlib import Path
import hashlib, json, math
from fractions import Fraction
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT=Path(__file__).resolve().parents[2]
E=ROOT/'rank2'/'evidence'
B=Path(__file__).parent/'build'
B.mkdir(exist_ok=True)
manifest={}
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    p=E/p
    manifest[str(p.relative_to(ROOT))]=digest(p)
    return json.loads(p.read_text())
def rows(name,table):
    (B/(name+'.tex')).write_text(''.join(' & '.join(map(str,t))+r' \\'+'\n' for t in table))

mpl.rcParams.update({'font.size':8.3,'font.family':'DejaVu Sans','pdf.fonttype':42,
  'axes.linewidth':.5,'xtick.major.width':.5,'ytick.major.width':.5,'axes.spines.top':False,
  'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#646D78'})
ink='#122B46'
pos='#007562'
neg='#AF4619'
pale='#E4ECF1'
from matplotlib.ticker import ScalarFormatter
from collections import OrderedDict
import gzip
def save(fig,name):
    fig.savefig(B/(name+'.pdf'),metadata={'CreationDate':None})
    plt.close(fig)
def style(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',color=pale,lw=.6);ax.tick_params(labelsize=7.8,length=2,pad=3)
def sixteen():
    result=read('verified_sixteen.json')
    a,b=(np.array(u['difference_pp']) for u in result['worlds'])
    x=np.arange(1,33)
    fig,ax=plt.subplots(figsize=(3.34,2.04))
    fig.subplots_adjust(left=.133,bottom=.216,right=.963,top=.95)
    ax.axvspan(1,16,color='#eaf1f7')
    ax.axhline(0,c='#6c7a8a',lw=.75)
    ax.axvline(16,c='#8c9daf',lw=.7,ls=':')
    ax.plot(x,a,c=pos,lw=1.85)
    ax.plot(x,b,c=neg,lw=1.6,ls=(0,(3,2)))
    for yy,col,mark,x0,y0,label in [(a,pos,'o',30,2.62,'A   +2.25'),(b,neg,'s',27.7,-2.26,'B   −2.25')]:
        ax.plot(32,yy[-1],marker=mark,ms=4,c=col,clip_on=False)
        ax.text(x0,y0,label,ha='right',va='center',c=col,fontsize=7.3,weight='bold')
    ax.text(8.5,-1.04,'Identical printed',ha='center',color=ink,weight='bold',fontsize=7.25)
    ax.text(8.5,-1.69,'accuracies',ha='center',color=ink,weight='bold',fontsize=7.25)
    ax.text(3,2.58,'Athene leads',c=ink,fontsize=7.1)
    ax.set(xticks=[1,8,16,24,32],xlim=(1,32.55),yticks=[-2,-1,0,1,2],ylim=(-2.73,3.1))
    ax.set_ylabel('Accuracy difference (pp)',labelpad=1)
    ax.set_xlabel('Candidates offered ($K$)',labelpad=1)
    ax.tick_params(labelsize=7.8,length=2,pad=2)
    save(fig,'sixteen')

def deployment():
    fig,ax=plt.subplots(1,2,figsize=(6.92,1.98),gridspec_kw={'width_ratios':[1.05,1]})
    fig.subplots_adjust(left=.069,bottom=.218,top=.845,right=.985,wspace=.24)
    for a,name in zip(ax,['A   IFEval: which judge wins?','B   MATH: PRM minus Skywork']):
        style(a);a.set_title(name,loc='left',size=8.8,color=ink,pad=6,weight='bold')
    a=ax[0]
    z=read('census/ppe_ifeval_census.json')
    t=z['t'];k=np.arange(2,t+1)
    for j,col,ls,name,m in [(12,ink,'-','Nemotron','o'),(6,neg,'--','Skywork','^'),(11,pos,'-.','InternLM','s')]:
        y=np.array(z['utility'][j][1:])*100
        a.plot(k,y,color=col,ls=ls,lw=1.48)
        a.text(34,y[-1],name,color=col,va='center',ha='left',size=7.2)
        p=[i-2 for i in (2,3,8) if z['leaders'][i-1]==[j]]
        a.scatter(k[p],y[p],s=11,marker=m,c=col,clip_on=False,zorder=4)
    a.set_xscale('log',base=2);a.set(xticks=[2,4,8,16,32],yticks=[56,59,62,65],ylim=(55.5,66.3),xlim=(2,89))
    a.xaxis.set_major_formatter(ScalarFormatter());a.minorticks_off()
    a.set_ylabel('Accuracy (%)',labelpad=1);a.set_xlabel('Candidates (K)',labelpad=1)
    a=ax[1];z=read('generators/h7_auc_gap.json')['roles']['all']
    q=z['first']['gap'][0]*100
    y=100*(np.array(read('census/h7_census.json')['utility'])[:2,:])
    a.axhline(0,lw=.8,color=ink);a.plot(k,y[0,1:]-y[1,1:],lw=1.65,c=pos)
    a.plot(1,q,'D',ms=3.7,color=neg)
    a.text(6,4.55,'Best-of-K',color=pos,size=7.6,weight='bold',ha='center')
    a.set_xscale('log',base=2);a.set(xticks=[1,2,4,8,16,32],yticks=[-1,1,3,5],ylim=(-1.65,6),xlim=(.83,33))
    a.set_xticklabels(['AUC','2','4','8','16','32']);a.minorticks_off()
    a.set_ylabel('Gap (pp)',labelpad=1);a.set_xlabel('Metric or K on M1',labelpad=1)
    save(fig,'deployment')
def guarantees():
    z=read('generators/h7_certification.json')
    fig,a=plt.subplots(figsize=(3.32,1.74))
    fig.subplots_adjust(.123,.211,.959,.925)
    style(a)
    a.axhline(.1,lw=.75,ls=':',c=ink)
    for i,(name,col,style_,label,mark) in enumerate([('powers',neg,'-','Powers of two','s'),
                                                  ('exchange',pos,'--','Design','o')]):
        y=100*np.array(z['panels']['h7']['all']['designs'][name]['bounds'])
        a.plot(np.arange(2,33),y,ls=style_,lw=1.65,color=col,label=label)
        slots=z['grids'][name]
        a.scatter(slots,[-.3-i*.34]*len(slots),s=10,marker=mark,color=col,clip_on=False)
    a.set(ylim=(-.8,3.55),xlim=(1.6,32.5),xticks=[2,5,10,15,20,25,30],yticks=[0,1,2,3])
    a.set_ylabel('Loss bound (pp)',labelpad=1)
    a.set_xlabel('Candidates (K)',labelpad=1)
    a.legend(loc='upper left',frameon=False,fontsize=7.6,handlelength=2,borderpad=0)
    save(fig,'guarantees')
def tables():
    z=read('reporting/grid_check.json')
    records=sorted(z['records'],key=lambda r:(r['t'],r['m']))
    d=[]
    for r in records:
        f=E/'reporting'/("optimum_%d_%d.json.gz"%(r['t'],r['m']))
        assert r['source']==digest(f);manifest[str(f.relative_to(ROOT))]=digest(f)
        err=Fraction(r['radius'])
        d.append([r['t'],r['m'],f'{math.ceil(err*10**8)/10**6:.6f}',*r['k']])
    rows('design',d)
    names={'h7':'M1','h6':'M7','llama_gsm':'L-G','llama_math':'L-M'}
    dec=[];dets=[]
    for k,title in names.items():
        a=read('generators/'+k+'_certification.json')['panels'][k]['deployment' if 'llama' in k else 'all']['designs']
        grids=['prefix','powers','uniform','exchange','ten']
        dec.append([title,*[a[b]['counts']['1/1000'] for b in grids]])
        for b in ('powers','exchange'):
            m=a[b]
            dets.append([title,'Powers' if b=='powers' else 'Design',f"{m['worst']*100:.2f}",*[f'{100*v:.3f}' for v in
                [m['error']['mean'],m['linear']['error']['mean'],m['log']['error']['mean']]]])
    rows('decisions',dec);rows('accuracy',dets)
    panels={'ppe_math':'PPE MATH','ppe_mmlu_pro':'PPE MMLU-Pro','ppe_gpqa':'PPE GPQA','ppe_mbpp_plus':'PPE MBPP+',
        'ppe_ifeval':'PPE IFEval','college_math':'College','gaokao2023en':'GaoKao','olympiadbench':'Olympiad',
        'minerva_math':'Minerva','gsm':'GSM8K','math_extra':'MATH extra','rb':'RB2',**names}
    out=[]
    for k,name in panels.items():
        a=read('census/'+k+'_census.json')
        out.append([name,a['n'],a['clusters'],a['t'],a['j'],a['counts']['crossed'],
                     f"{100*a['pair_loss']['worst']:.2f}",f"{100*a['auc_loss']['worst']:.2f}"])
    rows('panels',out)
    out=[]
    for s,tag in [('h7','M1'),('h6','M7')]:
        a=read('generators/'+s+'_cost.json')
        for b in ('384','1536','6144'):
            f=a['fixed'][b]['folds']
            out.append([tag,b,*[f"{sum(50*x['methods'][key]['utility'] for x in f):.2f}" for key in
                ['auc','f2','f8','f32','pair','cross','early','early8','halvepair','halveearly']]])
    rows('matched',out)
    for path in sorted((E/'shape').glob('*_shape.json')):
        read('shape/'+path.name)
    hist=read('shape/histogram.json')
    for path in ['pickgap/published.json','census/ifeval_robust.json','generators/h7_grades.json']:
        read(path)
    for path in ['rubric/report.md','rubric/certificate.json.gz']:
        p=E/path;manifest[str(p.relative_to(ROOT))]=digest(p)
    for task in ('h7','h6'):
        read('generators/'+task+'_curves.json')
    for fname in ['gsm_deployment_4-8-2-70_prefix','college_math_deployment_1-16-2-12_prefix']:
        read('prefix/'+fname+'.json')
sixteen()
for f in ['ordinals','verified_three','ppe_dev','verify_joint','joint_result','gpqa_replay','opponent_assess','check_opponent','sixteen_ordinals','sources/ifeval_joint_risk','reverse_cost','reverse_tight','check_half','change']:
    read(f+'.json')
for k in ['paper/extensions/crossfit.json','reviews/v4/extensions/prompt-control.json']:
    manifest[k]=digest(ROOT/k)
deployment()
guarantees()
tables()
(B/'inputs.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')

def panel_map():
    data=json.loads((B.parent/'map.json').read_bytes())
    ordered=[('college_math','College'),('gaokao2023en','GaoKao'),('minerva_math','Minerva'),('olympiadbench','Olympiad'),
             ('gsm','GSM8K'),('math_extra','MATH extra'),('h7','MATH M1'),('h6','MATH M7'),
             ('llama_gsm','Llama GSM'),('llama_math','Llama MATH'),('ppe_math','PPE MATH'),('ppe_mmlu_pro','PPE MMLU-Pro'),
             ('ppe_gpqa','PPE GPQA'),('ppe_ifeval','PPE IFEval'),('ppe_mbpp_plus','PPE MBPP+'),('rb','RewardBench 2')]
    assert set(data)==set(dict(ordered))
    fig,ax=plt.subplots(figsize=(6.89,2.63))
    fig.subplots_adjust(left=.163,right=.983,top=.867,bottom=.102)
    colors=['#155C83','#F3AC36','#61B9A3','#D9DCDF']
    for i,(tag,label) in enumerate(ordered):
        for k,(start,single,end,above,s0,sc,s1) in data[tag].items():
            x=int(k)
            ax.add_patch(mpl.patches.Rectangle((x-.468,i-.437),.936,.874,lw=0,color=colors[0 if start else 1 if single else 2 if end else 3]))
            if above:
                ax.plot(x,i,'o',markersize=2.4,markeredgecolor='white',markeredgewidth=.34,markerfacecolor='#0E1723')
    ax.set_xlim(1.45,64.5)
    ax.set_ylim(15.55,-.55)
    ax.set_yticks(range(16),[label for t,label in ordered])
    ax.tick_params(length=0,pad=2.8,labelsize=7.45)
    ax.set_xticks([2,4,8,12,16,20,24,28,32,40,48,56,64])
    for s in ax.spines.values():s.set_visible(False)
    for i,text in enumerate(['Table (251)','Coverage (+65)','Histogram (+61)','Still open (138)']):
        pos=[.006,.155,.345,.54][i]
        fig.text(pos,.95,'■',fontsize=11,color=colors[i],va='center',ha='left')
        fig.text(pos+.024,.95,text,fontsize=7.55,color=ink,va='center',ha='left')
    fig.text(.728,.95,'●   Measured lead > band (58)',fontsize=7.5,va='center',color=ink)
    ax.text(48.6,8.65,'Candidate count $K$ →',fontsize=8.5,va='center',ha='center',color=ink)
    ax.text(48.6,11,'White columns are printed sizes\nor outside a panel’s range.',fontsize=7.65,linespacing=1.32,ha='center',va='center',color=ink)
    save(fig,'panelmap')

panel_map()
