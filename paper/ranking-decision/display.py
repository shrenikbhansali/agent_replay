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
def example():
    fig,ax=plt.subplots(figsize=(3.32,1.26));fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,10.6),ylim=(0,4.05));ax.axis('off')
    def label(x,y,s,**kw):
        ax.text(x,y,s,va='center',ha='center',**kw)
    for x,title in [(2.44,'Descending score'),(6.2,'File 1'),(7.9,'File 2'),(9.69,'Top')]:
        label(x,3.6,title,fontsize=8.2,weight='bold',color=ink)
    seq=[('P1','F1','F2','P2'),('F2','P2','P1','F1')]
    for y,order in zip([2.45,1.03],seq):
        for j,it in enumerate(order):
            x=.73+1.13*j
            ax.add_patch(FancyBboxPatch((x-.47,y-.52),.94,1.04,boxstyle='round,pad=0.02,rounding_size=.12',
                           fc=pos if it[0]=='P' else neg,lw=0))
            label(x,y,'$'+it[0]+'_'+it[1]+'$',color='white',fontsize=9.5,weight='bold')
        wins=[sum(order.index('P'+p)<order.index('F'+f) for p,f in zip('12',a)) for a in ('12','21')]
        assert wins==[1,1]
        for x,w in zip([6.2,7.9],wins):label(x,y,str(w)+'/2',color=ink,fontsize=9)
        good=order[0].startswith('P')
        label(9.69,y,'Pass' if good else 'Fail',weight='bold',color=pos if good else neg,fontsize=8.5)
    ax.plot([5,5],[.43,3],lw=.5,c='#abb6be')
    fig.savefig(B/'rotation.pdf');plt.close(fig)

def floorgap(a):
    # Report downwards to avoid overstating a certificate by rounding.
    return f"{math.floor(a*100000)/1000:.3f}"
cert=[]
for task,short,k,h in [('college_math','College',64,1),('college_math','College',8,8),('gsm','GSM',32,4),('gsm','GSM',8,8)]:
    field=f'{k}_{h}'
    line=[short,k,h]
    for role in ['selection','deployment']:
        prefix=Path('inverse')/f'{task}_{role}'
        d=read(str(prefix)+'_bands.json')
        audit=read(str(prefix)+'_verified.json')
        assert audit['source']==d['source']
        assert audit['public_sha256']==hashlib.sha256(json.dumps(d,separators=(',',':'),sort_keys=True).encode()).hexdigest()
        m=d['config'][field]['order']
        extremes=[(int(a),int(b)) for a,b,_,_ in m['bands']]
        gap=Fraction(min(v[0]-u[1] for u,v in zip(extremes,extremes[1:])),int(m['d']))
        assert float(gap)==m['min_gap']>0
        check=audit['results'][field+'/order']
        assert Fraction(int(check['min_gap_num']),int(check['d']))>=gap
        assert m['max_cells']==max(t[2] for t in m['bands'])
        line.append(floorgap(gap))
    line.extend([m['max_cells'],audit['n']*audit['t']])
    cert.append(line)
rows('cert',cert)
names={'college_math':'College','gsm':'GSM','rb':'RB2'}
plan=ROOT/'prereg/rank2_forecasts.json'
forecast=json.loads(plan.read_text())['panels']
manifest[str(plan.relative_to(ROOT))]=digest(plan)
example()
data={}; intervals={}; comparison=[]; switches=[]; predrows=[]; checks=[]
for t,short in names.items():
    x=data[t]=read('decision/'+t+'_main.json')
    z=read('decision/'+t+'_bootstrap.json')
    raw=read('decision/'+t+'_slot.json')
    full=read('decision/'+t+'_full.json') if t!='rb' else x
    f=forecast[t]
    assert x['models']==f['models']==z['models']
    assert x['plan']==z['plan']==digest(plan)
    mu=np.asarray(x['utility']); D=np.array(x['disagreement'])
    np.testing.assert_allclose(mu,x['diagnostic_deploy']['target_mean'],atol=1e-12,rtol=0)
    np.testing.assert_allclose(D,D.T,atol=1e-12,rtol=0)
    assert np.all(np.abs(mu[:,None]-mu[None])<=D+1e-10)
    for b,est in x['estimates'].items():
        for k,r in est['methods'].items():
            p=np.asarray(r['freq'])
            assert abs(p.sum()-1)<1e-10 and r['spent']<=int(b)*len(mu)
            for v,y in [('utility',p@mu),('regret',mu.max()-p@mu),('disagree',p@D@p),
                        ('switch',1-p@p),('within_half',p@(mu>=mu.max()-.005))]:
                assert abs(y-r[v])<1e-11
        for nm,r in est['contrasts'].items():
            a,c=nm.split('-')
            assert abs(est['methods'][a]['utility']-est['methods'][c]['utility']-r['gain'])<1e-11
    primary='halveearly-halvepair'
    e=x['estimates']['192']
    c=e['contrasts'][primary]
    assert x['predicted']==f['predictions']['192']['contrasts'][primary]['gain']
    assert abs(c['gain']-x['realized'])<1e-10
    v=z['contrasts'][primary]['joint']
    assert np.allclose([v['quantiles'][i] for i in [0,-1]],[.025/3,1-.025/3])
    lo,hi=100*v['values'][0],100*v['values'][-1]
    intervals[t]=[lo,hi]
    comparison.append([short,*[f"{100*a:.3f}" for a in [x['predicted'],c['gain']]],f"[{lo:.3f}, {hi:+.3f}]"])
    switches.append([short,*[f"{100*c[v]:.2f}" for v in ['chosen_different','grade_different','mass_one_point_better','mass_one_point_worse']]])
    a=e['methods']['pair']
    predrows.append([short,*[f"{100*f['diagnostic'][v]['switch']:.1f}" for v in ['margin','joint','resample']],f"{100*a['switch']:.1f}"])
    checks.append([short,*[f"{100*y:.3f}" for y in (raw['realized'],full['realized'],z['contrasts'][primary]['joint']['values'][1],z['contrasts'][primary]['joint']['values'][-2])]])
for n,t in [('contrasts',comparison),('switches',switches),('forecasts',predrows),('checks',checks)]:rows(n,t)
def policy():
    methods={'pair':'Pair','match':'Match','cross':'Cross','few':'Two negatives','mixpair':'Mixed pair','small':'Four',
             'direct':'Direct','early':'Early','blocks':'Groups','longer':'Larger pool','all':'All','blend':'Blend','correct':'Correct',
             'halve':'Direct SH','halveearly':'Early SH','halvepair':'Pair SH'}
    assert set(methods)==set(data['gsm']['estimates']['192']['methods'])
    out=[]
    for key,label in methods.items():
        row=[label]
        for t,x in data.items():
            for b in ['48','192','384']:
                u=x['estimates'][b]['methods'][key]['utility']
                best=max(a['utility'] for a in x['estimates'][b]['methods'].values())
                st=f'{100*u:.2f}'
                row.append(r'\textbf{'+st+'}' if abs(u-best)<1e-12 else st)
        out.append(row)
    rows('policies',out)
    out=[]
    for key in ['pair','direct','early','mixpair','halve','halveearly','halvepair']:
        row=[methods[key]]
        for x in data.values():
            r=x['estimates']['192']['methods'][key]
            row.extend([f"{100*r[v]:.1f}" for v in ('switch','disagree','within_half')]+[f"{r['completed']:.1f}"])
        out.append(row)
    rows('choices',out)
policy()

def bounds():
    import sys
    sys.path.insert(0,str(ROOT))
    from rank2.identified import envelope,counts
    fig,ax=plt.subplots(figsize=(3.29,1.77))
    fig.subplots_adjust(.153,.239,.98,.955)
    k=np.arange(1,17)
    d=np.array([[float(v)*100 for v in envelope(8,8,Fraction(7,8),int(z))] for z in k])
    for j,y in enumerate(([0]+[1]*8+[0]*7,[1]*7+[0]*8+[1])):
        np.testing.assert_allclose(d[:,j],[v*100/math.comb(16,s) for s,v in enumerate(counts(y),start=1)])
    ax.fill_between(k,d[:,0],d[:,1],color=pale)
    for j,col,marker in [(0,neg,'s'),(1,pos,'o')]:
        ax.plot(k,d[:,j],color=col,marker=marker,ms=2.8,lw=1.4,markeredgewidth=0)
    ax.annotate('Same 7 of 8 wins\non every matching',(11.3,69),ha='center',va='center',color=ink,fontsize=8)
    ax.text(4.3,15,'Fail first',color=neg,ha='left',fontsize=8)
    ax.text(15.9,87,'Pass first',color=pos,ha='right',fontsize=8)
    ax.set(xlim=(.7,16.3),ylim=(-2,104),xticks=(1,2,4,8,12,16),yticks=(0,25,50,75,100))
    ax.set_xlabel('Number of answers considered',labelpad=1)
    ax.set_ylabel('Success (%)',labelpad=1)
    ax.tick_params(length=2,pad=1)
    ax.grid(axis='y',lw=.4,color='0.85');ax.set_axisbelow(True)
    fig.savefig(B/'bounds.pdf')
    plt.close(fig)

def effects():
    fig,ax=plt.subplots(1,2,figsize=(6.85,1.57),gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(.107,.27,.973,.82,wspace=.50)
    for a in ax:
        a.set_axisbelow(True)
        a.tick_params(axis='both',length=0,pad=3)
        a.grid(axis='x',color='#CDD3D8',lw=.5)
        a.set_ylim(-.48,2.65)
    a=ax[0]
    a.set_title('A    Every judge can occupy every position',loc='left',weight='bold',fontsize=8.6,color=ink)
    x=read('decision/college_math_full.json')
    levels=read('inverse/college_math_deployment_bands.json')['config']['64_1']['order']
    for i,(lo,hi,_,_) in enumerate(levels['bands']):
        l,h=(100*int(v)/int(levels['d']) for v in (lo,hi))
        a.axvspan(l,h,color=pos,alpha=.3)
        a.plot([(l+h)/2]*4,[2.2,1.45,.70,-.05],color=pos,marker='s',ms=4,lw=0)
    y=[2.2,1.45,.70,-.05]
    a.scatter(np.array(x['utility'])*100,y,s=22,marker='o',color=ink,edgecolors='white',linewidths=.5,zorder=4)
    a.set(xlim=(44,51.1),xticks=[44,46,48,50])
    a.set_yticks(y,['Ace 7B','Ace 72B','Qwen 1.7B','Llama 1B'])
    a.set_xlabel('College Math best-of-64 success (%)',labelpad=2)
    a=ax[1]
    a.set_title('B    Early direct minus pair halving',loc='left',weight='bold',fontsize=8.6,color=ink)
    a.axvline(0,c=ink,lw=.75)
    for i,t in enumerate(names):
        y=2-i
        lo,hi=intervals[t]
        a.plot([lo,hi],[y,y],lw=1.7,c=neg)
        a.scatter(100*data[t]['realized'],y,s=24,c=neg,zorder=3)
        a.scatter(100*data[t]['predicted'],y+.22,s=23,marker='D',facecolor='white',edgecolor=ink,linewidth=.9,zorder=4)
    a.set(xticks=[-1.2,-.8,-.4,0,.4],xlim=(-1.38,.45))
    a.set_yticks([2,1,0],names.values())
    a.set_xlabel('Change in deployment success (points)',labelpad=2)
    fig.savefig(B/'effects.pdf')
    plt.close(fig)
bounds()
effects()
(B/'inputs.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
