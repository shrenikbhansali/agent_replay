"""Study 281. Generate whole predictions from pre-existing approved memories, with matched interventions."""
import sys,argparse,time
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
from archive_fit import similarity,Factor
from graph_grade import snapshot,material,checks,MODES
from graph_priority import view,summarize
from graph_engine import AREACODES,ROOT,read,sha,paths,load,references
from graph_store import recover,lexical,alternatives,logfile,OUT,centers
from agent_signals import problem,represent
from api_report import save
from graph_grade import raw_outcomes
def neighbors(v,n):
    # stable chronological tie break
    idx=np.argsort(-v,axis=1,kind='stable')[:,:n]
    rows=np.arange(len(v))[:,None]
    out=np.zeros_like(v);out[rows,idx]=v[rows,idx]
    return out
def normalized_rows(m):
    return m/np.maximum(1e-9,m.sum(axis=1,keepdims=True))
def indicators(bs,plans):
    q=np.zeros((len(plans),len(next(iter(bs.values())).names)**2))
    for row,(u,plan)in enumerate(plans.items()):
        b=bs[u]
        for x in plan['nodes']+plan['links']:q[row,b.ids[x]]=1.
    return q
def shifted(dev,raw,correction):
    assert len(correction)==len(dev)
    return {u:raw[u]+c[b.ids] for (u,b),c in zip(dev.items(),correction)}
def additive(control,predictions,dev,weight=1.):
    return {u:predictions[u]+weight*centers(v[b.ids])for (u,b),v in zip(dev.items(),control)}
def score(dev,y,values):
    return [raw_outcomes(b,y[u],values[u])for u,b in dev.items()]
def learn(factors,raw,**kw):
    return {mode:fac.fit(raw,**kw)for mode,fac in factors.items()}
def adjust(fits,k,harness=True,memory=True):
    bn=0.
    if harness:bn=sum(z.shared for z in fits.values())
    if memory:return bn+k@sum(z.m*z.residual for z in fits.values())
    assert harness
    return np.broadcast_to(bn,(k.shape[0],len(bn)))
def factors(bs,plans,K):
    return {mode:Factor(problem(bs,plans,mode),K)for mode in MODES}
def frozen(m,a,method,seed=279,tag='a',src='both',version='t'):
    area=AREACODES[a];bs,vals,dev=material(m,a)
    plans=recover(m,a,src)
    assert set(plans)<=set(bs)and set(plans).isdisjoint(dev)
    bs={u:b for u,b in bs.items()if u in dev or u in plans}
    assert len(bs)==len(dev)+len(plans)
    lex={u:lexical(b,area)for u,b in bs.items()}
    if method!='base':vals=snapshot(m,a,method,plans,seed,tag,src,version)[0]
    return bs,dev,vals,lex,plans
def compare(m,a,method='base',seed=279,tag='a',grid='main'):
    tic=time.monotonic()
    area=AREACODES[a]
    bs,dev,vals,lex,plans=frozen(m,a,method,seed,tag)
    K,k=similarity(bs,plans,dev)
    settings=[]
    if grid in ('main','subset'):
        settings+=[('global',1.,0.,'lse'),('memory',0.,4.,'lse'),('joint',1.,4.,'lse'),
                   ('weak',1.,1.,'lse'),('strong',1.,16.,'lse'),('sparse',1.,4.,'sq')]
    if grid=='subset':settings=[v for v in settings if v[0]in ('memory','joint','global')]
    assert settings
    fac=factors(bs,plans,K)
    archive=indicators(bs,plans)
    permutation=np.random.default_rng(281).permutation(len(plans))
    refs=references(area,'dev',dev)
    labels=checks(dev,refs)
    fixed=dict(model=m,area=a,teacher='both',weight=method,seed=seed,tag=tag)
    records=[];full=[];stats=[]
    views=['raw','blend']
    if grid=='main'and method=='base':views.append('lex')
    for basis in views:
        raw={u:view(b,vals[u],lex[u],basis)for u,b in bs.items()}
        common=dict(**fixed,basis=basis)
        def assess(label,values):
            z=score(dev,refs,values)
            f=dict(**common,controls=label)
            row=dict(**f,**summarize(z))
            records.append(row)
            full.extend(dict(**f,**info,**s)for info,s in zip(labels,z))
            print(m,a,method,basis,label,*[round(row[h],3)for h in
               ('joint','nodes','path','first','four','solved','cost')],round(time.monotonic()-tic,1),flush=True)
        assess('none',raw)
        if grid=='main':
            for n in (1,8,64):
                nn=normalized_rows(neighbors(k,n))@archive
                assess('nn'+str(n),additive(nn,raw,dev,.5))
        for name,H,M,kind in settings:
            fits=learn(fac,raw,H=H,M=M,kind=kind)
            for mode,z in fits.items():stats.append(dict(**common,controls=name,mode=mode,**z.stats))
            assess(name,shifted(dev,raw,adjust(fits,k)))
            if name=='joint':
                assess('omit_mem',shifted(dev,raw,adjust(fits,k,memory=False)))
                assess('omit_prog',shifted(dev,raw,adjust(fits,k,harness=False)))
                assess('shuffle',shifted(dev,raw,adjust(fits,k[:,permutation])))
                if grid=='main':
                    for n in (1,8,64):assess('top'+str(n),shifted(dev,raw,adjust(fits,neighbors(k,n))))
    prefix=f'arch281_{m}_{a}_{method}_{seed}_{tag}_{grid}_'
    for j,v in [('fits',stats),('cases',full),('summary',records)]:
        save(OUT/(prefix+j+'.csv'),v)
    print('verified',prefix,len(records),len(stats),round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',choices=['1','7'])
    p.add_argument('area',choices=['m','h'])
    p.add_argument('methods',nargs='+')
    p.add_argument('--grid',choices=['main','subset'],default='main')
    p.add_argument('--seed',type=int,default=279)
    p.add_argument('--tag',default='a')
    a=p.parse_args()
    for method in a.methods:compare('olmo'+a.m,a.area,method,a.seed,a.tag,a.grid)

