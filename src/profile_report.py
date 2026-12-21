"""Use identical complete-plan and co-fitted evaluations across studies 279 and 283."""
from types import SimpleNamespace
import sys,argparse,time
import numpy as np
from archive_fit import lse,norm2,similarity
from profile_io import verify_run
from profile_schedule import fit_anchor,upper,BUDGETS,MODES,distribution
from archive_graph import frozen,factors,adjust,shifted,checks,score,view,summarize
from graph_grade import snapshot
from graph_store import OUT,ROOT,AREACODES,read,write,sha
from graph_engine import references
from api_report import save
def digest(model,a,tag,seed,method):
    return f'system284_{model}_{a}_{tag}_{seed}_{method}'
def measure(fac,vals,H,M,T=.3):
    return {k:fit_anchor(f,f.p.gaps(vals),H,M,T) for k,f in fac.items()}
def components(info):return {k:x[0]for k,x in info.items()}
def trial(fac,prior,now,old,new,T=.3):
    z,lp,lc,h0=old
    u,_,_,h1=new
    change=fac.p.gaps(now)-fac.p.gaps(prior)
    loss0=lse(h0,fac.p.cases,fac.n,T)[0]/fac.n
    loss1=lse(h0+change,fac.p.cases,fac.n,T)[0]/fac.n
    frozen=loss1-loss0
    bound=upper(change,lp,lc,T)/fac.n
    oneside=upper(change,lp,lc,T,1.)/fac.n
    true=u.stats['prim']-z.stats['prim']
    max_true=u.stats['replay']-z.stats['dual']
    min_true=u.stats['dual']-z.stats['replay']
    slack=z.stats['replay']-z.stats['dual']
    assert min_true-1e-7<=true<=max_true+1e-7
    assert min_true<=frozen+1.e-7 and true<=frozen+slack+1.e-7+u.stats['gap']
    assert frozen<=bound+1.e-7
    eff=(np.exp(lp)@change)/fac.n
    return dict(prim0=z.stats['prim'],prim1=u.stats['prim'],before_loss=loss0,old_loss=loss1,change=true,
           low=min_true,high=max_true,static=frozen,upper=bound,one=oneside,slack=slack,initial_derivative=eff,
           max_abs=float(np.max(abs(change))),mean_abs=float(np.mean(abs(change))),
           profile_fraction=float((np.abs(fac.contrasts(z.read(fac.K)))>1.e-5).mean()),
           old_mass=z.flow.sum(),new_mass=u.flow.sum(),
           old_support=z.stats['support'],new_support=u.stats['support'],old_nn=z.stats['nnz'],new_nn=u.stats['nnz'])
def trained(m,a,policy,seed,tag,plans,prior):
    if policy=='base':return prior,None
    if '-'in policy:
        config,loss=policy.split('-')
        return verify_run(SimpleNamespace(model=m,area=a,config=config,loss=loss,seed=seed,tag=tag))
    return snapshot(m,a,policy,plans,seed,tag)
def clean(y):
    # Tools having the same set must count as one resampling group.
    assert len(y)>0 and all(set(r['nodes'])and set(r['links'])for r in y.values())
def run(m,a,methods,seed=279,tag='a',minimal=False):
    tic=time.monotonic()
    area=AREACODES[a]
    bs,dev,vals,lex,plans=frozen(m,a,'base')
    K,k=similarity(bs,plans,dev)
    fac=factors(bs,plans,K)
    assert all(p.p.uids==list(plans)for p in fac.values())
    perm=np.random.default_rng(281).permutation(len(plans))
    old={}
    for kind in ('raw','blend'):
        raw={u:view(b,vals[u],lex[u],kind)for u,b in bs.items()}
        old[kind]=measure(fac,raw,1.,4.)
    y=references(area,'dev',dev);clean(y)
    labels=checks(dev,y)
    for method in methods:
        trainedscores,info=trained(m,a,method,seed,tag,plans,vals)
        head=digest(m,a,tag,seed,method)
        fixed=dict(model=m,area=a,tag=tag,seed=seed,method=method)
        if info is not None:save(OUT/(head+'_verified.csv'),[dict(**fixed,**info)])
        summary=[];allcases=[];losses=[]
        for kind in ['raw','blend']:
            raw={u:view(b,trainedscores[u],lex[u],kind)for u,b in bs.items()}
            prior={u:view(b,vals[u],lex[u],kind)for u,b in bs.items()}
            common=dict(**fixed,basis=kind)
            learned={}
            for cfg in ('shared','memory','both','none'):
                current=measure(fac,raw,*BUDGETS[cfg])
                learned[cfg]=components(current)
                anchor=old[kind]if cfg=='both'else measure(fac,prior,*BUDGETS[cfg])
                for mode in MODES:
                    change=trial(fac[mode],prior,raw,anchor[mode],current[mode])
                    losses.append(dict(**common,controls=cfg,mode=mode,**change))
            shared,local,both=learned['shared'],learned['memory'],learned['both']
            initial=components(old[kind])
            saved_h=adjust(initial,k,memory=False)
            saved_m=adjust(initial,k,harness=False)
            new_h=adjust(both,k,memory=False)
            new_m=adjust(both,k,harness=False)
            assert np.allclose(new_h+new_m,adjust(both,k))
            def schemes():
                yield 'none',None
                yield 'shared',adjust(shared,k)
                yield 'memory',adjust(local,k)
                yield 'both',new_h+new_m
                yield 'frozen',saved_h+saved_m
                if minimal:return
                yield 'independent',adjust(shared,k)+adjust(local,k)
                yield 'no_key',new_h
                yield 'no_program',new_m
                yield 'old_key',new_h+saved_m
                yield 'old_program',saved_h+new_m
                yield 'shuffle',adjust(both,k[:,perm])
            for control,field in schemes():
                output=raw if field is None else shifted(dev,raw,field)
                rows=score(dev,y,output)
                assert len(rows)==len(labels)
                base=dict(**common,controls=control)
                allcases.extend(dict(**base,**s,**r)for s,r in zip(labels,rows))
                sv=summarize(rows)
                summary.append(dict(**base,**sv))
                if control in ('none','memory','shared','both','frozen'):
                    print(m,a,method,kind,control,*[round(sv[z],4)for z in ('joint','nodes','path','first','solved')],
                          round(time.monotonic()-tic,1),flush=True)
        for suffix,rows in [('loss',losses),('cases',allcases),('summary',summary)]:
            save(OUT/(head+'_'+suffix+'.csv'),rows)
        print('validated',head,len(allcases),len(summary),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',choices=['1','7'])
    p.add_argument('area',choices=['m','h'])
    p.add_argument('method',nargs='+')
    p.add_argument('--seed',type=int,default=279)
    p.add_argument('--tag',default='a')
    p.add_argument('--minimal',action='store_true')
    q=p.parse_args()
    run('olmo'+q.m,q.area,q.method,q.seed,q.tag,q.minimal)

