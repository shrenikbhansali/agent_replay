"""294. Exploratory replay on 286. Conditional acting and teaching costs for the same policy."""
from types import SimpleNamespace
from dataclasses import replace
import time,sys,argparse,numpy as np
from score_cert import model,predict,correct,compact,squash,moments,OUT,save
from joint_agent import Meta,Spec,MODES
from mask_agent import profile

def grid(scope):
    if scope in ('main','fast','test'):
        yield 'gate',Spec()
        yield 'gate1',Spec(charge=.01)
        if scope=='test':return
        yield 'gate5',Spec(charge=.05)
        yield 'gate5t',Spec(charge=.05,premium=.5)
        yield 'flat',Spec(gate='flat')
        yield 'flat1',Spec(gate='flat',charge=.01)
        yield 'flat5',Spec(gate='flat',charge=.05)
        for b in [.1,.25,.5,1.]:
            yield 'fixed'+str(b),Spec(gate='fixed',floor=b)
        if scope=='fast':return
        yield 'gate0',Spec(charge=.001)
        yield 'gate10',Spec(charge=.1)
        yield 'gate20',Spec(charge=.2)
        yield 'gate20t',Spec(charge=.2,premium=.5)
        yield 'gate1t',Spec(charge=.01,premium=.5)
        yield 'flat20',Spec(gate='flat',charge=.2)
        for b in [.04,.25,.5]:
            yield 'pay'+str(b),Spec(gate='fixed',floor=b,charge=.05)
        return
    if scope=='channel':
        for c in [0.,.01,.05]:
            for label,R,M in [('without',0.,0.),('program',.25,0.),('memory',0.,4.),('couple',.25,4.)]:
                yield label+str(c),Spec(R=R,M=M,charge=c)
        return
    raise KeyError(scope)

def evaluate(v,y,obs,external,weights,r=.5,law='path',audit=True):
    for u,b in v.dev.items():
        cheap=external[u];raw=v.vals[u];width=weights[u]
        t=width*obs[u]
        zz,links,row=profile(b,cheap,width,t,r,audit,law)
        target=y[u];pair=(zz,links)
        base=predict(b,cheap,law)
        if audit:assert pair==predict(b,cheap+t,law)
        score=correct(pair,target);initial=correct(base,target)
        yield dict(uid=u,toolset=target['group'],size=b.n,**row,joint=score,tools=int(zz==target['nodes']),
              different=int(base!=pair),base=initial,issued=correct(predict(b,v.output[u],law),target),
              net=correct(predict(b,raw,law),target),rescue=int(score and not initial),harm=int(initial and not score))

def summary(v,y,obs,state,**kw):
    cheap,scale=state.emit(v.bs,v.book,v.dev,**kw)
    return compact(list(evaluate(v,y,obs,cheap,scale,audit=False)))
def run(m,area,practice,tag='a',seed=286,scope='main'):
    tic=time.monotonic()
    v,y=model(m,area,practice,seed,tag)
    learner=Meta(v.bs,v.book,v.plans)
    cal=moments(v.bs,v.plans,v.vals)
    obs={u:squash(q,cal,1.)for u,q in v.vals.items()}
    sm=[];st=[];dets=[]
    job=f'joint294_{m}_{area}_{practice}_{seed}_{tag}_{scope}'
    print(job,len(v.plans),cal,flush=True)
    for label,spec in grid(scope):
        fixed=dict(model=m,area=area,policy=practice,seed=seed,tag=tag,method=label)
        models=learner.train(obs,spec)
        state=learner.issue(models)
        counts={}
        for k,f in learner.channels.items():
            z=models[k]
            calls=f.validate(obs,z)
            counts[k]=calls
            st.append(dict(**fixed,channel=k,**calls,**z.stats,**spec.meta()))
        cheap,scale=state.emit(v.bs,v.book,v.dev)
        rows=list(evaluate(v,y,obs,cheap,scale,r=spec.r))
        z=compact(rows)
        n=sum(q['nend']for q in counts.values())
        out=dict(**fixed,**z,refit=sum(q['must']+q['optional']for q in counts.values())/n,
            fixed_target=sum(q['static']for q in counts.values())/n,
            node_b=models['node'].stats['bavg'],wire_b=models['typed_tree'].stats['bavg'],
            program=sum(q.stats['edits']for q in models.values()),gap=max(q.stats['relative']for q in models.values()))
        sm.append(out)
        dets.extend(dict(**fixed,**v)for v in rows)
        print(job,label,*[round(out[k],4)for k in
                 ('joint','base','issued','act_frac','teach_frac','refit','fixed_target','node_b','wire_b')],
                 round(time.monotonic()-tic,2),flush=True)
    for suffix,rows in [('summary',sm),('cases',dets),('fits',st)]:save(OUT/f'{job}_{suffix}.csv',rows)
    print('verified',job,len(dets),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('sizes');p.add_argument('areas');p.add_argument('practice',nargs='+')
    p.add_argument('--tag',default='a');p.add_argument('--seed',type=int,default=286);p.add_argument('--scope',default='main')
    args=p.parse_args()
    for m in args.sizes:
        for a in args.areas:
            for practice in args.practice:run(m,a,practice,args.tag,args.seed,args.scope)

