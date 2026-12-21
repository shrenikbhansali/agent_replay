"""300 | Keep earned plans and model responses identical across rewrites of the external agent."""
import argparse, time
from dataclasses import replace
import numpy as np
from agent_signals import Problems
from successor import Spec,train,Lesson,fit_pair,gather,bound_cost,minimize,norm2
from joint_dev import Meta,model,MODES,save,OUT,squash,moments,evaluate,compact
from score_cert import correct,predict

def fit_record(f,t,code,p,start=None):
    """Memory after a fixed program. Apply the same price to the combined gaps."""
    i,j=f.pos,f.neg
    b=np.full(f.sz,p.floor)
    c=f.p.within()**p.exponent/p.tau
    s=np.sqrt(p.M)
    def calc(x,final=False):
        a=s*f.forward(x)
        d=code+(a[i]-a[j])
        h=np.maximum(p.r+p.floor*(t[j]-t[i])-d,0.)
        cost,l=bound_cost(f,d,b,p)
        z=c*h
        term=f.align(z+l)
        val=.5*(h@z+norm2(x))+cost
        grad=x-s*f.backward(term)
        if final:
            # Optimality gap by minimizing the tangent lower bound plus the quadratic exactly.
            rel=.5*norm2(grad)/max(1.,val)
            assert rel<.0004,(rel,val,res.nit)
            return f.vector(term),rel,val
        return val,grad
    res=minimize(calc,np.zeros(f.sz) if start is None else start,jac=True,method='L-BFGS-B',
       options={'ftol':2.e-12,'gtol':2.e-8,'maxiter':900,'maxls':70,'maxcor':14})
    return calc(res.x,True)

def run(m,a,practice,seed=286,tag='a',level='main'):
    tic=time.monotonic()
    v,y=model(m,a,practice,seed,tag)
    learner=Meta(v.bs,v.book,v.plans)
    cal=moments(v.bs,v.plans,v.vals)
    obs={u:squash(q,cal,1.)for u,q in v.vals.items()}
    name=f'ctrl300_{m}_{a}_{practice}_{seed}_{tag}_{level}'
    sm=[];cases=[]
    levels={'main':[.05,.0,.01,.2],'check':[.05],'normal':[.05],'free':[0.],'light':[.01],'high':[.20]}
    for lam in levels[level]:
        p=Spec(gate='fixed',floor=.2,charge=lam,premium=.5)
        def measure(entry,prog,mem,ratio=1.,gap=0.):
            state={k:replace(prog[k],spec=p,mem=mem[k].mem*(mem[k].spec.M/p.M)*ratio)for k in MODES}
            if prog is not mem:assert not any(f.spec.M for f in prog.values())
            agent=learner.issue(state,check=False)
            cheap,width=agent.emit(v.bs,v.book,v.dev)
            fixed=dict(model=m,area=a,practice=practice,seed=seed,tag=tag,method=entry,price=lam)
            plain={u:v.book[u].emit(agent.plan.program)for u in v.dev}
            data=list(evaluate(v,y,obs,cheap,width,r=p.r))
            for row in data:
                u=row['uid'];t=width[u]*obs[u]
                def acc(z):return correct(predict(v.dev[u],z),y[u])
                row.update(rules=acc(plain[u]),nomem=acc(plain[u]+t),norules=acc(cheap[u]-plain[u]+t))
            edits=sum(e.stats['edits']for e in prog.values())
            records=int(np.sum(np.max(np.abs(agent.plan.records),axis=1)>1.e-6))
            rel=max([e.stats['rel']for e in list(prog.values())+list(mem.values())]+[gap])
            summary=compact(data)
            extra={key:np.mean([e[key]for e in data])for key in ('rules','nomem','norules')}
            report=dict(**fixed,**summary,**extra,records=records,edits=edits,rel=rel)
            sm.append(report)
            cases.extend(dict(**fixed,**e)for e in data)
            print(name,lam,entry,*[round(report[k],5)for k in
              ('joint','base','nomem','norules','act_frac','teach_frac')],edits,records,'%.3g'%rel,
              round(time.monotonic()-tic,2),flush=True)
            save(OUT/(name+'_partial.csv'),sm)
        def fit(p=p,alpha=0.,view='portable'):
            try:return train(learner,obs,p,alpha,view)
            except AssertionError as error:
                # A difficult duplicate view can still have a large dual gap at 900 iterations.
                if 'ITERATIONS' not in str(error):raise
                print('retry with increased iteration budget',str(error),flush=True)
                return train(learner,obs,p,alpha,view,limit=5400)
        for entry,alpha,view in [('live',0.,'portable'),('portable',1.,'portable')]:
            spec=fit(p,alpha,view)
            measure(entry,spec,spec)
        rule=fit(replace(p,M=0.))
        memory=fit(replace(p,R=0.))
        measure('rule',rule,rule);measure('memory',memory,memory)
        measure('sum',rule,memory)
        sequential={};gap=0.
        for k,h in learner.channels.items():
            record,d,_=fit_record(h.f,gather(h.coords,obs),rule[k].code_gap,p)
            gap=max(gap,d)
            sequential[k]=replace(memory[k],mem=record)
        measure('residual',rule,sequential,gap=gap)
        if level=='check':
            for k,h in learner.channels.items():
                record,_,_=fit_record(h.f,gather(h.coords,obs),np.zeros(len(h.f.pos)),p)
                contrast=h.f.contrasts(h.f.K@(p.M*(record-memory[k].mem)))
                print('zero offset maxdiff',k,max(abs(contrast)),flush=True)
                assert max(abs(contrast))<.005
            continue
        measure('third',rule,memory,1./3.)
        measure('half',rule,memory,.5)
        measure('double',rule,memory,2.)
        for view in ['duplicate','memory','half']:
            spec=fit(p,1.,view)
            measure('view_'+view,spec,spec)
        if lam==.05:
            for M in [.125,.5,1.,2.,8.]:
                spec=fit(replace(p,M=M))
                measure('joint_'+str(M),spec,spec)
    assert len(cases)==len(sm)*len(v.dev)
    save(OUT/(name+'_cases.csv'),cases)
    save(OUT/(name+'_summary.csv'),sm)
    print('checked',name,len(cases),len(sm),flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('sizes');q.add_argument('areas');q.add_argument('practice')
    q.add_argument('--seed',type=int,default=286);q.add_argument('--tag',default='a');q.add_argument('--level',default='main')
    args=q.parse_args()
    for m in args.sizes:
        for a in args.areas:run(m,a,args.practice,args.seed,args.tag,args.level)

