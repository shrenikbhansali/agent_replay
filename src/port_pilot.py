"""298. Two exposures of the same approved lesson, one has to work without the old episode."""
import time,argparse
import numpy as np
from successor import train,Spec,get_lesson,gather
from joint_dev import Meta,model,MODES,save,OUT,squash,moments,evaluate,compact
from score_cert import correct,predict
def params(scope):
    for beta in ([.04,.2]if scope=='core'else [.25,.5]):
        for lam in ([.2,.05]if scope=='core'else[.05,0.]):
            p=Spec(gate='fixed',floor=beta,charge=lam,premium=.5)
            yield p,0.,'portable'
            yield p,.2,'portable'
            yield p,1.,'portable'
            yield p,.2,'neural'
def run(m,a,practice,scope='core',tag='a',seed=286):
    tic=time.monotonic()
    v,y=model(m,a,practice,seed,tag)
    alg=Meta(v.bs,v.book,v.plans)
    cal=moments(v.bs,v.plans,v.vals)
    obs={u:squash(q,cal,1.)for u,q in v.vals.items()}
    name=f'port298_{m}_{a}_{practice}_{seed}_{tag}_{scope}'
    sm=[];st=[];cases=[]
    for p,alpha,kind in params(scope):
        fixed=dict(model=m,area=a,method=practice,tag=tag,seed=seed,beta=p.floor,rate=p.charge,gain=alpha,probe=kind)
        fit=train(alg,obs,p,alpha,kind)
        state=alg.issue(fit)
        stat={}
        for k,q in fit.items():
            ch=alg.channels[k]
            require,cover=q.lower(ch.f,gather(ch.coords,obs))
            stat[k]=dict(core=len(require),extra=len(cover),lower=len(require)+len(cover),**q.stats)
            st.append(dict(**fixed,channel=k,**stat[k]))
        cheap,width=state.emit(v.bs,v.book,v.dev)
        data=list(evaluate(v,y,obs,cheap,width,r=p.r))
        summary=compact(data)
        # Portable intervention holds the weights, program and normalized neural scores unchanged.
        plain={u:v.book[u].emit(state.plan.program)for u in v.dev}
        dense=np.array([z['joint']for z in data])
        sums=[]
        for u,b in v.dev.items():
            x=width[u]*obs[u]
            test=y[u]
            def trial(z):return correct(predict(b,z),test)
            sums.append(dict(portable=trial(plain[u]+x),memory=trial(cheap[u]-plain[u]+x),
                naive=trial(plain[u]),alone=trial(x)))
        extras={k:np.mean([x[k]for x in sums])for k in sums[0]}
        totals={key:sum(s[key]for s in stat.values())for key in
            ('occurrences','core','extra','lower','nonzero','native','isolated','force','mass','local','private','effective','edits')}
        denom=max(1,totals['occurrences'])
        result=dict(**fixed,**summary,**totals,**extras,demand=totals['lower']/denom,support=totals['nonzero']/denom,
           alone_need=totals['native']/denom,residual=totals['isolated']/denom)
        sm.append(result)
        cases.extend(dict(**fixed,**z,**s)for z,s in zip(data,sums))
        print(name,p.floor,p.charge,alpha,kind,*[round(result[k],5)for k in
             ('joint','base','portable','naive','act_frac','teach_frac','support','residual','demand','mass')],
              round(time.monotonic()-tic,1),flush=True)
        save(OUT/(name+'_summary.csv'),sm);save(OUT/(name+'_fits.csv'),st)
    save(OUT/(name+'_cases.csv'),cases)
    print('verified',name,len(cases))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('sizes');p.add_argument('areas');p.add_argument('practice');p.add_argument('--scope',default='core')
    args=p.parse_args()
    for m in args.sizes:
        for a in args.areas:run(m,a,args.practice,args.scope)

