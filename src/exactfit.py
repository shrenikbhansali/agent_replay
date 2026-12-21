"""346. Failure updates routed to subsets of the trainable components on the same history."""
from structpairs import history,restore,files as oldfiles
from paircheck import located
import structmodel as sm
from structmodel import Server,parameters,fit,ROOT,sha,read,write,variants,logprob,loss
from types import SimpleNamespace
import sys,os,numpy as np,torch,time,itertools
from contextlib import contextmanager
def files():return oldfiles()+[ROOT/'src'/'paircheck.py',ROOT/'src'/'routefit.py',ROOT/'notes'/'341_route_pre.md',ROOT/'src'/'exactfit.py',ROOT/'notes'/'346_precision_pre.md']
def root(m,a,tag):return 'exact346_'+m+'_'+a+'_'+tag
def masks():return [''.join(x)for x in itertools.product('01',repeat=3)]
def slot(k):return 0 if k=='w'else 2 if k=='m'else 1
@contextmanager
def replace(module,**new):
    old={k:getattr(module,k)for k in new}
    for k,v in new.items():setattr(module,k,v)
    try:yield
    finally:
        for k,v in old.items():setattr(module,k,v)
def route(anchor,mask):
    assert mask not in ('000','111')
    def take(model,a,y,n,v,scale,method,extra_view):
        assert extra_view==0
        def scores(items):
            z,t,e=model.output(items,n,n,scale)
            return logprob(a,z+e,t)[0]
        changed=scores(v)
        restricted=scores({k:(x if mask[slot(k)]=='1' else anchor[k])for k,x in v.items()})
        use=torch.where(y.bool(),changed,restricted)
        val=loss(use,y,'bit')
        penalty=sum(x.square().sum()for x in v.values())*.5
        return val+penalty,torch.stack((val,val*0.,penalty,use.max(),use.min(),use.exp().sum()))
    return take
def learn(model,plans,y,mask,anchor,scale):
    if mask=='000':return fit(model,plans,y,scale,'hit',steps=300)
    if mask=='111':return fit(model,plans,y,scale,'bit',steps=300)
    with replace(sm,take=route(anchor,mask)):
        return fit(model,plans,y,scale,'bit',steps=300)
def run(m,a,tag):
    from lmcore import make_run,meta,now
    torch.set_num_threads(3)
    torch.manual_seed(346)
    tic=now()
    d,info=history(m,a,'first')
    prev=located(m,a,'orig')
    before=read(prev/'verified.json')
    assert before['src']==sha(prev/'complete.json')and before['code']==sha(ROOT/'src'/'paircheck.py')
    dst=make_run(root(m,a,tag),SimpleNamespace(m=m,a=a,tag=tag),files())
    agent=Server(m,a);b=agent.b
    assert b.cert==info['base']
    scale=variants()['hit'][1]
    cases={}
    for row in ('hit','full'):
        plans,y=restore(d,info,row)
        assert list(plans)==b.z['train']
        anchor=None
        for mask in masks():
            key=row+'_'+mask
            start=now()
            v,trace=learn(agent,plans,y,mask,anchor,scale)
            if mask=='000':anchor=v
            coef=parameters(agent,v,b.n,scale)
            f=dst/(key+'_state3.npz')
            np.savez_compressed(f,**coef,trace=trace)
            dev=agent.propose(v,b.n,b.total,scale)
            sig=write(dst/(key+'_plandev.json'),dev)
            if mask in ('000','111'):
                z=row+('_hit'if mask=='000'else'_full')
                base=prev/(z+'_plandev.json')
                assert sha(base)==read(prev/'complete.json')['cases'][z]['dev']
                assert list(read(base))==list(dev)
            cases[key]=dict(idx=3,row=row,mask=mask,objective=float(trace[-1,0]),gradient=float(trace[-1,1]),
                wall=now()-start,state=sha(f),dev=sig,steps=len(trace))
            print('fit',m,a,key,round(trace[-1,0],3),round(trace[-1,1],4),round(now()-tic,1),flush=True)
    meta(dst/'complete.json',dict(m=m,a=a,tag=tag,job=os.environ['SLURM_JOB_ID'],cases=cases,origin=sha(d/'verified.json'),
        prev=sha(prev/'verified.json'),base=b.cert,elapsed=now()-tic,peak=torch.cuda.max_memory_allocated()/2**20))
    print('complete',m,a,round(now()-tic,1),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
