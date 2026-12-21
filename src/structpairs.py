"""337. Hold the entire one-attempt history fixed before changing the objective."""
from structmodel import Server,parameters,fit,name,sources,ROOT,sha,read,write,variants
from structcheck import location,state
from pathlib import Path
from types import SimpleNamespace
import sys,os,numpy as np,torch,time
def files():return sources()+[ROOT/'src'/'structpairs.py',ROOT/'src'/'structcheck.py',ROOT/'notes'/'337_match_pre.md']
def root(m,a,tag):return 'pairs337_'+m+'_'+a+'_'+tag
def history(m,a,tag):
    d=location(m,a,tag)
    v=read(d/'verified.json')
    assert sha(d/'complete.json')==v['source'] and v['code']==sha(ROOT/'src'/'structcheck.py')
    info=read(d/'complete.json')
    return d,info
def restore(d,info,key):
    p={};y=[]
    for rec in info['cases'][key]['stages']:
        f=d/(key+'_plan'+str(rec['idx'])+'.json')
        assert sha(f)==rec['plan']
        t=read(f);assert set(t).isdisjoint(p)and len(t)==len(rec['log'])
        y.extend(rec['log']);p.update(t)
    assert len(y)==len(p)
    return p,np.asarray(y,float)
def pairs():return [('hit','full'),('porthit','portable')]
def run(m,a,tag):
    from lmcore import make_run,meta,now
    torch.manual_seed(335);torch.set_num_threads(3)
    tic=now()
    d,info=history(m,a,'first')
    dst=make_run(root(m,a,tag),SimpleNamespace(m=m,a=a,tag=tag),files())
    agent=Server(m,a)
    b=agent.b
    assert info['base']==b.cert
    data={}
    for left,right in pairs():
        for row in (left,right):
            plans,y=restore(d,info,row)
            assert list(plans)==b.z['train']
            for col in (left,right):
                method=variants()[col];k,scale,mem=method
                key=row+'_'+col
                start=now()
                v,trace=fit(agent,plans,y,scale,k,mem,steps=60)
                params=parameters(agent,v,b.n,scale)
                f=dst/(key+'_state3.npz')
                np.savez_compressed(f,**params,trace=trace)
                proposal=agent.propose(v,b.n,b.total,scale)
                sig=write(dst/(key+'_plandev.json'),proposal)
                difference=0;delta=0.;price=0.
                if row==col:
                    original=read(d/(row+'_plandev.json'))
                    ref=state(d,row,info['cases'][row]['stages'][-1])
                    difference=sum(proposal[u]!=original[u]for u in original)
                    delta=max(float(abs(ref[k]-x).max()) for k,x in params.items())
                    price=float(trace[-1,0]-ref['trace'][-1,0])
                joint=dict(source=row,target=col,state=sha(f),dev=sig,idx=3,labels=len(plans),hits=int(y.sum()),steps=len(trace),wall=now()-start,
                    objective=float(trace[-1,0]),residual=float(trace[-1,1]),replay=difference,drift=delta,change=price)
                data[key]=joint
                print('retrained',m,a,key,joint['hits'],difference,'drift',delta,price,round(now()-start,2),flush=True)
    report=dict(job=os.environ['SLURM_JOB_ID'],m=m,a=a,prefix=sha(d/'verified.json'),cases=data,elapsed=now()-tic,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(dst/'complete.json',report)
    print('complete',m,a,round(report['elapsed'],2),flush=True)
if __name__=='__main__':run(*sys.argv[1:])

