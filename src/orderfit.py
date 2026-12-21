"""344. Independent hashed orders of the same online stream. Public information only in the fitter."""
import structlaw as law,structmodel as sm,structcheck as sc
from structmodel import ROOT,OUT,sha,read,write,variants,Server,fit,parameters,stem
from structpairs import restore
from gifts import sample,digest
from routefit import replace
from contextlib import contextmanager
from types import SimpleNamespace
import numpy as np,torch,sys,os,hashlib,math,gc

def files():
    return sm.sources()+[ROOT/'src'/k for k in ['routefit.py','structcheck.py','structpairs.py','gifts.py','orderfit.py']]+[ROOT/'notes'/'344_orders_pre.md']
def name(m,a,t):return f'order344_{m}_{a}_{t}'
def indexof(t):return int(t.split('_')[0])
def permute(xs,j):
    return np.array(sorted(range(len(xs)),key=lambda i:hashlib.sha256(f'344|{j}|{xs[i]}'.encode()).digest()))
def ix(sizes,order):
    offsets=np.cumsum(np.r_[0,sizes])
    return np.concatenate([np.arange(offsets[i],offsets[i+1],dtype=np.int64)for i in order])
def shuffle(z,T,j):
    n=len(z['train'])
    ix0=permute(z['train'],j);order=np.r_[ix0,n:len(T['length'])]
    z1=dict(z,train=[z['train'][i]for i in ix0])
    ncol=T['length']+4
    cnt=np.array([math.comb(int(k),4)for k in ncol])
    idx=ix(ncol**2,order)
    segment=np.repeat(np.arange(len(ncol)),ncol**2)
    U={'mask':T['mask'][ix(cnt,order)],'length':T['length'][order],
        'gram':T['gram'][np.ix_(order,ix0)]}
    for k in ('lexical','role','ID'):U[k]=T[k][idx]
    for code,k in enumerate(('nodes','edges'),1):
        row=np.bincount(segment[T['role']==code],minlength=len(ncol))
        U[k]=T[k][ix(row,order)]
    assert set(T)==set(U)and all(T[k].shape==U[k].shape for k in U)
    return z1,U
@contextmanager
def prepared(a,t):
    z,T=law.load(a)
    new=shuffle(z,T,indexof(t));ids=new[0]['train']
    orig=law.boards
    def boards(area,split):
        b=orig(area,split)
        if split=='stream':
            assert set(ids)==set(b)
            return {u:b[u]for u in ids}
        return b
    def supplied(b):
        assert b==a
        return new
    with replace(law,boards=boards),replace(sm,load=supplied):
        yield ids
def design(b,d,info,j):
    stream=b.z['train']
    logs=[restore(d,info,k)for k in ['hit','full']]
    assert all(list(p)==stream for p,y in logs)
    cols={code:{u:p[u]for u,k in zip(stream,y)if k}for code,(p,y)in zip(('P','B'),logs)}
    assert all(cols['P'][u]==cols['B'][u]for u in cols['P'].keys()&cols['B'].keys())
    stage={u:k for k,us in enumerate(np.array_split(stream,4))for u in us}
    gift=dict(order=stream,examples=cols,stage=stage)
    yield 'PB','bit',logs[0][0],logs[0][1]
    yield 'BP','hit',logs[1][0],logs[1][1]
    for rule in ('exclusive','length'):
        plans=sample(gift,rule,j)
        assert len(plans[0])==len(plans[1])
        for code,(p,y),keep in zip('PB',logs,plans):
            assert all(p[u]==x for u,x in keep.items())
            use=np.array([float(u in keep)for u in p])
            assert (use<=y).all()
            yield rule+code,'hit',p,use
def run(m,a,t):
    from lmcore import make_run,meta,now
    tic=now()
    d=make_run(name(m,a,t),SimpleNamespace(m=m,a=a,tag=t,choices=['hit','full']),files())
    with prepared(a,t)as ids:
        agent=Server(m,a);b=agent.b
        states={}
        for k in ['hit','full']:states[k]=sm.run(agent,variants()[k],k,d)
        assert states['hit']['stages'][0]['plan']==states['full']['stages'][0]['plan']
        info=dict(job=os.environ['SLURM_JOB_ID'],m=m,a=a,tag=t,meta=sha(stem(a).with_suffix('.json')),base=b.cert,
            cfg=b.cfg,cases=states,order=digest(ids))
        extra={};cached={}
        p,y=restore(d,info,'hit')
        cached[digest([u for u,l in zip(p,y)if l])]='hit'
        scale=variants()['hit'][1]
        for key,k,plans,y in design(b,d,info,indexof(t)):
            passed=digest([u for u,l in zip(plans,y)if l])
            row=dict(hits=int(y.sum()),method=k,accepted=passed,idx=3)
            if k=='hit'and passed in cached:
                source=cached[passed];row['alias']=source
                row['dev']=(extra[source]if source in extra else states[source])['dev']
            else:
                v,trace=fit(agent,plans,y,scale,k)
                p=parameters(agent,v,b.n,scale)
                f=d/(key+'_state3.npz');np.savez_compressed(f,**p,trace=trace)
                action=agent.propose(v,b.n,b.total,scale)
                row.update(state=sha(f),objective=float(trace[-1,0]),grad=float(trace[-1,1]),dev=write(d/(key+'_plandev.json'),action))
                if k=='hit':cached[passed]=key
            extra[key]=row
            print('crossed',m,a,t,key,int(y.sum()),row.get('alias','new'),round(now()-tic,1),flush=True)
        info.update(extra=extra,peak=torch.cuda.max_memory_allocated()/2**20,elapsed=now()-tic)
        meta(d/'complete.json',info)
        print('complete',m,a,t,round(now()-tic,1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(3);torch.manual_seed(344)
    for t in sys.argv[3:]:
        run(*sys.argv[1:3],t)
        gc.collect();torch.cuda.empty_cache()
