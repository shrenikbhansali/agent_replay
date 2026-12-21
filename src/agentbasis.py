"""327. Public program and memory features for the same order of observations as weights327. No terminal feedback."""
from weights327 import files,public,prompts,encode,ROOT,read,sha,source
from inspect_issue import descriptors
from bridge_fit import similarity
from shop_world import OUT,write
from pathlib import Path
import sys,os,numpy as np,time
def codes():return files()+[ROOT/'src'/s for s in ['agentbasis.py','inspect_issue.py','bridge_fit.py']]
def f(a):return OUT/('base327_'+a)
def load(a):
    tag=f(a)
    z=read(tag.with_suffix('.json'))
    for p in codes():assert sha(p)==z['hash'][p.name]
    atoms={}
    for key,name in z['files'].items():
        p=OUT/name['path'];assert name['sha']==sha(p)
        atoms[key]=np.load(p,mmap_mode='r',allow_pickle=False)
    return z,atoms
def features(w,uids):
    q,F=descriptors(w,uids)
    h=np.array([[[w.menu(u)[j].score for j in range(4)],
        [w.read(u,j).value for j in range(4)]]for u in uids])
    assert h.shape==(len(uids),2,4)
    t=[[w.menu(u)[j].k for j in range(4)]for u in uids]
    return q,F,h,t
def run(pool):
    tick=time.monotonic()
    w,dev,ids=public()
    train=ids[pool];test=ids['dev']
    assert not set(train)&set(test)
    slot=source(pool)
    addresses=np.array([i for i,u in enumerate(slot)if w.menu(u)])
    assert [slot[v]for v in addresses]==train
    x,A,h,n=features(w,train)
    q,B,z,r=features(dev,test)
    K,H=similarity(x,q)
    assert np.allclose(K,K.T)and K.min()>=0 and K.max()<1.0000001
    print('keys',pool,len(set(x)),len(set(x)&set(q)),(np.diag(K)>.9).mean(),round(time.monotonic()-tick,2),flush=True)
    by={}
    def put(key,a):
        p=OUT/(f(pool).name+'_'+key+'.npy')
        assert not p.exists()and np.isfinite(a).all()
        np.save(p,a)
        by[key]=dict(path=p.name,sha=sha(p))
    put('slot',addresses)
    for k in [0,1]:
        F=np.concatenate([A[k],B[k]],0)
        print('norm',pool,k,F.shape,np.mean((F-F.mean(1,keepdims=True))[:750]**2)*F.shape[2],flush=True)
        val=h[:,k]
        sort=np.sort(val,axis=1)
        for key,U in [('all',val),('gap',sort[:,-1]-sort[:,-2]),('sd',np.std(val,axis=1))]:
            print('quantile',pool,k,key,np.round(np.quantile(U,[0.,.025,.25,.5,.75,.975,1.]),3),flush=True)
        put('feat'+str(k),F)
    put('prior',np.concatenate((h,z),0))
    put('gram',np.concatenate((K,H),0))
    i=sorted(set(k for row in n+r for k in row));idx={u:j for j,u in enumerate(i)}
    put('item',np.array([[idx[u]for u in row]for row in n+r]))
    sig={k:encode(prompts(b,t))for k,b,t in [(pool,w,train),('dev',dev,test)]}
    meta=dict(pool=pool,train=train,dev=test,sign=sig,hash={p.name:sha(p)for p in codes()},
      files=by,world=w.sigs,held=dev.sigs,job=os.environ['SLURM_JOB_ID'])
    print('verified',pool,write(f(pool).with_suffix('.json'),meta),round(time.monotonic()-tick,2),flush=True)
if __name__=='__main__':
    for a in sys.argv[1:]:run(a)

