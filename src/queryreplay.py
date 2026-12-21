"""353. Independent CPU audit of public inputs, one feedback bit, program scores and temporal isolation."""
from querylearn import name,cases,scripts
from querybasis import ROOT,public_matrix,setup,load,normalize,readout,sha,read,write,pieces,similarity,directory
from queryoracle import lookup,checks
from scipy.special import expit,softmax
import numpy as np,sys,time
def locate(m,w,tag):
    [z]=(ROOT/'runs').glob(name(m,w,tag)+'_*/complete.json')
    d=z.parent;r=read(z)
    assert (r['m'],r['width'],r['tag'],r['job'])==(m,w,tag,d.name.split('_')[-1])
    assert r['private']==checks(m,w)
    assert read(d/'args.json')==dict(m=m,width=w,tag=tag,variants=list(r['cases']))
    src=read(d/'hashes.json')
    assert src=={q.name:sha(q)for q in scripts(m,w)}
    assert src=={q:sha(d/'code'/q)for q in src}
    return d,r
def taskbank(b):
    v,x,o,ids,H,L,B,w,origin=setup(b.m,b.width)
    tags,n,arrays=public_matrix(v,x,o,ids,b.width)
    assert origin==b.origin and n==b.n and tags==b.ids
    for k,z in dict(**arrays,H=H,L=L,B=B,w=w).items():assert np.array_equal(z,getattr(b,k)),k
    tr=b.I<pieces(n)[0]
    mu,sig,lmean,lstd=readout(H,L,b.idx,tr)
    assert np.array_equal(mu,b.mu)and(sig,lmean,lstd)==(b.sig,b.lmean,b.lstd)
    assert np.sqrt(np.mean(np.sum(b.rule[tr]**2,axis=1)))==b.scale
    q=[normalize(v['work'][u]['q'])for u in tags]
    G,K=similarity(q[:n],q[n:])
    x=np.vstack([G+np.eye(n)*1.e-7,K])
    assert np.max(np.abs(b.R@b.R[:n].T-x))<1.e-8
    assert np.max(abs(np.triu(b.R[:n],1)))<1.e-15
    return x
def restore(b,G,a,n,hi):
    t=int(np.searchsorted(b.I,hi));j=b.J[:t];i=b.I[:t];k=b.idx[:t]
    s=.5*(b.L[k].astype(float)-b.lmean)/b.lstd
    gate=3*(np.maximum(b.gate[:hi,0],b.gate[:hi,1])-.5)
    reg=0
    if 'weights'in a:
        delta=a['weights']-b.w
        assert np.allclose(delta[0],-delta[1])
        change=2*delta[1]
        assert np.allclose(change*b.sig/2,a['w'])
        assert abs(float(a['offset'])+b.mu@change)<1.e-8
        reg+=np.dot(change,change)*(b.sig/2)**2
        s+=(b.H@change)[k]+a['offset']
    if 'clauses'in a:
        z=a['clauses']
        assert np.allclose(z*b.scale/2,a['r'])
        reg+=z@z*(b.scale/2)**2+a['k']@a['k']+a['g']@a['g']
        s+=b.rule[:t]@z+a['k'][0]+a['k'][j+1]
        gate+=b.gate[:hi]@a['g']
    if 'charges'in a:
        v=a['charges']
        assert v.shape==(n,b.width)
        assert np.max(abs(b.R[:n,:n].T@v-a['m']))<1.e-7
        mem=G[:hi,:n]@v
        reg+=np.sum(mem[:n]*v)
        s+=mem[i,j]
    out=np.full((hi,b.width),-np.inf);out[i,j]=s
    return out,expit(gate),reg*.5
def pool(scores,g,groups,mode):
    ok=groups[:,0]>=0
    assert np.array_equal(ok,np.isfinite(scores))
    if mode=='independent':return expit(scores)
    c=ok.sum(1)
    pi=softmax(np.column_stack([scores,np.log(np.maximum(c,1))]),axis=1)[:,:-1]
    out=np.zeros_like(pi)
    for j in range(pi.shape[1]):
        for dim,w in ([(0,1)]if mode=='ordered'else [(0,g),(1,1-g)]):
            z=groups[:,dim]
            out[:,j]+=np.sum(pi*(z==z[:,j,None]),1)*w
    out[~ok]=0
    return out
def assess(p,y,mode):
    if mode=='bit':return -np.log(p[y]).sum()-np.log1p(-.9999*p[~y]).sum()
    if mode=='hit':return -np.log(p[y]).sum()
    if mode=='square':return ((p-y)**2).sum()
    if mode=='zero':return 0.
    raise ValueError(mode)
def replay(b,G,d,key,rec,t,f):
    mode=rec['policy']['mode'];loss=rec['policy']['loss']
    path=d/(key+'.json')
    assert sha(path)==rec['record']and cases()[key]==rec['policy']
    r=read(path)
    choice=np.array(r['stream']+r['dev']);conf=np.array(r['p']+r['pred'])
    bits=np.array(r['bits'],bool)
    assert len(choice)==len(conf)==b.total and len(bits)==b.n and bits.sum()==rec['earned']
    assert len(rec['states'])==8
    state={};start=0;err=0.
    for j,end in enumerate(pieces(b.n)+[b.total]):
        scores,g,pen=restore(b,G,state,start,end)
        p=pool(scores,g,b.groups[:end],mode)
        if j:
            fit=np.array(r['stream'][:start])
            z=p[np.arange(start),fit]
            val=assess(z,bits[:start],loss)
            diff=abs(pen+val-rec['states'][j-1]['obj'])
            assert diff<1.e-5 and abs(val-state['trace'][-1,1])<1.e-5,(key,j,diff)
            err=max(err,diff)
        v=p[start:end].copy();v[~np.isfinite(scores[start:end])]=-1
        act=np.argmax(v,1)
        act[np.max(v,1)<0]=-1
        assert np.array_equal(act,choice[start:end]),(key,j,np.sum(act!=choice[start:end]))
        assert np.max(np.abs(conf[start:end]-p[np.arange(start,end),act]))<1.e-7
        if j==8:break
        for i,a in enumerate(act,start):
            u=b.ids[i]
            if a==-1:assert all(q is None for q in f[u])and not bits[i]
            else:
                result=f[u][a];assert result
                yes=t[u]is not None and result[t[u][0]]==t[u][1]
                assert yes==bits[i]
        info=rec['states'][j]
        q=d/f'{key}_state{j}.npz'
        assert info['file']==sha(q)and info['end']==end
        with np.load(q,allow_pickle=False)as z:state=dict(z.items())
        assert np.all(np.isfinite(state['trace'])) and state['trace'][-1,0]==info['obj']
        allowed={'w','r','m'}&set(rec['policy']['active'])
        assert allowed==set(state)&{'w','r','m'}
        start=end
    return err
def validate(m,w,*tags):
    w=int(w)
    tic=time.monotonic()
    b=load(m,w)
    b.H=b.H.astype(np.float64)
    G=taskbank(b)
    t,f=lookup(m,w)
    print('inputs',m,w,len(b.ids),time.monotonic()-tic,flush=True)
    for tag in tags:
        d,r=locate(m,w,tag);assert b.key==r['inputs']
        e={}
        for k,rec in r['cases'].items():
            e[k]=replay(b,G,d,k,rec,t,f)
            print('verified',m,w,k,rec['earned'],e[k],round(time.monotonic()-tic,1),flush=True)
        a=directory(m,w)/(d.name+'_audit.json')
        print('checked',tag,write(a,dict(key=sha(d/'complete.json'),error=e,replay=sha(ROOT/'src'/'queryreplay.py'))),flush=True)
if __name__=='__main__':validate(*sys.argv[1:])
