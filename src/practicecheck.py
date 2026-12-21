"""356. Rebuild physical modules from the lists, check the polar inequality, score after replay."""
from practice import ROOT,OUT,read,write,sha,name,archive,files,norms,diff,cert
from structlaw import propose,AREACODES
from graph_engine import references,boards
from structcheck import recover
from structstats import score,boot,write as table
from scipy.linalg import cho_factor,cho_solve
import numpy as np,torch,sys,time,os
def locate(m,a,tag):
    [p]=(ROOT/'runs').glob(name(m,a,tag)+'_*/complete.json')
    d=p.parent;cfg=read(p)
    assert (cfg['m'],cfg['a'],cfg['tag'],cfg['job'])==(m,a,tag,d.name.split('_')[-1])
    h=read(d/'hashes.json')
    assert h=={f.name:sha(f)for f in files()+[ROOT/'src'/'lmcore.py']}and all(sha(d/'code'/q)==s for q,s in h.items())
    assert sha(d/'flows.npz')==cfg['flows']and sha(d/'approved.json')==cfg['archive']
    return d,cfg
def make(g,z,vectors):
    b=g.b;L=b.u.limit[b.n]
    w,r,m=vectors
    def balance(x):
        assert x.shape==(z.n,)and np.all(np.isfinite(x))and np.all(x>=0)
        r=np.zeros(L)
        np.add.at(r,z.p,x);np.add.at(r,z.q,-x)
        return r
    W=balance(w);A=balance(r);M=balance(m)
    v={'t':g.f([0.,0.])}
    d=np.zeros(b.H.shape[1])
    for p in range(0,L,3072):
        u=slice(p,min(p+3072,L))
        d+=W[u]@b.H[u].astype(float)
    v['w']=g.f(d/np.sqrt(b.cfg['w']))
    for j,key in enumerate(('nodes','edges')):
        which=A[b.role[:L]==j+1]
        v['r'+str(j)]=g.f(2*(which@b.T[key][:len(which)])/np.sqrt(b.cfg[key]))
    a=np.zeros(b.dim)
    np.add.at(a,b.ID[:L],A)
    v['g']=g.f(a)
    addr=np.zeros((b.n,b.dim))
    np.add.at(addr,(b.row[:L],b.ID[:L]),M)
    v['m']=g.f(b.R.T@addr)
    return v
def fixed(g,z,h):
    b=g.b;keys=z.owned;G=b.T['gram'][:b.n].copy()
    G[np.diag_indices(b.n)]+=b.jitter
    v=cho_solve(cho_factor(G[np.ix_(keys,keys)]),G[keys]@h.charge)
    return dict(h.v,m=g.f(b.R[keys].T@v))
def reconstruct(g,scale,v):
    from structmodel import parameters
    b=g.b
    t=parameters(g,v,b.n,scale)
    x,e,h,p=recover(b,t,b.n,scale)
    assert np.allclose(h,b.primary)
    assert np.abs(p*2-norms(v).sum())<2.e-5
    return propose(b.u,x+e,h,b.n,b.total)
def validate(m,a,tag):
    torch.set_num_threads(3)
    tic=time.monotonic()
    d,r=locate(m,a,tag)
    g,s,T,e,z,src=archive(m,a,'cpu')
    assert src==r['teacher']and read(d/'approved.json')==e and z.n==r['size']and r['base']==g.b.cert
    with np.load(d/'flows.npz')as z0:flows=dict(z0.items())
    assert set(flows)==set(r['solver'])
    for k,x in flows.items():
        assert abs(x.sum()-r['solver'][k]['mass'])<1.e-5
        if k=='B_example':
            lo=np.full(g.b.n,np.inf);hi=lo*-1
            np.minimum.at(lo,z.i,x);np.maximum.at(hi,z.i,x)
            assert np.max(hi-lo)<1.e-8
    actual={}
    for k,cell in r['states'].items():
        label,sub=k.split('_')
        h=T[label];z0=cell['recipe']
        if z0=='target':v=h.v
        elif z0=='floor':v=fixed(g,z,h)
        else:
            assert len(z0)==3
            v=make(g,z,[flows[label+'_'+j]for j in z0])
        val=diff(v,h.v)**2
        assert np.max(abs(val-cell['error']))<1.e-5,(val,cell)
        if sub=='joint':
            witness=cert(g,s,z,h.v,v)
            for t in witness:assert abs(witness[t]-cell[t])<1.e-5,(t,witness,cell)
        old=d/(k+'.json')
        assert sha(old)==cell['plan']and read(old)==reconstruct(g,s,v)
        print('verified',m,a,k,round(float(val.sum()),6),round(time.monotonic()-tic,1),flush=True)
        actual[k]=read(old)
    report(d,r,T,actual)
def report(d,r,T,actual):
    a=r['a'];m=r['m']
    area=AREACODES[a];ref=references(area,'dev',boards(area,'dev'))
    groups=np.array([v['group']for v in ref.values()])
    outcomes={};rows=[]
    for k,z in actual.items():
        y,node,edge=score(ref,z);outcomes[k]=y
        cell=r['states'][k];w,p,j=cell['error']
        den=norms(T[k[0]].v).sum()
        rows.append(dict(m=m,a=a,key=k,rate=y.mean(),wins=y.sum(),nodes=node.mean(),edges=edge.mean(),W=w,R=p,M=j,
            distance2=w+p+j,norm2=den,relative=(w+p+j)/den,lower=cell.get('lower',''),violation=cell.get('certified','')))
    X=outcomes.copy()
    for k in ('P_joint','B_target','B_joint','B_separate','B_keyed','B_shareexample','B_keysonly'):
        for alt in ('P_target','B_target','B_joint'):
            if k!=alt:X[k+'_vs_'+alt]=outcomes[k]-outcomes[alt]
    job=OUT/f'proj356_{m}_{a}'
    def p(label):return job.parent/(job.name+'_'+label+'.csv')
    table(p('summary'),rows)
    table(p('cases'),[dict(uid=u,group=groups[j],**{k:f[j]for k,f in outcomes.items()})for j,u in enumerate(ref)])
    results=boot(X,groups)
    table(p('groups'),results)
    meta=write(d/'verified.json',dict(code=sha(ROOT/'src'/'practicecheck.py'),src=sha(d/'complete.json'),
       scores={k:sha(p(k))for k in ('cases','groups','summary')}))
    print('graded',m,a,meta)
    for z in results:
        k=z['contrast']
        if k in ('B_joint_vs_P_target','B_separate_vs_B_joint','B_target_vs_P_target','B_keysonly_vs_B_target','B_joint_vs_B_target'):
            print('effect',m,a,k,*[round(z[j]*100,3)for j in ('mean','low','high')])
if __name__=='__main__':validate(*sys.argv[1:])
