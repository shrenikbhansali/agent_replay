"""355. Feasible comparison dictionary from approved workflows only. Training data diagnostics."""
from exactcheck import spot,history,restore,read,write,state,ROOT,sha
from exactfit import files as base
from structmodel import Server,variants,numpy,parameters,OUT
from graph_engine import planner
from mixorder import coordinates
from scipy.linalg import cho_factor,cho_solve
from types import SimpleNamespace as NS
from collections import Counter
import os,sys,numpy as np,torch,time
def files():return base()+[ROOT/'src'/q for q in ('exactcheck.py','orderfit.py','mixorder.py','lessonspace.py')]+[ROOT/'notes'/s for s in ('345_teach.md','355_space_pre.md')]
def targets(m,a,device):
    d=spot(m,a,'v1')
    cert=read(d/'verified.json');r=read(d/'complete.json')
    assert cert['src']==sha(d/'complete.json')and cert['code']==sha(ROOT/'src'/'exactcheck.py')
    origin,z=history(m,a,'first')
    assert r['origin']==sha(origin/'verified.json')
    p,y=restore(origin,z,'full')
    g=Server(m,a,device);b=g.b
    s=variants()['full'][1]
    assert b.cert==r['base']==z['base']and list(p)==b.z['train']and s==(1.,4.,1.,.5,1.)
    t={};examples={u:w for (u,w),ok in zip(p.items(),y)if ok}
    for mark,mask in [('P','000'),('B','111')]:
        k='full_'+mask;theta=state(d,k,r['cases'][k])
        v=coordinates(g,theta,s)
        v['t'].zero_()
        t[mark]=NS(v=v,charge=theta['m'],grad=float(theta['trace'][-1,1]))
    return g,s,t,examples,cert['src']
def pairs(b,examples):
    matrix=[];owned=[];taken=set()
    for i,u in enumerate(b.z['train']):
        if u not in examples:continue
        ns,es=examples[u]
        board=b.u.boards[u];grid=b.u.grid[i]
        for typ,z in [('node',tuple((j,j)for j in ns)),('typed_tree',tuple(map(tuple,es)))]:
            prog=planner(board,typ,ns)
            for A in z:taken.add(int(grid[A]))
            for A,B in prog.exchanges(z):
                a=int(grid[A]);c=int(grid[B])
                assert a>=0 and c>=0
                matrix.append((i,a,c))
        owned.append(i)
    i,a,c=np.asarray(matrix,int).T
    assert set(i)==set(owned)and set(a)<=taken and not set(c)&taken
    assert np.array_equal(b.row[a],i) and np.array_equal(b.row[c],i)
    assert np.array_equal(b.role[a],b.role[c]) and len(set(matrix))==len(matrix)
    return NS(i=i,p=a,q=c,owned=np.array(owned,int),taken=np.array(sorted(taken)),n=len(i))
def norms(v):return np.array([float(v['w'].square().sum()),sum(float(v[k].square().sum())for k in ('g','r0','r1')),
        float(v['m'].square().sum())])
def floor(b,z,h):
    F=z.owned
    A=b.R[F]
    K=A@A.T
    cho=cho_factor(K)
    best=cho_solve(cho,A@numpy(h.v['m']))
    diff=numpy(h.v['m'])-A.T@best
    assert np.max(abs(A@diff))<1.e-6
    err=np.sum(diff**2)
    return err,best
def simulate(g,v,slot):
    b=g.b;n=b.n
    tot=b.u.limit[n]
    assert slot.shape==(tot,)
    # Recover every arm of the target from a single signed balance on slots.
    w=g.f(slot)
    rec={}
    rec['w']=g.W[:tot].T@w
    for j,(ix,X)in enumerate(g.F):
        ix=ix[ix<tot]
        rec['r'+str(j)]=(2.*X[:len(ix)].T)@w[ix]
    rec['g']=g.f(np.bincount(b.ID[:tot],weights=slot,minlength=b.dim))
    score=np.zeros((n,b.dim))
    np.add.at(score,(b.row[:tot],b.ID[:tot]),slot)
    rec['m']=g.R[:n].T@g.f(score)
    return rec
def diff(v,h):return np.sqrt(norms({k:u-h[k]for k,u in v.items()}))
def stats(m,a):
    start=time.monotonic()
    g,s,t,e,ck=targets(m,a,'cpu');b=g.b;z=pairs(b,e)
    end=b.u.limit[b.n];r=b.row[:end];ids=b.ID[:end]
    assert len(set(zip(r,ids)))==end
    use=np.zeros((b.n,b.dim),bool);use[r,ids]=True
    pos=np.zeros((b.n,b.dim),bool);pos[r[z.taken],ids[z.taken]]=True
    approved=np.zeros(b.n,bool);approved[z.owned]=True
    u=(~approved)[:,None]
    print('archive',m,a,b.n,len(e),z.n,np.bincount(b.role[z.p]),b.dim,b.H.shape,round(z.n**2*8/1e9,3),flush=True)
    records={}
    for k,h in t.items():
        err,proj=floor(b,z,h)
        rec=simulate(g,h.v,h.charge[r,ids])
        c=h.charge
        delta=diff(rec,h.v)
        mass=float(np.sum(c[pos]))
        neg=float(np.minimum(0,c[pos]).sum())
        spill=float(abs(c[~use]).sum())
        excluded=float(np.abs(c[~approved]).sum())
        sign=float(np.sum(abs(c[approved]))*.5-mass)
        norms0=norms(h.v)
        records[k]=dict(squared=norms0.tolist(),relative=float(err/norms0[2]),floor=float(err),gradient=h.grad,
                        deviation=delta.tolist(),mass=mass,negative=neg,spill=spill,sign=sign,rejected=excluded)
        print('target',m,a,k,'squared',norms0.round(4),'bound',round(err,4),'error',delta.round(4),
              'mass',round(mass,4),round(neg,4),round(sign,4),'rejected',round(excluded,4),'spill',round(spill,6),flush=True)
    file=OUT/f'lessons355_{m}_{a}.json'
    print('prepared',m,a,write(file,dict(teacher=ck,keys=len(e),lessons=z.n,results=records,files={p.name:sha(p)for p in files()})),
        round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(3)
    for x in sys.argv[1:]:stats(*x.split(','))
