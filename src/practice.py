"""356. Can verified comparisons alone teach a change in the whole agent?"""
from lessonspace import files as previous,targets,pairs,norms,diff,floor,simulate
from lessonspace import torch,np,NS,numpy,sha,read,write,ROOT,OUT,os,sys,time
import math,gc
def files():return previous()+[ROOT/'src'/'practice.py',ROOT/'notes'/'356_projection_pre.md']
def name(m,a,tag):return f'project356_{m}_{a}_{tag}'
def archive(m,a,device):
    g,s,t,e,src=targets(m,a,device);b=g.b
    z=pairs(b,e)
    inv=read(OUT/f'lessons355_{m}_{a}.json')
    assert inv['teacher']==src and inv['keys']==len(e)and inv['lessons']==z.n
    assert inv['files']=={p.name:sha(p)for p in previous()}
    g.counts(b.n)
    return g,s,t,e,z,src
def factors(g,s,z):
    b=g.b;n=b.n
    p=g.index(z.p);q=g.index(z.q);i=g.index(z.i);J=g.id[p];L=g.id[q]
    h=(g.W[p]-g.W[q])*s[0]**.5
    W=h@h.T
    r0=len(p)
    R=torch.zeros_like(W)
    for j,(idx,A)in enumerate(g.F):
        ni=int((idx<b.u.limit[n]).sum())
        pos=torch.where(g.index(b.role[z.p])==j+1)[0]
        assert len(pos)>0
        t=torch.searchsorted(idx,p[pos]);u=torch.searchsorted(idx,q[pos])
        assert torch.equal(idx[t],p[pos])and torch.equal(idx[u],q[pos])and int(t.max())<ni
        gap=A[t]-A[u]
        R[pos[:,None],pos[None,:]]=s[1]*(gap@gap.T)
    M=torch.empty_like(W)
    K=g.R[:n]@g.R[:n].T
    for u in range(0,len(i),768):
        j=slice(u,u+768)
        H=((J[j,None]==J).double()+(L[j,None]==L).double()-(J[j,None]==L).double()-(L[j,None]==J).double())
        R[j]+=s[2]*H
        M[j]=s[4]*K[i[j,None],i]*H
    return dict(w=W,r=R,m=M)
def adjoint(g,s,z,v):
    w,r,gg,t,m=s;b=g.b;n=b.n
    p=g.index(z.p);q=g.index(z.q)
    def grad(x):return x[p]-x[q]
    B={}
    B['w']=grad(g.W@v['w'])*w**.5
    out=gg**.5*v['g'][g.id]
    for j,(index,T)in enumerate(g.F):out[index]+=r**.5*T.mv(v['r'+str(j)])
    B['r']=grad(out)
    mem=g.R[:n]@v['m']
    k=b.u.limit[n]
    B['m']=grad(mem[g.r[:k],g.id[:k]])*m**.5
    return B
def sums(d,key='wrm'):
    return sum(d[k]for k in key)
def replay(g,s,z,flows):
    b=g.b
    diff=g.blanks(b.n,s)
    for k,flow in flows.items():
        assert k in ('w','r','m')and np.isfinite(flow).all()and np.min(flow)>=0
        bal=g.f(np.bincount(z.p,weights=flow,minlength=b.u.limit[b.n])-np.bincount(z.q,weights=flow,minlength=b.u.limit[b.n]))
        count=len(bal)
        if k=='w':diff['w']=s[0]**.5*(g.W[:count].T@bal)
        if k=='r':
            for j,(idx,T)in enumerate(g.F):
                length=g.samples.get((b.n,j),int((idx<count).sum()))
                diff['r'+str(j)]=s[1]**.5*(T[:length].T@bal[idx[:length]])
            diff['g']=s[2]**.5*g.f(np.bincount(b.ID[:count],weights=numpy(bal),minlength=b.dim))
        if k=='m':
            addr=b.row[:count]*b.dim+b.ID[:count]
            C=np.bincount(addr,weights=numpy(bal),minlength=b.n*b.dim).reshape(b.n,b.dim)
            diff['m']=s[4]**.5*(g.R[:b.n].T@g.f(C))
    return diff
def cert(g,s,z,y,u):
    b=g.b
    r={k:y[k]-u[k]for k in y}
    v=sums(adjoint(g,s,z,r))
    violation=numpy(v).clip(min=0)+1.e-8
    k=b.u.limit[b.n]
    a=np.zeros(k);c=np.zeros(k)
    np.maximum.at(a,z.p,violation)
    np.maximum.at(c,z.q,violation)
    assert not np.any((a>0)&(c>0))
    val=np.zeros((b.n,b.dim))
    val[b.row[:k],b.ID[:k]]=(c-a)*.5
    ids=g.index(z.owned);K=g.R[ids]
    patch=K.T@torch.linalg.solve(K@K.T,g.f(val[z.owned]))
    r['m']=r['m']+patch/s[4]**.5
    # Full re-evaluation, independent of the constructed Gram matrix.
    high=float(sums(adjoint(g,s,z,r)).max())
    assert high<=0.,high
    num=float(sum((w*y[k]).sum()for k,w in r.items()))
    den=float(sum(w.square().sum()for w in r.values()))
    lower=max(0.,num)**2/max(den,1.e-40)
    upper=float(norms({k:y[k]-u[k]for k in y}).sum())
    assert lower<=upper+1.e-8
    return dict(lower=lower,upper=upper,raw=float(v.max()),certified=high,change=float(patch.norm()))
def solve(A,q,steps=4200,tol=1.e-7):
    """Accelerated nonnegative least squares after unit-normalizing each feature vector."""
    n=len(q)
    scale=A.diagonal().clamp_min(1.e-10).rsqrt()
    B=(A*scale)*scale[:,None]
    d=q*scale
    r=torch.randn_like(d)
    for _ in range(65):
        x=B@r
        r=x/x.norm()
    L=float(r@(B@r))*1.025
    assert L>0 and math.isfinite(L)
    x=torch.zeros_like(d);y=x;theta=1.
    history=[];restarts=0
    for j in range(1,steps+1):
        a=(y+(d-B.mv(y))/L).clamp_min_(0)
        theta2=.5*(1.+math.sqrt(1+4*theta**2))
        if j%5==0 and float(torch.dot(y-a,a-x))>0:
            y=a;theta=1.;restarts+=1
        else:
            y=a+((theta-1.)/theta2)*(a-x)
            theta=theta2
        x=a
        if j in (1,25,100)or j%250==0 or j==steps:
            b=B.mv(x);obj=float(x@(b-2*d))
            g=d-b
            kkt=float((x-(x+g).clamp_min(0)).abs().max())
            history.append([j,obj,kkt])
            if kkt<tol:break
    out=numpy(x*scale)
    assert np.isfinite(out).all()and history[-1][1]<=1.e-8
    return out,dict(mass=float(out.sum()),active=int((out>1.e-8).sum()),KKT=kkt,steps=j,L=L,restarts=restarts,history=history)
def practice(g,s,z,A,target,mode,solver=solve):
    q=adjoint(g,s,z,target)
    G=sums(A,mode);d=sums(q,mode)
    f,info=solver(G,d)
    v=replay(g,s,z,{k:f for k in mode})
    est=sums(adjoint(g,s,z,v),mode)
    assert float(abs(est-G@g.f(f)).max())<1.e-6
    return f,info
def requests(g,z):
    B=g.f(np.zeros((z.n,len(z.owned))))
    k=np.searchsorted(z.owned,z.i)
    B[g.index(np.arange(z.n)),g.index(k)]=g.f(1./np.bincount(k)[k])
    return B
def run(m,a,tag):
    from lmcore import make_run,meta,now
    torch.set_num_threads(3);torch.manual_seed(356)
    start=now()
    d=make_run(name(m,a,tag),NS(m=m,a=a,tag=tag),files())
    g,s,T,e,z,src=archive(m,a,'cuda');b=g.b;A=factors(g,s,z)
    req=requests(g,z)
    print('ready',m,a,z.n,b.dim,round(now()-start,1),flush=True)
    allout={};stats={};policies={};saved={}
    for label in ('P','B'):
        h=T[label];v=h.v
        # The solution is a nonnegative weight per available lesson or per approved request.
        flows={}
        for module in (('wrm',)if label=='P'else('wrm','w','r','m','wr')):
            f,info=practice(g,s,z,A,v,module)
            flows[module]=f
            stats[label+'_'+module]=info
            print('fit',label,module,info['steps'],round(info['KKT'],7),round(info['mass'],3),round(now()-start,1),flush=True)
        if label=='B':
            z0,info=solve((req.T@sums(A))@req,req.T@sums(adjoint(g,s,z,v)))
            flows['example']=numpy(req@g.f(z0))
            stats[label+'_example']=info
        for k,f in flows.items():saved[label+'_'+k]=f
        def emit(sub,v0,recipe):
            key=label+'_'+sub
            loss=diff(v0,v)
            y=g.propose(v0,b.n,b.total,s)
            out=dict(recipe=recipe,error=(loss**2).tolist(),plan=write(d/(key+'.json'),y))
            if sub=='joint':out.update(cert(g,s,z,v,v0))
            allout[key]=out
            print('plan',m,a,key,(loss**2).round(4),round(out.get('lower',0),4),round(now()-start,1),flush=True)
        emit('target',v,'target')
        def send(sub,how):
            emit(sub,replay(g,s,z,{k:flows[j]for k,j in zip('wrm',how)}),list(how))
        send('joint',['wrm']*3)
        if label=='B':
            send('separate',['w','r','m'])
            send('keyed',['wr','wr','m'])
            for k in ('example','w','r','m','wr'):send('share'+k,[k]*3)
            floorval,C=floor(b,z,h)
            forced=dict(v,m=g.R[g.index(z.owned)].T@g.f(C))
            assert abs(np.sum(diff(forced,v)**2)-floorval)<1.e-6
            emit('keysonly',forced,'floor')
    np.savez_compressed(d/'flows.npz',**saved)
    key=write(d/'approved.json',e)
    meta(d/'complete.json',dict(m=m,a=a,tag=tag,job=os.environ['SLURM_JOB_ID'],teacher=src,archive=key,
        size=z.n,base=b.cert,states=allout,solver=stats,flows=sha(d/'flows.npz'),
        elapsed=now()-start,peak=torch.cuda.max_memory_allocated()/2**20))
    print('complete',m,a,round(now()-start,1),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
