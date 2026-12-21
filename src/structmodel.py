"""336. Joint agent update on one-bit complete-workflow feedback.
The memory coefficient lives at a request key and an operation or directed-link address.
"""
from structlaw import ROOT,OUT,load,network,arrangements,stem,read,write,sha,deps,logprob,positions,propose,truth,AREACODES
from graph_store import centers
from types import SimpleNamespace
from pathlib import Path
from scipy.linalg import cholesky,solve_triangular
import time,numpy as np,torch,sys,os
def sources():return deps()+[ROOT/'src'/'structmodel.py',ROOT/'notes'/'336_bit_pre.md']
def numpy(x):return x.detach().cpu().numpy()
def maximum(x):return float(x.abs().max())
def name(m,a,tag):return 'struct336_'+m+'_'+a+'_'+tag
def chunks(n):return [int(t[-1]+1)for t in np.array_split(np.arange(n),4)]
def variance(X,idx,num):
    # Total centered trace, allowing rows of a menu with no eligible directed slots.
    s=0.;tot=0;k=0
    for n in num:
        U=X[k:k+n].astype(float);k+=n
        if n>0:s+=((U-U.mean(0))**2).sum();tot+=n
    assert tot==k and tot>0 and s>0
    return float(s/tot)
def public(m,a):
    z,T=load(a)
    order=arrangements(z,T)
    H,wt,L,cert=network(m,a,z,T)
    r=T['role'];sel=r>0
    group=np.repeat(np.arange(len(T['length'])),(T['length']+4)**2)
    first=chunks(len(z['train']))[0]
    n=len(z['train'])
    active=r[sel];row=group[sel];ID=T['ID'][sel]
    x0=[];x1=[]
    j=0
    for k in T['length']:
        size=k+4;ix=slice(j,j+size**2);j+=size**2
        x0.extend(centers(L[ix].reshape(size,size)).ravel())
        x1.extend(centers(T['lexical'][ix].reshape(size,size)).ravel())
    r0=np.array(x0)[sel];r1=np.array(x1)[sel]
    initial=.75*r0+.60*r1
    cfg={};firstslot=order.limit[first]
    assert firstslot==(row<first).sum()
    within=np.bincount(row[row<first],minlength=first)
    # Hidden vectors share a single output row difference, normalized by typical action variation.
    cfg['w']=variance(H[:firstslot],None,within)
    for j,key in enumerate(['nodes','edges'],1):
        count=np.bincount(row[(row<first)&(active==j)],minlength=first)
        cfg[key]=variance(T[key][:count.sum()],None,count)
        assert len(T[key])==(active==j).sum()
    G=T['gram'][:n]
    assert np.allclose(G,G.T)
    # At a new query the jitter is absent. It creates no transfer between different tasks.
    jitter=1.e-5
    R=cholesky(G+np.eye(n)*jitter,lower=True)
    A=solve_triangular(R,T['gram'][n:].T,lower=True).T
    assert np.max(abs(A@R.T-T['gram'][n:]))<1.e-7
    rd=np.concatenate([R,A],axis=0)
    assert np.max(abs(R@R.T-G-np.eye(n)*jitter))<1.e-7
    return SimpleNamespace(z=z,T=T,a=a,m=m,cert=cert,u=order,H=H,wt=wt,cfg=cfg,initial=initial,row=row,
        role=active,ID=ID,read=rd,R=R,jitter=jitter,n=n,total=len(T['length']),dim=len(z['names'])**2,
        prefix=chunks(n),primary=np.array([.35,0.]),prior=(r0,r1))
class Server:
    def __init__(self,m,a,device='cuda'):
        b=self.b=public(m,a)
        self.device=device
        f=self.f
        self.x=f(b.initial)
        self.h=f(b.primary)
        self.W=f(b.H)/b.cfg['w']**.5
        self.R=f(b.read)
        self.r=self.index(b.row);self.id=self.index(b.ID)
        self.F=[]
        for role,t in enumerate(['nodes','edges'],1):
            ix=np.flatnonzero(b.role==role)
            self.F.append((self.index(ix),f(b.T[t])/b.cfg[t]**.5))
        self.samples={}
    def f(self,x):return torch.as_tensor(x,dtype=torch.float64,device=self.device)
    def index(self,x):return torch.as_tensor(x,dtype=torch.long,device=self.device)
    def blanks(self,n,scale):
        a=self.b;w,r,g,t,m=scale
        shapes={'w':(self.W.shape[1],)if w else(0,),
                'r0':(self.F[0][1].shape[1],)if r else(0,),'r1':(self.F[1][1].shape[1],)if r else(0,),
                'g':(a.dim,)if g else(0,),'t':(2,)if t else(0,),'m':(n,a.dim)if m else(0,)}
        return {k:torch.zeros(d,dtype=self.x.dtype,device=self.device)for k,d in shapes.items()}
    def output(self,v,n,high,scale):
        w,r,g,t,m=scale
        k=self.b.u.limit[high]
        rows=self.r[:k];ids=self.id[:k]
        y=self.x[:k]
        if w:y=y+w**.5*(self.W[:k]@v['w'])
        if r:
            more=torch.zeros_like(y)
            for i,(ix,X)in enumerate(self.F):
                size=self.samples[(high,i)]
                more[ix[:size]]=X[:size]@v['r'+str(i)]
            y=y+r**.5*more
        if g:y=y+g**.5*v['g'][ids]
        h=self.h
        if t:h=self.h+t**.5*v['t']
        extra=None
        if m:
            mem=self.R[:high,:n]@v['m']
            extra=m**.5*mem[rows,ids]
        return y,h,extra
    def counts(self,high):
        for i in (0,1):self.samples[high,i]=int((self.b.role[:self.b.u.limit[high]]==i+1).sum())
    def propose(self,v,n,high,scale):
        self.counts(high)
        y,h,e=self.output(v,n,high,scale)
        if e is not None:y=y+e
        return propose(self.b.u,numpy(y),numpy(h),n,high)
def loss(scores,y,mode,epsilon=1.e-4):
    if mode=='hit':return -(scores*y).sum()
    if mode=='bit':return torch.where(y.bool(),-scores,-torch.log1p(-(1.-epsilon)*scores.exp())).sum()
    if mode=='raw':return ((1.-2.*y)*scores).sum()
    raise ValueError(mode)
def take(model,a,y,n,v,scale,method,extra_view):
    z,t,e=model.output(v,n,n,scale)
    score=logprob(a,z if e is None else z+e,t)[0]
    first=loss(score,y,method)
    second=first*0.
    if extra_view>0 and e is not None:
        second=loss(logprob(a,z,t)[0],y,method)*extra_view
    penalty=sum(x.square().sum()for x in v.values())*.5
    return first+second+penalty,torch.stack((first,second,penalty,score.max(),score.min(),score.exp().sum()))
def fit(model,plans,answers,scale,method='bit',extra_view=0.,steps=60,previous=None):
    n=len(plans);model.counts(n);b=model.b
    Y=model.f(answers)
    a=positions(b.u,0,n,plans,model.device)
    v=model.blanks(n,scale)
    if previous:
        for k,old in previous.items():
            if old.numel():v[k][:len(old)]=old.detach()
    weights=[u.requires_grad_()for u in v.values()if u.numel()]
    solver=torch.optim.LBFGS(weights,lr=1.,max_iter=steps,history_size=10,tolerance_grad=1.e-7,
            tolerance_change=1.e-8,line_search_fn='strong_wolfe',max_eval=steps*2)
    log=[]
    def objective():
        solver.zero_grad(set_to_none=True)
        val,stats=take(model,a,Y,n,v,scale,method,extra_view)
        val.backward()
        grad=sum(w.grad.square().sum()for w in weights).sqrt()
        log.append(torch.cat([val.detach().view(1),grad.detach().view(1),stats.detach()]))
        return val
    solver.step(objective)
    objective()
    out={k:g.detach()for k,g in v.items()}
    hist=numpy(torch.stack(log,0))
    assert np.isfinite(hist).all()and hist[-1,0]<=hist[0,0]+1.e-6 and hist[:,5].max()<1.e-7
    return out,hist
def variants():
    # readout, rule clauses, global priorities, path control, archive
    S=(1.,4.,1.,.5,1.)
    def scale(*no,s=1.):return tuple((a*s if k not in no else 0.)for k,a in zip('wrgtm',S))
    return {'full':('bit',S,0.),'hit':('hit',S,0.),'portable':('bit',S,1.),'porthit':('hit',S,1.),
       'cold':('bit',scale('w'),0.),'rules':('bit',scale('w','m'),0.),'noread':('bit',scale('m'),0.),
       'model':('bit',scale('r','g','t','m'),0.),'static':('bit',scale('r','g','t'),0.),
       'soft':('bit',scale(s=.25),0.),'wide':('bit',scale(s=4.),0.)}
def parameters(model,v,n,scale):
    # Convert the whitened optimization variables into the actual readout rows, executable
    # coefficients and signed values stored at the n past keys. Easy to replay outside this model.
    w,r,g,t,m=scale
    a=model.b
    state={}
    if w:
        z=numpy(v['w'])*(w/a.cfg['w'])**.5
        mid=a.wt.astype(float).mean(0)
        state['w']=np.stack((mid-.5*z,mid+.5*z))
    if r:
        for j,s in enumerate(['nodes','edges']):state['r'+str(j)]=numpy(v['r'+str(j)])*(r/a.cfg[s])**.5
    if g:state['g']=numpy(v['g'])*g**.5
    if t:state['t']=numpy(v['t'])*t**.5
    if m:
        state['m']=solve_triangular(a.R[:n,:n].T,numpy(v['m'])*m**.5,lower=False)
        assert np.max(abs(a.R[:n,:n].T@state['m']-numpy(v['m'])*m**.5))<1.e-7
    return state
class Verifier:
    def __init__(self,b):
        self.v=b.z
        self.sent=0
    def one(self,calls):
        assert list(calls)==self.v['train'][self.sent:self.sent+len(calls)]
        self.sent+=len(calls)
        return truth(self.v,calls,'stream')
def run(model,method,name0,d,steps=60):
    b=model.b;v=None;low=0;past={};bits=[];records=[];svc=Verifier(b)
    k,scale,other=method
    begin=time.monotonic();t=begin
    def commit(j,n):
        z=model.propose(v,low,n,scale)if v is not None else propose(b.u,b.initial,b.primary,low,n)
        f=d/(name0+'_plan'+str(j)+'.json');assert not f.exists()
        sig=write(f,z)
        return z,sig
    for j,n in enumerate(b.prefix):
        z,sig=commit(j,n)
        y=svc.one(z);past.update(z);bits.extend(y)
        v,h=fit(model,past,np.array(bits),scale,k,other,steps)
        r=parameters(model,v,n,scale)
        file=d/(name0+'_state'+str(j)+'.npz')
        np.savez_compressed(file,**r,trace=h)
        rec=dict(idx=j,start=low,end=n,plan=sig,log=y.astype(int).tolist(),n=len(z),passed=int(y.sum()),state=sha(file),wall=time.monotonic()-t)
        print('learn',name0,j,n,int(y.sum()),len(h),np.round(h[-1,:4],3),round(rec['wall'],3),flush=True)
        records.append(rec)
        low=n;t=time.monotonic()
    assert low==svc.sent==b.n
    z,sig=commit('dev',b.total)
    return dict(stages=records,dev=sig,config=method,steps=steps,wall=time.monotonic()-begin)
def launch(m,a,tag,choices):
    from lmcore import make_run,meta,now
    import torch
    torch.set_num_threads(3)
    torch.manual_seed(335)
    start=now()
    form=variants()
    names=choices.split(',')
    assert set(names)<=set(form) and len(names)==len(set(names))
    d=make_run(name(m,a,tag),SimpleNamespace(m=m,a=a,tag=tag,choices=names),sources())
    agent=Server(m,a)
    print('ready',m,a,agent.b.cfg,round(now()-start,2),flush=True)
    data={}
    for v in names:
        data[v]=run(agent,form[v],v,d)
    record=dict(job=os.environ['SLURM_JOB_ID'],m=m,a=a,tag=tag,meta=sha(stem(a).with_suffix('.json')),base=agent.b.cert,
       cfg=agent.b.cfg,cases=data,elapsed=now()-start,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',record)
    print('complete',m,a,round(record['elapsed'],2),round(record['peak']),flush=True)
if __name__=='__main__':launch(*sys.argv[1:])

