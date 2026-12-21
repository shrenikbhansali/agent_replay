"""353. A distribution on denotations with an outside hypothesis, and a one-bit update."""
from querybasis import load,files,ROOT,pieces,sha,read,write
from queryoracle import grader,checks
from scipy.linalg import solve_triangular
from types import SimpleNamespace as NS
import sys,os,time,numpy as np,torch,gc,math
def scripts(m,width):
    return files(m,width)+[ROOT/'src'/p for p in ('querylearn.py','queryoracle.py','lmcore.py')]
def name(m,width,tag):return f'commit353_{m}_{width}_{tag}'
def tocpu(x):return x.detach().cpu().numpy()
def cases():
    return {k:dict(loss=loss,mode=mode,active=active)for k,loss,mode,active in [
        ('B','bit','both','wrm'),('P','hit','both','wrm'),('square','square','both','wrm'),
        ('order','bit','ordered','wrm'),('ind','bit','independent','wrm'),('indP','hit','independent','wrm'),
        ('zero','zero','both',''),('W','bit','both','w'),('R','bit','both','r'),('M','bit','both','m'),
        ('WR','bit','both','wr'),('WM','bit','both','wm'),('RM','bit','both','rm'),
        ('Wp','hit','both','w'),('Rp','hit','both','r'),('WRp','hit','both','wr')]}
def grouping(eq,valid,dtype):
    return ((eq[:,:,:,None]==eq[:,:,None,:])&valid[:,None,:,None]&valid[:,None,None,:]).to(dtype)
def predictions(score,gate,valid,group,mode):
    if mode=='independent':
        return torch.sigmoid(score)*valid
    logits=score-torch.log(valid.sum(1,keepdim=True).clamp_min(1).to(score.dtype))
    prob=torch.softmax(torch.cat([torch.zeros_like(logits[:,:1]),logits.masked_fill(~valid,-torch.inf)],1),1)[:,1:]
    pooled=(group*prob[:,None,None,:]).sum(3)
    if mode=='ordered':return pooled[:,0]
    assert mode=='both'
    g=torch.sigmoid(gate)[:,None]
    return g*pooled[:,0]+(1-g)*pooled[:,1]
def measure(p,y,loss):
    if loss=='zero':return p.sum()*0
    if loss=='square':return (p-y).square().sum()
    hit=-(p.clamp_min(1.e-50).log()*y).sum()
    if loss=='hit':return hit
    assert loss=='bit'
    return hit-(torch.log1p(-.9999*p)*(1-y)).sum()
def test():
    valid=torch.tensor([[0,0,0],[1,0,0],[1,1,1],[1,1,1]],dtype=torch.bool)
    eq=torch.tensor([[[-1]*3]*2,[[0,-1,-1]]*2,[[0,0,2],[0,0,0]],[[0,1,2]]*2])
    group=grouping(eq,valid,torch.float64)
    score=torch.zeros((4,3),dtype=torch.float64,requires_grad=True)
    gate=torch.zeros(4,dtype=torch.float64,requires_grad=True)
    z=predictions(score,gate,valid,group,'both')
    np.testing.assert_allclose(tocpu(z),[[0.]*3,[.5,0,0],[5/12,5/12,1/3],[1/6]*3])
    y=torch.tensor([0.,1.,0.,0.],dtype=torch.float64)
    for mode in ['both','ordered','independent']:
        for loss in ['bit','hit','square']:
            def f(s,g):return measure(predictions(s,g,valid,group,mode)[:,0],y,loss)
            assert torch.autograd.gradcheck(f,(score,gate),atol=1.e-5)
    print('fabricated gradients ok',flush=True)
class Learner:
    def __init__(self,b,device='cuda'):
        self.b=b;self.device=device
        F=self.f;I=self.idx
        self.i=I(b.I);self.j=I(b.J)
        self.valid=I(b.groups[:,0])>=0
        self.group=grouping(I(b.groups),self.valid,torch.float64)
        self.fixed=.5*(F(b.L[b.idx])-b.lmean)/b.lstd
        self.W=2.*(F(b.H)[I(b.idx)]-F(b.mu))/b.sig
        self.Z=2.*F(b.rule)/b.scale
        self.gate=F(b.gate)
        self.base=3*(self.gate[:,0:2].max(1).values-.5)
        self.M=F(b.R)
        assert torch.allclose(self.W@F(b.w[1]-b.w[0])*(b.sig/2)+F(b.mu)@F(b.w[1]-b.w[0]),
            F(b.L[b.idx]),atol=1.e-4,rtol=1.e-5)
    def f(self,x):return torch.as_tensor(x,dtype=torch.float64,device=self.device)
    def idx(self,x):return torch.as_tensor(x,dtype=torch.long,device=self.device)
    def empty(self,n,active):
        width=self.b.width
        dims={'w':(self.W.size(1),),'r':(self.Z.size(1),),'k':(1+width,),'g':(self.gate.size(1),),'m':(n,width)}
        return {k:torch.zeros(s,dtype=torch.float64,device=self.device)for k,s in dims.items()if ('r'if k in 'kg'else k)in active}
    def value(self,v,n,high,mode):
        top=int(np.searchsorted(self.b.I,high))
        p=self.fixed[:top]
        g=self.base[:high]
        if 'w'in v:p=p+self.W[:top]@v['w']
        if 'r'in v:
            p=p+self.Z[:top]@v['r']+v['k'][0]+v['k'][1:][self.j[:top]]
            g=g+self.gate[:high]@v['g']
        s=torch.zeros((high,self.b.width),dtype=p.dtype,device=p.device)
        s[self.i[:top],self.j[:top]]=p
        if 'm'in v and n:s=s+self.M[:high,:n]@v['m']
        return predictions(s,g,self.valid[:high],self.group[:high],mode)
    def propose(self,v,lo,hi,mode):
        raw=self.value(v,lo,hi,mode)[lo:]
        valid=self.valid[lo:hi]
        ids=torch.argmax(raw.masked_fill(~valid,-1.),1)
        chosen=raw.gather(1,ids[:,None]).ravel()
        ids=torch.where(valid.any(1),ids,-1)
        return tocpu(ids),tocpu(chosen)
    def train(self,actions,y,active,loss,mode,steps=100):
        n=len(actions);v=self.empty(n,active)
        if loss=='zero':return v,np.zeros((1,5))
        choice=self.idx(np.maximum(actions,0))[:,None]
        good=self.idx(np.asarray(actions)>=0).bool()
        Y=self.f(y)
        weights=[z.requires_grad_()for z in v.values()]
        solver=torch.optim.LBFGS(weights,lr=1.,max_iter=steps,history_size=13,tolerance_grad=1.e-7,
             tolerance_change=1.e-8,line_search_fn='strong_wolfe',max_eval=steps*2)
        trace=[]
        def objective():
            solver.zero_grad(set_to_none=True)
            val=self.value(v,n,n,mode).gather(1,choice).flatten()
            train=measure(val[good],Y[good],loss)
            reg=sum(z.square().sum()for z in weights)*.5
            f=train+reg
            f.backward()
            grad=sum(z.grad.square().sum()for z in weights).sqrt()
            trace.append(torch.stack([f,train,reg,grad,val.sum()]).detach())
            return f
        solver.step(objective)
        objective()
        result={k:z.detach()for k,z in v.items()}
        hist=tocpu(torch.stack(trace))
        assert np.isfinite(hist).all() and hist[-1,0]<=hist[0,0]+1.e-6
        return result,hist
    def export(self,v,n):
        x={k:tocpu(z)for k,z in v.items()}
        b=self.b
        if 'w'in x:
            delta=x['w']*2/b.sig
            x['weights']=b.w.astype(float)+np.stack([-delta/2,delta/2])
            x['offset']=np.array(-b.mu@delta)
        if 'r'in x:x['clauses']=x['r']*2/b.scale
        if 'm'in x:
            x['charges']=solve_triangular(b.R[:n,:n].T,x['m'],lower=False)
        return x
def chain(agent,key,d):
    b=agent.b;policy=cases()[key]
    report=grader(b)
    v0=agent.empty(0,policy['active'])
    lo=0;old=[];reward=[];confidence=[];checks0=[]
    for j,hi in enumerate(pieces(b.n)):
        t=time.monotonic()
        choice,score=agent.propose(v0,lo,hi,policy['mode'])
        bit=report(lo,choice)
        old+=choice.tolist();reward+=bit.tolist();confidence+=score.tolist()
        v0,trace=agent.train(old,reward,**policy)
        f=d/f'{key}_state{j}.npz'
        np.savez(f,**agent.export(v0,hi),trace=trace)
        checks0.append(dict(end=hi,file=sha(f),obj=float(trace[-1,0]),grad=float(trace[-1,3]),time=time.monotonic()-t))
        print('round',key,j,len(choice),int((choice>=0).sum()),int(bit.sum()),round(trace[-1,0],3),
            round(trace[-1,3],5),round(time.monotonic()-t,1),flush=True)
        lo=hi
    final,score=agent.propose(v0,b.n,b.total,policy['mode'])
    decisions=write(d/(key+'.json'),dict(stream=old,bits=reward,p=confidence,dev=final.tolist(),pred=score.tolist()))
    return dict(states=checks0,record=decisions,policy=policy,earned=sum(reward))
def run(m,width,tag,*variants):
    from lmcore import make_run,meta,now
    width=int(width)
    torch.set_num_threads(3);torch.manual_seed(353)
    test()
    assert len(variants)==len(set(variants)) and set(variants)<=set(cases())
    begin=now()
    d=make_run(name(m,width,tag),NS(m=m,width=width,tag=tag,variants=variants),scripts(m,width))
    b=load(m,width)
    agent=Learner(b)
    print('loaded',m,width,b.n,round(now()-begin,1),flush=True)
    rows={k:chain(agent,k,d)for k in variants}
    meta(d/'complete.json',dict(m=m,width=width,tag=tag,job=os.environ['SLURM_JOB_ID'],inputs=b.key,
          private=checks(m,width),cases=rows,peak=torch.cuda.max_memory_allocated()/2**20,elapsed=now()-begin))
    print('complete',m,width,[(k,r['earned'])for k,r in rows.items()],round(now()-begin,1),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
