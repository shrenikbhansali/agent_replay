"""333. One attempt on distinct proposed plans. Coefficients for model weights, decision rules and episode reads."""
import agent_signals
from graphcombo import public,origin,dependencies
from graphslate import locate,ROOT,OUT,AREACODES,read,write,sha,K
from graph_engine import references,boards
from graph_split import part
from unique331 import optimum,check
from editbudget import draw
from onesolve import mat,factor,solve,blocks,tensor,norm,conj,assign,maxabs
from oneread import ht,signature,lotto,retrieve,arr,chosen
import os,sys,numpy as np,torch,time
from types import SimpleNamespace
from pathlib import Path
def files():return dependencies()+[ROOT/'src'/q for q in ['graphone.py','editbudget.py','unique331.py','onesolve.py','oneread.py']]+[ROOT/'notes'/q for q in ['331_unique.md','333_single_pre.md']]
def name(m,a):return 'graphone333_'+m+'_'+a
def init(m,a,device):
    z,D=public(m,a)
    return prepare(z,D,device)
def prepare(z,D,device):
    num=len(z['train']);T=lambda x:tensor(x,device)
    x=np.zeros((*D['terms'].shape[:2],len(z['names'])**2),float)
    i,j,k=np.nonzero(D['ids']>=0)
    x[i,j,D['ids'][i,j,k]]=D['weight'][i,k]
    F={'w':T(D['H']),'r':T(D['clauses']),'g':T(x)}
    scales={k:norm(F[k],num//4)for k in F}
    scales['m']=scales['g']
    active=np.arange(K)[None,:]<D['counts'][:,None]
    return SimpleNamespace(m=z['m'],a=z['b'],z=z,D=D,n=num,active=active,F=F,scales=scales,
        mem=T(D['gram']),base=T(D['prior']),wt=T(D['wt']),T=T)
def target(z,split):
    area=AREACODES[z['b']]
    ref=references(area,split,boards(area,split))
    labels=z['train'if split=='stream'else split]
    assert list(ref)==labels
    Y=np.zeros((len(labels),K))
    for i,u in enumerate(labels):
        ok=ref[u]
        for j,(nodes,links)in enumerate(z['actions'][u]):
            Y[i,j]=float(tuple(map(tuple,nodes))==ok['nodes']and tuple(map(tuple,links))==ok['links'])
    assert Y.sum(1).max()<=1.
    return Y,ref
def slot(u,uniform=False):
    n=u.n;active=u.active[:n]
    mask=u.T(active)
    tmp=torch.ones_like(mask) if uniform else torch.exp(8.*u.base[:n])
    a=tmp*mask
    vote=.9*a/a.sum(1,keepdim=True)+.1*mask/mask.sum(1,keepdim=True)
    c=(~active).sum(1)
    slot=vote.clone()
    slot[:,0]/=u.T(1.+c)
    slot=torch.where(mask.bool(),slot,slot[:,0:1])
    S=factor(slot)
    B=S*mask[:,None,:]
    B[:,:,0]+=((1.-mask)[:,None,:]*S).sum(2)
    assert maxabs(B.sum(2))<1.e-8 and maxabs(B.mT@B-K*(torch.diag_embed(vote)-vote[:,:,None]*vote[:,None,:]))<1.e-8
    return B,arr(vote)
def kernel(u,feat,S,mode):
    if mode=='fit':
        v=mat(S@u.F[feat][:u.n])
        x=v@v.T
        if feat=='g':
            n,r,k=S.shape
            w=x.clone()
            w.view(n,r,n,r).mul_(u.mem[:n,None,:,None])
            yield 'm',w
    else:
        v=mat(S@u.F[feat][:u.n])
        x=mat(u.F[feat][u.n:])@v.T
        if feat=='g':
            n,r,k=S.shape
            w=x.clone()
            w.view(-1,k,n,r).mul_(u.mem[n:,None,:,None])
            yield 'm',w
    yield feat,x
def bank(u,S,mode):
    return {kind:G for feat in u.F for kind,G in kernel(u,feat,S,mode)}
def combine(components,lr):
    out=None
    for key,x in components.items():
        v=lr.get(key,0.)
        if v>0.:
            if out is None:out=x*v
            else:out.add_(x,alpha=v)
    assert out is not None
    return out
def changes():
    # w = neural readout, r = global clauses, g = global slot priorities, m = keyed priorities
    return dict(joint=(.035,.2,.12,.30),rm=(0.,.2,.12,.30),wr=(.035,.2,.12,0.),rule=(0.,.2,.12,0.),
        raw=(.035,0.,0.,0.),strong=(.00875,.05,.03,.075),weak=(.28,.2,.12,.3),
        zero=(.035,.2,.12,.30),equal=(.035,.2,.12,.30))
def designs(G,counts):
    p=np.zeros(G.shape[:2]);ctr=p.copy()
    lower=np.zeros(len(p));upper=lower.copy()
    rect=np.diagonal(G,axis1=1,axis2=2).clip(min=0.)**.5
    cert=[]
    for c in sorted(set(counts)):
        idx=np.flatnonzero(counts==c)
        g=G[idx,:c,:c]
        assert c>=2 and abs(G[idx,c:]).max(initial=0.)<1.e-8 and np.all(rect[idx,:c]>0.)
        x,p1,lo,hi,it=optimum(g)
        ctr[idx,:c]=x;p[idx,:c]=p1
        lower[idx]=lo;upper[idx]=hi
        cert.append([int(c),len(idx),float((hi-lo).max()),it])
    return dict(prob=p,base=ctr,lo=lower,hi=upper,
      mid=rect/rect.sum(1,keepdims=True),midhigh=.25*rect.sum(1)**2,cert=cert)
def policies(vote,counts,laws,main):
    f=(vote>0.)/counts[:,None]
    yield 'unique',laws['prob'],laws['base']
    yield 'rect',laws['mid'],.5
    yield 'positive',f,0.
    yield 'unimid',f,.5
    yield 'prior',vote,.70*vote
    if main:
        yield 'priorpos',vote,0.
        yield 'priormid',vote,.5
        yield 'priorcenter',vote,laws['base']
        yield 'uniquezero',laws['prob'],0.
        yield 'uniquecv',laws['prob'],.70*vote
        yield 'uniformcv',f,.70*vote
        yield 'uniformcenter',f,laws['base']
def lottery(p,n,seed=333):
    assert p.min()>=0. and abs(p.sum(1)-1.).max()<1.e-9
    a=draw(p,np.random.default_rng(seed),n)
    assert np.all(a>=0)and np.all(p[np.arange(len(p)),a]>0.)
    return a
def solvebank(u,fitbank,testbank,S,variant):
    lr={k:v/u.scales[k]for k,v in zip('wrgm',changes()[variant])}
    Q,s=solve(combine(fitbank,lr),S)
    H=combine(testbank,lr)
    n,r,k=S.shape
    G=S.mT@S-S.mT@blocks(Q,n,r)@S
    assert maxabs(G.diagonal(dim1=1,dim2=2)-s**2)<1.e-8
    return Q,G,H,lr
def run(m,a,nroll=128):
    from lmcore import make_run,now,meta
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tic=now();dst=make_run(name(m,a),SimpleNamespace(m=m,a=a,nroll=nroll),files())
    u=init(m,a,'cuda')
    print('ready',m,a,u.n,u.scales,round(now()-tic,2),flush=True)
    C=u.D['counts'][:u.n]
    src={'prior':chosen(u.base[u.n:])}
    certs={};decisions={};attempts={};params={};results={}
    for shape in [False,True]:
        S,vote=slot(u,shape)
        fitbank=bank(u,S,'fit');testbank=bank(u,S,'test')
        print('formed',shape,round(now()-tic,2),flush=True)
        for v,params0 in changes().items():
            if (v=='equal')!=shape:continue
            tick=now()
            Q,G,H,lr=solvebank(u,fitbank,testbank,S,v)
            base=u.base if v!='zero'else torch.zeros_like(u.base)
            h=designs(arr(G),C)
            cfg={}
            for k,p,offset in policies(vote,C,h,v in ['joint','equal']):
                tag=v+'_'+k
                act=lottery(p,nroll)
                assert np.all(act<C)
                cfg[tag]=act,p,offset
                attempts[tag+'_a']=act.astype(np.int8);attempts[tag+'_p']=p
                attempts[tag+'_offset']=np.asarray(offset)
            committed={k:signature(x)for k,x in attempts.items()if k.startswith(v+'_')}
            sig=write(dst/(v+'_commit.json'),committed)
            # Verified bits for all replicates, the separate dense reference and retrospective risk.
            Y=target(u.z,'stream')[0]
            ref=u.T(Y[:,:,None])
            study={}
            def fit(tag,labels):
                Z=conj(S,labels-base[:u.n,:,None])
                beta=Q@Z
                score=(H@beta).view(-1,K,labels.shape[2])+base[u.n:,:,None]
                diff=conj(S,labels-ref)
                gap=.5*(diff*(diff-Q@diff)).sum(0)
                assert torch.isfinite(score).all()and gap.min().item()>=-1.e-8
                decision=chosen(score.masked_fill(~u.T(u.active[u.n:]).bool()[:,:,None],-float('inf')))
                assert np.all(decision<u.D['counts'][u.n:])
                decisions[tag]=decision
                # Save the first replica's dual charges plus the exact neural readout.
                d=assign(S,beta[:,:1]).squeeze(-1)
                params[tag+'_d']=arr(d)
                params[tag+'_s']=arr(score[...,0])
                if lr['w']>0.:
                    dw=(mat(u.F['w'][:u.n]).T@d.ravel())*lr['w']
                    mid=u.wt.mean(0)
                    params[tag+'_w']=arr(torch.stack((mid-.5*dw,mid+.5*dw)))
                if tag.endswith('_all'):
                    for role,z in testbank.items():
                        piece=(z@beta).view(-1,K,labels.shape[2])*lr[role]
                        # Apply the availability mask after subtraction to avoid numerical duplicates.
                        drop=(score-piece).masked_fill(~u.T(u.active[u.n:]).bool()[:,:,None],-float('inf'))
                        decisions[v+'_drop_'+role]=chosen(drop)
                return arr(gap).tolist()
            for tag,(act,p,offset)in cfg.items():
                r=retrieve(Y,act)
                attempts[tag+'_r']=r.astype(np.int8)
                label=u.T(ht(p,act,r,offset))
                observed=fit(tag,label)
                study[tag]=dict(excess=observed,hits=r.sum(1).astype(int).tolist())
            study[v+'_all']=dict(excess=fit(v+'_all',ref),hits=[int(Y.sum())])
            record=dict(reports=study,quota=u.n,scale=lr,cert=h['cert'],seal=sig,
                lower=.5*float(h['lo'].sum()),upper=.5*float(h['hi'].sum()),
                midpoint=.5*float(h['midhigh'].sum()),time=now()-tick)
            results[v]=record
            print('fit',v,len(study),round(record['time'],3),round(record['upper'],2),
                 round(record['midpoint'],2),round(now()-tic,2),flush=True)
            del Q,H,G
        del fitbank,testbank
    manifests={}
    for k,data in [('attempts',attempts),('decisions',{**src,**decisions}),('coeff',params)]:
        file=dst/(k+'.npz');np.savez_compressed(file,**data);manifests[k]=sha(file)
    done=dict(m=m,a=a,job=os.environ['SLURM_JOB_ID'],files=manifests,nroll=nroll,results=results,source=sha(origin(m,a).with_suffix('.json')),
        oracle=sha(part(AREACODES[a],'stream','y')),peak=torch.cuda.max_memory_allocated()/2**20,wall=now()-tic)
    meta(dst/'complete.json',done)
    print('complete',m,a,round(done['wall'],2),len(decisions),round(done['peak'],2),flush=True)
if __name__=='__main__':run(*sys.argv[1:])

