"""330. Learn the next output rows, planning rules and signed memory after one terminal attempt per task."""
import agent_signals
from agentbasis import load as atoms,codes,ROOT,OUT,read,write,sha,f
from weights327 import manifest,load
from inspect_collect import path,files
from editbudget import draw,design
from onesolve import Fit,tensor,factor,scales,maxabs
from pathlib import Path
from types import SimpleNamespace
import sys,torch,os,numpy as np,hashlib,time
def files330():
    return codes()+[ROOT/'src'/q for q in ('editbudget.py','onesolve.py','oneread.py','inspect_replay.py')]+[ROOT/'notes'/q for q in ('328_learner.md','330_single_pre.md')]
def label(m,p):return 'joint330_'+m+'_'+p
def blocks(p):return f(p).with_suffix('.json')
def fit_data(m,p,view=1,device='cuda'):
    d,v=manifest(m)
    cert=read(d/'verified.json')
    assert cert['done']==sha(d/'done.json') and cert['code']==sha(ROOT/'src'/'weights327.py')
    z,D=atoms(p);n=len(z['train'])
    for k,key in [(p,'train'),('dev','dev')]:
        assert v['signature'][k]==z['sign'][k]and v['ids'][k]==z[key]
    def a(names):
        return tensor(np.concatenate([load(d,v,key)[:,view]for key in names]),device)
    x=a(['H'+p,'Hdev']);raw=a(['Z'+p,'Zdev'])
    H=tensor(load(d,v,'weights'),device)
    assert maxabs(x@(H[1]-H[0])-raw)<.001
    bank=dict(w=x,r=tensor(D['feat'+str(view)],device))
    prior=tensor(D['prior'][:,view],device)
    K=tensor(D['gram'],device)
    assert K.shape==(n+678,n)
    scale=scales(bank,int((D['slot']<750).sum()))
    assert all(a>0. for a in scale.values())
    scale['m']=1.
    return SimpleNamespace(z=z,D=D,m=m,p=p,n=n,bank=bank,K=K,raw=raw,wt=H,base=prior*.7,h=prior,scale=scale,d=d,
              sig=dict(basis=sha(d/'verified.json'),features=sha(blocks(p)),pool=p,size=m,view=view))
def truth(p,z,raw=False):
    v=read(path(p,'collected'));g=read(path(p,'checked'))
    assert g['source']==sha(path(p,'collected'))and g['replay']==sha(ROOT/'src'/'inspect_replay.py')and g['actions']==v['attempts']
    assert v['rewards']==sha(path(p,'rewards'))and v['actors']==sha(path(p,'actions'))and v['vis']==z['world']
    for q in files():assert sha(q)==v['code'][q.name]
    data=read(path(p,'rewards'))
    Y=np.array([data[u]for u in z['train']])
    assert Y.shape==(len(z['train']),4)and np.isfinite(Y).all()and np.min(Y)>=0. and np.max(Y)<=1.
    return Y if raw else (Y==1.).astype(np.float64)
def retrieve(y,a):
    # y lives in the replay server. The caller receives a masked log.
    n,k=y.shape;j,i=np.where(a>=0)
    assert n==a.shape[1]and a.max()<k and a.min()>=-1
    r=np.full(a.shape,np.nan)
    r[j,i]=y[i,a[j,i]]
    return r
def ht(prob,a,r,baseline):
    n,k=prob.shape
    j,i=np.where(a>=0);b=a[j,i]
    assert np.array_equal(np.isfinite(r),a>=0) and np.all(prob[i,b]>0)
    if np.isscalar(baseline):
        ans=np.zeros((len(a),n,k))
        ans[j,i,b]=(r[j,i]-baseline)/prob[i,b]
    else:
        assert baseline.shape==(n,k)
        ans=np.broadcast_to(baseline,(len(a),n,k)).copy()
        ans[j,i,b]+=(r[j,i]-baseline[i,b])/prob[i,b]
    return np.moveaxis(ans,0,-1)
def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def lotto(p,b,n,seed=330):
    assert np.all(p>0)and abs(p.sum()-b)<1.e-7 and p.sum(1).max()<1.+1.e-12
    v=draw(p,np.random.default_rng(seed),n)
    assert np.all((v>=0).sum(1)==b)
    return v
def arr(x):return x.detach().cpu().numpy()
def chosen(x):return arr(x.argmax(1)).T.astype(np.int8)
def apply(u,f,labels):
    dev=slice(u.n,None)
    d=f.fit(labels,u.base)
    total=u.base[dev,:,None].expand(-1,-1,labels.shape[-1]).clone()
    model={};contrib={'base':total[:,:,0].clone()}
    for k,w,g in f.emit(d,dev):
        if k=='w':
            mid=u.wt.mean(0)
            wt=torch.stack([mid-.5*w[:,0],mid+.5*w[:,0]])
            assert maxabs(u.bank['w'][dev]@(wt[1]-wt[0])-g[:,:,0])<1.e-9
            model[k]=arr(wt)
        else:model[k]=arr(w[...,0])
        total+=g;contrib[k]=g[:,:,0]
    assert torch.isfinite(total).all()
    return total,model,contrib
def allocations(s,p,denom,control=None,full=True):
    z=s.sum(1);n,k=s.shape;one=np.ones_like(z)
    b=n//denom
    yield 'design',design(s,z,b)
    yield 'uniform',design(np.ones_like(s),one,b)
    if full:
        yield 'policy',design(p,one,b)
        diag=(p*(1.-p))**.5
        yield 'diag',design(diag,one,b)
        yield 'uncertain',design(np.ones_like(s),(diag**2).sum(1),b)
        if control is not None:yield 'external',design(control,control.sum(1),b)
def variants():
    return dict(
       rm=(0.,.3,.025), joint=(.04,.3,.025), raw=(.04,0.,0.), rule=(0.,.3,0.), wr=(.04,.3,0.),
       weak=(.32,.3,.025),strong=(.01,.075,.00625),equal=(.04,.3,.025))
def rates(u,arg):return {k:v/u.scale[k]for k,v in zip('wrm',arg)}
def distribution(u,uniform=False):
    h=u.h[:u.n]
    return torch.full_like(h,.25)if uniform else .0125+.95*torch.softmax(5.*h,1)
def key(name,frac,arm,b):return name+'_'+str(frac)+'_'+arm+'_'+str(b)
def run(m,p,nroll=128):
    from lmcore import make_run,now,meta
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    dst=make_run(label(m,p),SimpleNamespace(m=m,p=p,nroll=nroll),files330())
    tic=now()
    u=fit_data(m,p)
    print('ready',len(u.z['dev']),u.scale,round(now()-tic,2),flush=True)
    pred={'prior':chosen(u.base[u.n:]),'network':chosen(u.raw[u.n:])}
    saved={};laws={};report={};control=None
    T=lambda x:tensor(x,u.h.device)
    for name,arg in variants().items():
        start=now();p0=distribution(u,name=='equal')
        eta=rates(u,arg)
        model=Fit(factor(p0),u.bank,u.K,eta)
        s=arr(model.s)
        assert np.all(s>0.)
        if name=='rm':control=s
        plans={}
        for den in [1,4]:
            for which,q in allocations(s,arr(p0),den,control if name=='joint'else None,name in ['joint','equal']):
                k=name+'_'+str(den)+'_'+which
                votes=lotto(q,u.n//den,nroll)
                plans[k]=q,votes,which
                laws[k+'_p']=q;laws[k+'_a']=votes.astype(np.int8)
        def keep(k,arm,labels,ref):
            a=now()
            scores,state,parts=apply(u,model,labels)
            h=chosen(scores);pred[k]=h
            for role,v in state.items():saved[k+'_'+role]=v
            saved[k+'_score']=arr(scores[...,0])
            risk=arr(model.loss(labels-ref))
            assert np.min(risk)>=-1.e-9 and np.isfinite(risk).all()
            info=dict(regret=risk.tolist(),solve=now()-a)
            if arm=='all':
                for role,x in parts.items():
                    pred[name+'_drop_'+role]=chosen(scores[:,:,0]-x)
                    pred[name+'_only_'+role]=chosen(x)
            return info
        seal={k:signature(v)for k,v in laws.items()if k.startswith(name+'_')}
        write(dst/(name+'_commit.json'),seal)
        # The server's full table is needed for the dense comparator and retrospective loss.
        y=truth(p,u.z)
        ref=T(y[:,:,None]);stat={}
        for k,(q,votes,arm)in plans.items():
            r=retrieve(y,votes)
            laws[k+'_r']=np.where(np.isfinite(r),r,-1).astype(np.int8)
            for b,offset in [('mid',.5),('low',.15),('pos',0.)]:
                if b!='mid' and (arm not in ('design','uniform','policy')or (arm!='design'and name not in ('joint','equal'))):continue
                tag=k+'_'+b
                labels=T(ht(q,votes,r,offset))
                info=keep(tag,arm,labels,ref)
                info.update(baseline=offset,bound=.125*float((s**2/q).sum()),cost=int((votes[0]>=0).sum()),attempt=np.nanmean(r,axis=1).tolist())
                stat[tag]=info
        stat[name+'_all']=keep(name+'_all','all',ref,ref)
        report[name]=dict(rows=stat,precision=eta,elapsed=now()-start,scale=[float(s.min()),float(s.max())])
        print('solved',m,p,name,len(stat),round(now()-start,2),report[name]['scale'],flush=True)
        del model
    dig={}
    for k,v in [('predict',pred),('coeff',saved),('sample',laws)]:
        file=dst/(k+'.npz')
        np.savez_compressed(file,**v)
        dig[k]=sha(file)
    meta(dst/'complete.json',dict(job=os.environ['SLURM_JOB_ID'],sources=u.sig,scale=u.scale,verification=sha(path(p,'checked')),
        reports=report,files=dig,rolls=nroll,dev=u.z['dev'],peak=torch.cuda.max_memory_allocated()/2**20,wall=now()-tic))
    print('complete',m,p,len(pred),len(saved),len(laws),round(now()-tic,2),flush=True)
if __name__=='__main__':run(*sys.argv[1:])

