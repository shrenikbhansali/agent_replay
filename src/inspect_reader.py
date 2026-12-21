"""319. Practice predictive decisions on verified exploration histories, separated from the policy and grading code."""
import os,sys,argparse,time,hashlib,json,re
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OPENBLAS_CORETYPE']='HASWELL'
from inspect_collect import Tour,ROOT,OUT,path,load,read,write,sha,source,files
from inspect_cards import parts,grams,encode,stripped
from functools import lru_cache
from types import SimpleNamespace
from pathlib import Path
import numpy as np
def label(a):return f'view319_{a.size}{a.pool}_{a.kind}_{a.steps}_{a.seed}_{a.tag}'
def sources():return files()+[ROOT/'src'/p for p in ('inspect_reader.py','lmcore.py','skill_prior.py','device_eval.py')]+[ROOT/'notes/319_readers_pre.md']
def select(q,txt,cap):
    # Rank contiguous chunks by query overlap. All snippets derive from a single inspected page.
    if len(txt)<=cap:return txt
    a=parts(q);v=set(a);b=grams(a)
    lines=re.split(r'(?<=[?.!])\s+|[\u2022|;]',txt)
    chunks=[s[i:i+cap]for s in lines if s.strip()for i in range(0,len(s),max(80,cap-45))]
    def rank(t):
        w=parts(t)
        return len(v.intersection(w))+.7*len(b&grams(w))
    return ' '.join(sorted(chunks,key=lambda t:-rank(t)))[:cap]
def prompt(listing,card=None):
    q=encode(listing.msg)
    intro='Customer request: '+q[:590]+'\nProduct: '+listing.title[:230]+'\nDisplayed price: '+listing.price
    if card is None:
        ask='Will choosing this product, with the most suitable available options, satisfy every requirement?'
        more=''
    else:
        assert listing==card.listing
        choices=', '.join(f'{k} = {v}'for k,v in card.options)
        info=select(stripped(q),card.bullet,280)
        desc=select(stripped(q),card.description,180)
        more='\nSelected options: '+(choices or 'none')[:162]+'\nFeatures: '+info+'\nDescription: '+desc
        ask='Will choosing this product with these options satisfy every requirement?'
    return intro+more+'\n'+ask+' Answer yes or no.\nAnswer:'
class Inputs:
    def __init__(self,pool,split='train'):
        self.w=Tour(split)
        self.pool=pool;self.split=split
        self.ids=source(pool)if split=='train'else list(self.w.uids)
        self.sig=self.w.sigs
        self.k=np.array([min(4,len(self.w.menu(u)))for u in self.ids])
        assert not set(self.k)-{0,4}
        self.empty=np.where(self.k==0)[0]
        self.index={u:i for i,u in enumerate(self.ids)}
        self.live=np.where(self.k==4)[0]
        if split=='train':
            _,z,m=load(self.w,pool)
            assert list(z)==self.ids
            self.sig=dict(**self.sig,attempt=sha(path(pool,'collected')))
            self.values=np.array([z[u]if self.k[i]==4 else [0.]*4 for i,u in enumerate(self.ids)])
            self.training=np.flatnonzero((np.arange(len(self.ids))%5!=4)&(self.k==4))
            self.judge=np.flatnonzero((np.arange(len(self.ids))%5==4)&(self.k==4))
            assert len(self.ids)==3000 and self.values.shape==(len(self.ids),4)
            assert set(self.live)==set(self.training)|set(self.judge)
    @lru_cache(66000)
    def message(self,i,j,v):
        u=self.ids[i]
        assert 0<=j<4 and v in (0,1)
        return prompt(self.w.menu(u)[j],self.w.read(u,j)if v else None)
    def records(self,idx,views=(0,1)):
        return [self.message(i,j,v)for i in idx for v in views for j in range(4)]
    def signature(self):
        h=hashlib.sha256()
        for s in self.records(self.live):h.update(s.encode()+b'\0')
        return dict(count=len(self.live),prompt=h.hexdigest(),sigs=self.sig,ids=self.ids)
    def pieces(self):
        return [g[g<len(self.ids)]for g in np.split(np.arange(len(self.ids)),4)]
    def fold(self,j):
        end=750*(j+1)
        now=self.live[(self.live>=end-750)&(self.live<end)]
        return now,self.training[self.training<end],self.judge[self.judge<end]
def schedule(a,train,j):
    rng=np.random.default_rng(np.random.SeedSequence([a.seed,j,319]))
    cur,ok,judge=train.fold(j)
    draws=rng.choice(ok,size=(a.steps,8))
    assert (draws.max(initial=0)<(j+1)*750)and not set(draws.ravel())&set(judge)
    return draws
def fit(a,db,r,draws):
    import torch
    from torch.nn import functional as F
    from lmcore import now
    t0=now();large=a.size!='1'
    if large:r.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    trace=[]
    for s,rows in enumerate(draws):
        prompts=db.records(rows,(s%2,))
        y=torch.as_tensor((db.values[rows]==1.).astype(np.int64),device='cuda')
        assert y.shape==(8,4)and len(prompts)==32
        def obj(z,_):
            g=(z[:,1]-z[:,0]).reshape(y.shape)
            loss=F.binary_cross_entropy_with_logits(g,y.float())
            if a.kind=='binary':return loss
            assert a.kind=='contrast'
            keep=(y[:,:,None]>y[:,None,:]).float()
            extra=(keep*F.softplus(g[:,None,:]-g[:,:,None])).sum()/keep.sum().clamp_min(1.)
            return .5*loss+.5*extra
        trace.append(r.step(r.encode(prompts),y,obj))
        if (s+1)%12==0:print('practice',s+1,trace[-1].tolist(),round(now()-t0,2),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    if large:r.net.gradient_checkpointing_disable()
    r.net.eval()
    z=torch.stack(trace).cpu().numpy()
    assert z.shape==(a.steps,2)and np.isfinite(z).all()and (z[:,1]>0).all()
    return z
def checkfile(p,sig):
    assert sha(p)==sig
    return np.load(p)
def run(a):
    from lmcore import make_run,now,meta
    from skill_prior import get_reader
    from device_eval import fixed
    import torch
    torch.use_deterministic_algorithms(True)
    tic=now()
    name=label(a)
    dst=make_run(name,a,sources())
    store={};charges=[]
    def save(k,v):
        p=dst/(k+'.npy')
        assert k not in store and np.isfinite(v).all()
        np.save(p,v);store[k]=sha(p)
    db=Inputs(a.pool)
    r=get_reader('olmo'+a.size,a.seed,dst,3.e-5)
    t=db.records(db.live[:1]);r.check_suffix(t);error=r.verify(r.encode([t[0],t[-1]]))
    r.reset()
    def measure(key,db,idx):
        prev=dict(r.counts);start=now();r.net.eval()
        values=fixed(r,db.records(idx),48).reshape(len(idx),2,4)
        save(key,values)
        info=dict(reason=key,prompts=values.size,wall=now()-start,**{k:v-prev[k]for k,v in r.counts.items()})
        charges.append(info)
        print('observe',name,info,round(now()-tic,2),flush=True)
        return values
    for j in range(4):
        now_idx,past,judge=db.fold(j)
        measure('arrive'+str(j),db,now_idx)
        if j:
            # These points are strictly prior and have never provided gradient labels.
            probe=judge[judge<750*j][:64]
            prev=checkfile(dst/f'cal{j-1}.npy',store['cal'+str(j-1)])
            assert np.array_equal(measure('again'+str(j),db,probe),prev)
        draws=schedule(a,db,j)
        save('ticket'+str(j),draws)
        trace=fit(a,db,r,draws)
        save('log'+str(j),trace)
        small=measure('cal'+str(j),db,judge[:64])
        if j<3:
            r.save(dst/f'adapter{j}')
    r.save(dst/'adapter3')
    sigs=[sha(dst/f'adapter{j}'/'adapter_model.safetensors')for j in range(4)]
    z=measure('latest',db,db.live)
    assert np.array_equal(small,z[np.searchsorted(db.live,judge[:64])])
    pre=db.signature()
    dev=Inputs(a.pool,'dev')
    assert set(dev.ids).isdisjoint(db.ids)
    measure('dev',dev,dev.live)
    details=dict(name=name,train=pre,dev=dev.signature(),files=store,adapters=sigs,readout=error,charges=charges,
        counts=r.counts,wall=now()-tic,peak=torch.cuda.max_memory_allocated()/2**20)
    assert sum(v['eval']for v in charges)==r.counts['eval']
    assert r.counts['steps']==4*a.steps
    meta(dst/'done.json',details)
    print('complete',name,r.counts,round(details['wall'],2),details['peak'],flush=True)
def parse(args):
    p=argparse.ArgumentParser()
    p.add_argument('size',choices=['1','7','13']);p.add_argument('pool',choices=['A','B'])
    p.add_argument('kind',choices=['binary','contrast']);p.add_argument('tag')
    p.add_argument('--steps',type=int,default=48);p.add_argument('--seed',type=int,default=319)
    q=p.parse_args(args)
    assert 0<q.steps<=96 and q.steps%2==0
    return q
if __name__=='__main__':run(parse(sys.argv[1:]))
