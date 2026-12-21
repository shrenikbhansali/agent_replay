"""308. Open model diagnostics on single-attempt tasks. No access to feedback."""
from shop_action import Browser,plain,publish,ingredients,ROOT,read,write,sha,MODES
from pathlib import Path
from collections import Counter
import numpy as np,sys,os,argparse,time
ARMS=('raw','item','lexopt','mixed','keyword','short','option')
def codes():
    return ingredients()+[ROOT/'src'/(k+'.py')for k in ('shop_frozen','skill_prior','device_eval','lmcore')]+[ROOT/'notes/308_shop_frozen_pre.md']
def label(m,arm):return f'zero308_{m}_{arm}'
class Cache:
    def __init__(self,ask):
        self.ask=ask
        self.raw={};self.stats=[]
    def values(self,prompts,reason):
        missing=list(dict.fromkeys(s for s in prompts if s not in self.raw))
        t=time.monotonic()
        if missing:
            out=self.ask(missing)
            assert len(out)==len(missing)and np.isfinite(out).all()
            self.raw.update(zip(missing,map(float,out)))
        self.stats.append(dict(reason=reason,charged=len(prompts),miss=len(missing),time=time.monotonic()-t))
        return np.array([self.raw[z]for z in prompts])
def scan(c,arm,w):
    assert arm in ARMS
    qname={'keyword':'keywords','short':'short'}.get(arm,'specific')
    fixed=plain(qname,'first','lex',requests=w.tasks)
    def decide(ds):
        mode=ds[0].kind
        assert all(d.kind==mode for d in ds)
        if mode=='search'and arm not in ('raw','mixed','lexopt'):return fixed(ds)
        if mode=='open'and arm=='option':return fixed(ds)
        if mode=='select'and arm not in ('raw','mixed','option'):return fixed(ds)
        val=c.values([s for d in ds if len(d.ids)>1 for s in d.texts],arm+'_'+mode)
        start=0;out=[]
        for d in ds:
            n=len(d.ids)
            if n==1:out.append(0);continue
            x=val[start:start+n]
            if arm=='mixed':
                a=np.array(d.naive)
                x=a+dict(search=.5,open=.23,select=.47)[mode]*np.tanh((x-x.mean())/2.)
            out.append(int(np.argmax(x)))
            start+=n
        assert start==len(val)
        return out
    return w.run(w.uids,decide)
def run(a):
    from lmcore import make_run,now,meta
    from skill_prior import get_reader
    from device_eval import fixed
    import torch
    init=now()
    d=make_run('shop308_'+a.size,a,codes())
    w=Browser('dev')
    r=get_reader('olmo'+a.size,308,d)
    r.net.eval()
    first=list(w.query(w.uids[0]).texts)
    r.check_suffix(first);gap=r.verify(r.encode(first))
    c=Cache(lambda strings:fixed(r,strings,48))
    digest={}
    for arm in ARMS:
        pos=len(c.stats)
        name=label(a.size,arm)
        seq=scan(c,arm,w)
        charges=c.stats[pos:]
        digest[name]=publish(w,name,seq,codes(),dict(size=a.size,arm=arm,costs=charges,run=d.name))
        print('published',name,digest[name],*[sum(z[k]for z in charges)for k in ('charged','miss')],round(now()-init,1),flush=True)
    assert not r.counts['train']
    meta(d/'done.json',dict(trace=digest,inputs=w.sigs,raw=write(d/'cache.json',c.raw),costs=c.stats,counts=r.counts,
          readout=gap,peak=torch.cuda.max_memory_allocated()/2**20,wall=now()-init))
    print('complete',d.name,len(c.raw),r.counts,round(now()-init,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('size',choices=['1','7','13'])
    run(p.parse_args())
