"""Compute observable confidence of frozen greedy drafts. No labels or continuations."""
import agent_signals
from moresamples import prior,SEEDS,sha,ROOT,read,NS
from refresh import get,TASKS,write
from pathlib import Path
import os,sys,json
import numpy as np
def files():
    return [ROOT/'notes/464_pre.md']+[ROOT/'src'/(k+'.py')for k in ('conf464','lmcore','schoollm','skill_prior','sql_write','moresamples','refresh')]
def tag(s,k):return f'score464_{s}_{k}'
def args(s,k):
    assert s in ('1','7')and int(k)in SEEDS
    return NS(s=s,k=int(k),batch=36,tokens=17000)
def source(s,v,k):
    p,z=prior(s,v,k);f=p/'M.jsonl'
    assert z['routes']['M']['output']==sha(f)
    return p,dict(path=p.name,receipt=sha(p/'complete.json'),adapter=z['adapter'],output=sha(f),tasks=sha(TASKS))
def inputs(s,v,k,tok):
    from sql_write import pack
    p,src=source(s,v,k)
    doc=get(TASKS)
    original={r['uid']:r for r in map(json.loads,(p/'M.jsonl').open())}
    assert set(original)==set(doc['dev']+doc['probe'])
    rows=pack([(u,doc['panel'][u]['M'])for u in doc['dev']],tok,3936)
    result=[]
    for u,q in rows:
        m=original[u]
        assert m['inp']==len(q)
        z=m['ids']
        assert len(z)>0 and (z[-1]==tok.eos_token_id)==m['eos']
        result.append((u,q,z))
    return p,src,result
def score(r,rows,a):
    import torch
    from schoollm import pack
    from lmcore import now
    r.net.eval();net=r.net.get_base_model()
    current={};i=0;start=now();padded=0
    with torch.inference_mode():
        while i<len(rows):
            j=i+1;width=sum(map(len,rows[i][1:]))
            while j<len(rows) and j-i<a.batch:
                w=max(width,sum(map(len,rows[j][1:])))
                if (j-i+1)*w>a.tokens:break
                width=w;j+=1
            group=rows[i:j];x,y,ii,jj=pack(r.tok,group)
            h=r.decoder(input_ids=x,use_cache=False,return_dict=True).last_hidden_state
            z=net.lm_head(h[ii,jj]).float()
            values,indices=z.topk(2,dim=1)
            correct=z.gather(1,y[:,None]).squeeze(1)
            m=values[:,0]-correct
            logp=torch.log_softmax(z,dim=1)
            H=-(logp.exp()*logp).sum(1)
            N=-logp.gather(1,y[:,None]).squeeze(1)
            arr=torch.stack([N,H,values[:,0]-values[:,1],m,(z.argmax(1)!=y).float()],1).cpu().numpy()
            assert np.isfinite(arr).all()
            if not i:
                test=h[ii[:8],jj[:8]]
                assert torch.allclose(net.lm_head(test).float(),z[:8],rtol=.03,atol=.30)
            h0=0
            for u,q,t in group:
                n=len(t)
                current[u]=arr[h0:h0+n].tolist()
                h0+=n
            assert h0==len(arr)
            padded+=x.numel()
            i=j
            del z,h,logp,H,N,arr
    cat=np.concatenate([np.asarray(x)for x in current.values()])
    cost=dict(elapsed=now()-start,padded=padded,total=sum(len(q)+len(t)for u,q,t in rows),
        n=len(rows),tokens=len(cat),mean=cat.mean(0).tolist(),max_gap=float(cat[:,3].max()))
    return current,cost
def run(s,k):
    from lmcore import make_run,meta,now
    from skill_prior import get_reader
    from schoollm import loadweights
    import torch
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    a=args(s,k);t=now();d=make_run(tag(a.s,a.k),a,files())
    r=get_reader('olmo'+s,a.k,d,lr=1.e-4)
    receipt=dict(job=os.environ['SLURM_JOB_ID'],arms={},setup=now()-t)
    for v in 'DM':
        p,src,rows=inputs(s,v,a.k,r.tok)
        costs={}
        r.reset()
        for mode in ('base','current'):
            if mode=='current':loadweights(r,p/'adapter.safetensors')
            scores,res=score(r,rows,a)
            res.update(digest=write(d/(v+'_'+mode+'.json'),scores),peak=torch.cuda.max_memory_allocated()/2**20)
            costs[mode]=res
            print('scored',v,mode,res,flush=True)
        assert costs['current']['mean'][-1]<.08
        receipt['arms'][v]=dict(proof=src,cost=costs)
    receipt.update(seconds=now()-t)
    meta(d/'complete.json',receipt)
    print('complete',round(receipt['seconds'],2))
if __name__=='__main__':run(*sys.argv[1:])
