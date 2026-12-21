"""Inspect final LoRA fits with auxiliary catalog-only requests and practice records."""
import sqlite3,os,sys,math,time
import input863 as source
from input863 import ROOT,Path,load,sha,put,hx,stream,t,panel,trie
OUT=ROOT/'results/program/864'
def protocol(m):
    if m!='zd':return source
    import input863z
    return input863z
def stamp(m):
    sig=protocol(m).pins(m)
    p=source.loc(m)
    assert load(p)['sig']==sig
    for k in (p,Path(__file__)):sig['files'][str(k.relative_to(ROOT))]=sha(k)
    return sig
def home(m,h,j):return ROOT/'runs'/('_'.join(['read864',m,h,j]))
def dest(m,h):return OUT/m/h
def predict(raw,index):
    import numpy as np
    a=np.asarray(raw,dtype=np.float64)
    assert a.shape==(7,206,50)and np.all(np.isfinite(a))and a.max()<1e-5
    total=np.exp(a).sum(-1)
    assert 0<total.min()and total.max()<=1.0001
    b=a.reshape(7,2,103,50)
    y=(a-np.log(total[:,:,None])).reshape(b.shape)
    assert np.allclose(np.exp(y).sum(-1),1)
    def center(x):return x-np.median(x,axis=-1,keepdims=True)
    delta=y[:,1]-y[:,0]
    raw_delta=b[:,1]-b[:,0]
    blank=delta[:,:3].mean(1)
    raw_blank=raw_delta[:,:3].mean(1)
    prior=np.stack([delta[:,3:,k][:,np.array(index)==k].mean(1)for k in range(50)],axis=1)
    assert np.allclose(center(blank),center(raw_blank),rtol=0,atol=1e-10)
    assert np.allclose(center(delta),center(raw_delta),rtol=0,atol=1e-10)
    q=center(blank)
    ans=dict(blank=q,norm=blank,raw=raw_blank,prior=prior,center=center(prior),adjust=center(q-q[6:]),
             twin=center(q-q[[1,0,3,2,5,4,6]]))
    assert all(z.shape==(7,50)and np.all(np.isfinite(z))for z in ans.values())
    assert np.array_equal(ans['twin'][[0,2,4]],-ans['twin'][[1,3,5]])
    return dict(scores={k:z.tolist()for k,z in ans.items()},bits={k:np.where(z>=0,1,-1).tolist()for k,z in ans.items()},
        max=float(total.max()),mean=float(total.mean()),min=float(total.min()))
def get(m,h,j):
    root=home(m,h,j);p=root/'sealed.json';z=load(p)
    assert (m,h,j)==(z['model'],z['block'],z['job'])and z['sig']==stamp(m)
    assert z['code']==sha(root/'source.tar.gz')and z['env']==sha(root/'environment.json')
    e=load(root/'environment.json')
    assert e['model']==load(ROOT/'env'/(m+'.json'))and e['rank']==8 and e['target']=='full'and e['seed']==stream.SEEDS[h[1]]
    assert z['raw']==sha(root/'log.json')
    return load(root/'log.json'),z,sha(p)
def access(m,h):
    root=dest(m,h);p=root/'checked.json';z=load(p)
    raw,s,k=get(m,h,z['job']);cert=load(source.loc(m))
    assert k==z['sealed']and z['check']!=z['job']and s['models']==cert['models'][h]
    meta=cert['info'][h[0]]
    out=predict(raw,meta['index'])
    assert out==load(root/'bits.json')and z['decision']==sha(root/'bits.json')
    return out,sha(p)
def main(mode,*args):
    job=os.environ['SLURM_JOB_ID'];start=time.monotonic()
    if mode=='read':j=job
    else:assert mode=='verify';j,*args=args
    m,h=args;sig=stamp(m)
    tr=panel.FixedSize(t.tokenizer(m))
    seq,tails,bins,meta=protocol(m).inputs(tr,h[0]);tr.check()
    cert=load(source.loc(m));assert cert['info'][h[0]]==meta
    models=cert['models'][h]
    if mode=='read':
        import torch
        from schoollm import loadweights
        d=home(m,h,j);d.mkdir(parents=True,exist_ok=False)
        code=panel.snapshot(d,sig)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(m,d,stream.SEEDS[h[1]],.0001)
        raw=[]
        for v in stream.CELLS:
            p=ROOT/models[v]['file']
            assert sha(p)==models[v]['adapter']
            loadweights(r,p);r.net.eval()
            with torch.inference_mode():
                if not raw:
                    layout=trie.program(tails,meta['edges'])
                    checks=trie.test(r,seq,tails,meta,layout)
                answer=torch.full((len(seq),len(tails)),float('nan'),dtype=torch.float32,device='cuda')
                for i,b in enumerate(bins):
                    answer[b]=trie.compute(r,[seq[k]for k in b],layout,not i)
                assert torch.isfinite(answer).all()and answer.max()<1e-5
                raw.append(answer.tolist())
            print('read',m,h,v,round(time.monotonic()-start,2),flush=True)
        stats=predict(raw,meta['index'])
        assert sig==stamp(m)
        print('sealed',put(d/'sealed.json',dict(job=job,model=m,block=h,sig=sig,models=models,
                code=code,env=sha(d/'environment.json'),checks=checks,metadata=hx(meta),
                peak=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-start,
                raw=put(d/'log.json',raw),estimate=hx(stats))),flush=True)
    else:
        raw,z,k=get(m,h,j)
        assert z['models']==models and z['metadata']==hx(meta)and len(z['checks'])==2
        for nm,test in zip(('direct','reversed'),z['checks'],strict=True):
            assert nm==test['test']and test['checked']==200 and test['mean']<.1 and test['maximum']<.65
        for v in stream.CELLS:assert models[v]==source.adapter(m,h,v)
        out=predict(raw,meta['index'])
        assert hx(out)==z['estimate']
        # Verify independently from the recorded, unnormalized log paths.
        import statistics
        for jv,rows in enumerate(raw):
            def mass(q):return math.fsum(map(math.exp,q))
            assert all(0<mass(t)<=1.0001 for t in rows)
            d0=[math.fsum(rows[103+i][k]-rows[i][k]for i in range(3))/3 for k in range(50)]
            for k,u in enumerate(d0):
                assert abs(out['scores']['blank'][jv][k]-(u-statistics.median(d0)))<1e-10
                ix=[i+3 for i,x in enumerate(meta['index'])if x==k];assert len(ix)==2
                def logp(i):return rows[i][k]-math.log(mass(rows[i]))
                assert abs(out['scores']['prior'][jv][k]-sum(logp(i+103)-logp(i)for i in ix)/2)<1e-10
        d=dest(m,h);d.mkdir(exist_ok=False,parents=True)
        print('verified',put(d/'checked.json',dict(job=j,check=job,sealed=k,decision=put(d/'bits.json',out),
            elapsed=time.monotonic()-start)))
        assert access(m,h)[0]==out
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
