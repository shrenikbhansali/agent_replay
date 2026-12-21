"""Instance-wise name confidence on labels-free prompts. Read-only 747 adapters, archive scores from 864v."""
import sqlite3,os,sys,time,math
import input870 as prompts
import check864 as old
from input870 import ROOT,Path,sha,hx,put,load,stream,source,raw,panel,t,trie
import numpy as np
OUT=ROOT/'results/program/871'
PARTS={'full':tuple(range(7)),'left':(0,1,2,3),'right':(4,5,6)}
RULES=('entropy','maximum','gap','raw','cc','marginal','practice')
def block(m,h,part):
    assert m in source.MODELS and h[0]in 'OA'and len(h)==2
    assert h[1]in ('123'if m=='olmo7'else'1')
    assert part in (('left','right')if m=='olmo13'else ('full',))
    return PARTS[part]
def stamp(m):
    s=prompts.stamp(m)
    f=prompts.loc(m)
    assert load(f)['sig']==s
    for p in (Path(__file__),Path(prompts.__file__),Path(old.__file__),f):
        s['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return s
def home(m,h,part,j):return ROOT/'runs'/('_'.join(('confident871',m,h,part,j)))
def dest(m,h,part):return OUT/m/h/part
def normalize(x):
    s=x.sum(axis=-1,keepdims=True)
    assert np.isfinite(x).all()and x.min()>0 and np.all(s>0)
    return x/s
def probability(log):
    full=np.exp(np.asarray(log,dtype=np.float64))
    mass=full.sum(axis=-1)
    assert np.isfinite(mass).all()and mass.max()<=1.0001 and mass.min()>0
    return normalize(full),mass
def utility(p):
    assert np.allclose(p.sum(-1),1)and np.all(p>0)
    return (p*np.log(p)).sum(axis=-1)
def pick(log,aux):
    # axis 0 = assignment, axis 1 = display (negative then positive), axis 2 = request
    assert log.ndim==4 and log.shape[1]==2 and log.shape[-1]==50 and aux.shape==(len(log),2,103,50)
    p,mass=probability(log)
    known,_=probability(aux)
    tail=np.partition(p,-2,axis=-1)[...,-2:]
    assert np.all(tail[...,1]>=tail[...,0])
    scores=dict(entropy=utility(p),maximum=p.max(axis=-1),gap=tail[...,1]-tail[...,0],raw=log.max(axis=-1))
    for k,v in [('cc',known[:,:,:3]),('marginal',p),('practice',known[:,:,3:])]:
        prior=v.mean(axis=2,keepdims=True)
        scores[k]=utility(normalize(p/prior))
    assert tuple(scores)==RULES
    bits={k:np.where(x[:,1]>=x[:,0],1,-1).astype(np.int8)for k,x in scores.items()}
    agree=(p.argmax(-1)[:,0]==p.argmax(-1)[:,1]).mean(axis=1)
    meta=dict(maximum=mass.max(axis=(1,2)).tolist(),minimum=mass.min(axis=(1,2)).tolist(),
       mean=mass.mean(axis=(1,2)).tolist(),agreement=agree.tolist(),
       positive={k:(x>0).sum(1).tolist()for k,x in bits.items()},
       ties={k:(x[:,1]==x[:,0]).sum(1).tolist()for k,x in scores.items()})
    return bits,meta
def check_single(x,tape,score):
    # Independent scalar computation on an arbitrary assortment of new inputs and all fits.
    n=x.shape[2]
    for a in range(len(x)):
        def prob(row):
            w=list(map(math.exp,row));den=math.fsum(w)
            return [z/den for z in w]
        def num(q):
            den=math.fsum(q);return math.fsum(x/den*math.log(x/den)for x in q)
        def prior(arr):
            return [math.fsum(z)/len(arr)for z in zip(*map(prob,arr),strict=True)]
        each=[]
        for b in range(2):
            each.append(dict(cc=prior(tape[a,b,:3]),marginal=prior(x[a,b]),practice=prior(tape[a,b,3:])))
        for i in sorted({0,1,n//4,n//2,n-2,n-1}):
            checks=[]
            for b in range(2):
                y=x[a,b,i];p=prob(y);z=sorted(p)
                q=dict(entropy=num(p),maximum=z[-1],gap=z[-1]-z[-2],raw=max(y))
                for k,r in each[b].items():q[k]=num([u/v for u,v in zip(p,r,strict=True)])
                checks.append(q)
            for k in RULES:
                delta=checks[1][k]-checks[0][k]
                if abs(delta)>1e-11:assert score[k][a,i]==(1 if delta>0 else -1)
def memory(m,h,ids):
    _,digest=old.access(m,h)
    src=load(old.dest(m,h)/'checked.json')
    log,z,manifest=raw.get(m,h,src['job'])
    assert manifest==src['sealed']
    return np.asarray(log,dtype=np.float64)[list(ids)].reshape(len(ids),2,103,50),digest
def get(m,h,part,j):
    root=home(m,h,part,j);p=root/'sealed.json'
    z=load(p)
    assert z['job']==j and (m,h,part)==(z['model'],z['block'],z['part'])and z['code']==sha(root/'source.tar.gz')
    assert z['sig']==stamp(m)and z['env']==sha(root/'environment.json')
    e=load(root/'environment.json')
    assert e['model']==load(ROOT/'env'/(m+'.json'))and e['rank']==8 and e['target']=='full'and e['seed']==stream.SEEDS[h[1]]
    assert z['raw']==sha(root/'score.npy')
    x=np.load(root/'score.npy',allow_pickle=False)
    assert x.dtype==np.float32 and x.shape==(len(block(m,h,part)),2,1169,50)
    return x,z,sha(p)
def access(m,h,part):
    d=dest(m,h,part);f=d/'checked.json';z=load(f);ids=block(m,h,part)
    x,receipt,digest=get(m,h,part,z['job'])
    assert z['check']!=z['job']and digest==z['sealed']and z['choices']==sha(d/'choices.json')
    aux,prior=memory(m,h,ids);bits,summary=pick(x,aux)
    assert prior==z['prior']and receipt['statistics']==summary
    choices=load(d/'choices.json')
    assert choices=={k:v.tolist()for k,v in bits.items()}and hx(choices)==receipt['estimate']
    return bits,sha(f)
def run(mode,*args):
    start=time.monotonic();job=os.environ['SLURM_JOB_ID']
    if mode=='score':j=job
    else:assert mode=='verify';j,*args=args
    m,h,part=args;ids=block(m,h,part);sig=stamp(m)
    tr=panel.FixedSize(t.tokenizer(m))
    seq,tails,meta,bins,keys,info=prompts.inputs(tr,m,h[0]);tr.check()
    assert info==load(prompts.loc(m))['info'][h[0]]
    models=load(source.loc(m))['models'][h]
    aux,prior=memory(m,h,ids)
    if mode=='score':
        import torch
        from schoollm import loadweights
        root=home(m,h,part,j);root.mkdir(parents=True,exist_ok=False)
        code=panel.snapshot(root,sig)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(m,root,stream.SEEDS[h[1]],.0001)
        buf=[]
        for idx in ids:
            v=stream.CELLS[idx];p=ROOT/models[v]['file']
            assert sha(p)==models[v]['adapter']
            loadweights(r,p);r.net.eval()
            with torch.inference_mode():
                if not buf:
                    layout=trie.program(tails,meta['edges'])
                    verify=trie.test(r,seq,tails,meta,layout)
                answer=torch.full((len(seq),len(tails)),float('nan'),device='cuda',dtype=torch.float32)
                for i,b in enumerate(bins):
                    answer[b]=trie.compute(r,[seq[k]for k in b],layout,i==0)
                    if i in (39,119):
                        torch.cuda.synchronize();print('tick',m,h,v,i,len(bins),round(time.monotonic()-start,2),flush=True)
                assert torch.isfinite(answer).all()and answer.max()<=1e-5
                buf.append(answer.cpu().numpy())
            print('read',m,h,part,v,round(time.monotonic()-start,2),flush=True)
        x=np.stack(buf).reshape(len(ids),2,len(keys),50)
        bits,stats=pick(x,aux)
        np.save(root/'score.npy',x,allow_pickle=False)
        assert np.array_equal(x,np.load(root/'score.npy',allow_pickle=False))
        assert sig==stamp(m)
        print('sealed',put(root/'sealed.json',dict(job=job,model=m,block=h,part=part,sig=sig,models=models,
             code=code,env=sha(root/'environment.json'),checks=verify,prior=prior,inputs=hx(info),
             peak=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-start,raw=sha(root/'score.npy'),
             statistics=stats,estimate=hx({k:v.tolist()for k,v in bits.items()}))),flush=True)
    else:
        x,receipt,digest=get(m,h,part,j)
        assert receipt['models']==models and receipt['inputs']==hx(info)and receipt['prior']==prior
        for nm,test in zip(('direct','reversed'),receipt['checks'],strict=True):
            assert nm==test['test']and test['checked']==200 and test['mean']<.1 and test['maximum']<.65
        for q in ids:
            v=stream.CELLS[q];assert models[v]==source.adapter(m,h,v)
        bits,stats=pick(x,aux);check_single(x,aux,bits)
        decisions={k:v.tolist()for k,v in bits.items()}
        assert receipt['statistics']==stats and receipt['estimate']==hx(decisions)
        d=dest(m,h,part);d.mkdir(parents=True,exist_ok=False)
        saved=put(d/'checked.json',dict(job=j,check=job,prior=prior,sealed=digest,choices=put(d/'choices.json',decisions),
                  elapsed=time.monotonic()-start))
        assert access(m,h,part)[1]==saved
        print('verified',m,h,part,saved,flush=True)
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
