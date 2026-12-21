"""Constrained evaluation on all 50 API names for each of 3,200 original prompts."""
import sqlite3,os,sys,collections,itertools,math,time
import numpy as np
import input913 as src
from input913 import ROOT,Path,sha,hx,put,load,trie,panel,t,ARMS,STUDIES
OUT=ROOT/'results/program/914'
def subsets(m):
    assert m in ('olmo7','olmo1')
    return {'1':ARMS[:2],'2':ARMS[2:4],'3':ARMS[4:]}if m=='olmo7'else{'0':ARMS}
def stamp(m,s):
    f=src.loc(m,s);r=load(f)
    sig=src.pins(m,s);assert sig==r['sig']
    sig['files'][str(f.relative_to(ROOT))]=sha(f)
    sig['files'][str(Path(__file__).resolve().relative_to(ROOT))]=sha(Path(__file__))
    return sig
def home(m,s,h,j):return ROOT/'runs'/('_'.join(['name914',m,s,h,j]))
def dest(m,s,h):return OUT/m/s/h
def inspect(raw,arms):
    assert raw.shape==(len(arms),3200,50)and np.isfinite(raw).all()and raw.max()<1e-5
    mass=np.exp(raw.astype(np.float64)).sum(-1)
    assert np.all(mass<=1.0001)and np.all(mass>0)
    d={}
    for a,row in zip(arms,mass,strict=True):
        d[a]=dict(min=float(row.min()),mean=float(row.mean()),max=float(row.max()),excess=int((row>1).sum()))
    return d
def read(m,s,h):
    import torch
    from schoollm import loadweights
    timer=time.monotonic();j=os.environ['SLURM_JOB_ID']
    sig=stamp(m,s);u=STUDIES[s];arms=subsets(m)[h]
    d=home(m,s,h,j);d.mkdir(parents=True,exist_ok=False)
    code=panel.snapshot(d,sig)
    torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
    a=u.config(m,'0',arms[0]);r=t.actor(m,d,a.seed,a.lr)
    tr=panel.FixedSize(r.tok);seq,tails,groups,meta=src.inputs(tr,m,s);tr.check()
    cert=load(src.loc(m,s));assert cert['meta']==meta
    states={k:cert['models'][k]for k in arms}
    raw=[];checks={}
    for v in arms:
        obj=states[v];p=ROOT/obj['file'];assert obj['seed']==a.seed and sha(p)==obj['adapter']
        loadweights(r,p);r.net.eval()
        with torch.inference_mode():
            layout=trie.program(tails,meta['edges'])
            checks[v]=trie.test(r,seq,tails,meta,layout)
            scores=torch.full((len(seq),50),float('nan'),device='cuda',dtype=torch.float32)
            for i,b in enumerate(groups):
                scores[b]=trie.compute(r,[seq[k]for k in b],layout,not i)
                if i and i%200==0:print('step',v,i,len(groups),round(time.monotonic()-timer,2),flush=True)
            z=scores.cpu().numpy();raw.append(z)
            print('read',m,s,h,v,inspect(z[None],[v]),round(time.monotonic()-timer,2),flush=True)
    x=np.stack(raw);stats=inspect(x,arms)
    np.save(d/'logp.npy',x,allow_pickle=False)
    assert sig==stamp(m,s)
    print('sealed',put(d/'sealed.json',dict(model=m,s=s,h=h,job=j,sig=sig,code=code,
          env=sha(d/'environment.json'),metadata=hx(meta),refs=states,checks=checks,stats=stats,
          raw=sha(d/'logp.npy'),elapsed=time.monotonic()-timer,peak=torch.cuda.max_memory_allocated())),flush=True)
def get(m,s,h,j):
    d=home(m,s,h,j);f=d/'sealed.json';z=load(f)
    assert (z['model'],z['s'],z['h'],z['job'])==(m,s,h,j)and stamp(m,s)==z['sig']
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')and z['raw']==sha(d/'logp.npy')
    env=load(d/'environment.json')
    arms=subsets(m)[h]
    assert env['model']==load(ROOT/'env'/(m+'.json'))and env['rank']==8 and env['target']=='full'
    assert set(z['checks'])==set(z['refs'])==set(arms)and all(obj['seed']==env['seed']for obj in z['refs'].values())
    raw=np.load(d/'logp.npy',allow_pickle=False)
    assert inspect(raw,arms)==z['stats']
    return raw,z,sha(f)
def verify(m,s,h,j):
    raw,z,key=get(m,s,h,j)
    tr=panel.FixedSize(t.tokenizer(m));seq,tails,bins,meta=src.inputs(tr,m,s);tr.check()
    cert=load(src.loc(m,s))
    assert cert['meta']==meta and z['metadata']==hx(meta)
    arms=subsets(m)[h]
    for v,x in zip(arms,raw,strict=True):
        assert src.adapter(m,s,v)==cert['models'][v]==z['refs'][v]
        for c,r in zip(('direct','reversed'),z['checks'][v],strict=True):
            assert r['test']==c and r['checked']==200 and r['mean']<.1 and r['maximum']<.65
        independent=[math.fsum(math.exp(float(p))for p in row)for row in x]
        assert min(independent)>0 and max(independent)<=1.0001
        assert abs(math.fsum(independent)/len(x)-z['stats'][v]['mean'])<1e-10
        assert np.array_equal(x.reshape(800,4,50).argmax(2),np.array([max(range(50),key=row.__getitem__)for row in x]).reshape(800,4))
    d=dest(m,s,h);d.mkdir(parents=True,exist_ok=False)
    print('verified',put(d/'checked.json',dict(job=j,verified=os.environ['SLURM_JOB_ID'],sealed=key,raw=z['raw'])))
def access(m,s):
    # Only complete 7-fit panels enter analysis.
    files=[dest(m,s,h)/'checked.json'for h in subsets(m)]
    assert all(f.is_file()for f in files)
    keys={};data=[];arms=[]
    for h,f in zip(subsets(m),files,strict=True):
        c=load(f);q,z,key=get(m,s,h,c['job'])
        assert z['raw']==c['raw']and key==c['sealed']and c['verified']!=c['job']
        keys[h]=sha(f);data.append(q);arms.extend(subsets(m)[h])
    assert tuple(arms)==tuple(ARMS)
    return np.concatenate(data).reshape(7,800,4,50).astype(np.float64),keys
if __name__=='__main__':
    os.umask(0o077)
    {'read':read,'verify':verify}[sys.argv[1]](*sys.argv[2:])
