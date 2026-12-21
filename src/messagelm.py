"""358. Train the ordinary LoRA comparison model from the discrete message."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OPENBLAS_CORETYPE']='HASWELL'
from resample_branch import sources as earlier
from live_data import ROOT,OUT,boards,AREACODES,sha,write,read,locate,unpack
from graph_public import text,load
from graph_engine import planner
from types import SimpleNamespace as NS
import sys,numpy as np,hashlib,random,itertools
SETS={'a':['B_common','P_common','B_w'],'b':['request','uniform','B_r']}
def name(x):return f'lesson358_{x.source}_{x.area}_{x.size}_{x.seed}_{x.tag}'
def args(source,area,size,seed,tag):
    return NS(source=source,area=area,size=size,seed=int(seed),tag=tag,pairs=16)
def scripts(x):return earlier()+[ROOT/'src'/q for q in ('messagelm.py','device_eval.py','graph_train.py','skill_prior.py','lmcore.py')]+[
    ROOT/'notes'/'358_transfer_pre.md',ROOT/'env'/f'olmo{x.size}.json']
def expand(area,hits):
    tasks=boards(area,'stream')
    pairs=[]
    for u in tasks:
        if u not in hits:continue
        ns,es=hits[u]
        for kind,z in [('node',tuple((j,j)for j in ns)),('typed_tree',tuple(map(tuple,es)))]:
            for pos,neg in planner(tasks[u],kind,ns).exchanges(z):
                pairs.append([u,list(pos),list(neg)])
    return pairs
def build(x):
    [doc]=(ROOT/'runs').glob(f'lists357_{x.source}_{x.area}_*/payload/lists.npz')
    p=doc.parent/'approved.json'
    pairs=expand(AREACODES[x.area],read(p))
    order=np.random.default_rng(x.seed).permutation(1536)
    out={}
    with np.load(doc,allow_pickle=False)as data:
        for k in SETS[x.tag]:
            ids=data['1536_'+k]
            assert ids.min()>=0 and ids.max()<len(pairs)and len(ids)==1536
            row=[pairs[i]for i in ids[order]]
            out[k]=[dict(kind='pair',pairs=row[i:i+x.pairs],params=[[0.,0.,.5]]*x.pairs)for i in range(0,len(row),x.pairs)]
    return dict(data=out,archive=sha(p),lists=sha(doc),n=len(pairs))
def run(x):
    import torch
    from lmcore import make_run,meta,now
    from skill_prior import get_reader
    from teach_loop import train
    from device_eval import fast
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    t0=now();d=make_run(name(x),x,scripts(x))
    plan=build(x)
    key=write(d/'teaching.json',plan)
    area=AREACODES[x.area];db=load(area)
    dev=boards(area,'dev')
    requests=[text(area,db['dev',u],*ij)for u,ij in locate(dev,dev)]
    r=get_reader('olmo'+x.size,x.seed,d,3.e-5)
    r.check_suffix(requests[:3])
    gap=r.verify(r.encode(requests[:3]));costs={}
    for k in SETS[x.tag]:
        print('start',k,round(now()-t0,1),flush=True)
        r.reset();start=now()
        hist=train(x,r,db,dict(batches=plan['data'][k]))
        np.save(d/(k+'_log.npy'),hist)
        r.save(d/k)
        trainwall=now()-start
        scores=fast(r,requests,64)
        p=d/(k+'_dev.npy');np.save(p,scores)
        assert np.isfinite(scores).all() and r.counts['steps']==96
        costs[k]=dict(scores=sha(p),weights=sha(d/k/'adapter_model.safetensors'),trace=sha(d/(k+'_log.npy')),
                counts=dict(r.counts),wall=now()-start,train=trainwall,peak=torch.cuda.max_memory_allocated()/2**20)
        print('trained',k,costs[k]['counts'],round(now()-t0,1),flush=True)
    meta(d/'complete.json',dict(name=name(x),gap=gap,plan=key,costs=costs,elapsed=now()-t0))
    print('complete',name(x),round(now()-t0,1))
if __name__=='__main__':run(args(*sys.argv[1:]))
