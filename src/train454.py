"""One adapter per public release, retaining all earlier accepted observations."""
from house454 import *
def train(s,k):
    import torch
    from lmcore import make_run,now
    from skill_learn import inputs,learn,verify_zero,grid,get_reader
    t=now();torch.set_num_threads(3)
    a=config(s,k);q,b=data(k)
    txt,chosen,ids=examples(a,b)
    assert txt==inputs(vocab)
    out=make_run(name(s,k),a,files(k))
    print('practice',s,k,summary(b),flush=True)
    r=get_reader(a.agent,a.seed,out,a.lr)
    zero,gap=verify_zero(r,txt,a.agent)
    np.save(out/'zero.npy',zero)
    tr=learn(r,chosen,a.batch)
    assert r.counts['steps']==a.steps==len(tr)
    fresh=grid(r,txt)
    np.save(out/'grid.npy',fresh)
    size=r.save(out/'adapter')
    z=dict(approved=summary(b),steps=len(tr),counts=r.counts,labels=ghash(json.dumps(chosen)),
        pairs=write(out/'examples.json',ids),loss=write(out/'loss.json',tr),release=sha(release(k)),
        job=os.environ['SLURM_JOB_ID'],start=sha(out/'zero.npy'),gap=gap,grid=sha(out/'grid.npy'),
        weights=sha(out/'adapter'/'adapter_model.safetensors'),bytes=size,elapsed=round(now()-t,2),
        peak=round(torch.cuda.max_memory_allocated()/2**20,1))
    print('done',s,k,z,write(out/'complete.json',z),flush=True)
if __name__=='__main__':
    os.umask(0o077);train(sys.argv[1],int(sys.argv[2]))
