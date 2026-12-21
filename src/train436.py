"""One update from paid visits during successful native attempts. No access to private games."""
from observe436 import ROOT,HERE,PUB,BOOT,VOC,ghash,sha,read,write,prior,bootstrap,exposures,summary,scripts,NS,np
import os,sys,json
def inputs(s):
    return scripts()+[PUB,BOOT,VOC]+[ROOT/'src'/p for p in ('lmcore.py','skill_prior.py','skill_learn.py','train436.py')]
def config(s):
    assert s in ('1','7')
    return NS(size=s,agent='olmo'+s,batch=16,steps=48,lr=3.e-5,seed=4361)
def label(s):return f'native436_{s}'
def corpus(s):
    from skill_learn import select_text,vocab,inputs as phrases
    q,log=bootstrap();b=exposures(q,log)
    a=config(s);txt=phrases(vocab)
    chosen=select_text(b.pairs,txt,a.seed,a.batch,a.steps)
    return a,b,txt,chosen
def run(s):
    import torch
    from lmcore import make_run,now
    from skill_learn import learn,verify_zero,grid,get_reader
    t=now();torch.set_num_threads(3)
    a,b,txt,chosen=corpus(s)
    out=make_run(label(s),a,inputs(s))
    print('practice',summary(b),flush=True)
    r=get_reader(a.agent,a.seed,out,a.lr)
    zero,gap=verify_zero(r,txt,a.agent)
    np.save(out/'zero.npy',zero)
    tr=learn(r,chosen,a.batch)
    assert r.counts['steps']==a.steps
    sig=write(out/'loss.json',tr)
    data=grid(r,txt)
    np.save(out/'grid.npy',data)
    size=r.save(out/'adapter')
    z=dict(approved=summary(b),steps=len(tr),counts=r.counts,labels=ghash(json.dumps(chosen)),loss=sig,
        job=os.environ['SLURM_JOB_ID'],start=sha(out/'zero.npy'),gap=gap,grid=sha(out/'grid.npy'),
        weights=sha(out/'adapter'/'adapter_model.safetensors'),bytes=size,elapsed=round(now()-t,2),
        peak=round(torch.cuda.max_memory_allocated()/2**20,1))
    print('done',s,z,write(out/'complete.json',z),flush=True)
if __name__=='__main__':run(sys.argv[1])

