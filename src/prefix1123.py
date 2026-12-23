"""Check numerical reproducibility before proceeding with dialogue transfers."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import sys,sqlite3
from pathlib import Path
import state1124 as h
from state1124 import single,cut,c,t,l,read,sha,put,S,br,q
HERE=Path(__file__).resolve()
def ctx(m,s,a):
    assert a=="Prefix" and s==S
    z,data,w,sig,texts,base,old=single.context(m,s,"Large")
    sig["files"].update(c.pins([h.HERE,HERE,cut.HERE,t.HERE]))
    return z,data,w,sig,texts,base,old
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"]
    z,data,w,sig,texts,base,old=ctx(m,s,a)
    out=c.folder(1123,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,w)
    rows,ref,tests,meta=single.prepare(q.r.CachedSize(r.tok),z,data,sig,texts,base)
    orig=[v.detach().clone() for v in r.params]
    r.net.train();r.opt=None
    comp={}
    for code in ["default","strict"]:
        torch.use_deterministic_algorithms(code=="strict")
        entries=[]
        for i in range(2):
            with torch.no_grad():
                for param,start in zip(r.params,orig,strict=True):param.copy_(start)
            opt=torch.optim.AdamW(r.params,lr=l.LR,weight_decay=.01,fused=True)
            assert cut.color.initial(r)==base["initial"]
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                trace=[h.step(r,opt,ref[j],j) for j in range(3)]
            val=dict(bill=cut.bill(ref[:3],trace),end=cut.identity(r,opt))
            print(code,i,val,flush=True);entries.append(val)
        comp[code]=entries
        print("same",code,entries[0]==entries[1],flush=True)
    put(out/"sealed.json",dict(job=job,sig=sig,digest=sha(out/"environment.json"),comp=comp),True)
def verify(job,m,s,a):
    z,data,w,sig,texts,base,old=ctx(m,s,a)
    out=c.folder(1123,m,s,a,job);v=read(out/"sealed.json")
    assert (v["job"],v["sig"],v["digest"])==(job,sig,sha(out/"environment.json"))
    rows,ref,tests,meta=single.prepare(q.r.CachedSize(c.get_tokenizer(m)),z,data,sig,texts,base)
    same={}
    for code,entries in v["comp"].items():
        for e in entries:
            l.checkbill(e["bill"],ref[:3])
            assert e["end"]["moments"]["n"]==3
        same[code]=entries[0]==entries[1]
    print(same,flush=True)
    assert same["strict"]
    c.certify(out,c.dest(1123,m,s,a),dict(same=same,reference={k:old["bill"][k][:3] for k in ["loss","grad"]},
              comparisons=v["comp"]),job)
if __name__=="__main__":{"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
