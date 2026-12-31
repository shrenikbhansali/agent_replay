"""Greedy HotpotQA banks. Cache token IDs, then authenticate and decode on CPU."""
import json,os,sys,time
from pathlib import Path
import numpy as np
from rank2 import hotpot_inputs as inp
from rank2.hotpot_inputs import m,ROOT,sha,MAX_NEW,atomic,hobj


def report(tag):
    return m.PUBLIC/f"hotpot_generation_{tag}.json"


def setup(tag):
    x,meta,z=inp.load(tag)
    batches,checks=inp.plans(tag,x["offset"])
    plan=dict(code=sha(Path(__file__)),input=sha(inp.path(tag)),meta=meta,tag=tag,spec=z["spec"])
    return x,meta,plan,batches,checks,inp.HOME/tag/"results"


def valid(ids,output,meta):
    assert output.dtype==np.int32 and output.shape==(len(ids),MAX_NEW)
    assert np.all((output>=-1)&(output<meta["vocab"]))
    eos=np.isin(output,meta["eos"])
    end=np.minimum(np.where(eos.any(1),np.argmax(eos,axis=1)+1,MAX_NEW),MAX_NEW)
    assert np.array_equal(output<0,np.arange(MAX_NEW)[None,:]>=end[:,None])
    return end


def load(path,ids,key,meta):
    assert path.is_file() and not path.is_symlink()
    with np.load(path,allow_pickle=False) as u:
        assert u["key"].item()==key and u["digest"].item()==inp.lm.sig(u["output"])
        assert np.array_equal(u["ids"],ids)
        out=u["output"]
        job,seconds=str(u["job"].item()),float(u["seconds"])
    valid(ids,out,meta)
    assert job.isdigit() and np.isfinite(seconds) and seconds>=0
    return out,job,seconds


def commit(path,ids,out,key,meta,seconds):
    valid(ids,out,meta)
    draft=path.with_suffix("."+os.environ["SLURM_JOB_ID"]+".npz.tmp")
    with draft.open("xb") as dest:
        np.savez(dest,key=key,ids=ids,output=out,digest=inp.lm.sig(out),
                 job=os.environ["SLURM_JOB_ID"],seconds=seconds)
    os.link(draft,path)
    draft.unlink()


def trim(arr,meta):
    assert arr.ndim==2 and 0<arr.shape[1]<=MAX_NEW
    out=np.full((len(arr),MAX_NEW),-1,dtype="<i4")
    for i,row in enumerate(arr.tolist()):
        for j,v in enumerate(row):
            out[i,j]=v
            if v in meta["eos"]:
                assert all(k==meta["pad"] for k in row[j+1:])
                break
    valid(np.arange(len(out)),out,meta)
    return out


def pad(x,ids,meta):
    chunks=[x["tokens"][x["offset"][i]:x["offset"][i+1]] for i in ids]
    width=max(map(len,chunks))
    buf=np.full((len(ids),width),meta["pad"],dtype=np.int64)
    mask=np.zeros_like(buf)
    for j,s in enumerate(chunks):
        buf[j,-len(s):]=s
        mask[j,-len(s):]=1
    assert width+MAX_NEW<=meta["limit"]
    return buf,mask


def generate(model,config,meta,x,ids):
    import torch
    data,mask=pad(x,ids,meta)
    t=torch.as_tensor(data,device="cuda")
    a=torch.as_tensor(mask,device="cuda")
    seq=model.generate(input_ids=t,attention_mask=a,generation_config=config,use_model_defaults=False)
    assert torch.equal(t,seq[:,:t.shape[1]])
    return trim(seq[:,t.shape[1]:].cpu().numpy(),meta)


def fetch_model(tag,meta):
    import torch,transformers,tokenizers
    assert meta["versions"]==[transformers.__version__,tokenizers.__version__]
    torch.manual_seed(inp.SEED)
    assert torch.cuda.is_available()
    model=transformers.AutoModelForCausalLM.from_pretrained(
        m.home(tag),local_files_only=True,trust_remote_code=False,use_safetensors=True,
        dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa").eval()
    assert model.config.model_type==meta["architecture"] and next(model.parameters()).is_cuda
    assert model.config.vocab_size==meta["vocab"]
    cfg=transformers.GenerationConfig(max_new_tokens=MAX_NEW,eos_token_id=meta["eos"],pad_token_id=meta["pad"],
                                      bos_token_id=model.config.bos_token_id,use_cache=True,
                                      num_beams=1,do_sample=False,repetition_penalty=1.)
    print("loaded",tag,torch.cuda.get_device_name(),torch.__version__,transformers.__version__,flush=True)
    return model,cfg


def marker(folder,plan):
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/"plan.json"
    if not dest.exists():
        draft=folder/(os.environ["SLURM_JOB_ID"]+".tmp")
        draft.write_text(json.dumps(plan,indent=2)+"\n")
        try:
            os.link(draft,dest)
        except FileExistsError:
            pass
        draft.unlink()
    assert dest.is_file() and not dest.is_symlink() and json.loads(dest.read_bytes())==plan


def names(blocks,checks,first=0,last=None):
    if not first:
        yield "native.npz",[[i] for i in checks]
    for block in range(first,len(blocks) if last is None else last):
        yield f"part{block:04}.npz",blocks[block]


def run(tag,first=0,last=None):
    import torch
    x,meta,plan,blocks,native,folder=setup(tag)
    last=last if last is not None else len(blocks)
    assert 0<=first<last<=len(blocks)
    print("plan",tag,len(blocks),first,last,flush=True)
    marker(folder,plan)
    model,cfg=fetch_model(tag,meta)
    key=hobj(plan)
    with torch.inference_mode():
        for name,batches in names(blocks,native,first,last):
            path=folder/name
            ids=sum(batches,[])
            if not path.exists():
                tic=time.monotonic()
                data=np.vstack([generate(model,cfg,meta,x,b) for b in batches])
                commit(path,ids,data,key,meta,time.monotonic()-tic)
            result,job,dt=load(path,ids,key,meta)
            print("block",tag,name,last,len(blocks),len(ids),job,round(dt,2),flush=True)
    assert sha(inp.path(tag))==plan["input"]
    print("PASS generation",tag,first,last,len(blocks),flush=True)


def decode(tok,x):
    body=[row[row>=0].tolist() for row in x]
    return [s.strip() for s in tok.batch_decode(body,skip_special_tokens=True,clean_up_tokenization_spaces=False)]


def collect(tag):
    x,meta,plan,blocks,native,folder=setup(tag)
    tok,identity=m.template(tag)
    assert identity==meta
    assert json.loads((folder/"plan.json").read_bytes())==plan
    key=hobj(plan)
    out=np.full((plan["spec"]["prompts"],MAX_NEW),-2,dtype="<i4")
    files,jobs={},set()
    seconds=native_seconds=0.
    for name,chunks in names(blocks,native):
        ids=sum(chunks,[])
        results,job,dt=load(folder/name,ids,key,meta)
        files[name]=sha(folder/name)
        jobs.add(job)
        if name=="native.npz":
            assert ids==native and len(set(ids))==len(ids)
            checks=results
            native_seconds=dt
        else:
            assert np.all(out[ids]==-2)
            out[ids]=results
            seconds+=dt
    assert len(list(folder.glob("*.npz")))==len(files)==len(blocks)+1
    end=valid(range(len(out)),out,meta)
    answer=decode(tok,out)
    independent=decode(tok,checks)
    assert len(answer)==len(out)
    p=dict(n=len(native),first=int((out[native,0]==checks[:,0]).sum()),
           sequence=int((out[native]==checks).all(1).sum()),
           text=int(sum(answer[j]==w for j,w in zip(native,independent))))
    print("parity",tag,p,flush=True)
    assert p["first"]>=.85*p["n"] and p["text"]>=.60*p["n"]
    panels={}
    measures={}
    n=plan["spec"]["n"]
    for j,k in enumerate(inp.modes(tag)):
        sel=slice(j*n,(j+1)*n)
        v=out[sel]
        panel=panels[k]=answer[sel]
        measures[k]=dict(n=len(panel),blank=panel.count(""),reached_limit=int((~np.isin(v,meta["eos"]).any(1)).sum()),
                         generated=int(end[sel].sum()),multiline=sum("\n" in t for t in panel),
                         characters=sum(map(len,panel)),sig=hobj(panel))
    assert sorted(panels)==sorted(plan["spec"]["modes"])
    return panels,dict(plan=plan,files=files,jobs=sorted(jobs),seconds=seconds,native_seconds=native_seconds,
                       parity=p,measures=measures,result=inp.lm.sig(out))


def read(tag):
    z=json.loads(report(tag).read_bytes())
    assert z["plan"]["tag"]==tag and z["plan"]["input"]==sha(inp.path(tag))
    assert z["plan"]["code"]==sha(Path(__file__))
    f=inp.e.BASE/z["job"]/(tag+".json")
    assert not f.is_symlink() and sha(f)==z["bank"]
    panel=json.loads(f.read_bytes())
    for k,v in panel.items():
        assert len(v)==z["plan"]["spec"]["n"] and hobj(v)==z["measures"][k]["sig"]
    assert set(panel)==set(inp.modes(tag))
    return panel,z


def verify(*tags):
    job=os.environ["SLURM_JOB_ID"]
    d=inp.e.BASE/job
    for tag in tags:
        panel,res=collect(tag)
        f=d/(tag+".json")
        atomic(f,panel)
        atomic(d/report(tag).name,dict(job=job,bank=sha(f),**res))
        print("PASS full",tag,len(res["files"])-1,res["parity"],res["measures"],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="verify":
        verify(*sys.argv[2:])
    else:
        run(sys.argv[1],*map(int,sys.argv[2:]))
