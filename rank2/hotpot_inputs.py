"""Lock all generation prompts, batch order, token buffers, seeds and parity slots."""
import json,os,sys
from pathlib import Path
import numpy as np
from rank2 import hotpot_models as m,hotpot_enroll as e
from rank2.hotpot_models import ROOT,sha,lm,atomic
from rank2.infer import hobj

PLAN=ROOT/"prereg/rank2_hotpot_generation.md"
HOME=m.DEST/"generation"
SEED=2026123241
CAP=8192
MAX_NEW=32
NATIVE=24
BLOCK=12


def path(tag):
    return m.PUBLIC/f"hotpot_input_{tag}.json"


def modes(tag):
    assert tag in m.MODELS
    return "qr" if tag in m.GEN else "qre"


def limits(tag):
    if tag=="o332":
        return 48,16384
    if tag in ("ms24","q314","olmo13","phi14"):
        return 64,20480
    return 96,24576


def plans(tag,offset):
    count,budget=limits(tag)
    n=np.diff(offset)
    order=np.argsort(-n,kind="stable")
    assert min(n)>=5 and max(n)<=CAP-MAX_NEW
    batches=[]
    start=0
    while start<len(n):
        take=min(count,budget//(int(n[order[start]])+MAX_NEW))
        assert take>0
        batches.append(order[start:start+take].tolist())
        start+=take
    assert sorted(j for b in batches for j in b)==list(range(len(n)))
    blocks=[batches[j:j+BLOCK] for j in range(0,len(batches),BLOCK)]
    native=np.random.default_rng(SEED+m.TASKS.index(tag)).choice(len(n),NATIVE,replace=False).tolist()
    return blocks,native


def source():
    assert e.text.INSTRUCTION in PLAN.read_text()
    return e.read()


def pins(tag):
    files=[Path(__file__),Path(m.__file__),Path(e.__file__),Path(e.h.__file__),
           Path(e.text.__file__),Path(lm.__file__),e.MANIFEST,m.path(tag),PLAN]
    return {str(p.resolve().relative_to(ROOT)):sha(p) for p in files}


def prompts(tag,bank):
    for k in modes(tag):
        for i,q in enumerate(bank["questions"]):
            yield e.h.prompt(q,bank[k][i] if k!="q" else None)


def encode(tag,tok,strings,cap):
    timeline=[]
    lengths=[]
    options=m.settings(tag)
    for start in range(0,len(strings),128):
        msg=[[dict(role="user",content=s)] for s in strings[start:start+128]]
        docs=tok.apply_chat_template(msg,add_generation_prompt=True,tokenize=False,**options)
        plain=tok(docs,add_special_tokens=False,return_attention_mask=False,
                  padding=False,truncation=False)["input_ids"]
        assert tok.apply_chat_template(msg[0],add_generation_prompt=True,tokenize=True,**options)==plain[0]
        for u in plain:
            lengths.append(len(u))
            if len(u)>cap:
                u=u[:256]+u[-(cap-256):]
            timeline.append(np.asarray(u,dtype="<i4"))
    return dict(tokens=np.concatenate(timeline),raw=np.asarray(lengths,dtype="<i4"),
                offset=np.cumsum([0]+[len(x) for x in timeline],dtype="<i8"))


def describe(tag,x,meta,n):
    a,b=x["tokens"],x["offset"]
    assert b[0]==0 and b[-1]==len(a) and int(a.min())>=0 and int(a.max())<meta["vocab"]
    assert x["raw"].shape==(n*len(modes(tag)),)
    cap=min(CAP,meta["limit"])-MAX_NEW
    numbers={}
    for k,s,r in zip(modes(tag),np.diff(b).reshape(-1,n),x["raw"].reshape(-1,n)):
        assert np.array_equal(np.minimum(r,cap),s)
        numbers[k]=dict(rows=n,tokens=int(s.sum()),max=int(r.max()),clipped=int((r>cap).sum()))
    blocks,native=plans(tag,b)
    return dict(tag=tag,sig={k:lm.sig(v) for k,v in x.items()},n=n,modes=modes(tag),
                prompts=n*len(modes(tag)),numbers=numbers,batches=sum(len(u) for u in blocks),
                blocks=len(blocks),schedule=hobj(blocks),native=hobj(native),seed=SEED,cap=cap,
                new=MAX_NEW,limits=list(limits(tag)),block=BLOCK)


def load(tag,manifest=None):
    rec=json.loads((manifest or path(tag)).read_bytes())
    assert rec["pins"]==pins(tag) and __debug__
    folder=HOME/tag
    f=folder/"inputs.npz"
    assert not f.is_symlink() and sha(f)==rec["sha"]
    with np.load(f,allow_pickle=False) as src:
        x=dict(src)
    meta=m.verify(tag)["meta"]
    n=json.loads(e.MANIFEST.read_bytes())["eligible"]
    assert describe(tag,x,meta,n)==rec["spec"]
    return x,meta,rec


def main(*tags):
    os.environ["RAYON_NUM_THREADS"]=os.environ.get("SLURM_CPUS_PER_TASK","2")
    prior,u=source()
    job=os.environ["SLURM_JOB_ID"]
    for tag in tags:
        pp=pins(tag)
        folder=HOME/tag
        folder.mkdir(exist_ok=True,parents=True)
        f=folder/"inputs.npz"
        tok,meta=m.template(tag)
        assert meta==m.verify(tag)["meta"]
        strings=list(prompts(tag,u))
        x=encode(tag,tok,strings,min(CAP,meta["limit"])-MAX_NEW)
        spec=describe(tag,x,meta,prior["eligible"])
        if f.exists():
            with np.load(f,allow_pickle=False) as src:
                assert all(np.array_equal(src[k],v) for k,v in x.items())
        else:
            part=f.with_suffix(".part.npz")
            np.savez(part,**x)
            part.replace(f)
        assert pp==pins(tag)
        dest=e.BASE/job/path(tag).name
        atomic(dest,dict(pins=pp,spec=spec,job=job,sha=sha(f)))
        load(tag,dest)
        print("PASS",tag,spec["blocks"],spec["numbers"],flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
