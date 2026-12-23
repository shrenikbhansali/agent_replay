"""One ordinary dialogue API, one archive, two real examples per query. Score both retrieval orders."""
import os,sqlite3,sys,time
from pathlib import Path
from collections import Counter
import rehearse957 as r
from rehearse957 import p,l,q,br,c,ap,v,CAP,ROOT,read,put,hx,sha,parse,dump
DOC=ROOT/"notes/1104_pre.md"
HERE=Path(__file__).resolve()
MODELS=("o37","gr8","olmo7","olmo13","phi14","ms24","o332")
SEED="94301"
ARM="Collect"
def benchmark(m,s):
    assert m in MODELS and s==SEED
    r.register(m)
    b,sig=p.context(m,s)
    src=c.pins([HERE,DOC,Path(r.__file__),Path(v.__file__),Path(q.__file__),Path(q.r.__file__),ROOT/"src/wide956.py"])
    assert all(sig["files"].get(k,v0)==v0 for k,v0 in src.items())
    return b,{**sig["files"],**src}
def context(m,s,a):
    assert a==ARM
    b,files=benchmark(m,s)
    old,proof=p.verified(m,s)
    wt=old/"parent.safetensors"
    return b,wt,dict(model=m,seed=s,arm=a,files={**files,**c.pins([proof,old/"sealed.json",wt])})
def choose(b,x):
    a=b["archive"];assert len(a)==40
    assert all(e["dialogue"]!=x["dialogue"] for e in a)
    inp=b["words"][x["key"]]
    def rank(j):
        w=b["words"][a[j]["key"]]
        return (-len(inp&w)/max(1,len(inp|w)),a[j]["key"])
    ordered=sorted(range(40),key=rank);i=ordered[0]
    j=next(k for k in ordered if a[k]["action"]!=a[i]["action"])
    assert a[i]==p.retrieval(b,x,4)[0]
    return [i,j]
def inputtext(b,x,docs,menu=False):
    prefix=[p.HEAD]+([b["menus"][4]] if menu else [])
    record=v.block([b["archive"][i] for i in docs])
    return "\n\n".join(prefix+[record,"Dialogue:\n"+p.history(x)])
def plan(b,k):
    rows=b[k];a=b["archive"]
    idx=[choose(b,x) for x in rows]
    locations=[next((j for j,t in enumerate(u) if a[t]["action"]==x["action"]),-1)
               for x,u in zip(rows,idx,strict=True)]
    n=Counter(locations)
    assert (len(rows),n[0],n[1])=={"wave1":(733,424,157),"dev_eval":(730,462,128)}[k]
    return idx,locations
def encode(tk,b,k,menu=False):
    idx,hits=plan(b,k)
    texts=[inputtext(b,x,w,menu) for x,docs in zip(b[k],idx,strict=True) for w in (docs,docs[::-1])]
    ids=l.inputs(tk,texts)
    assert len(set(texts))==len(texts)==len(set(map(tuple,ids)))==len(b[k])*2
    assert max(map(len,ids))+CAP<=4096
    changed=[i for i in range(len(idx)) if Counter(ids[2*i])!=Counter(ids[2*i+1])]
    return ids,dict(inputs=hx(ids),prompts=hx(texts),docs=idx,hits=hits,changed=changed,
        longest=max(map(len,ids)),tokens=sum(map(len,ids)),menu=menu)
def grade(tk,b,info,raw):
    idx,hits=plan(b,"wave1")
    assert idx==info["docs"] and hits==info["hits"] and len(raw)==1466
    marks=[];meta=[];tokens=[];outcomes=[]
    for j,x in enumerate(b["wave1"]):
        bits=[];tt=[];ops=[]
        for seq in raw[j*2:j*2+2]:
            z=l.answer(tk,seq,cap=CAP)
            op,args=parse(z)
            correct=int(op==x["action"] and args is not None and dump(args)==dump(x["args"]))
            if correct:
                assert seq[-1]==tk.eos_token_id and not z["special"]
            bits.append(correct);tt.append(hx(seq) if correct else None);ops.append(op)
        same=int(sum(bits)==2 and tt[0]==tt[1])
        eligible=int(same and hits[j]>=0)
        marks.append(bits);tokens.append(tt)
        meta.append([same,eligible]);outcomes.append(ops)
    full=[sum(bits) for bits in marks]
    hit=[i for i,h in enumerate(hits) if h>=0]
    counts=dict(approved=sum(full),answered=sum(v>0 for v in full),both=full.count(2),none=full.count(0),
        same=sum(x[0] for x in meta),eligible=sum(x[1] for x in meta),single=full.count(1),
        ranking=sum(x[0] for x in marks),inverse=sum(x[1] for x in marks),
        covered=len(hit),lead=sum(marks[i][hits[i]] for i in hit),trail=sum(marks[i][1-hits[i]] for i in hit),
        different=sum(a!=b for a,b in outcomes),uncovered=sum(h<0 and n>0 for h,n in zip(hits,full)))
    assert counts["answered"]==counts["both"]+counts["single"]
    return dict(bits=marks,tokens=tokens,meta=meta,methods=outcomes,counts=counts)
def assets(d):return c.pins([d/"environment.json",d/"generations.json"])
def run(m,s,a):
    import torch
    tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    b,wt,sig=context(m,s,a)
    assert not c.dest(1104,m,s,a).exists()
    d=c.folder(1104,m,s,a,job);d.mkdir(exist_ok=False)
    eng=br.init(m,s,d,wt)
    ids,info=encode(q.r.CachedSize(eng.tok),b,"wave1")
    print("collect",m,info["longest"],info["tokens"],len(info["changed"]),flush=True)
    gens=l.generate(eng,ids,cap=CAP)
    put(d/"generations.json",gens)
    assert sig==context(m,s,a)[-1]
    put(d/"sealed.json",dict(job=job,sig=sig,info=info,hashes=assets(d),seconds=time.monotonic()-tic,
        peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    b,wt,sig=context(m,s,a)
    f=c.folder(1104,m,s,a,job);seal=read(f/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and assets(f)==seal["hashes"]
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,info=encode(tk,b,"wave1")
    assert info==seal["info"]
    raw=read(f/"generations.json")
    score=grade(tk,b,info,raw)
    print(score["counts"])
    c.certify(f,c.dest(1104,m,s,a),dict(model=m,seed=s,info=info,score=score,seconds=seal["seconds"],
            peak=seal["peak"],generated=sum(map(len,raw))),job)
def pre(m):
    b,wt,sig=context(m,SEED,ARM)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,info=encode(tk,b,"wave1")
    for flag in (False,True):
        ev,notes=encode(tk,b,"dev_eval",flag)
        print("test",m,flag,notes["longest"],len(notes["changed"]),notes["tokens"],flush=True)
    print("passed",m,info["longest"],info["tokens"],info["changed"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
