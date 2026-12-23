"""Measure how granting credit to the draft changes preference for every named operation."""
import os,sys,time,sqlite3,itertools,math
from pathlib import Path
import numpy as np
import credit1045 as treatment
import loss1033 as measure
from credit1045 import d,q,br,c,l,ap,ROOT,hx,read,put,sha,CAP,parse,dump,evaluation,testdocs,analyze,assets
DOC=ROOT/"notes/1048_pre.md"
NARCH=1024;NTEST=1744
def context(m,s,a):
    docs,origin,parent,sig=treatment.context(m,s,a)
    dest=c.dest(1045,m,s,a)
    cert=read(dest/"checked.json");folder=c.folder(1045,m,s,a,cert["gpu"])
    z=read(folder/"sealed.json")
    assert z["job"]==cert["gpu"] and z["sig"]==sig and z["hashes"]==assets(folder,True)
    assert cert["sealed"]==sha(folder/"sealed.json") and cert["summary"]==sha(dest/"summary.json")
    adapter=folder/"adapter.safetensors"
    extra=[dest/"checked.json",dest/"summary.json",folder/"sealed.json",adapter,folder/"generations.json"]
    return docs,folder,adapter,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins(
                        [*extra,DOC,Path(__file__),Path(measure.__file__)])})
def enumerate_names(tk,first,ps,meth):
    # Verify that appending any candidate to each serialized chat yields the same prefix.
    routes={}
    for name in meth:
        suffix=None
        for start in range(0,len(ps),512):
            full=tk([t+name for t in ps[start:start+512]],add_special_tokens=False).input_ids
            for base,ids in zip(first[start:start+512],full,strict=True):
                assert ids[:len(base)]==base
                tail=ids[len(base):]
                if suffix is None:suffix=tail
                assert tail==suffix
        assert len(suffix)>0 and c.decoded(tk,suffix)==name and not set(suffix)&set(tk.all_special_ids)
        routes[name]=suffix
    assert len(meth)==len(routes)==9
    for k,z in itertools.permutations(meth,2):
        assert not k.startswith(z) and routes[k][:len(routes[z])]!=routes[z]
    return routes

def prepare(tk,docs,folder,m,s,a):
    archive=docs["Practice"]
    ev=testdocs(docs)
    xs=archive+ev;assert len(xs)==len(set(x["dialogue"] for x in xs))==NARCH+NTEST
    meta=read(c.dest(1045,m,s,a)/"summary.json")
    ids,prefixes,labels=evaluation(tk,ev)
    assert all(meta["details"][k]==v for k,v in labels.items())
    prompts=[l.chat(tk,d.prompt(x)) for x in xs]
    inputs=tk(prompts,add_special_tokens=False).input_ids
    assert inputs[NARCH:]==ids[:NTEST] and hx(inputs[:NARCH])==read(treatment.o.verified(m,s)[1]/"sealed.json")["inputs"]
    meth=sorted(d.t.ontology())
    routes=enumerate_names(tk,inputs,prompts,meth)
    assert prefixes==[routes[x["action"]] for x in ev]
    assert all(x["prior"] in meth for x in xs)
    assert max(map(len,inputs))+max(map(len,routes.values()))<=4096
    # Verify that archived continuations correspond to the original labels and score convention.
    raw=read(folder/"generations.json")
    scores,totals=analyze(tk,ev,raw,prefixes)
    assert scores==meta["scores"] and totals==meta["totals"]
    choices=[];malformed=0
    for x,y,pr,given in zip(ev,raw[:NTEST],prefixes,raw[NTEST:],strict=True):
        matched=[i for i,name in enumerate(meth) if y[:len(routes[name])]==routes[name]]
        assert len(matched)<=1
        choices.append(matched[0] if matched else -1)
        status=l.answer(tk,pr+given,cap=CAP+len(pr))
        u,obj=parse(status)
        if u!=x["action"]:malformed+=1
    flat=[[(x["key"],seq,routes[k],1.) for k in meth] for seq,x in zip(inputs,xs,strict=True)]
    steps=[sum(flat[i:i+32],[]) for i in range(0,len(flat),32)]
    return steps,dict(**labels,inputs=hx(inputs),practice=hx([x["key"] for x in archive]),routes_ids=routes,
               methods=meth,archive=NARCH,n_test=NTEST,order=hx([(x["key"],x["prior"]) for x in xs]),
               bill=l.summarize(steps),free=choices,unparsed_or_extended=malformed)
def score(rows,details,raw):
    n=len(details["methods"])
    matrix=[];agrees=[];mass=[]
    for batch,preds in zip(rows,raw,strict=True):
        assert len(batch)==len(preds) and len(batch)%n==0
        for offset in range(0,len(batch),n):
            values=[];matches=[]
            for j,k in enumerate(details["methods"]):
                _,prompt,target,weight=batch[offset+j]
                assert weight==1. and prompt==batch[offset][1] and target==details["routes_ids"][k]
                assert len(target)==len(preds[offset+j])
                a,b,c0,top=np.asarray(preds[offset+j],float).T
                assert np.isfinite(preds[offset+j]).all() and np.all(a>=0) and np.allclose(a,c0-b,atol=5e-5,rtol=1e-5)
                assert np.all(top>=0) and np.all(top==top.astype(int))
                values.append(-math.fsum(a.tolist()))
                matches.append(int(np.all(top==target)))
            matrix.append(values)
            prob=math.fsum(math.exp(x) for x in values)
            mass.append(prob)
            agrees.append(matches.index(1) if sum(matches)==1 else (-1 if sum(matches)==0 else -2))
    assert np.asarray(matrix).shape==(NARCH+NTEST,n) and n==9
    return dict(scores=matrix,greedy_prefix=agrees,mass=mass)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    docs,src,w,sig=context(m,s,a)
    assert not c.dest(1048,m,s,a).exists()
    folder=c.folder(1048,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,meta=prepare(q.r.CachedSize(engine.tok),docs,src,m,s,a)
    print("scores",m,a,meta["bill"],round(time.monotonic()-t0,1),flush=True)
    raw=[];padded=0
    for i in range(0,len(rows),16):
        out,pad=measure.compute(engine,rows[i:i+16]);padded+=pad;raw.extend(out)
        print("batches",len(raw),round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=meta,padded=padded,hashes=assets(folder,False),
             seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    docs,src,w,sig=context(m,s,a)
    folder=c.folder(1048,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder,False)
    rows,meta=prepare(q.r.CachedSize(c.get_tokenizer(m)),docs,src,m,s,a)
    assert meta==z["details"]
    measured=score(rows,meta,read(folder/"generations.json"))
    result=dict(model=m,seed=s,arm=a,details=meta,seconds=z["seconds"],peak=z["peak"],padded=z["padded"],**measured)
    print(m,a,"free prefix agreement",np.mean(np.array(meta["free"])==measured["greedy_prefix"][NARCH:]),
                   "mean candidate mass",np.mean(measured["mass"]),flush=True)
    c.certify(folder,c.dest(1048,m,s,a),result,job)
def pre(m,s="101701",a="Route"):
    docs,src,w,sig=context(m,s,a)
    rows,meta=prepare(q.r.CachedSize(c.get_tokenizer(m)),docs,src,m,s,a)
    fake=[[[[1.,4.,5.,tok] for tok in y] for (k,x,y,c0) in step] for step in rows]
    check=score(rows,meta,fake)
    assert set(check["greedy_prefix"])=={-2}
    print(m,a,"passed",meta["bill"],meta["routes_ids"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

