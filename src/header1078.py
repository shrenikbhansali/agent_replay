"""Only a forced assistant stem. The agent supplies all fields, all values, and the final stop."""
from collections import defaultdict,Counter
import os,sys,sqlite3,time,tempfile
from pathlib import Path
import stock1072 as w
from stock1072 import q,c,d,e,l,br,old,put,read,hx,sha,ROOT,CAP
DOC=ROOT/"notes/1078_pre.md"
HERE=Path(__file__).resolve()
def context(m,s,a):
    assert s=="107801" and a=="Stem"
    fixture,sig=w.context(m,"107201","Cold")
    return fixture,dict(seed=s,model=m,arm=a,files={**sig["files"],**c.pins([HERE,DOC])})
def assets(f):return c.pins([f/"generations.json",f/"environment.json"])
def headers(tk):
    text={op:op+' {"' for op in d.OPERATIONS}
    heads={op:c.encode(tk,msg) for op,msg in text.items()}
    for op,prefix in heads.items():
        assert 1<=len(prefix)<=8 and c.decoded(tk,prefix).strip()==text[op] and not set(prefix)&set(tk.all_special_ids)
    return heads
def plan(tk,items,ids,heads):
    start=[];rows=[]
    for t,x in zip(items,ids,strict=True):
        v=heads[t[0]["op"]]
        start.append(v);rows.append(x+v)
    return start,rows
def encode(tk,fixture,names=w.PANELS):
    seq=w.sequences(fixture,names)
    ids,design=w.encode_direct(tk,seq)
    heads=headers(tk)
    info={}
    for name,items in seq.items():
        prefix,rows=plan(tk,items,ids[name],heads)
        info[name]=dict(prefixed=hx(rows),stem=hx(prefix),n=sum(map(len,prefix)))
    return seq,ids,design,heads,info
def generate(eng,items,ids,heads):
    prefix,rows=plan(None,items,ids,heads)
    lengths=defaultdict(list);result=[None]*len(items)
    for j,row in enumerate(prefix):lengths[len(row)].append(j)
    for n,idx in sorted(lengths.items()):
        raw=l.generate(eng,[rows[j] for j in idx],cap=CAP-n)
        for j,y in zip(idx,raw,strict=True):result[j]=prefix[j]+y
    assert all(1<len(v)<=CAP for v in result)
    return result
def evaluate(tk,fixture,info,raw):
    seq,ids,design,heads,header=info
    for name,items in seq.items():
        assert len(raw[name])==len(items)
        for t,y in zip(items,raw[name]):
            r=heads[t[0]["op"]]
            assert len(y)>len(r) and y[:len(r)]==r
    calls,budget=w.outputs(tk,seq,ids,raw)
    records=w.invoke(fixture,[w.action(t,a) for n,lines in calls.items() for t,a in zip(seq[n],lines,strict=True)])
    panels={n:dict(Direct=dict(**w.score(seq[n],lines,budget[n],fixture,records),outputs=hx(raw[n]))) for n,lines in calls.items()}
    return panels,records
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    fixture,sig=context(m,s,a);assert not c.dest(1078,m,s,a).exists()
    f=c.folder(1078,m,s,a,job);f.mkdir(exist_ok=False)
    eng=br.init(m,s,f,None)
    seq,ids,design,heads,info=encode(q.r.CachedSize(eng.tok),fixture)
    raw={};timing={}
    for name,items in seq.items():
        start=time.monotonic()
        raw[name]=generate(eng,items,ids[name],heads)
        timing[name]=time.monotonic()-start
        print(m,name,len(items),round(timing[name],2),sum(map(len,raw[name])),flush=True)
    put(f/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(f/"sealed.json",dict(job=job,sig=sig,hashes=assets(f),design=design,heads=heads,info=info,timing=timing,
           seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    fixture,sig=context(m,s,a)
    f=c.folder(1078,m,s,a,job);z=read(f/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==assets(f)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    info=encode(tk,fixture)
    assert info[2:]==(z["design"],z["heads"],z["info"])
    panels,records=evaluate(tk,fixture,info,read(f/"generations.json"))
    print(m,{k:sum(v["Direct"]["grades"]["approved"]) for k,v in panels.items()},flush=True)
    body={k:z[k] for k in ("design","heads","info","timing","seconds","peak")}
    w.register(f,1078,job,m,s,a,dict(**body,panels=panels),records)
def pre(m):
    fixture,sig=context(m,"107801","Stem")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    pack=encode(tk,fixture)
    seq,ids,design,heads,info=pack
    raw={}
    for name,items in seq.items():
        gold=[]
        for t in items:
            text=d.truth(*t)
            op=t[0]["op"];start=op+' {"'
            assert text.startswith(start)
            gold.append(text[len(start):])
        y=tk(gold,add_special_tokens=False).input_ids
        raw[name]=[heads[t[0]["op"]]+v+[tk.eos_token_id] for t,v in zip(items,y,strict=True)]
        assert max(map(len,raw[name]))<CAP
    panels,records=evaluate(tk,fixture,pack,raw)
    assert all(all(z["Direct"]["grades"]["approved"]) for z in panels.values())
    with tempfile.TemporaryDirectory(dir=ROOT/"runs") as tmp:w.receipt(Path(tmp),dict(panels=panels),records)
    print("passed",m,heads,len(records),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
