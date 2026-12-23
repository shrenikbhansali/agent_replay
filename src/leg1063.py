"""Outbound or reverse search. The state, client order and desired direction are independent inputs."""
import sys,os,time,sqlite3,itertools
from collections import Counter
from pathlib import Path
import numpy as np
import order1060 as hist
from order1060 import rail,route,c,q,ap,br,l,ROOT,put,read,hx,sha,CAP,parse
DOC=ROOT/"notes/1063_pre.md"
CELLS=tuple(itertools.product((0,1),repeat=3))
EVEN=tuple(i for i,z in enumerate(CELLS) if sum(z)%2==0)
ODD=tuple(i for i,z in enumerate(CELLS) if sum(z)%2==1)
CUE=("Apply the edit to the outbound search. For an outbound search keep the updated departure and destination. "
     "For a reverse search interchange the updated departure and destination, including any empty location. "
     "In both searches keep all other updated fields unchanged. Use the current route order. Requested search: ")
def context(m,s,a):
    assert a=="Grid"
    task,folder,sig=hist.context(m,s,"T")
    return task,folder,dict(sig,arm=a,files={**sig["files"],**c.pins([Path(__file__),DOC,Path(hist.__file__),hist.DOC])})
def prompt(x,world,cur,prev,rev):
    return route.prompt(x,cur,prev,world)+"\n\n"+CUE+("reverse" if rev else "outbound")
def encode(tk,task,panels=("practice","A","Natural")):
    ids={};design={}
    for key in panels:
        raw=[prompt(x,w,*z) for x in task[key] for w in range(2 if key=="A" else 1) for z in CELLS]
        batch=l.inputs(tk,raw)
        assert len(batch)==len(task[key])*(2 if key=="A" else 1)*8
        assert max(map(len,batch))+CAP<=4096
        for i in range(0,len(batch),8):
            assert len({tuple(row) for row in batch[i:i+8]})==8
            assert Counter(t for j in EVEN for t in batch[i+j])==Counter(t for j in ODD for t in batch[i+j])
        ids[key]=batch
        design[key]=dict(keys=hx([x["key"] for x in task[key]]),input_hash=hx(batch),inputs=sum(map(len,batch)),n=len(batch))
    return ids,design
def reverse_values(args):
    other={k:v for k,v in args.items() if k not in route.ENDS}
    for k,s in zip(route.ENDS,route.ENDS[::-1],strict=True):
        if k in args:other[s]=args[k]
    return other
def compiler(x,word,cur,rev):
    # Only the proposed named method and arguments, current array order and requested leg are used.
    method,args=word
    if not isinstance(args,dict):return "",None
    return rail.compiler((method,reverse_values(args) if rev else args),cur)
def assess(x,w,cur,prev,rev,prop):
    base=route.grade(x,w,cur^rev,prop)
    before,want=route.r.world(x,w)
    pair=route.decode(prop,cur)
    old=[before.get(k,"") for k in route.slots(prev)]
    copy=bool(pair and pair[0]==x["service"] and prop[1]["route"]==old)
    expected=reverse_values(want) if rev else want
    good=bool(pair and pair[0]==x["service"] and pair[1].keys()==expected.keys() and
              all(v in expected[k] for k,v in pair[1].items()))
    assert good==base["exact"]
    return {**base,"copy":int(copy)}
def series(tk,xs,raw,key,engine,named=False):
    decoded=[parse(l.answer(tk,y,cap=CAP)) for y in raw]
    ptr=0;runs=[];supported=[]
    sets={}
    if key=="A":
        rows,_,_=route.r.checked(key)
        verified,_=route.q.checked(engine,rows,key)
        sets={x["key"]:z for _,x,z in verified if x["service"]=="train"}
    for x in xs:
        calls=[];refs=sets.get(x["key"]);linked=bool(refs) and all(refs)
        supported.append(int(linked))
        for w in range(2 if key=="A" else 1):
            if named:word=decoded[ptr];ptr+=1
            for cur,prev,rev in CELLS:
                if named:prop=compiler(x,word,cur,rev)
                else:prop=decoded[ptr];ptr+=1
                g=assess(x,w,cur,prev,rev,prop)
                if key=="A":
                    original=route.grade(x,w^rev,cur,prop)
                    assert all(original[u]==g[u] for u in ("exact","roles","reversed","valid","other"))
                    assert not (g["roles"] and g["copy"]!=int(cur^prev^rev==0))
                if linked:
                    lookup=route.lookup(engine,x,w^rev,cur,prop,refs)
                    assert sum(lookup[k] for k in ("result","wrong","empty","rejected"))==1
                    assert lookup["opposite"]<=lookup["wrong"]
                    g.update(lookup)
                else:g.update({k:0 for k in rail.EXEC})
                calls.append(g)
        if named:
            for r in range(2 if key=="A" else 1):
                for k in ("exact","reversed","roles","other","valid"):
                    assert len({t[k] for t in calls[8*r:8*r+8]})==1
        runs.append(calls)
    assert ptr==len(raw)
    assert sum(supported)==(154 if key=="A" else 0)
    scores={k:[[j[k] for j in seq] for seq in runs] for k in runs[0][0]}
    return dict(grades=scores,linked=supported,outputs=hx(raw),tokens=sum(map(len,raw)))
def grade(tk,task,raw,named=False):
    engine=route.q.Catalog()
    return {key:series(tk,task[key],seqs,key,engine,named) for key,seqs in raw.items()}
def stats(table):
    result={}
    for k,t in table.items():
        xs=np.asarray(t["grades"]["exact"]).reshape(-1,8)
        a=xs[:,EVEN].sum(1);b=xs[:,ODD].sum(1)
        result[k]=[int(a.sum()),int(b.sum()),int(((a==4)&(b<4)).sum()),int(((a<4)&(b==4)).sum()),int((a+b==8).sum())]
    return result
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    task,src,sig=context(m,s,a)
    assert not c.dest(1063,m,s,a).exists()
    folder=c.folder(1063,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,src/"adapter.safetensors")
    ids,design=encode(q.r.CachedSize(engine.tok),task)
    gens={}
    for k,t in ids.items():
        gens[k]=l.generate(engine,t,cap=CAP)
        print(m,k,len(t),round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,design=design,hashes=rail.assets(folder,"Parent"),
              seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,src,sig=context(m,s,a)
    folder=c.folder(1063,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==rail.assets(folder,"Parent")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,design=encode(tk,task)
    assert design==z["design"]
    raw=read(folder/"generations.json")
    assert raw.keys()==ids.keys() and all(len(t)==len(ids[k]) for k,t in raw.items())
    table=grade(tk,task,raw)
    print(m,s,stats(table),flush=True)
    c.certify(folder,c.dest(1063,m,s,a),dict(model=m,seed=s,arm=a,panels=table,design=design,
              seconds=z["seconds"],peak=z["peak"]),job)
def pre(m,s="99101"):
    task,src,sig=context(m,s,"Grid")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,design=encode(tk,task);fake={}
    for key,seq in ids.items():
        texts=[]
        for x in task[key]:
            for w in range(2 if key=="A" else 1):
                labels=[]
                for cur,prev,rev in CELLS:
                    gold=route.target(x,w)
                    original=reverse_values(gold) if rev else gold
                    code=route.form(x["service"],original,cur)
                    pair=route.r.parse_text(code)
                    assert pair==route.r.parse_text(route.form(x["service"],gold,cur^rev))
                    assert route.decode(pair,cur)==(x["service"],original)
                    status=assess(x,w,cur,prev,rev,pair)
                    assert status["exact"]
                    if key=="A":assert status["copy"]==int((cur^prev^rev)==0)
                    labels.append(code)
                assert all(labels[i]==labels[i^2] for i in EVEN)
                if key=="A":assert all(labels[i]!=labels[i^1] for i in EVEN)
                texts.extend(labels)
        fake[key]=[t+[tk.eos_token_id] for t in tk(texts,add_special_tokens=False).input_ids]
        assert len(texts)==len(seq) and max(map(len,fake[key]))<=CAP
    example=grade(tk,task,fake)
    for series0 in example.values():assert np.all(series0["grades"]["exact"])
    for k in ("practice","A","Natural"):
        print(m,s,k,len(ids[k]),"gold",stats(example)[k],flush=True)
    named=rail.examples(tk,task,True)
    fixture=grade(tk,task,named,True)
    for key,obj in fixture.items():
        for val in ("exact","opposite","result","roles"):assert obj["grades"][val]==example[key]["grades"][val]
    assert all(not any(u) for u in example["A"]["grades"]["opposite"])
    print(m,s,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

