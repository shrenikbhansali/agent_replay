"""Rerendered use of a model's own historical decisions. No field spelling changes."""
import os,sys,time,sqlite3,itertools,json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import parent1017 as o
from parent1017 import d,q,br,c,l,ap,ROOT,hx,read,put,sha,CAP,parse,dump
DOC=ROOT/"notes/1018_pre.md"
REF=("B","Cold")
PAIR=("Match","Cross","Mix")
RULES=REF+PAIR+("Original","All","Remove","OneMatch","OneCross","OriginalMix")
TYPES=("Free","Given")
def context(m,s,a):
    assert a in RULES
    docs,folder,proof=o.verified(m,s)
    w=folder/"parent.safetensors"
    files=[*o.files(m),*proof,w,folder/"generations.json",DOC,Path(__file__)]
    return docs,folder,w if a!="Cold" else None,dict(model=m,seed=s,arm=a,files={**d.pins(),**c.pins(files)})

def accepted(tk,docs,folder,m,s):
    seqs=o.collection(tk,docs)
    assert hx(seqs)==read(folder/"sealed.json")["inputs"]
    items,stats=o.select(tk,docs,seqs,read(folder/"generations.json"),s)
    assert stats==read(c.dest(1017,m,s,"B")/"summary.json")["collect"]
    return items,stats

def pairs(items,s):
    bins=defaultdict(list);used=set();output=[]
    for x,t in items:
        name,obj=parse(dict(text=t,stopped=True,special=False));k=x["role"]
        assert d.serial(name,obj)==t and d.no_change(x)
        value=obj[k];cat=d.d.category(value)
        assert cat!="skip" and k in x["study"]["checks"] and d.d.explicit(value,"\n".join(u for a,u in x["after"] if a=="U"))
        assert k not in x["before"] or x["before"][k]==value
        forbidden={d.norm(w) for row in (obj,x["before"]) for w in row.values()}
        bins[k,cat].append((x,t,value,(d.norm(d.chat(x)),forbidden)))
    def fits(v,other):
        context,ban=other[-1]
        return d.norm(v) not in ban and d.norm(v) not in context
    for k in sorted(bins):
        pool=sorted(bins[k],key=lambda i:hx(["1018mate",s,i[0]["key"]]))
        while pool:
            first=pool.pop()
            index=next((j for j,q0 in enumerate(pool) if fits(first[2],q0) and fits(q0[2],first)),None)
            if index is None:continue
            second=pool.pop(index)
            duo=[(r[0],r[1],r[2],other[2]) for r,other in ((first,second),(second,first))]
            for x,t,v,z in duo:
                assert x["key"] not in used and d.norm(v)!=d.norm(z)
                used.add(x["key"])
            output.append(duo)
    seq=sorted(output,key=lambda row:hx(["1018order",s,row[0][0]["key"],row[1][0]["key"]]))
    matched=[g for duo in seq for g in duo]
    assert len(matched)>0 and len(matched)==len(used)
    info=dict(n=len(matched),unpaired=len(items)-len(matched),pairs=hx([(x["key"],t,v,z) for x,t,v,z in matched]),
        methods=dict(Counter(x["action"] for x,t,v,z in matched)),roles=dict(Counter(x["role"] for x,t,v,z in matched)),
        proposed_before=sum(x["role"] in x["before"] for x,t,v,z in matched),silent=sum(bool(x["study"]["silent"]) for x,t,v,z in matched))
    return matched,info
def render(x,value):
    k=x["role"]
    before={field:v for field,v in sorted(x["before"].items()) if field!=k}
    doc={k:value,**before} if value is not None else before
    return d.prompt(x,prev=x["prior"]+" "+json.dumps(doc,separators=(",",":"),ensure_ascii=False))

def trainset(tk,items,s,a):
    sample,info=pairs(items,s)
    if a in REF:return [],dict(coverage=info)
    if a=="All":sample=[(x,t,None,None) for x,t in items]
    steps=[]
    for pos in range(0,len(sample),4):
        group=[]
        for x,t,v,z in sample[pos:pos+4]:
            def row(key,text,w=1.):
                group.append((x["key"]+"_"+key,text,t,w))
            if a in PAIR:
                rate={"Match":0.,"Cross":1.,"Mix":.5}[a]
                row("same",render(x,v),1.-rate);row("swap",render(x,z),rate)
            elif a in ("Original","All"):row("original",d.prompt(x))
            elif a=="Remove":row("omit",render(x,None))
            elif a=="OneCross":row("swap",render(x,z))
            elif a=="OneMatch":row("same",render(x,v))
            elif a=="OriginalMix":
                row("original",d.prompt(x),.5);row("swap",render(x,z),.5)
            else:raise ValueError(a)
        steps.append(group)
    rows=l.tokenize(tk,steps)
    if a in PAIR:
        for step in rows:
            assert len(step) in (4,8)
            for j in range(0,len(step),4):
                t,u,v,w=step[j:j+4]
                assert t[2]==u[2] and v[2]==w[2] and t[3]+u[3]==v[3]+w[3]==1.
                assert t[1]!=u[1] and v[1]!=w[1]
                assert Counter(t[1]+v[1])==Counter(u[1]+w[1])
    assert sum(w for step in rows for k,v,y,w in step)==len(sample)
    activated={n:sum(len(row[j])*row[3] for s0 in rows for row in s0) for n,j in (("input",1),("output",2))}
    return rows,dict(coverage=info,targets=hx([(x["key"],t) for x,t,_,_ in sample]),
                    common=hx([[(k,x,y) for k,x,y,w in step] for step in rows]),weights=hx(rows),activated=activated)
def testdocs(docs):return [x for k in d.TEST for x in docs[k]]

def evaluation(tk,xs,render_prompt=d.prompt):
    ps=[l.chat(tk,render_prompt(x)) for x in xs]
    plain=tk(ps,add_special_tokens=False).input_ids
    known=tk([text+x["action"] for text,x in zip(ps,xs)],add_special_tokens=False).input_ids
    prefixes=[]
    for x,first,full in zip(xs,plain,known,strict=True):
        assert full[:len(first)]==first
        extra=full[len(first):]
        assert c.decoded(tk,extra)==x["action"]
        prefixes.append(extra)
    assert max(map(len,known))+CAP<=4096 and len(xs)==1744
    return plain+known,prefixes,dict(questions=hx(plain),routes=hx(known),ids=hx([x["key"] for x in xs]))

def grade(x,answer):
    m,obj=parse(answer)
    ok=m==x["action"] and obj is not None
    obj=obj or {}
    target=x["args"]
    r=x["study"];edit=r["overwrite"];preserve=r["silent"]
    def exact(keys):return all(obj.get(k)==target[k] for k in keys)
    stale=any(obj.get(k)==x["before"][k] for k in edit)
    keep=bool(preserve) and exact(preserve)
    changed=bool(edit) and exact(edit)
    return {k:int(v) for k,v in dict(exact=ok and dump(obj)==dump(target),
         parsed=bool(m and answer["stopped"] and parse(answer)[1] is not None),
         method=ok,keys=ok and set(obj)==set(target),hidden=ok and keep,edited=ok and changed,
         both=ok and keep and changed,stale=ok and stale,prior=ok and dump(obj)==dump(x["before"]),
         old_method=m==x["prior"],same_keys=ok and set(obj)==set(x["before"]),
         right_fields=exact(target),values=ok and all(type(v)==str for v in obj.values()) and Counter(obj.values())==Counter(target.values()),
         exact_edited=ok and changed and set(obj)==set(target)).items()}
def analyze(tk,xs,gens,prefixes):
    assert len(gens)==2*len(xs) and len(prefixes)==len(xs)
    scores=[];totals={}
    for j,t in enumerate(TYPES):
        subset=gens[j*len(xs):(j+1)*len(xs)]
        rows=[]
        for x,v,pref in zip(xs,subset,prefixes,strict=True):
            prefix=pref if j else []
            a=l.answer(tk,prefix+v,cap=CAP+len(prefix))
            if j:assert a["text"].startswith(x["action"])
            rows.append(grade(x,a))
        scores.append(rows)
        totals[t]=sum(z["exact"] for z in rows)
    return {t:{k:[x[k] for x in rows] for k in rows[0]} for t,rows in zip(TYPES,scores)},totals

def prep(tk,docs,folder,m,s,a):
    items,stats=accepted(tk,docs,folder,m,s)
    rows,bill=trainset(tk,items,s,a)
    xs=testdocs(docs)
    ids,prefixes,data=evaluation(tk,xs)
    return rows,xs,ids,prefixes,dict(collect=stats,**bill,**data)
def assets(folder,train):
    names=["environment.json","generations.json"]+(["adapter.safetensors"] if train else [])
    return c.pins([folder/k for k in names])
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    docs,origin,w,sig=context(m,s,a)
    assert not c.dest(1018,m,s,a).exists()
    f=c.folder(1018,m,s,a,job);f.mkdir(exist_ok=False)
    engine=br.init(m,s,f,w)
    rows,xs,ids,prefixes,details=prep(q.r.CachedSize(engine.tok),docs,origin,m,s,a)
    print(m,a,details["coverage"],l.summarize(rows),len(ids),flush=True)
    bill=None
    if rows:
        bill=l.train(engine,rows)
        ap.core.save(engine,f/"adapter.safetensors")
    t1=time.monotonic();print("prepared",len(rows),round(t1-t0,1),flush=True)
    put(f/"generations.json",l.generate(engine,ids,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(f/"sealed.json",dict(job=job,sig=sig,details=details,hashes=assets(f,a not in REF),bill=bill,
          peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t0,prep_train_s=t1-t0),True)
def verify(job,m,s,a):
    docs,origin,w,sig=context(m,s,a)
    f=c.folder(1018,m,s,a,job)
    z=read(f/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(f,a not in REF)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,xs,ids,prefixes,details=prep(tk,docs,origin,m,s,a)
    assert z["details"]==details and bool(rows)==(a not in REF)==bool(z["bill"])
    if rows:l.checkbill(z["bill"],rows)
    gens=read(f/"generations.json")
    scores,total=analyze(tk,xs,gens,prefixes)
    result=dict(model=m,seed=s,arm=a,details=details,scores=scores,totals=total,seconds=z["seconds"],
         peak=z["peak"],prep_train_s=z["prep_train_s"],inputs=sum(map(len,ids)),outputs=sum(map(len,gens)),
         cost=l.summarize(rows),padded=z["bill"]["padded"] if rows else 0)
    print(m,a,total,"overwrite",{k:sum(v["exact"][:444]) for k,v in scores.items()},flush=True)
    c.certify(f,c.dest(1018,m,s,a),result,job)
def get(m,s,a):
    docs,origin,w,sig=context(m,s,a)
    dest=c.dest(1018,m,s,a);q0=read(dest/"checked.json");f=c.folder(1018,m,s,a,q0["gpu"])
    assert q0["sealed"]==sha(f/"sealed.json") and q0["summary"]==sha(dest/"summary.json")
    z=read(f/"sealed.json")
    assert z["job"]==q0["gpu"] and z["sig"]==sig and z["hashes"]==assets(f,a not in REF)
    return docs,w if a in REF else f/"adapter.safetensors",[dest/"checked.json",dest/"summary.json",f/"sealed.json"]
def pre(m,s="101701"):
    docs,sig=o.context(m,s,"B")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    xs=testdocs(docs)
    ids,prefixes,data=evaluation(tk,xs)
    full=tk([d.target(x) for x in xs],add_special_tokens=False).input_ids
    assert all(seq[:len(route)]==route for seq,route in zip(full,prefixes))
    gen=[z+[tk.eos_token_id] for z in full]
    assert max(map(len,gen))<=CAP
    scores,total=analyze(tk,xs,gen+[z[len(v):] for z,v in zip(gen,prefixes)],prefixes)
    assert all(v==len(xs) for v in total.values())
    assert all(sum(scores[t]["both"][:444])==444 and not sum(scores[t]["stale"]) for t in TYPES)
    sample=[(x,d.target(x)) for x in docs["Practice"]]
    rows,bill=trainset(tk,sample,s,"Cross")
    assert l.summarize(rows)["nonzero"]==bill["coverage"]["n"]
    print(m,"passed",len(ids),max(map(len,ids)),max(map(len,gen)),bill["coverage"],flush=True)
def real(m,s="101701"):
    docs,f,proof=o.verified(m,s)
    tk=q.r.CachedSize(c.get_tokenizer(m));items,stats=accepted(tk,docs,f,m,s)
    rows,info=trainset(tk,items,s,"Cross")
    print(m,"real passed",len(items),len(rows),info["coverage"],flush=True)

if __name__=="__main__":{"run":run,"verify":verify,"pre":pre,"real":real}[sys.argv[1]](*sys.argv[2:])
