"""Key-order augmentation as a second matched factorial, starting from verified 991 histories."""
import os,sys,itertools,time,json,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import state992 as base
import alias997 as lang
from state992 import p,d,r,t,c,br,ap,l,hx,sha,read,put,q,CAP,ROOT
DOC=ROOT/"notes/998_pre.md"
GRID=list(itertools.product("HA","HA",[0,1],[0,1]))
ORDERS=("Sorted","Linked","Opposite","Free","Rotate")
def split(a):
    style,word,order=a.split("_")
    assert style in ("Auto","Affix") and word in ("Match","Cross","Mix") and order in ORDERS
    return style,word,order
def context(m,s,a):
    style,_,_=split(a)
    docs,origin,parent,bundle,prior=base.context(m,s,"B")
    if style=="Auto":book,files=lang.dictionary(m)
    else:book,files={k:d.fields(k,"A") for k in d.SERVICES},[]
    assert sorted(book)==d.SERVICES
    for service,fields in book.items():
        assert set(fields)==set(d.fields(service,"H")) and len(set(fields.values()))==len(fields)
        assert all(v.startswith("input_") for v in fields.values())
    files+= [Path(__file__),DOC,Path(base.__file__),base.DOC,Path(lang.__file__),lang.DOC]
    sig=dict(prior,arm=a,files={**prior["files"],**c.pins(files)},dictionary=hx(book))
    return docs,origin,parent,bundle,book,sig

def weight(word,order):
    out=[]
    for m,h,i,j in GRID:
        w=.5 if word=="Mix" else float((m==h)==(word=="Match"))
        u={"Sorted":float(i==j==0),"Rotate":.5*int(j==0),"Free":.25,
           "Linked":.5*int(i==j),"Opposite":.5*int(i!=j)}[order]
        out.append(.5*w*u)
    assert sum(out)==1.
    for col in (0,1):
        assert sum(q for z,q in zip(GRID,out) if z[col]=="A")==.5
    return out

def form(service,vals,v,reverse,book):
    mapping=d.fields(service,"H") if v=="H" else book[service]
    x={mapping[k]:vals[k] for k in sorted(vals,reverse=bool(reverse))}
    name=d.method(service,v)
    text=name+" "+json.dumps(x,ensure_ascii=False,separators=(",",":"))
    nm,u=r.parse_text(text)
    assert nm==name and u==x
    inv={v0:k0 for k0,v0 in mapping.items()}
    assert {inv[k]:val for k,val in u.items()}==vals
    if not reverse and v=="H":assert d.form(service,vals,v)==text
    return text

def menus(book):
    spec="Available methods (? marks optional fields):\n"+"\n".join(
        d.method(s,"A")+"("+", ".join(k+"?" for k in sorted(book[s].values()))+")" for s in d.SERVICES)
    return dict(H=d.menu("H"),A=spec)

def encode(items,book,a):
    style,word,order=split(a)
    mnu=menus(book);w=weight(word,order)
    if style=="Affix":assert mnu["A"]==d.menu("A")
    stats=Counter();steps=[];accepted=[]
    for j0 in range(0,len(items),4):
        batch=[]
        for x,u in items[j0:j0+4]:
            s=x["service"];old=x["before"]
            assert d.grade(x,(d.method(s,"H"),u))["exact"]
            stats["n"]+=1
            stats["previous_many"]+=int(len(old)>1)
            stats["current_many"]+=int(len(u)>1)
            stats["both_many"]+=int(min(len(old),len(u))>1)
            stats["two_roles"]+=int(len(set(old)&set(u))>1)
            stats["two_unchanged"]+=int(sum(u.get(k)==val for k,val in old.items())>1)
            before={(h,i):form(s,old,h,i,book) for h in "HA" for i in (0,1)}
            targets={(m,j):form(s,u,m,j,book) for m in "HA" for j in (0,1)}
            prompts={(m,h,i):"\n\n".join([r.HEAD,mnu[m],"Previous state:\n"+before[h,i],
                       "Dialogue:\nSystem: "+x["after"][0]+"\nUser: "+x["after"][1]]) for m in "HA" for h,i in before}
            if style=="Affix":
                for m in "HA":
                    assert targets[m,0]==d.form(s,u,m)
                    for h in "HA":assert prompts[m,h,0]==d.prompt(x,m,h)
            accepted.append([x["key"],u,[targets[k] for k in sorted(targets)]])
            for (m,h,i,j),mass in zip(GRID,w,strict=True):
                batch.append((x["key"]+f"_{m}{h}{i}{j}",prompts[m,h,i],targets[m,j],mass))
        steps.append(batch)
    return steps,dict(census=dict(stats),targets=hx(accepted))

def compare(rows):
    lengths=[0,0];n=0
    for step in rows:
        assert len(step)%16==0
        for i in range(0,len(step),16):
            seqs=step[i:i+16];n+=1
            table=dict(zip(GRID,seqs,strict=True))
            for m,h,i0,j in GRID:
                key,enc,label,w=table[m,h,i0,j]
                assert enc==table[m,h,i0,0][1] and label==table[m,"H",0,j][2]
                assert key.endswith(f"_{m}{h}{i0}{j}")
            # Equality for Linked or Opposite under each language association, per accepted record.
            aggregate=None
            for word in ("Match","Cross"):
                for order in ("Linked","Opposite"):
                    chosen=[z for z,w0 in zip(seqs,weight(word,order),strict=True) if w0]
                    assert len(chosen)==4
                    hist=[Counter(t for z in chosen for t in z[k]) for k in (1,2)]
                    if aggregate is None:aggregate=hist
                    assert hist==aggregate
            for k in range(2):lengths[k]+=sum(aggregate[k].values())
    return dict(four_input=lengths[0],four_output=lengths[1],verified=n)
def trainset(tk,items,book,a):
    steps,j=encode(items,book,a)
    rows=l.tokenize(tk,steps)
    assert len(rows)==(len(items)+3)//4
    info=compare(rows)
    return rows,dict(**j,**info,step_hash=hx(rows),common=hx([[(k,x,y) for k,x,y,w in step] for step in rows]),
           assignment=weight(*split(a)[1:]),dictionary=hx(book))

def prep(tk,docs,origin,bundle,book,s,a):
    items,stat=base.verify_items(tk,docs,origin,s)
    rows,j=trainset(tk,items,book,a)
    ev=t.inputs(tk,bundle)
    return rows,ev,dict(**j,collect=stat,eval_hash=hx(ev))
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    docs,origin,parent,bundle,book,sig=context(m,s,a)
    assert not c.dest(998,m,s,a).exists()
    folder=c.folder(998,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,parent)
    rows,ev,details=prep(q.r.CachedSize(engine.tok),docs,origin,bundle,book,s,a)
    print(m,a,details["census"],l.summarize(rows),flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("trained",a,round(t1-t0,2),flush=True)
    put(folder/"generations.json",l.generate(engine,ev,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=base.assets(folder,True),
        seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    docs,origin,parent,bundle,book,sig=context(m,s,a)
    folder=c.folder(998,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==base.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,details=prep(tk,docs,origin,bundle,book,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    y=read(folder/"generations.json")
    assert len(y)==len(ev)
    raw=[l.answer(tk,k,cap=CAP) for k in y]
    result=t.analyze(bundle,"A",[r.parse(x) for x in raw])
    result.update(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),ids=details["eval_hash"],
          seconds=z["seconds"],prep_train_s=z["prep_train_s"],peak=z["peak"],padded=z["bill"]["padded"],
          stopped=sum(int(x["stopped"]) for x in raw),queries=len(y),inputs=sum(map(len,ev)),outputs=sum(map(len,y)))
    print(m,s,a,result["totals"],flush=True)
    c.certify(folder,c.dest(998,m,s,a),result,job)
def get(m,s,a):
    *_,sig=context(m,s,a)
    cert=c.dest(998,m,s,a)/"checked.json";z=read(cert)
    folder=c.folder(998,m,s,a,z["gpu"])
    assert z["sealed"]==sha(folder/"sealed.json") and z["summary"]==sha(cert.with_name("summary.json"))
    seal=read(folder/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==z["gpu"] and seal["hashes"]==base.assets(folder,True)
    return folder/"adapter.safetensors",[cert,folder/"sealed.json"]

def pre(m,style="Affix",s="99101"):
    a=style+"_Cross_Free"
    docs,origin,parent,bundle,book,sig=context(m,s,a)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    items,stat=base.verify_items(tk,docs,origin,s)
    rows,z=trainset(tk,items,book,a)
    assert z["verified"]==len(items)
    for word,order in itertools.product(("Match","Cross","Mix"),ORDERS):
        w=weight(word,order)
        alt=[[(k,x,y,w[j%16]) for j,(k,x,y,_) in enumerate(step)] for step in rows]
        assert l.summarize(alt)["mass"]==len(items)
    if style=="Affix":
        for k0,word in [("Agreement","Match"),("Conflict","Cross")]:
            ref,_=base.trainset(tk,items,s,k0)
            w=weight(word,"Sorted")
            for ours,prior in zip(rows,ref,strict=True):
                assert [(x,y,w[j%16]) for j,(_,x,y,_) in enumerate(ours) if w[j%16]]==[(x,y,v0) for _,x,y,v0 in prior if v0]
    overlap=[(s,k) for s,vals in book.items() for k,name in vals.items() if r.fields(s,1)[k]==name[6:]]
    print(m,style,"passed",z["census"],l.summarize(rows),"unprefixed overlap",overlap,flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
