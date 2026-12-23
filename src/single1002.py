"""Study 1002. Select only one or two positive rows per verified state edit."""
import os,sys,time,itertools,sqlite3
from collections import Counter
from pathlib import Path
import numpy as np
import order998 as full
from order998 import p,d,r,t,c,br,ap,l,hx,sha,read,put,q,CAP,ROOT,base
DOC=ROOT/"notes/1002_pre.md"
RULES=("OneMatch","OneCross","TwoMatch","TwoCross","Old","Past","Future","Both","Blend","Mix")
ORDERS=("Sorted","Free","Rotate")

def split(a):
    style,rule,order=a.split("_")
    assert style in ("Auto","Affix") and rule in RULES and order in ORDERS
    return style,rule,order
def context(m,s,a):
    style,_,_=split(a)
    docs,origin,parent,bundle,book,sig=full.context(m,s,style+"_Cross_Free")
    files=[Path(__file__),DOC,Path(full.__file__),full.DOC]
    return docs,origin,parent,bundle,book,dict(sig,arm=a,files={**sig["files"],**c.pins(files)})

def ranks(items,s):
    keys=[x["key"] for x,u in items]
    assert len(set(keys))==len(keys)
    def top(label,den=2):
        return set(sorted(keys,key=lambda k:hx([label,s,k]))[:len(keys)//den])
    menus=top("992one");i=top("1002i");j=top("1002j")
    blend=top("1002mix",4);mixed=top("1002mix")
    assert blend<=mixed
    return {k:("H" if k in menus else "A",int(k in i),int(k in j),k in mixed,k in blend) for k in keys}

def keep(rule,order,draw):
    menu,i,j,mix,blend=draw
    if order!="Free":j=0
    if order=="Sorted":i=0
    if rule in ("Old","Past"):menu="H"
    if rule in ("Future","Both"):menu="A"
    ms="HA" if rule.startswith("Two") else menu
    cross=rule.endswith("Cross") or rule in ("Past","Future") or (rule=="Blend" and blend) or (rule=="Mix" and mix)
    other={"H":"A","A":"H"}
    return [(m,other[m] if cross else m,i,j) for m in ms]
def pick(allrows,items,draws,rule,order):
    rows=[];count=Counter();assign=[];n=0
    for step in allrows:
        assert len(step)%16==0
        new=[]
        for off in range(0,len(step),16):
            key=items[n][0]["key"];n+=1
            table=dict(zip(full.GRID,step[off:off+16],strict=True))
            for z in full.GRID:assert table[z][0]==key+"_"+"".join(map(str,z))
            indexes=keep(rule,order,draws[key])
            assign.append([key,indexes])
            for index in indexes:
                rid,x,y,_=table[index]
                new.append((rid,x,y,1./len(indexes)))
                count["".join(map(str,index))]+=1
        rows.append(new)
    assert len(items)==len(assign)==n
    return rows,dict(assign=hx(assign),tally=dict(count))

def signatures(rows,items,rule):
    nrows=2 if rule.startswith("Two") else 1
    response=[];inputs=[];task=[];pairs=[];n=0
    for step in rows:
        for offset in range(0,len(step),nrows):
            active=step[offset:offset+nrows]
            key=items[n][0]["key"];n+=1
            assert abs(sum(w for k,x,y,w in active)-1.)<1e-8
            assert all(k.startswith(key+"_") for k,x,y,w in active)
            inp=sorted(Counter(t for k,x,y,w in active for t in x).items())
            out=[y for k,x,y,w in active]
            inputs.append(hx(inp));response.append(hx(out))
            task.append([key,[k[-4] for k,x,y,w in active]])
            pairs.append([key,sorted(k[-3:-1] for k,x,y,w in active)])
    assert n==len(items)
    return dict(inputs=hx(inputs),responses=hx(response),menus=hx(task),priors=hx(pairs))

def trainset(tk,items,s,book,a):
    style,rule,order=split(a)
    pool,j=full.encode(items,book,style+"_Cross_Free")
    draws=ranks(items,s)
    steps,chosen=pick(pool,items,draws,rule,order)
    rows=l.tokenize(tk,steps)
    sig=signatures(rows,items,rule)
    assert len(rows)==(len(items)+3)//4 and l.summarize(rows)["mass"]==len(items)
    if rule.startswith("Two"):
        mirror="TwoCross" if rule=="TwoMatch" else "TwoMatch"
        alt,_=pick(pool,items,draws,mirror,order)
        assert sig==signatures(l.tokenize(tk,alt),items,mirror)
    if style=="Affix" and order=="Sorted" and rule in ("Old","OneMatch","OneCross"):
        ref=base.encode(items,s,{"Old":"Repeat","OneMatch":"OnceMatch","OneCross":"Once"}[rule])[0]
        pairs=lambda steps:[[(x,y,w) for k,x,y,w in st] for st in steps]
        assert pairs(ref)==pairs(steps)
    return rows,dict(**j,**chosen,signatures=sig,draws=hx(draws),verified=len(items),
              step_hash=hx(rows),dictionary=hx(book))
def prep(tk,docs,origin,bundle,book,s,a):
    items,stat=base.verify_items(tk,docs,origin,s)
    rows,j=trainset(tk,items,s,book,a)
    ev=t.inputs(tk,bundle)
    return rows,ev,dict(**j,collect=stat,eval_hash=hx(ev))

def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    docs,origin,parent,bundle,book,sig=context(m,s,a)
    assert not c.dest(1002,m,s,a).exists()
    folder=c.folder(1002,m,s,a,job);folder.mkdir(exist_ok=False)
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
    folder=c.folder(1002,m,s,a,job);z=read(folder/"sealed.json")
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
    c.certify(folder,c.dest(1002,m,s,a),result,job)
def get(m,s,a):
    *_,sig=context(m,s,a)
    cert=c.dest(1002,m,s,a)/"checked.json";z=read(cert)
    folder=c.folder(1002,m,s,a,z["gpu"])
    assert z["sealed"]==sha(folder/"sealed.json") and z["summary"]==sha(cert.with_name("summary.json"))
    seal=read(folder/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==z["gpu"] and seal["hashes"]==base.assets(folder,True)
    return folder/"adapter.safetensors",[cert,folder/"sealed.json"]

def pre(m,s="99101"):
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for style in ("Affix","Auto"):
        docs,origin,parent,bundle,book,sig=context(m,s,style+"_OneCross_Free")
        items,stat=base.verify_items(tk,docs,origin,s)
        orig,_=full.encode(items,book,style+"_Cross_Free")
        allrows=l.tokenize(tk,orig);draws=ranks(items,s)
        for order in ORDERS:
            by={}
            for rule in RULES:
                rows,info=pick(allrows,items,draws,rule,order)
                by[rule]=signatures(rows,items,rule)
                assert l.summarize(rows)["mass"]==len(items)
            assert by["TwoCross"]==by["TwoMatch"]
            for a,b in (("OneMatch","OneCross"),("OneMatch","Blend"),("OneMatch","Mix"),("Old","Past"),("Future","Both")):
                assert all(by[a][k]==by[b][k] for k in ("menus","responses"))
        for rule,order in [("Old","Sorted"),("OneMatch","Sorted"),("OneCross","Sorted"),("TwoCross","Free")]:
            rows,j=trainset(tk,items,s,book,style+"_"+rule+"_"+order)
            assert rows==pick(allrows,items,draws,rule,order)[0]
        print(m,style,"passed",len(items),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
