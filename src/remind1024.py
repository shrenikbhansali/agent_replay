"""Equal pairwise exposures. Place the conflict when the previous action is or is not redundant."""
import os,sys,itertools,time,json,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import order998 as shared
from order998 import base,p,d,r,t,c,br,ap,l,hx,sha,read,put,q,CAP,ROOT
DOC=ROOT/"notes/1024_pre.md"
RULES=("PlainCross","ReminderCross","Always","Never","Independent")
G=[(z,*row) for z in range(2) for row in shared.GRID]
NOUN={"departure":"point of origin","destination":"place to go","arriveby":"time to get there by",
      "leaveat":"time to set off from","day":"date of the trip","bookpeople":"number of people",
      "bookday":"date for the reservation","bookstay":"number of nights","booktime":"time for the reservation",
      "area":"part of town","name":"place of interest","type":"kind of place","food":"style of cooking",
      "pricerange":"level of expense","internet":"online access","parking":"space for a vehicle",
      "stars":"quality rating"}
def reminder(prior):
    assert prior and set(prior)<=set(NOUN)
    snippets=[NOUN[k]+" was "+str(v) for k,v in sorted(prior.items())]
    return "Earlier in the dialogue, the "+", the ".join(snippets)+"."
def context(m,s,a):
    assert a in RULES
    docs,origin,parent,bundle,book,prior=shared.context(m,s,"Auto_Cross_Free")
    sig=dict(prior,arm=a,files={**prior["files"],**c.pins([Path(__file__),DOC])})
    return docs,origin,parent,bundle,book,sig

def weight(a):
    assert a in RULES
    out=[]
    for z,m,h,i,j in G:
        cross={"PlainCross":z==0,"ReminderCross":z==1,"Always":True,"Never":False,"Independent":None}[a]
        out.append(1/32 if cross is None else int((m!=h)==cross)/16)
    assert sum(out)==1 and sum(w>0 for w in out)==(32 if a=="Independent" else 16)
    for i0,j0 in itertools.product((0,1),repeat=2):
        for cols in [(0,1),(0,2)]+([(1,2)] if a not in ("Always","Never") else []):
            q0=Counter()
            for cell,w in zip(G,out):
                if cell[-2:]==(i0,j0):q0[tuple(cell[k] for k in cols)]+=int(32*w)
            assert sorted(q0.values())==[2]*4
    return out

def design(tk,items,book):
    steps,info=shared.encode(items,book,"Auto_Cross_Free")
    lines={x["key"]:reminder(x["before"]) for x,_ in items}
    assert len(lines)==len(items)
    both=[]
    for step in steps:
        dest=[]
        for offset in range(0,len(step),16):
            block=step[offset:offset+16]
            assert len(block)==16
            for z in (0,1):
                for key,prompt,target,w in block:
                    item=key[:-5]
                    if z:
                        parts=prompt.split("\n\nDialogue:\n")
                        assert len(parts)==2
                        prompt=parts[0]+"\n\n"+lines[item]+"\n\nDialogue:\n"+parts[1]
                    dest.append((str(z)+"_"+key,prompt,target,1/32))
        both.append(dest)
    tokenized=l.tokenize(tk,both)
    return tokenized,dict(**info,common=hx(tokenized),reminders=hx(lines),dictionary=hx(book))

def populate(blocks,a):
    w=weight(a);out=[]
    for step in blocks:
        assert len(step)%32==0
        active=[]
        for offset in range(0,len(step),32):
            cells=step[offset:offset+32]
            for r0,(z,m,h,i,j) in enumerate(G):
                k,x,y,_=cells[r0]
                assert k.startswith(str(z)+"_") and k.endswith(f"_{m}{h}{i}{j}")
                assert y==cells[G.index((0,m,"H",0,j))][2]
                assert x==cells[G.index((z,m,h,i,0))][1]
                active.append((k,x,y,w[r0]))
            for k in (1,2):
                unweighted=Counter();paid=Counter()
                for row,mass in zip(cells,w,strict=True):
                    unweighted.update(row[k])
                    if mass:paid.update(row[k]*int(32*mass))
                assert unweighted==paid
        out.append(active)
    return out
def trainset(tk,items,book,a):
    tokenized,info=design(tk,items,book)
    rows=populate(tokenized,a)
    assert l.summarize(rows)["mass"]==len(items)
    return rows,dict(**info,verified=len(items),step_hash=hx(rows),assignment=weight(a))
def prep(tk,docs,origin,bundle,book,s,a):
    items,stat=base.verify_items(tk,docs,origin,s)
    rows,j=trainset(tk,items,book,a)
    ev=t.inputs(tk,bundle)
    return rows,ev,dict(**j,collect=stat,eval_hash=hx(ev))
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    docs,origin,parent,bundle,book,sig=context(m,s,a)
    assert not c.dest(1024,m,s,a).exists()
    folder=c.folder(1024,m,s,a,job);folder.mkdir(exist_ok=False)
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
    folder=c.folder(1024,m,s,a,job);z=read(folder/"sealed.json")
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
    c.certify(folder,c.dest(1024,m,s,a),result,job)
def get(m,s,a):
    *_,sig=context(m,s,a)
    cert=c.dest(1024,m,s,a)/"checked.json";z=read(cert)
    folder=c.folder(1024,m,s,a,z["gpu"])
    assert z["sealed"]==sha(folder/"sealed.json") and z["summary"]==sha(cert.with_name("summary.json"))
    seal=read(folder/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==z["gpu"] and seal["hashes"]==base.assets(folder,True)
    return folder/"adapter.safetensors",[cert,folder/"sealed.json"]

def pre(m,s="99101"):
    docs,origin,parent,bundle,book,sig=context(m,s,"PlainCross")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    items,stat=base.verify_items(tk,docs,origin,s)
    blocks,info=design(tk,items,book)
    for a in RULES:
        rows=populate(blocks,a)
        bill=l.summarize(rows)
        assert bill["mass"]==len(items) and bill["n"]==len(items)*32
        assert bill["nonzero"]==len(items)*(32 if a=="Independent" else 16)
    print(m,"passed",info["census"],bill,flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
