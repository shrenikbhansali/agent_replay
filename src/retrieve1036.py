"""Whole logged blocks. Change their language and semantic retrieval independently.
Reserve a separate set of approvals to protect unaided old calls (1037)."""
import os,sys,time,sqlite3,itertools
from collections import Counter
from pathlib import Path
import numpy as np
import exchange1030 as lit
from exchange1030 import f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP,dump,parse,u,panel,grade,registry
D6=ROOT/"notes/1036_pre.md"
D7=ROOT/"notes/1037_pre.md"
ARMS=("Keep","Version","Other","Both","Random")
RULES=("Anchor","Light","AllOld")
HOLD=tuple(x+"_"+y for x in RULES for y in ("Block","Replay","Solo"))
def study(a):
    if a in ARMS:return 1036
    assert a in HOLD
    return 1037
def context(m,s,a):
    doc=D6 if study(a)==1036 else D7
    b,w,book,d,sig=lit.context(m,s,"One_Replay")
    files=[Path(__file__),doc,Path(lit.__file__),lit.DOC,Path(registry.__file__),registry.DOC]
    return b,w,book,d,dict(sig,arm=a,files={**sig["files"],**c.pins(files)})

def four(rows,s):
    _,pairs=lit.batches(rows,s)
    pairs.sort(key=lambda x:(rows[x[0]]["docs"],hx(["1036unit",s,[rows[k]["key"] for k in x]])))
    hist=Counter(rows[x[0]]["docs"] for x in pairs)
    n=len(pairs);big=max(hist.values());m=min(n//2,n-big)
    assert m>0
    groups=[];active=set();overlap=[]
    for i in range(m):
        units=[pairs[i],pairs[n-m+i]]
        inds=[k for unit in units for k in sorted(unit,key=lambda z:rows[z]["menu"])]
        assert [(rows[j]["lang"],rows[j]["menu"]) for j in inds]==[(0,0),(1,1)]*2
        z=[rows[j]["docs"] for j in inds]
        assert z[0]==z[1] and z[2]==z[3] and z[0]!=z[2]
        overlap.append(len(set(z[0]).intersection(z[2])))
        assert not (set(inds)&active)
        active.update(inds)
        groups.append((inds,True))
    rest=sorted(set(range(len(rows)))-active,key=lambda j:hx(["1036rest",s,rows[j]["key"]]))
    groups.extend((rest[k:k+4],False) for k in range(0,len(rest),4))
    groups.sort(key=lambda g:(len(g[0])<4,hx(["1036group",s,[rows[j]["key"] for j in g[0]]])))
    assert sorted(i for g,t in groups for i in g)==list(range(len(rows)))
    return groups,dict(eligible=2*n,largest=big,treated=4*m,overlap=[overlap.count(i) for i in range(3)])

def pairing(rows,s,a):
    groups,stat=four(rows,s);donor=list(range(len(rows)))
    for g,treat in groups:
        if not treat:continue
        if a=="Random":perm=sorted(g,key=lambda j:hx(["1036rand",s,rows[j]["key"]]))
        else:
            k=ARMS.index(a)
            perm=[g[i^k] for i in range(4)]
        assert sorted(perm)==sorted(g)
        for i,d in zip(g,perm,strict=True):donor[i]=d
    assert sorted(donor)==list(range(len(rows)))
    group=[g for g,t in groups]
    return group,donor,set(),set(),stat

def reserve(rows,s,a):
    mode,method=a.split("_")
    order,pairs=lit.batches(rows,s)
    trade=lit.replace(rows,s,"Block",pairs)
    paired=set(i for i,k in trade)
    possible={i for i,x in enumerate(rows) if x["menu"]==0 and (mode=="AllOld" or i not in paired)}
    omit=set(sorted(possible,key=lambda i:hx(["1037anchor",s,rows[i]["key"]]))[:len(possible)//2]) if mode=="Light" else possible
    noexample=set(range(len(rows))) if method=="Solo" else set(omit)
    assert omit and (mode=="AllOld" or not omit&paired)
    donor=[trade.get((i,0),(i,0))[0] if method=="Block" else i for i in range(len(rows))]
    assert all(rows[i]["docs"]==rows[t]["docs"] for i,t in enumerate(donor))
    return [order[k:k+4] for k in range(0,len(order),4)],donor,omit,noexample,dict(
        eligible=len(paired),H=sum(row["menu"]==0 for row in rows),paired_omit=len(paired&omit),
        available=len(possible),omitted=len(omit))

def trainset(tk,b,evidence,s,a):
    rows,text,collect=evidence
    assert len(rows)==len(text)==collect["total"]
    schedule,donor,omit,noexample,details=(pairing if study(a)==1036 else reserve)(rows,s,a)
    direct={x["key"]:p.prompt(b,x,"D") for x in b["wave1"]}
    original=[];applied=[];blocks=[];mismatched=[];changed=[];content=[]
    for i,(row,elem) in enumerate(zip(rows,text,strict=True)):
        k=donor[i]
        if i in omit:
            assert row["menu"]==0
            x=direct[row["key"]]
            assert x=="\n\n".join([p.HEAD,elem["request"]])
            original.append(x);applied.append(x);blocks.append(None)
        elif i in noexample:
            x=lit.render(elem,())
            original.append(x);applied.append(x);blocks.append(None)
        else:
            original.append(lit.render(elem,elem["examples"]))
            applied.append(lit.render(elem,text[k]["examples"]))
            blocks.append(text[k]["examples"])
            mismatched.append(int(row["menu"]!=rows[k]["lang"]))
            if rows[k]["docs"]!=row["docs"]:content.append(i)
            if elem["examples"]!=text[k]["examples"]:changed.append(i)
    if study(a)==1036:
        if a in ("Keep","Version"):assert not content
        if a in ("Other","Both"):assert len(content)==details["treated"]
    base=l.inputs(tk,original);inp=l.inputs(tk,applied)
    assert all(base[i]==t["observed"] for i,t in enumerate(text) if i not in noexample)
    assert max(len(ids)+len(t["emitted"]) for ids,t in zip(inp,text))<=4096
    basegroups=[];steps=[]
    for G in schedule:
        if not a.startswith("AllOld_"):
            assert Counter(blocks[k] for k in G if k not in noexample)==Counter(text[k]["examples"] for k in G if k not in noexample)
            assert Counter(t for k in G for t in inp[k])==Counter(t for k in G for t in base[k])
        steps.append([(rows[k]["key"],inp[k],text[k]["emitted"],1.) for k in G])
        basegroups.append([base[k] for k in G])
    targets=hx([[(k,y) for k,x,y,w in step] for step in steps])
    assert len(steps)==(len(rows)+3)//4
    assert all(len(g)==4 for g in steps[:-1])
    return steps,dict(collect=collect,order=hx(schedule),donors=hx(donor),targets=targets,base=hx(basegroups),
           step_hash=hx(steps),moved=len(changed),content=len(content),unassisted=len(omit),
           omitted_keys=hx(sorted(omit)),offered=len(mismatched),mismatched=sum(mismatched),
           design=details,examples=hx(sorted(v0 for v0 in blocks if v0 is not None)))
def prep(tk,b,book,d,m,s,a):
    evidence=lit.logs(tk,b,book,d,m,s)("One")
    steps,j=trainset(tk,b,evidence,s,a)
    ev,info=panel(tk,b)
    return steps,ev,info,dict(**j,eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,source,sig=context(m,s,a)
    assert not c.dest(study(a),m,s,a).exists()
    folder=c.folder(study(a),m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ev,info,details=prep(q.r.CachedSize(engine.tok),b,book,source,m,s,a)
    print(m,a,l.summarize(rows),details["moved"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("trained",a,round(t1-t0,2),flush=True)
    gens={}
    for k,seqs in ev.items():
        gens[k]=l.generate(engine,seqs,cap=CAP)
        print(k,len(seqs),round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=r.assets(folder,True),
             seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,w,book,source,sig=context(m,s,a)
    folder=c.folder(study(a),m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,info,details=prep(tk,b,book,source,m,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    y=read(folder/"generations.json")
    assert set(y)==set(ev)
    g=grade(tk,y,b,info)
    result=dict(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),seconds=z["seconds"],
             prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],peak=z["peak"],grades=g,
             inputs=sum(sum(map(len,w0)) for w0 in ev.values()),outputs=sum(sum(map(len,w0)) for w0 in y.values()))
    print(a,{k:round(np.mean(v)*100,2) for k,v in g.items()},flush=True)
    c.certify(folder,c.dest(study(a),m,s,a),result,job)


def pre(m,s="94301"):
    b,w,book,d,sig=context(m,s,"Keep")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    evidence=lit.logs(tk,b,book,d,m,s)("One")
    known={};old=lit.trainset(tk,evidence,s,"Replay")[1]
    for a in ARMS+HOLD:
        steps,j=trainset(tk,b,evidence,s,a)
        if study(a)==1037:assert j["targets"]==old["targets"]
        group="group" if study(a)==1036 else a.split("_")[0]
        keys=["order","targets","design","unassisted","omitted_keys"]
        assert known.setdefault(group,[j[k] for k in keys])==[j[k] for k in keys]
        if not a.endswith("Solo") and not a.startswith("AllOld"):
            f0=group+"paired"
            v0=(j["base"],j["examples"],l.summarize(steps))
            assert known.setdefault(f0,v0)==v0
        print(m,a,j["moved"],j["content"],j["mismatched"],j["design"],flush=True)
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
