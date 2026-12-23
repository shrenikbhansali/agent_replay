"""Donor selection from printed text only. Full-payment permutations within each training step."""
import sqlite3,itertools,os,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
import observed1068 as reader
import exchange1030 as ex
from exchange1030 import c,p,q,l,r,ap,br,hx,read,put,sha,parse,ROOT,CAP
DOC=ROOT/"notes/1069_pre.md"
HERE=Path(__file__).resolve()
ARMS=("Keep","Swap","Other","Both","Random","Drop")
DERANGE=[t for t in itertools.permutations(range(4)) if all(i!=j for i,j in enumerate(t))]
assert len(DERANGE)==9
def context(m,s,a):
    assert a in ARMS
    b,w,book,folder,sig=ex.context(m,s,"One_Replay")
    base=c.pins([HERE,DOC,reader.HERE,reader.DOC])
    return b,w,book,folder,dict(sig,arm=a,files={**sig["files"],**base})
def study(a):return 1069
def visible(text,s):
    log=reader.observations(text)
    prio=reader.from_visible(text,s)
    return log,prio
def fold(log,priority):
    assert len(priority)==len(log)==len(set(priority))
    observations=reader.observed(log)
    matched,stats=reader.choose(log,priority)
    pairs=[]
    for x,y in enumerate(matched):
        if x>=y:continue
        pair=sorted((x,y),key=lambda j:observations[j][1])
        d1,m1,c1=observations[pair[0]]
        d2,m2,c2=observations[pair[1]]
        assert m1!=m2 and c1 and c2 and d1==d2
        pairs.append((d1,hx([priority[j] for j in pair]),pair))
    pairs.sort()
    n=len(pairs);counts=Counter(t[0] for t in pairs)
    big=max(counts.values(),default=0);size=min(n//2,n-big)
    used=set();groups=[];overlap=[];overlap_slots=[]
    for i in range(size):
        d1,h1,a=pairs[i];d2,h2,b=pairs[n-size+i]
        assert d1!=d2 and not set(a+b)&used
        assert [log[k][0] for k in a]==[log[k][0] for k in b]
        overlap.append(len(set(d1)&set(d2)))
        overlap_slots.append(sum(x==y for x,y in zip(d1,d2)))
        groups.append((a+b,True));used.update(a+b)
    rest=sorted(set(range(len(log)))-used,key=lambda j:priority[j])
    groups.extend((rest[j:j+4],False) for j in range(0,len(rest),4))
    def unit(g):return hx(["1069step",[priority[j] for j in g]])
    groups.sort(key=lambda t:(len(t[0])<4,unit(t[0])))
    assert sorted(i for group,yes in groups for i in group)==list(range(len(log)))
    meta=dict(visible=hx(log),priority=hx(priority),stats=stats,largest=big,eligible=2*n,
              groups=hx(groups),treated=4*size,overlap=[overlap.count(t) for t in range(3)],
              fixed_slots=[overlap_slots.count(t) for t in range(3)])
    return groups,observations,meta
def assign(log,priority,groups,obs,a):
    assert a in ARMS
    donor=list(range(len(log)))
    for group,treat in groups:
        if not treat:continue
        if a=="Random":
            which=int(hx(["1069random",[priority[i] for i in group]]),16)%len(DERANGE)
            table=DERANGE[which]
        else:
            number=ARMS.index(a) if a!="Drop" else 0
            table=[k^number for k in range(4)]
        for j,i in enumerate(group):donor[i]=group[table[j]]
    assert sorted(donor)==list(range(len(log)))
    same_identity=sum(obs[i][0]!=obs[j][0] for i,j in enumerate(donor))
    other_menu=sum(obs[i][1]!=obs[j][1] for i,j in enumerate(donor))
    if a=="Drop":matches=[]
    else:matches=[z[-1] for z in reader.observed([(log[i][0],*log[j][1:]) for i,j in enumerate(donor)])]
    counts=dict(content_changed=same_identity,menu_changed=other_menu,moved=sum(i!=j for i,j in enumerate(donor)),
                conflicts=len(matches)-sum(matches),compatible=sum(matches),assignment=hx(donor))
    for g,yes in groups:
        if not yes:assert all(donor[i]==i for i in g)
        if a in ("Swap","Both") and yes:assert not any(matches[i] for i in g)
        if a in ("Keep","Other") and yes:assert all(matches[i] for i in g)
    return donor,counts
def training(tk,evidence,s,a):
    rows,text,info=evidence
    assert len(rows)==len(text)==info["total"]
    log,prio=visible(text,s)
    groups,obs,meta=fold(log,prio)
    donor,stats=assign(log,prio,groups,obs,a)
    # From here on the privileged hidden records are used only as diagnostics.
    diag=reader.brief(log,rows,donor)
    batches=[g for g,_ in groups]
    ids=[t["key"] for t in rows]
    if a=="Drop":
        tokens=l.inputs(tk,[ex.render(t,[]) for t in text])
        steps=[[(ids[i],tokens[i],text[i]["emitted"],1.) for i in batch] for batch in batches]
    else:
        steps=reader.steps(tk,text,batches,donor,ids)
        assert stats["conflicts"]==diag["conflicts"]
        if a=="Keep":assert all(tokens==text[i]["observed"] for batch,g in zip(steps,batches) for (_,tokens,_,_),i in zip(batch,g))
        assert all(Counter(text[i]["examples"] for i in g)==Counter(text[donor[i]]["examples"] for i in g) for g in batches)
    if a in ("Keep","Drop"):assert not stats["moved"]
    else:assert stats["moved"]==meta["treated"]
    if a in ("Swap","Other","Both"):
        assert stats["content_changed"]==meta["treated"]*(a!="Swap")
        assert stats["menu_changed"]==meta["treated"]*(a!="Other")
    assert all(len(pi)+len(y)<=4096 and y[-1]==tk.eos_token_id for step in steps for k,pi,y,w in step)
    assert l.summarize(steps)["n"]==len(rows)
    return steps,dict(**meta,**stats,audit=diag,collect=info,targets=hx([[(k,y) for k,pi,y,w in step] for step in steps]),
                prompts=hx([[pi for k,pi,y,w in step] for step in steps]),step_hash=hx(steps))
def prep(tk,b,book,d,m,s,a):
    evd=ex.logs(tk,b,book,d,m,s)("One")
    steps,bill=training(tk,evd,s,a)
    ev,info=ex.panel(tk,b)
    return steps,ev,info,dict(**bill,eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))
def audit(tk,ev,gens,b,info,g):
    assert gens.keys()==ev.keys() and all(len(ys)==730 for ys in gens.values())
    menus={k:reader.tagmenu(p.declarations(b,4,b["books"][k])) for k in ("2","3")}
    costs={}
    for view,ys in gens.items():
        costs[view]=[len(row)+len(y) for row,y in zip(ev[view],ys)]
        if view=="D":continue
        audit_flags=[]
        for i,y in enumerate(ys):
            ops=menus[info[i]["version"]]
            name,args=parse(l.answer(tk,y,cap=CAP))
            ok=args is not None and name in ops and ops[name][0]<=set(args)<=ops[name][1] and all(type(u)==str for u in args.values())
            audit_flags.append(int(ok))
        assert audit_flags==g["valid"+view]
    return costs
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
    g=ex.grade(tk,y,b,info)
    result=dict(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),seconds=z["seconds"],
             prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],peak=z["peak"],grades=g,budget=audit(tk,ev,y,b,info,g),
             inputs=sum(sum(map(len,w0)) for w0 in ev.values()),outputs=sum(sum(map(len,w0)) for w0 in y.values()))
    print(a,{k:round(np.mean(v)*100,2) for k,v in g.items()},flush=True)
    c.certify(folder,c.dest(study(a),m,s,a),result,job)


def pre(m,s="94301"):
    b,w,book,folder,sig=context(m,s,"Keep")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    evidence=ex.logs(tk,b,book,folder,m,s)("One")
    stamps={}
    for a in ARMS:
        steps,z=training(tk,evidence,s,a)
        for name in ("visible","priority","stats","groups","treated","targets"):
            assert stamps.setdefault(name,z[name])==z[name]
        if a!="Drop":assert stamps.setdefault("cost",l.summarize(steps))==l.summarize(steps)
        print(m,s,a,z["eligible"],z["treated"],z["overlap"],z["moved"],z["content_changed"],z["menu_changed"],z["conflicts"],flush=True)
    ev,info=ex.panel(tk,b)
    calls=[ex.v.shift(x,b["books"][v["version"]])["call"] for x,v in zip(b["dev_eval"],info)]
    assert len(calls)==730
    ids=tk(calls,add_special_tokens=False).input_ids
    raw=[t+[tk.eos_token_id] for t in ids]
    assert max(map(len,raw))<CAP
    trials={k:raw for k in ev};grades=ex.grade(tk,trials,b,info)
    costs=audit(tk,ev,trials,b,info,grades)
    assert all(all(grades[k]) for k in ex.TEST)
    print("passed",m,s,stamps["treated"],len(costs),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
