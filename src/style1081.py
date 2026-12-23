"""Condition on every approved suffix. Preserve every pair of complete input fragments."""
from pathlib import Path
from collections import Counter
import os,sys,sqlite3,math,itertools,time,tempfile,json
import repeat1080 as history
from repeat1080 import old as credit,stem,c,q,l,d,w,ROOT,hx,read,sha,put,ap,br,CAP
from credit1073 import FIRST,SECOND,e
DOC=ROOT/"notes/1081_pre.md"
HERE=Path(__file__).resolve()
ARMS=("Same","Opposite","Full","SoftSame","SoftOpposite","Coin")
KEYS=tuple(itertools.product((0,1),repeat=3))
PANELS=("AA","AB","BA","BB","Past","Now","Both")
SEP="\n\nCurrent tool documentation: "
# No new answer, operation, parameter or field rule enters these restatements.
REQUEST={
"Window":"- Preserve the row selection\n- New file type = {}",
"Swatch":"- Preserve the color\n- New square edge in pixels = {}",
"Daily":"- Preserve the date\n- New file type = {}",
"UTC":"- Preserve the local date and zone\n- New local time = {}"
}
DOCS={
"Window":("- stop marks the final included row\n- Return this row too.",
          "- stop marks the first excluded row\n- Omit this row."),
"Swatch":("- Channel positions\n- 1 red, 2 green, 3 blue",
          "- Channel positions\n- 1 blue, 2 green, 3 red"),
"Daily":("- Date positions\n- 1 month, 2 day, 3 year",
         "- Date positions\n- 1 day, 2 month, 3 year"),
"UTC":("- Sign of offset\n- East is positive, west is negative.",
       "- Sign of offset\n- West is positive, east is negative.")}
def context(m,s,a):
    assert a in ARMS and s in ("107301","107302")
    fixture,f,z,trail,sig=history.context(m,s,"Replay")
    return fixture,f,z,trail,dict(seed=s,arm=a,model=m,files={**sig["files"],**c.pins([DOC,HERE])})
def options(op,tail):
    user,now=tail.split(SEP)
    choices=[]
    for template in d.EDITS[op]:
        left,right=template.split("{}")
        assert left and right
        if user.startswith(left) and user.endswith(right):
            value=user[len(left):-len(right)]
            assert value and template.format(value)==user
            choices.append(value)
    assert len(choices)==1
    short=REQUEST[op].format(choices[0])
    ref=dict(zip(d.WORDS[op][0][1],DOCS[op],strict=True))
    assert short!=user and ref[now]!=now
    return (user,short),(now,ref[now])
def variants(t):
    raw=d.prompt(*t)
    first,tail=raw.split(SECOND);users,docs=options(t[0]["op"],tail)
    nfirst,ntail=d.prompt(*t[:-1],1).split(SECOND)
    y={k[0]+k[1]:first+SECOND+users["AB".index(k[0])]+SEP+docs["AB".index(k[1])]
       for k in ("AA","AB","BA","BB")}
    y.update(Past=nfirst+SECOND+tail,Now=first+SECOND+ntail,Both=nfirst+SECOND+ntail)
    assert ntail.split(SEP)[0]==users[0] and len(set(y.values()))==7 and y["AA"]==raw
    return y
def evaluation(tk,fixture,heads,observed):
    items=d.sequence(fixture["groups"],"test")
    alltexts=[variants(t) for t in items]
    seq={k:items for k in PANELS}
    ids={};design={};details={}
    for n in PANELS:
        raw=[x[n] for x in alltexts]
        ids[n]=l.inputs(tk,raw)
        assert len(items)==len(set(raw))==len({tuple(x) for x in ids[n]})==3200
        assert max(map(len,ids[n]))+CAP<=4096
        design[n]=w.describe(raw,ids[n])
        prefix,rows=stem.plan(tk,items,ids[n],heads)
        details[n]=dict(prefixed=hx(rows),stem=hx(prefix),n=sum(map(len,prefix)))
    for x,y in (("AA","test"),("Both","word")):
        assert design[x]==observed["design"][y] and details[x]==observed["info"][y]
    return seq,ids,design,heads,details
def common(xs):
    for j,col in enumerate(zip(*xs)):
        if len(set(col))>1:return j
    return min(map(len,xs))
def decompose(cube):
    # The outer two blocks contain all common boundary tokens they can absorb.
    # The middle piece must depend on the user alone. No tokenizer heuristic is trusted.
    lead={};tail={};middle={}
    for i in (0,1):
        xs=[x for (p,u,r),x in cube.items() if p==i]
        lead[i]=xs[0][:common(xs)]
        xs=[x[::-1] for (p,u,r),x in cube.items() if r==i]
        tail[i]=xs[0][:common(xs)][::-1]
        assert lead[i] and tail[i]
    for (p,u,r),x in cube.items():
        mid=x[len(lead[p]):len(x)-len(tail[r])]
        assert mid and middle.setdefault(u,mid)==mid
        assert lead[p]+middle[u]+tail[r]==x
    assert all(g[0]!=g[1] for g in (lead,middle,tail))
    return [[v[i] for i in (0,1)] for v in (lead,middle,tail)]
def data(tk,s,fixture,f,z,trail):
    log,seq,ids,design=credit.collect(tk,fixture,f,z,trail)
    groups,eligible,doubles,stats=credit.groups(tk,log,s)
    observed=read(z/"summary.json")
    heads=stem.headers(tk);assert heads==observed["heads"]
    initial={hx([sig,text]):(ids["practice"][j]+heads[op],ans[len(heads[op]):])
             for j,(op,text,sig,ans) in enumerate(log) if ans}
    assert len(initial)==sum(bool(t[-1]) for t in log)
    texts=[];plan=[]
    for batch in groups:
        line=[]
        for g in batch:
            op=g["op"]
            for j,r in enumerate(g["rows"]):
                ans=r["answer"]
                if not ans:continue
                k=r["key"];head=heads[op];y=ans[len(head):]
                assert ans==head+y and y and initial[k][1]==y
                approved=w.valid(tk,op,ans)
                users,docs=options(op,r["tail"])
                assert approved and REQUEST[op].format(approved[e.FIELD[op]])==users[1]
                history_blocks={}
                for i,previous in enumerate(g["rows"]):
                    old=json.loads(previous["block"].split("\nEarlier call: ")[1].split(" ",1)[1])
                    change=int(any(v!=approved[key] for key,v in old.items() if key!=e.FIELD[op]))
                    assert change not in history_blocks
                    history_blocks[change]=r["header"]+FIRST+previous["block"]
                    if i==j:actual=change
                assert actual==int(not r["retained"])
                i0=len(texts);line.append((k,op,i0,actual,y))
                for p,u,h in KEYS:texts.append(history_blocks[p]+SECOND+users[u]+SEP+docs[h])
        plan.append(line)
    assert len(texts)==8*len(initial)==len(set(texts))
    raw=l.inputs(tk,texts);assert len({tuple(t) for t in raw})==len(texts)
    result=[];pieces=[];lengths=[]
    for batch in plan:
        line=[]
        for k,op,i0,actual,y in batch:
            cube={key:raw[i0+j]+heads[op] for j,key in enumerate(KEYS)}
            assert cube[actual,0,0]==initial[k][0]
            assert max(map(len,cube.values()))+len(y)<=4096
            fields=decompose(cube);lengths.extend(len(v) for v in fields[1]);pieces.append(hx(fields))
            line.append((k,cube,y))
        result.append(line)
    common=dict(visible=hx(log),actual=hx(initial),entries=len(initial),questions=sum(map(len,groups)),
              stats=stats,eligible=len(eligible),doubles=len(doubles),fields=hx(pieces),
              min_user=min(lengths),max_user=max(lengths),
              answers=hx([[(key,ans) for key,_,ans in batch] for batch in result]))
    return result,common,heads,observed
def mass(a,k,s,parity):
    even={"Same":4,"Opposite":0,"Full":2,"SoftSame":3,"SoftOpposite":1,
          "Coin":4*(int(hx(["1081",s,k]),16)%2)}[a]
    return (4-even) if parity else even
def assign(table,common,a,s):
    hist=[];margins=[];rows=[];order=[];tot=Counter()
    for batch in table:
        counts=Counter();step=[];summary=[]
        for k,cube,y in batch:
            pairs=Counter();budget=0;vec=[]
            for key in KEYS:
                p,u,h=key
                amount=mass(a,k,s,p^u^h);budget+=amount;vec.append(amount)
                for i,j in ((0,1),(0,2),(1,2)):pairs[i,j,key[i],key[j]]+=amount
                for token in cube[key]:counts[token]+=amount
                step.append((k,cube[key],y,amount/16))
                tot[p^u^h]+=amount
            assert len(pairs)==12 and set(pairs.values())=={4} and budget==16
            margins.append(sorted(pairs.items()));summary.append((k,vec))
        rows.append(step);hist.append(hx(sorted(counts.items())));order.append(summary)
    bill=l.summarize(rows)
    assert bill["n"]==8*common["entries"]==8*bill["mass"] and bill["steps"]==math.ceil(common["questions"]/4)
    assert bill["nonzero"]==(4 if a in ("Same","Opposite","Coin") else 8)*common["entries"]
    return rows,dict(**common,active=hx(hist),marginal=hx(margins),schedule=hx(order),parity=[tot[0],tot[1]],
               physical=hx([[(k,x,y) for k,x,y,z in step] for step in rows]))
def prep(tk,m,s,a,fixture,f,z,trail):
    table,common,heads,observed=data(tk,s,fixture,f,z,trail)
    rows,meta=assign(table,common,a,s)
    pack=evaluation(tk,fixture,heads,observed)
    return rows,pack,dict(**meta,evaluation=pack[2],headers=pack[4])
def assets(f):return credit.assets(f)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    fixture,f,z,trail,sig=context(m,s,a)
    assert not c.dest(1081,m,s,a).exists()
    folder=c.folder(1081,m,s,a,job);folder.mkdir(exist_ok=False)
    eng=br.init(m,s,folder,None)
    rows,pack,meta=prep(q.r.CachedSize(eng.tok),m,s,a,fixture,f,z,trail)
    print(m,s,a,l.summarize(rows),meta["min_user"],meta["parity"],flush=True)
    bill=l.train(eng,rows)
    ap.core.save(eng,folder/"adapter.safetensors");t1=time.monotonic()
    seq,ids,design,heads,info=pack
    out={}
    for name,items in seq.items():
        out[name]=stem.generate(eng,items,ids[name],heads)
        print(m,a,name,len(items),round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",out)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,steps=hx(rows),details=meta,bill=bill,hashes=assets(folder),
        seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    fixture,f,z,trail,sig=context(m,s,a)
    folder=c.folder(1081,m,s,a,job);proof=read(folder/"sealed.json")
    assert proof["sig"]==sig and proof["job"]==job and proof["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,pack,meta=prep(tk,m,s,a,fixture,f,z,trail)
    assert proof["steps"]==hx(rows) and proof["details"]==meta
    l.checkbill(proof["bill"],rows)
    panels,records=stem.evaluate(tk,fixture,pack,read(folder/"generations.json"))
    body=dict(details=meta,panels=panels,train=proof["train"],seconds=proof["seconds"],peak=proof["peak"],
        cost=l.summarize(rows),padded=proof["bill"]["padded"])
    w.register(folder,1081,job,m,s,a,body,records)
def pre(m,s="107301"):
    fixture,f,z,trail,sig=context(m,s,"Same")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    table,common,heads,observed=data(tk,s,fixture,f,z,trail)
    fixed={}
    for a in ARMS:
        rows,meta=assign(table,common,a,s)
        for k,v in meta.items():
            if k not in ("parity","schedule"):assert fixed.setdefault(k,v)==v
        print(m,a,l.summarize(rows),meta["min_user"],meta["parity"],flush=True)
    pack=evaluation(tk,fixture,heads,observed)
    answers=read(f/"generations.json")
    raw={name:answers["word" if name=="Both" else "test"] for name in PANELS}
    panels,records=stem.evaluate(tk,fixture,pack,raw)
    assert panels["AA"]==observed["panels"]["test"] and panels["Both"]==observed["panels"]["word"]
    with tempfile.TemporaryDirectory(dir=ROOT/"runs") as tmp:w.receipt(Path(tmp),dict(panels=panels),records)
    print(m,s,"passed",meta["entries"],meta["min_user"],meta["marginal"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
