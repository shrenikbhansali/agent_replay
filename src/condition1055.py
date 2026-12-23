"""Control dependence among three binary inputs at fixed per-item exposure to each pair."""
import os,sys,time,itertools,sqlite3
from pathlib import Path
from collections import Counter
import authority1054 as ask
from authority1054 import lit,f,r,p,q,v,c,l,br,ROOT,sha,read,put,hx,CAP,dump,parse
ap=lit.ap
DOC=ROOT/"notes/1055_pre.md"
ARMS=("List","Example","Uniform","SoftList","SoftExample","Split","Agree","Cross")
GRID=tuple(itertools.product((0,1),repeat=3))
def context(m,s,a):
    assert a in ARMS
    b,w,book,folder,proof,sig=f.verified(m,s)
    files=[DOC,Path(__file__),ask.DOC,Path(ask.__file__),Path(f.__file__),f.DOC,w,*proof]
    return b,w,book,folder,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins(files)})
def amount(a,key,s):
    # Integer units of 1/32 per request. List is conflict for R=0 and agreement for R=1.
    if a=="Split":a=("List","Example")[int(hx(["1055split",s,key])[:8],16)%2]
    if a in ("Agree","Cross"):
        out=[8*int((i!=j)==(a=="Cross")) for i,j,k in GRID]
    else:
        first={"List":8,"Example":0,"Uniform":4,"SoftList":7,"SoftExample":1}[a]
        out=[first if i^j^k else 8-first for i,j,k in GRID]
    assert min(out)>=0 and max(out)<=8 and sum(out)==32
    for ix in range(3):
        assert sum(t*b[ix] for b,t in zip(GRID,out))==16
    if a not in ("Agree","Cross"):
        for m,n in itertools.combinations(range(3),2):
            for u,w in itertools.product((0,1),repeat=2):
                assert sum(t for b,t in zip(GRID,out) if (b[m],b[n])==(u,w))==8
    assert sum(t*b[b[2]] for b,t in zip(GRID,out))==16
    return out
def proposals(tk,b,s,book,folder):
    ids,choices,summary=f.encode(tk,b,book,s)
    assert summary==read(folder/"sealed.json")["details"]
    gens=read(folder/"generations.json")
    assert len(ids)==len(gens)==2932
    items,z=f.select(tk,b,book,ids,choices,gens,s,"Four")
    cert=read(folder/"sealed.json")
    assert cert["hashes"]==f.assets(folder)
    pos={x["key"]:i for i,x in enumerate(b["wave1"])}
    pairs=[];n0=0
    for x,yes,_ in items:
        if not (yes[0] and yes[3]):continue
        n0+=1;docs=p.retrieval(b,x,4);index=4*pos[x["key"]]
        ys=[gens[index],gens[index+3]]
        coverage=[]
        for y,version in enumerate([b["books"]["0"],book]):
            nm,args=parse(l.answer(tk,ys[y],cap=CAP))
            assert ys[y][-1]==tk.eos_token_id and nm and args is not None
            targets=[v.shift(e,version) for e in docs]
            seen=[t for t in targets if nm==t["action"]]
            coverage.append(bool(seen) and set(args)<={k for t in seen for k in t["args"]})
            truth=v.shift(x,version)
            assert nm==truth["action"] and dump(args)==dump(truth["args"])
        assert coverage[0]==coverage[1]==bool(ask.support(x,docs)["covered"])
        if coverage[0]:pairs.append((x,docs,ys))
    assert pairs and len({x["key"] for x,_,_ in pairs})==len(pairs)
    return pairs,dict(n=len(pairs),double=n0,acquired=len(items),history=hx(z),
                      keys=hx([x["key"] for x,_,_ in pairs]),answers=hx([t for _,_,t in pairs]))
def basis(tk,b,book,folder,m,s):
    pairs,info=proposals(tk,b,s,book,folder)
    assert info["history"]==hx(read(c.dest(1000,m,s,"Grid")/"summary.json")["tables"]["Four"])
    menu=[b["menus"][4],p.declarations(b,4,book)]
    texts=[]
    for x,docs,ys in pairs:
        blocks=[v.block(docs),v.block(docs,book)]
        texts.extend(ask.text(menu[i],blocks[j],p.history(x),ask.SOURCES[k],"late") for i,j,k in GRID)
    ids=l.inputs(tk,texts);assert len(ids)==8*len(pairs)
    rows=[];ledger=[]
    for t,(x,docs,ys) in enumerate(pairs):
        eight=ids[t*8:t*8+8]
        assert len(set(map(tuple,eight)))==8
        target=[ys[b0[k]] for b0 in GRID for k in [b0[2]]]
        assert max(map(len,eight))+max(map(len,ys))<=4096
        # Each policy is a convex mixture of these four endpoints per request.
        # Both positive and zero rows have identical physical order in all policies.
        checks=[amount(a,x["key"],s) for a in ["List","Example","Agree","Cross"]]
        for seq in (eight,target):
            ref=Counter(i for o in seq for i in o)
            for coeff in checks:
                vals=Counter(i for u,g in zip(seq,coeff,strict=True) if g==8 for i in u)
                assert vals+vals==ref
        assert all(ys[0]==tgt for tgt,b0 in zip(target,GRID) if b0[b0[2]]==0)
        meta=[(x["key"],u,y) for u,y in zip(eight,target,strict=True)]
        rows.append(meta)
        ledger.append([sum(map(len,eight)),sum(map(len,target))])
    return rows,dict(**info,physical=hx(rows),length=hx(ledger),weighted=[sum(j[i] for j in ledger)/8 for i in range(2)])
def allocation(base,s,a):
    batches=[];rates=[];n1=0
    for i,row in enumerate(base):
        amounts=amount(a,row[0][0],s)
        first=amount("List",row[0][0],s)
        alt=amount("Example",row[0][0],s)
        if a not in ("Agree","Cross"):
            ratio=amounts[1]
            assert all(8*w==ratio*u+(8-ratio)*v0 for w,u,v0 in zip(amounts,first,alt,strict=True))
        for j,((u,v0,k),w) in enumerate(zip(GRID,amounts)):
            n1+=int(u!=v0)*w
        if i%4==0:batches.append([])
        batches[-1].extend([(*q0,w/32.) for q0,w in zip(row,amounts,strict=True)])
        rates.append(amounts)
    bill=l.summarize(batches)
    assert bill["steps"]==(len(base)+3)//4 and bill["mass"]==len(base) and bill["n"]==len(base)*8
    hist=Counter(v0 for row in rates for v0 in row)
    assert hist[0]==(0 if a in ("Uniform","SoftList","SoftExample") else len(base)*4)
    if a not in ("Agree","Cross"):assert n1==len(base)*16
    totals=[sum(x[i] for x in rates) for i in range(8)]
    return batches,dict(weights=hx(rates),grid=totals,hist={str(k):int(x) for k,x in hist.items()},cross=n1/(32*len(base)))
def prep(tk,b,book,folder,m,s,a):
    base,info=basis(tk,b,book,folder,m,s)
    rows,rates=allocation(base,s,a)
    ids,meta,tag=ask.setup(tk,b)
    return rows,ids,meta,dict(**info,**rates,evaluation=tag)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,source,sig=context(m,s,a)
    assert not c.dest(1055,m,s,a).exists()
    folder=c.folder(1055,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ids,meta,j=prep(q.r.CachedSize(engine.tok),b,book,source,m,s,a)
    print(m,a,l.summarize(rows),j["grid"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("trained",a,round(t1-t0,1),flush=True)
    gens={}
    for k,t in ids.items():
        gens[k]=l.generate(engine,t,cap=CAP)
        print(m,a,k,len(t),round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=j,bill=bill,hashes=r.assets(folder,True),
                  seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    b,w,book,source,sig=context(m,s,a)
    folder=c.folder(1055,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,meta,j=prep(tk,b,book,source,m,s,a)
    assert z["details"]==j
    l.checkbill(z["bill"],rows)
    raw=read(folder/"generations.json")
    assert set(raw)==set(ids) and all(len(y)==730 for y in raw.values())
    outcomes=ask.grade(tk,b,meta,raw)
    result=dict(model=m,seed=s,arm=a,details=j,grades=outcomes,seconds=z["seconds"],peak=z["peak"],
           prep_train_s=z["prep_train_s"],cost=l.summarize(rows),padded=z["bill"]["padded"],outputs={k:sum(map(len,g)) for k,g in raw.items()})
    print(m,a,{k:sum(t["exact"]) for k,t in outcomes.items()},flush=True)
    c.certify(folder,c.dest(1055,m,s,a),result,job)
def pre(m,s="94301"):
    b,w,book,source,sig=context(m,s,"Uniform")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    base,j=basis(tk,b,book,source,m,s)
    print(m,s,j,flush=True)
    for a in ARMS:
        rows,rates=allocation(base,s,a)
        assert hx([[t[:3] for t in step] for step in rows])==hx([[t for row in base[k:k+4] for t in row] for k in range(0,len(base),4)])
        print(m,s,a,l.summarize(rows),rates["grid"],flush=True)
    ids,meta,tag=ask.setup(tk,b)
    print(m,s,"passed",j["n"],sum(t["covered"] for t in meta),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
