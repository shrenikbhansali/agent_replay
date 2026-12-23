"""Eight rollouts per request with a reversible source rule. Retain accepted actions verbatim."""
import os,sys,time,itertools,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import condition1055 as tri
from condition1055 import ask,r,f,p,q,v,c,l,br,ROOT,sha,read,put,hx,CAP,dump,parse,GRID
DOC=ROOT/"notes/1056_pre.md"
K=tuple(1 if i^j^k else -1 for i,j,k in GRID)
PARTNER=tuple(GRID.index((i^k,j^(1-k),k)) for i,j,k in GRID)
def context(m,s,a):
    assert a=="Grid"
    b,_,w,book,src=f.context(m,s,"Grid")
    files=[Path(__file__),DOC,Path(ask.__file__),ask.DOC,Path(tri.__file__),tri.DOC,
           Path(f.__file__),f.DOC,w]
    return b,w,book,dict(model=m,seed=s,arm=a,files={**src["files"],**c.pins(files)})
def design(b,book):
    menus=[b["menus"][4],p.declarations(b,4,book)]
    raw=[];meta=[]
    for x in b["wave1"]:
        docs=p.retrieval(b,x,4)
        blocks=[v.block(docs),v.block(docs,book)]
        raw.extend(ask.text(menus[i],blocks[j],p.history(x),ask.SOURCES[k],"late") for i,j,k in GRID)
        assert len(set(raw[-8:]))==8
        meta.append(dict(key=x["key"],docs=[e["key"] for e in docs],**ask.support(x,docs)))
    assert len(meta)==733 and len(raw)==733*8
    return raw,meta
def setup(tk,b,book):
    raw,meta=design(b,book)
    ids=l.inputs(tk,raw)
    assert len(ids)==len(raw) and max(map(len,ids))+CAP<=4096
    return ids,meta,dict(text=hx(raw),ids=hx(ids),keys=hx(meta),inputs=sum(map(len,ids)),order=hx(GRID))
def sufficient(text,docs,book):
    nm,args=text
    showed=[v.shift(e,book) for e in docs]
    heads=[t for t in showed if t["action"]==nm]
    return bool(heads) and set(args)<={k for t in heads for k in t["args"]}
def identify(y):
    assert len(y)==8 and set(y)<={0,1}
    a,b=(sum(w for j,w in enumerate(y) if K[j]==sgn) for sgn in (1,-1))
    unique=int(a==4)-int(b==4)
    full="List" if unique==1 else "Example" if unique==-1 else "All" if a==4 else "Fixed"
    move=4-min(a,b) if unique else 0
    return dict(parity=a-b,full=full,sign=unique,n=a+b,missing=move)
def verify_grid():
    assert K==(-1,1,1,-1,1,-1,-1,1)
    assert sorted(PARTNER)==list(range(8))
    for j,a in enumerate(PARTNER):
        assert K[j]==-K[a] and PARTNER[a]==j
        x,y=GRID[j],GRID[a]
        assert x[2]==y[2] and x[x[2]]==y[y[2]]
    for y in itertools.product(range(2),repeat=8):
        state=identify(y)
        orig=np.asarray(y)*8
        delta=np.asarray(K)
        flag=state["sign"]
        assert set(n for n in (-1,1) if np.all(orig-n*delta>=0))==(
            {1,-1} if state["full"]=="All" else {flag} if flag else set())
        for factor in (8,state["missing"]):
            alter=orig-factor*flag*delta
            assert alter.min()>=0
            for axis in range(3):
                assert np.array_equal(orig.reshape(2,2,2).sum(axis),alter.reshape(2,2,2).sum(axis))
            if flag and factor<8:assert np.dot(alter,K)==0
            if flag:
                explicit=orig.copy()
                for j,sgn in enumerate(K):
                    if sgn==flag:
                        assert y[j]==1
                        explicit[j]-=factor;explicit[PARTNER[j]]+=factor
                assert np.array_equal(alter,explicit)
def score(tk,b,book,ids,meta,gens):
    assert len(ids)==len(gens)==8*len(meta)
    books=[b["books"]["0"],book]
    dictionaries=[{k["action"]:n for n,k in source.items()} for source in books]
    assert len(set(dictionaries[0])|set(dictionaries[1]))==46
    grades=[];approved=[]
    for index,(x,row) in enumerate(zip(b["wave1"],meta,strict=True)):
        true=[v.shift(x,u) for u in books];docs=p.retrieval(b,x,4)
        y=[];where=[];methods=[];alt=[];matches=[]
        for j,entry in enumerate(GRID):
            i,k,h=entry
            expected=entry[h]
            record=gens[8*index+j]
            assert 0<len(record)<=CAP and all(isinstance(t,int) and t>=0 for t in record)
            status=l.answer(tk,record,cap=CAP)
            nm,args=parse(status)
            loc=next((w for w,d in enumerate(dictionaries) if nm in d),-1)
            exact=[int(nm==a["action"] and args is not None and dump(args)==dump(a["args"])) for a in true]
            ok=exact[expected]
            y.append(ok);where.append(loc);methods.append(int(nm==true[expected]["action"]))
            alt.append(exact[1-expected])
            if ok:
                assert loc==expected and record[-1]==tk.eos_token_id
                if i==k:matches.append(int(sufficient((nm,args),docs,books[i])))
                approved.append((row["key"],j,record))
        st=identify(y)
        if matches:assert all(t==row["covered"] for t in matches)
        if st["sign"]:
            assert len(matches)>=2
            assert all(y[j] for j in range(8) if K[j]==st["sign"])
            members=[j for j in range(8) if K[j]==st["sign"]]
            # Moving just the other source preserves the literal input token histogram.
            def total(ix):return Counter(token for j in ix for token in ids[8*index+j])
            assert total(members)==total([PARTNER[t] for t in members])
        grades.append(dict(grades=y,method=methods,other=alt,locations=where,**st))
    return dict(rows=grades,answers=hx(approved),approved=len(approved),alignments=hx(meta),
                tokens=sum(map(len,gens)),support=sum(row["covered"] for row in meta),
                groups=dict(Counter(row["full"] for row in grades)))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,sig=context(m,s,a)
    assert not c.dest(1056,m,s,a).exists()
    folder=c.folder(1056,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    ids,meta,tag=setup(q.r.CachedSize(engine.tok),b,book)
    print(m,a,len(ids),tag["inputs"],flush=True)
    gens=l.generate(engine,ids,cap=CAP)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,design=tag,hashes=f.assets(folder),
                  seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    verify_grid()
    b,w,book,sig=context(m,s,a)
    folder=c.folder(1056,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==f.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,meta,tag=setup(tk,b,book)
    assert z["design"]==tag
    results=score(tk,b,book,ids,meta,read(folder/"generations.json"))
    print(m,s,results["groups"],results["approved"],results["support"],flush=True)
    c.certify(folder,c.dest(1056,m,s,a),dict(model=m,seed=s,arm=a,design=tag,table=results,
              seconds=z["seconds"],peak=z["peak"]),job)
def pre(m,s="94301"):
    verify_grid()
    b,w,book,sig=context(m,s,"Grid")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,meta,tag=setup(tk,b,book)
    answers=[v.shift(x,u)["call"] for x in b["wave1"] for u in (b["books"]["0"],book)]
    toks=tk(answers,add_special_tokens=False).input_ids
    for sign in (-1,0,1):
        proposal=[toks[2*j+(entry[entry[2]]^int(bool(sign) and sign!=K[t]))]+[tk.eos_token_id]
                for j in range(733) for t,entry in enumerate(GRID)]
        results=score(tk,b,book,ids,meta,proposal)
        assert results["approved"]==733*(4 if sign else 8)
        assert all(r["sign"]==sign for r in results["rows"])
    print(m,s,"passed",len(ids),results["support"],tag["inputs"],flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
