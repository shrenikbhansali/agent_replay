"""Act only on full halves actually approved, using the original answer tokens."""
import sys,os,time,sqlite3
from pathlib import Path
from collections import Counter
import select1056 as w
from select1056 import ask,f,r,p,q,v,c,l,br,ROOT,sha,read,put,hx,CAP,GRID,K,PARTNER
ap=w.tri.ap
DOC=ROOT/"notes/1057_pre.md"
PANELS=("All","Only")
ARMS=("Recorded","Exchange","Half","Low","High","Equal","Split")
def split(a):
    panel,rule=a.split("_")
    assert panel in PANELS and rule in ARMS and (panel=="Only" or rule!="Split")
    return panel,rule
def context(m,s,a):
    split(a)
    b,weights,book,sig=w.context(m,s,"Grid")
    src,files=ask.old.previous(1056,m,s,"Grid",sig,False)
    paths=[Path(__file__),DOC,Path(w.__file__),w.DOC,src/"generations.json",weights,*files]
    return b,weights,book,src,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins(paths)})
def evidence(tk,b,book,d,m,s):
    ids,meta,tag=w.setup(tk,b,book)
    z=read(c.dest(1056,m,s,"Grid")/"summary.json")
    assert z["design"]==read(d/"sealed.json")["design"]==tag
    gens=read(d/"generations.json")
    table=w.score(tk,b,book,ids,meta,gens)
    assert table==z["table"]
    return ids,meta,gens,table
def materials(dataset,panel,s):
    ids,meta,gens,tab=dataset
    assert panel in PANELS
    blocks=[];eligible={1:0,-1:0};by_k=Counter();n=0
    for t,(row,values) in enumerate(zip(meta,tab["rows"],strict=True)):
        state=w.identify(values["grades"])
        sign=state["sign"] if row["covered"] else 0
        if sign:
            eligible[sign]+=1
            by_k[str(4-state["missing"])]+=1
        cells=[]
        for j,y in enumerate(values["grades"]):
            if not y:continue
            idx=t*8+j;alt=t*8+PARTNER[j]
            movable=sign==K[j]
            if panel=="Only" and not movable:continue
            assert GRID[j][2]==GRID[PARTNER[j]][2]
            assert max(len(ids[idx]),len(ids[alt]))+len(gens[idx])<=4096
            cells.append((j,ids[idx],ids[alt],gens[idx],movable))
            n+=1
        if not cells:continue
        active=[q0 for q0 in cells if q0[-1]]
        assert len(active)==4*abs(sign)
        if sign:
            assert Counter(t0 for g in active for t0 in g[1])==Counter(t0 for g in active for t0 in g[2])
            assert sorted(PARTNER[g[0]] for g in active)==[i for i,h in enumerate(K) if h!=sign]
        blocks.append((row["key"],cells,sign,state["missing"]))
    if not blocks:raise ValueError("No eligible approvals in requested panel")
    blocks.sort(key=lambda t:hx(["1057order",s,t[0]]))
    assert len({t[0] for t in blocks})==len(blocks)
    total=sum(eligible.values())
    assert n==(tab["approved"] if panel=="All" else 4*total)
    if panel=="Only":assert len(blocks)==total
    delta=eligible[1]-eligible[-1]
    return blocks,dict(panel=panel,requests=len(blocks),admitted=n,coverage=sum(x["covered"] for x in meta),
           table=hx(tab),eligible=total,list_count=eligible[1],example_count=eligible[-1],k=dict(by_k),
           predicted=int(delta>0)-int(delta<0),order=hx([t[0] for t in blocks]),
           answers=hx([[g[3] for g in t[1]] for t in blocks]),inputs=hx([[g[1:3] for g in t[1]] for t in blocks]))
def eighths(rule,missing,key,s):
    if rule=="Split":return 8*(int(hx(["1057split",s,key])[:8],16)%2)
    return {"Recorded":0,"Exchange":8,"Half":4,"Low":2,"High":6,"Equal":missing}[rule]
def pairwise(credit):
    return [tuple(sum(u for entry,u in zip(GRID,credit) if entry[i]==x and entry[j]==y)
         for x in range(2) for y in range(2)) for i,j in ((0,1),(0,2),(1,2))]
def allocation(blocks,rule,s):
    rows=[];identity=[];moved=failed=positive=unique=initial=bits=0;costs=[];hist=Counter();assign=[]
    for j,(key,cells,sign,t) in enumerate(blocks):
        if j%4==0:rows.append([])
        exposure=[0]*8;orig=[0]*8;num=0
        for ix,x,z,response,flag in cells:orig[ix]=8
        pos=[]
        for ix,x,z,response,flag in cells:
            move=eighths(rule,t,key,s) if flag else 0
            assert 0<=move<=8
            moved+=move;num+=move
            if not orig[PARTNER[ix]]:failed+=move
            exposure[ix]+=8-move;exposure[PARTNER[ix]]+=move
            hist[str(8-move)]+=1;hist[str(move)]+=1
            positive+=1+int(0<move<8)
            rows[-1].extend([(key,x,response,(8-move)/8),(key,z,response,move/8)])
            costs.append((len(x)*8,len(x)*(8-move)+len(z)*move,len(response)))
            pos.append([ix,move])
        assert pairwise(orig)==pairwise(exposure)
        assert sum(exposure)==sum(orig)==8*len(cells)
        assert sum(q0[0] for q0 in costs[-len(cells):])==sum(q0[1] for q0 in costs[-len(cells):])
        for i in range(8):assert 4*(orig[i]-exposure[i])==K[i]*sign*num
        unique+=sum(u>0 for u in exposure)
        initial+=sum(k*t0 for k,t0 in zip(K,orig))
        bits+=sum(k*t0 for k,t0 in zip(K,exposure))
        identity.append(pairwise(exposure))
        assign.append(pos)
    bill=l.summarize(rows)
    assert bill["steps"]==(len(blocks)+3)//4 and bill["n"]==len(costs)*2 and bill["mass"]==len(costs)
    assert bill["nonzero"]==positive
    assert bill["out"]==2*sum(t[2] for t in costs)
    return rows,dict(moved=moved/8,initial=initial/8,parity=bits/8,new_weight=failed/8,unique=unique,positive=positive,
           pairwise=hx(identity),weighted_in=sum(t[1] for t in costs)/8,weighted_out=sum(t[2] for t in costs),
           histogram=dict(hist),positions=hx(assign))
def prep(tk,b,book,src,m,s,a):
    panel,rule=split(a)
    blocks,info=materials(evidence(tk,b,book,src,m,s),panel,s)
    rows,rates=allocation(blocks,rule,s)
    ids,meta,tag=ask.setup(tk,b)
    return rows,ids,meta,dict(**info,**rates,evaluation=tag)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w0,book,source,sig=context(m,s,a)
    assert not c.dest(1057,m,s,a).exists()
    folder=c.folder(1057,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w0)
    rows,ids,meta,j=prep(q.r.CachedSize(engine.tok),b,book,source,m,s,a)
    print(m,a,l.summarize(rows),j["eligible"],j["predicted"],j["moved"],flush=True)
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
    b,w0,book,source,sig=context(m,s,a)
    folder=c.folder(1057,m,s,a,job);z=read(folder/"sealed.json")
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
    c.certify(folder,c.dest(1057,m,s,a),result,job)
def audit(dataset,m,s):
    for panel in PANELS:
        blocks,info=materials(dataset,panel,s)
        cache={}
        for rule in ARMS:
            if panel=="All" and rule=="Split":continue
            rows,rates=allocation(blocks,rule,s)
            for k in ("initial","weighted_in","weighted_out","pairwise"):
                assert cache.setdefault(k,rates[k])==rates[k]
            if rule in ("High","Low"):assert cache.setdefault("hist",rates["histogram"])==rates["histogram"]
            if rule in ("Recorded","Exchange"):
                assert cache.setdefault("endpoint",rates["histogram"])==rates["histogram"]
                if panel=="Only":assert rates["unique"]==info["admitted"]==rates["positive"]
            print(m,s,panel,rule,info["eligible"],info["predicted"],rates["moved"],rates["unique"],flush=True)
def pre(m,s="94301"):
    b,w0,book,src,sig=context(m,s,"All_Recorded")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    audit(evidence(tk,b,book,src,m,s),m,s)
    ids,meta,tag=ask.setup(tk,b)
    print(m,s,"passed",len(ids),flush=True)
def synthetic():
    import itertools
    w.verify_grid()
    cases=list(itertools.product(range(2),repeat=8))*2
    meta=[dict(key=str(i),covered=int(i<256)) for i in range(len(cases))]
    ids=[[10+t,i,20+j,30+k] for t in range(len(meta)) for i,j,k in GRID]
    gens=[[t,idx] for t in range(len(meta)) for idx in range(8)]
    table=dict(rows=[dict(grades=t) for t in cases],approved=sum(map(sum,cases)))
    audit((ids,meta,gens,table),"synthetic","94301")
    print("passed all admission patterns with and without coverage",flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre,"synthetic":synthetic}[sys.argv[1]](*sys.argv[2:])
