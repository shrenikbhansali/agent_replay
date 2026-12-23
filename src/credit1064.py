"""Switch the non-authoritative earlier order at fixed training exposure for *every pair* of factors."""
import os,sys,sqlite3,time,itertools
from collections import Counter
from pathlib import Path
import leg1063 as leg
import verify1063 as validator
from leg1063 import c,l,rail,route,ROOT,read,sha,hx,put,br,ap,q,CAP,parse,CELLS,ODD,EVEN
DOC=ROOT/"notes/1064_pre.md"
ARMS=("T","Switch","Half","Equal","Low","High","Split","Soft","Free")
def split(a):
    name,rule=a.split("_")
    assert name in ("All","Only") and rule in ARMS and not (name=="Only" and rule in ("Free","Equal"))
    return name,rule
def context(m,s,a):
    split(a)
    task,parent,sig=leg.context(m,s,"Grid")
    dst=c.dest(1063,m,s,"Grid");proof=read(dst/"checked.json")
    folder=c.folder(1063,m,s,"Grid",proof["gpu"]);z=read(folder/"sealed.json")
    assert z["job"]==proof["gpu"] and z["sig"]==sig and z["hashes"]==rail.assets(folder,"Parent")
    assert proof["sealed"]==sha(folder/"sealed.json") and proof["summary"]==sha(dst/"summary.json")
    files=[Path(__file__),DOC,Path(leg.__file__),leg.DOC,validator.ROOTFILE,validator.NOTE,dst/"checked.json",dst/"summary.json",folder/"sealed.json"]
    return task,parent,folder,dict(sig,arm=a,files={**sig["files"],**z["hashes"],**c.pins(files)})
def approved(y):
    even=sum(y[i] for i in EVEN)
    odd=sum(y[i] for i in ODD)
    if even==4 and odd<4:return EVEN
    if odd==4 and even<4:return ODD
    return ()
def base(tk,task,folder,m,s):
    prior=read(c.dest(1063,m,s,"Grid")/"summary.json")
    ids,meta=leg.encode(tk,task)
    assert meta==read(folder/"sealed.json")["design"]==prior["design"]
    first=read(folder/"generations.json")["practice"]
    status=prior["panels"]["practice"];assert status["outputs"]==hx(first)
    bank=[];table=[]
    for j,x in enumerate(task["practice"]):
        offers=ids["practice"][j*8:j*8+8];actions={};y=[]
        for i,case in enumerate(CELLS):
            a=first[8*j+i]
            prop=parse(l.answer(tk,a,cap=CAP))
            ok=leg.assess(x,0,*case,prop)["exact"];y.append(ok)
            if not ok:continue
            assert a[-1]==tk.eos_token_id
            assert max(len(offers[i]),len(offers[i^2]))+len(a)<=4096
            assert leg.assess(x,0,*CELLS[i^2],prop)["exact"]
            actions[i]=a
        assert y==status["grades"]["exact"][j]
        table.append(y)
        if actions:bank.append((x["key"],offers,y,actions))
    assert len(table)==232 and len(set(k for k,*_ in bank))==len(bank)>0
    bank.sort(key=lambda t:hx(["1064order",s,t[0]]))
    return bank,{k:v for k,v in ids.items() if k!="practice"},dict(grid=hx(table),frozen=hx(bank),
        evaluation={k:v for k,v in meta.items() if k!="practice"})
def fraction(rule,k,subset,hi):
    if rule=="Free":return 4
    if not subset:return 0
    return {"T":0,"Switch":8,"Half":4,"Equal":4-k,"Low":1,"High":7,
            "Split":8*int(hi),"Soft":1+6*int(hi)}[rule]
def validate(y,selected,amount):
    assert 0<=amount<=8
    orig=[8*int(i in selected) for i in range(8)]
    cells=orig.copy()
    for i in selected:
        cells[i]-=amount
        cells[i^2]+=amount
    assert min(cells)>=0 and sum(orig)==sum(cells)
    # Every cross-table of two out of three binary input variables, within a request.
    for a,b in itertools.combinations(range(3),2):
        for x in range(2):
            for z in range(2):
                assert sum(o-v for i,(o,v) in enumerate(zip(orig,cells)) if CELLS[i][a]==x and CELLS[i][b]==z)==0
    return cells
def allocation(bank,s,a):
    name,rule=split(a)
    movable=sorted((k for k,_,y,_ in bank if approved(y)),key=lambda k:hx(["1064split",s,k]))
    high=set(movable[:len(movable)//2])
    even=odd=0;rows=[];tokens=[0,0];records=[];changes=[];hist=Counter()
    totals=[0]*8;raw=[0]*8
    emp=0;failed=0;count=0;moved=0;distinct=0;reqs=0
    for key,offers,y,actions in bank:
        half=approved(y)
        even+=int(half==EVEN);odd+=int(half==ODD)
        if name=="Only" and not half:continue
        admitted=sorted(actions) if name=="All" else list(half)
        count+=len(admitted)
        if reqs%4==0:rows.append([])
        reqs+=1
        delta=Counter()
        cells=[0]*8
        for i in admitted:
            answer=actions[i]
            w=fraction(rule,max(0,len(admitted)-4),i in half,key in high)
            moved+=w;changes.append(w)
            raw[i]+=8
            for j,u in ((i,8-w),(i^2,w)):
                cells[j]+=u;totals[j]+=u
                hist[str(u)]+=1;failed+=u*(1-y[j])
                tokens[0]+=len(offers[j])*u;tokens[1]+=len(answer)*u
                rows[-1].append((key,offers[j],answer,u/8))
            if w and rule!="Free":
                for j,sgn in ((i,-1),(i^2,1)):
                    for token,cnt in Counter(offers[j]).items():delta[token]+=w*sgn*cnt
            records.append((key,i,answer))
        assert not any(delta.values())
        if rule!="Free":
            # For partially approved tables the incomplete side is unchanged.
            checked=validate(y,half,fraction(rule,max(0,len(admitted)-4),bool(half),key in high))
            assert cells==[checked[i]+8*int(i in admitted and i not in half) for i in range(8)]
        if half and rule=="Equal":assert sum(cells[i] for i in EVEN)==sum(cells[i] for i in ODD)
        distinct+=sum(q0>0 for q0 in cells)
        emp+=int(all(y[i] for i in admitted))
    assert reqs==emp and reqs>0
    bill=l.summarize(rows);assert bill["steps"]==(reqs+3)//4
    assert bill["n"]==2*count and sum(raw)==sum(totals)==8*count and bill["mass"]==count
    if rule in ("T","Switch","Split"):
        assert bill["nonzero"]==count
        if name=="Only":assert distinct==count
    if rule=="Free":assert bill["nonzero"]==2*count
    return rows,dict(even=even,odd=odd,requests=reqs,selected=count,moved8=moved,unique=distinct,failed8=failed,
         tokens8=tokens,raw8=raw,totals8=totals,hist=dict(hist),positions=hx(records),weights=hx(changes),
         physical=hx([[v[:3] for v in step] for step in rows]))
def prep(tk,task,folder,m,s,a):
    bank,ids,meta=base(tk,task,folder,m,s)
    rows,info=allocation(bank,s,a)
    return rows,ids,dict(**meta,**info)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    task,initial,src,sig=context(m,s,a)
    assert not c.dest(1064,m,s,a).exists()
    folder=c.folder(1064,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,initial/"adapter.safetensors")
    rows,ids,meta=prep(q.r.CachedSize(engine.tok),task,src,m,s,a)
    print(m,a,l.summarize(rows),meta["moved8"],meta["selected"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("trained",a,round(t1-t0,1),flush=True)
    gens={}
    for k,t in ids.items():
        gens[k]=l.generate(engine,t,cap=CAP)
        print(m,a,k,len(t),round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,design=meta,bill=bill,hashes=rail.assets(folder,"Matched"),
               seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,initial,src,sig=context(m,s,a)
    folder=c.folder(1064,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["job"]==job and z["hashes"]==rail.assets(folder,"Matched") and z["sig"]==sig
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,meta=prep(tk,task,src,m,s,a)
    assert z["design"]==meta
    l.checkbill(z["bill"],rows)
    raw=read(folder/"generations.json")
    assert raw.keys()==ids.keys() and all(len(t)==len(ids[k]) for k,t in raw.items())
    table=validator.grade(tk,task,raw)
    print(m,s,a,leg.stats(table),flush=True)
    c.certify(folder,c.dest(1064,m,s,a),dict(model=m,seed=s,arm=a,details=meta,panels=table,train=z["train"],
              seconds=z["seconds"],peak=z["peak"],cost=l.summarize(rows),padded=z["bill"]["padded"]),job)
def synthetic():
    cases=0
    for y in itertools.product(range(2),repeat=8):
        sel=approved(y)
        if sel:cases+=1
        for t in range(9):
            changes=validate(y,sel,t)
            final=[changes[i]+8*int(y[i] and i not in sel) for i in range(8)]
            assert sum(final)==sum(y)*8 and min(final)>=0
            if sel and t==8-sum(y):
                assert sum(final[i] for i in EVEN)==sum(final[i] for i in ODD)
    assert cases==30
    print("passed 256 patterns, 30 unique halves",flush=True)
def pre(m,s="99101"):
    task,parent,src,sig=context(m,s,"All_T")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    mats,ids,j=base(tk,task,src,m,s)
    for name in ("All","Only"):
        if name=="Only" and not any(approved(y) for _,_,y,_ in mats):
            print("no movable",flush=True)
            continue
        same={}
        for rule in ARMS:
            if name=="Only" and rule in ("Free","Equal"):continue
            rows,info=allocation(mats,s,name+"_"+rule)
            for k in ("physical","selected","positions","raw8"):
                assert same.setdefault(k,info[k])==info[k]
            if rule!="Free":assert same.setdefault("tokens8",info["tokens8"])==info["tokens8"]
            print(m,s,name,rule,info["selected"],info["even"],info["odd"],info["moved8"]/8,info["unique"],flush=True)
    print(m,s,"passed",len(mats),len(ids),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify,"synthetic":synthetic}[sys.argv[1]](*sys.argv[2:])

