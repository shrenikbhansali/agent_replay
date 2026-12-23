"""Change only the presentation of the previous journey attached to an accepted response."""
import os,sys,sqlite3,time
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
import route1059 as rail
from route1059 import route,c,l,ap,br,q,ROOT,sha,read,put,hx,CAP,parse,CELLS
DOC=ROOT/"notes/1060_pre.md"
ARMS=("T","I","Switch","Reverse","Both","Uniform","Aligned","Cross","Weak","Strong")
FIXED=("T","I","Switch","Reverse","Both")
def context(m,s,a):
    assert a in ARMS
    data,w,sig=rail.context(m,s,"Matched")
    dst=c.dest(1059,m,s,"Matched");proof=read(dst/"checked.json")
    src=c.folder(1059,m,s,"Matched",proof["gpu"])
    z=read(src/"sealed.json")
    assert z["job"]==proof["gpu"] and z["sig"]==sig
    assert proof["sealed"]==sha(src/"sealed.json") and proof["summary"]==sha(dst/"summary.json")
    assert z["hashes"]==rail.assets(src,"Matched")
    files=[Path(__file__),DOC,Path(rail.__file__),rail.DOC,dst/"checked.json",dst/"summary.json",src/"sealed.json"]
    return data,src,dict(model=m,seed=s,arm=a,files={**sig["files"],**z["hashes"],**c.pins(files)})
def weights(a,y,i,j):
    assert a in ARMS and y[2*i+j]==1
    swap=(tuple(y)==(1,0,0,1) and a in ("Switch","Both")) or (tuple(y)==(0,1,1,0) and a in ("Reverse","Both"))
    if a=="I":t=F(y[0]+y[2],sum(y))
    elif a in FIXED:t=F(1-(j^int(swap)))
    else:
        cross={"Uniform":F(1,2),"Aligned":F(0),"Cross":F(1),"Weak":F(1,4),"Strong":F(3,4)}[a]
        t=cross if i else 1-cross
    assert 0<=t<=1
    return [t,1-t]
def base(tk,data,src,m,s):
    ids,meta=rail.encode(tk,data)
    history=read(c.dest(1059,m,s,"Matched")/"summary.json")
    assert meta==history["design"]==read(src/"sealed.json")["design"]
    raw=read(src/"generations.json")["practice"]
    practice=ids["practice"]
    assert hx(raw)==history["panels"]["practice"]["outputs"]
    bits=history["panels"]["practice"]["grades"]["exact"]
    mats=[]
    for t,x in enumerate(data["practice"]):
        offers=practice[t*4:t*4+4]
        accepted=[];y=[]
        for b,(cur,prev) in enumerate(CELLS):
            response=raw[4*t+b]
            prop=parse(l.answer(tk,response,cap=CAP))
            ok=route.grade(x,0,cur,prop)["exact"]
            y.append(ok)
            if not ok:continue
            assert response[-1]==tk.eos_token_id
            accepted.append((cur,prev,response))
        assert y==bits[t]
        if not accepted:continue
        assert Counter(offers[0]+offers[3])==Counter(offers[1]+offers[2])
        assert max(map(len,offers))+max(len(z[2]) for z in accepted)<=4096
        mats.append((x["key"],offers,y,accepted))
    mats.sort(key=lambda row:hx(["1060order",s,row[0]]))
    assert len({h[0] for h in mats})==len(mats)>0
    info=dict(requests=len(mats),approved=sum(map(sum,bits)),table=hx(bits),physical=hx(mats),
             positions=hx([row[0] for row in mats]),answers=hx([row[-1] for row in mats]),
             evaluation={k:t for k,t in meta.items() if k!="practice"})
    return mats,{k:t for k,t in ids.items() if k!="practice"},info
def allocation(mats,s,a):
    rows=[];book=[];cross=failed=mass=F(0);changed=0
    exposure=[F(0),F(0)];total=[F(0) for _ in range(4)]
    hist=Counter()
    for j,(key,offers,y,accepted) in enumerate(mats):
        if j%4==0:rows.append([])
        cells=[F(0) for _ in range(4)]
        credit=[]
        for curr,prior,resp in accepted:
            arr=weights(a,y,curr,prior)
            assert sum(arr)==1
            changed+=int(arr[prior]!=1)
            credit.append([str(k) for k in arr])
            for prev,amount in enumerate(arr):
                index=2*curr+prev
                cells[index]+=amount
                total[index]+=amount
                hist[str(amount)]+=1
                if prev!=curr:cross+=amount
                if not y[index]:failed+=amount
                mass+=amount
                exposure[0]+=amount*len(offers[index])
                exposure[1]+=amount*len(resp)
                rows[-1].append((key,offers[index],resp,float(amount)))
        book.append(credit)
        for i in (0,1):
            assert cells[2*i]+cells[2*i+1]==y[2*i]+y[2*i+1]
            if a in FIXED:assert cells[i]+cells[i+2]==y[i]+y[i+2]
        if a in FIXED:
            # A zero-margin 2x2 change is a multiple of (+1,-1,-1,+1).
            # Equality of the diagonal token histograms then suffices for every row.
            c0=cells[0]-y[0]
            assert [v0-z for v0,z in zip(cells,y)]==[c0,-c0,-c0,c0]
            assert sum(t*len(o) for t,o in zip(cells,offers))==sum(t*len(o) for t,o in zip(y,offers))
        if a=="I":assert cells[0]*cells[3]==cells[1]*cells[2]
    bill=l.summarize(rows)
    assert mass==sum(len(t[3]) for t in mats)
    assert bill["steps"]==(len(mats)+3)//4 and bill["n"]==2*mass and abs(bill["mass"]-int(mass))<1.e-9
    if a in FIXED and a!="I":assert bill["nonzero"]==mass
    return rows,dict(changed=changed,failed=str(failed),weighted=[str(k) for k in exposure],
              distribution=[str(u) for u in total],hist=dict(hist),credits=hx(book),cross=float(cross/mass))
def prep(tk,data,src,m,s,a):
    mats,ids,info=base(tk,data,src,m,s)
    rows,performance=allocation(mats,s,a)
    return rows,ids,dict(**info,**performance)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    task,src,sig=context(m,s,a)
    assert not c.dest(1060,m,s,a).exists()
    folder=c.folder(1060,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,src/"adapter.safetensors")
    rows,ids,meta=prep(q.r.CachedSize(engine.tok),task,src,m,s,a)
    print(m,a,l.summarize(rows),meta["changed"],meta["cross"],flush=True)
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
    task,src,sig=context(m,s,a)
    folder=c.folder(1060,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["job"]==job and z["hashes"]==rail.assets(folder,"Matched") and z["sig"]==sig
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,meta=prep(tk,task,src,m,s,a)
    assert z["design"]==meta
    l.checkbill(z["bill"],rows)
    raw=read(folder/"generations.json")
    assert raw.keys()==ids.keys() and all(len(t)==len(ids[k]) for k,t in raw.items())
    table=rail.grade(tk,task,raw)
    print(m,s,a,rail.summary(table),flush=True)
    c.certify(folder,c.dest(1060,m,s,a),dict(model=m,seed=s,arm=a,details=meta,panels=table,train=z["train"],
              seconds=z["seconds"],peak=z["peak"],cost=l.summarize(rows),padded=z["bill"]["padded"]),job)
def test(mats,s):
    saved={}
    for a in ARMS:
        rows,j=allocation(mats,s,a)
        if a in FIXED:assert saved.setdefault("weighted",j["weighted"])==j["weighted"]
        assert saved.setdefault("physical",hx([[t[:3] for t in step] for step in rows]))==hx([[t[:3] for t in step] for step in rows])
        print(a,j["changed"],j["cross"],j["weighted"],j["distribution"],flush=True)
def pre(m,s="99101"):
    task,src,sig=context(m,s,"T")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    mats,ids,j=base(tk,task,src,m,s)
    test(mats,s)
    print(m,s,"passed",len(mats),j["approved"],len(ids),flush=True)
def synthetic():
    import itertools
    mats=[]
    for t in range(1,16):
        y=list(map(int,format(t,"04b")))
        offers=[[t,100+i,200+j] for i,j in CELLS]
        values=[(i,j,[t,10+i,20+j]) for i,j in CELLS if y[2*i+j]]
        mats.append((str(t),offers,y,values))
    test(mats,"99101")
    print("passed",flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre,"synthetic":synthetic}[sys.argv[1]](*sys.argv[2:])
