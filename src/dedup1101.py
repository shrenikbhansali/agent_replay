"""One teacher, five identical-output ties, two policies for choosing the retained demonstrations."""
import os,sys,time,sqlite3
from pathlib import Path
import all1099 as full
from all1099 import base,geo,rule,mat,color,old,br,l,q,c,ap,hx,read,sha,put,ROOT
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1101_pre.md"
TEACHER="olmo7"
SEED="106601"
TIES=(75,87,175,183,200)
MODES=("First","Last","Split","Repeat","Full")+tuple("B"+format(i,"05b") for i in range(1,31))
def parts(a):
    elements=a.split("_")
    assert len(elements) in (1,2) and elements[0] in MODES
    order="Original" if len(elements)==1 else elements[1]
    assert order in ("Original","Reverse","Cedar","Elm","Within")
    return elements[0],order
def context(m,s,a):
    parts(a);assert s==SEED
    z,data,weights,sig=full.context(m,s,"G_olmo7_Full")
    task,ref,src,path,pins=geo.history(TEACHER,SEED)
    assert task==data[0]
    raw=read(src/"generations.json")["practice"]
    check=mat.st.RESULTS/"1095/verified/olmo7.json"
    previous=read(check)
    assert previous["labels"]==z["masks"][TEACHER] and previous["design"]==z["design"]
    assert all(sha(ROOT/k)==v for k,v in previous["pins"].items())
    assert len(raw)==1024 and sum(map(sum,z["masks"][TEACHER]))==516
    digest=[]
    for i in TIES:
        y=raw[4*i+2]
        assert y==raw[4*i+3]
        v=previous["literal"][4*i+2]
        assert v==previous["literal"][4*i+3]==z["design"]["targets"][4*i+2]
        digest.append([hx(y),v])
    sig["arm"]=a;sig["ties"]=digest;sig["files"].update({**pins,**c.pins([HERE,DOC,check])})
    return z,data,weights,sig
def decisions(z,mode):
    assert mode in MODES
    labels=z["masks"][TEACHER]
    assert len(labels)==256
    assert [i for i,v in enumerate(labels) if v==[1,0,1,1]]==list(TIES)
    assert labels.count([1,0,0,1])==250 and labels[164]==[1,0,0,0]
    first=[1.,0.,1.,0.];last=[1.,0.,0.,1.]
    n=0;credit=[];flips=[]
    for i,row in enumerate(labels):
        w=list(map(float,row))
        if i in TIES:
            if mode=="First":w=first
            elif mode=="Last":w=last
            elif mode=="Split":w=[1.,0.,.5,.5]
            elif mode=="Repeat":w=[1.,0.,0.,2.]
            elif mode!="Full":
                w=first if mode[1+TIES.index(i)]=="1" else last
            assert w[0]==1 and w[1]==0 and sum(w[2:])==(2 if mode in ("Repeat","Full") else 1)
            flips.append(w[2])
        assert all(not mass or flag for mass,flag in zip(w,row,strict=True))
        if mode=="First" or mode=="Last":
            for j in (0,2):
                good=[k for k in (j,j+1) if row[k]]
                assert [k for k in (j,j+1) if w[k]]==([good[0 if mode=="First" else -1]] if good else [])
        credit.append(w);n+=sum(w)
    assert n==(516 if mode in ("Repeat","Full") else 511)
    return credit,flips
def split_steps(idx,how):
    steps=[idx[j:j+4] for j in range(0,256,4)]
    if how=="Reverse":steps.reverse()
    if how in ("Cedar","Elm"):
        steps=[x for j,x in sorted(enumerate(steps),key=lambda p:hx(["1101 order",how,p[0]]))]
    if how=="Within":steps=[s[::-1] for s in steps]
    assert len(steps)==64 and sorted(sum(steps,[]))==list(range(256))
    return steps
def assign(z,packed,mode,order):
    idx,bundle,tests,common=packed
    wt,flips=decisions(z,mode)
    schedules=split_steps(idx,order)
    bank=dict(zip(idx,bundle,strict=True));rows=[];changes=[]
    for step,active in enumerate(schedules):
        batch=[]
        for i in active:
            for (key,x,y),value in zip(bank[i],wt[i],strict=True):batch.append((key,x,y,value))
            if i in TIES:changes.append((i,step))
        rows.append(batch)
    cost=l.summarize(rows)
    assert cost["n"]==1024 and cost["steps"]==64 and cost["mass"]==sum(map(sum,wt))
    assert cost["nonzero"]==(516 if mode in ("Split","Full") else 511)
    seq=[[hx(y) for _,x,y,v in row for _ in range(int(2*v))] for row in rows]
    info=dict(**common,ordering=order,mode=mode,schedule=hx(schedules),source=hx(z["masks"][TEACHER]),allocation=hx(wt),
        ties=flips,steps_of_ties=[list(t0) for t0 in sorted(changes)],earlier_a=sum(w[0]+w[2] for w in wt),
        retained=hx(seq),step_mass=[len(v)/2 for v in seq],cost=cost)
    return rows,tests,info
def prep(tk,z,data,s,a):
    mode,how=parts(a)
    packed=full.units(tk,z,s,data)
    rows,tests,info=assign(z,packed,mode,how)
    anchor="Full" if mode in ("Full","Repeat") else "Last"
    _,_,ref=assign(z,packed,anchor,how)
    assert all(info[k]==ref[k] for k in ("retained","step_mass","physical","schedule","answers","tests"))
    return rows,tests,info
def assets(f):return full.assets(f)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    z,data,weights,sig=context(m,s,a)
    assert a!="Full" and not c.dest(1101,m,s,a).exists()
    out=c.folder(1101,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,weights);start=color.initial(eng)
    rows,tests,meta=prep(q.r.CachedSize(eng.tok),z,data,s,a)
    print(m,s,a,l.summarize(rows),meta["steps_of_ties"],start,flush=True)
    t1=time.monotonic();bill=l.train(eng,rows);ap.core.save(eng,out/"adapter.safetensors")
    t2=time.monotonic();raw={}
    for k,vec in tests.items():
        raw[k]=l.generate(eng,vec,cap=geo.CAP)
        print(k,len(vec),round(time.monotonic()-t0,2),flush=True)
    put(out/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=assets(out),steps=hx(rows),initial=start,
          details=meta,bill=bill,seconds=time.monotonic()-t0,train=t2-t1,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    z,data,weights,sig=context(m,s,a)
    out=c.folder(1101,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["job"]==job and seal["sig"]==sig and seal["hashes"]==assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,tests,meta=prep(tk,z,data,s,a)
    assert seal["details"]==meta and seal["steps"]==hx(rows)
    l.checkbill(seal["bill"],rows)
    body=dict(cost=l.summarize(rows),padded=seal["bill"]["padded"],
       **{k:seal[k] for k in ("details","steps","initial","seconds","train","peak")})
    panels,images=geo.maps.collect(tk,*data,tests,read(out/"generations.json"))
    geo.receipt.register(out,1101,job,m,s,a,dict(**body,panels=panels),images)
def pre(m):
    s=SEED
    z,data,weights,sig=context(m,s,"First")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    packed=full.units(tk,z,s,data)
    common={};signs=set()
    for mode in MODES:
        rows,tests,info=assign(z,packed,mode,"Original")
        kind=int(mode in ("Full","Repeat"))
        assert common.setdefault(kind,info["retained"])==info["retained"]
        if info["cost"]["nonzero"]==511 and not kind:signs.add(tuple(info["ties"]))
        if mode=="Full":
            ref,_,audit=full.setup(z,"G_olmo7_Full",packed)
            assert ref==rows and info["tests"]==audit["tests"]
        if mode=="First":first=info
    assert len(signs)==32
    for order in ("Reverse","Cedar","Elm","Within"):
        _,_,fa=assign(z,packed,"First",order);_,_,la=assign(z,packed,"Last",order)
        assert fa["retained"]==la["retained"] and fa["schedule"]!=first["schedule"]
    print("passed",m,first["steps_of_ties"],first["cost"],sig["ties"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
