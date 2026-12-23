"""Transfer approval dependence between model families without transferring weights."""
import os,sys,time,sqlite3,itertools
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
import numpy as np
import common1035 as origin
from common1035 import f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP,dump,parse,panel,grade,w10,lit
DOC=ROOT/"notes/1052_pre.md"
GROUPS=("Joint","Level","Place","Log","Ind")
ARMS=tuple(k+t for k in GROUPS for t in "TI")+("Flat",)
def split(a):
    h,arm=a.split("_");assert arm in ARMS
    return h,arm
def context(m,s,a):
    h,arm=split(a)
    b,folder,w,book,target=f.context(m,s,"Grid")
    data,_,labels,folders,sig=origin.context(h,"94301","TLogI")
    assert labels==book and [x["key"] for x in b["wave2"]]==[x["key"] for x in data["wave2"]]
    assert w==folder/"parent.safetensors" and w.exists()
    files={}
    for group in (c.pins([DOC,Path(__file__),origin.DOC,Path(origin.__file__),w]),target["files"],sig["files"]):
        for k,z in group.items():assert files.setdefault(k,z)==z
    return data,w,book,folders,dict(model=m,seed=s,teacher=h,arm=a,files=files)
def streams(tk,source_tk,b,book,folders,h,s):
    ids,info=w10.encode(source_tk,b,book)
    xy={};stats={}
    for teacher,d in folders.items():
        assert read(d/"sealed.json")["details"]==info
        items,t=w10.select(source_tk,b,book,ids,read(d/"generations.json"),s)
        assert t==read(c.dest(1010,h,s,teacher)/"summary.json")["table"]
        xy[teacher]={x["key"]:(x,y,z) for x,y,z in items}
        assert len(items)==len(xy[teacher])
        stats[teacher]=dict(n=t["covered"],success=t["accepted"],table=hx(t),targets=t["targets"])
    keys=[k for k in xy["T"] if k in xy["I"]]
    assert keys==[k for k in xy["I"] if k in xy["T"]] and keys
    common=[];ys=[]
    for k in keys:
        x,y,z=xy["T"][k];x2,y2,z2=xy["I"][k]
        assert x==x2 and z==z2 and sum(y)>0 and sum(y2)>0
        common.append((x,y,z))
        ys.append([y,y2])
    steps,targets=r.encode(b,common,book,.5)
    rows=l.tokenize(tk,steps)
    assert sum(map(len,rows))==len(ys)*4 and len(rows)==(len(ys)+3)//4
    for step in rows:
        assert len(step)%4==0
        for k in range(0,len(step),4):
            S=step[k:k+4]
            assert S[0][2]==S[1][2] and S[2][2]==S[3][2]
            assert Counter(S[0][1]+S[3][1])==Counter(S[1][1]+S[2][1])
    return rows,ys,dict(n=len(keys),common=hx(rows),targets=targets,
                  keys=hx(keys),responses=hx(ys),collect=stats)

def interaction(x):
    a,b,c0,d0=x
    return a*d0-b*c0
def margins(x):
    a,b,c0,d0=x
    return [[a+b,c0+d0],[a+c0,b+d0]]
def independent(x):
    rows,cols=margins(x)
    return [u*v0 for u in rows for v0 in cols]
def pattern(ys):
    direction=(1,-1,-1,1)
    normalized=[];differences=[]
    for answers in ys:
        pair=[]
        for votes in answers:
            assert all(z in (0,1) for z in votes) and sum(votes)>0 and len(votes)==4
            vals=[F(int(z),int(sum(votes))) for z in votes]
            ind=independent(vals)
            delta=interaction(vals)
            assert all(x-y==t*delta for x,y,t in zip(vals,ind,direction,strict=True))
            pair.append(vals)
        assert len(pair)==2
        normalized.append(pair)
        differences.append(interaction(pair[0])-interaction(pair[1]))
    mean=sum(differences)/len(differences)
    return normalized,differences,mean
def allocations(ys,arm):
    paired,differences,mean=pattern(ys)
    direction=(1,-1,-1,1);uniform=[F(1,4)]*4
    weights=[];totals=[F(0)]*4
    for i,(pair,delta) in enumerate(zip(paired,differences,strict=True)):
        if arm=="Flat":w=uniform
        else:
            variant=arm[:-1];teacher="TI".index(arm[-1])
            if variant=="Log":w=pair[teacher]
            elif variant=="Ind":w=independent(pair[teacher])
            else:
                d0=dict(Joint=delta,Level=mean,Place=delta-mean)[variant]
                sign=1-2*teacher
                w=[F(1,4)+sign*d0*j/2 for j in direction]
                assert margins(w)==margins(uniform) and min(w)>0
                assert interaction(w)==sign*d0/2
        assert sum(w)==1 and min(w)>=0
        weights.append(w);totals=[x+y for x,y in zip(totals,w,strict=True)]
    if arm.startswith("Place") or arm=="Flat":assert totals==[F(len(ys),4)]*4
    stats=dict(weight_hash=hx([[str(v0) for v0 in t] for t in weights]),
        distribution=[str(t) for t in totals],delta_hash=hx([str(t) for t in differences]),
        changed=sum(bool(t) for t in differences),mean=str(mean),positive=sum(t>0 for r0 in weights for t in r0),
        minimum=str(min(t for w0 in weights for t in w0)),agreement=float((totals[0]+totals[3])/len(ys)))
    return weights,stats
def trainset(data,arm):
    clean,ys,common=data
    weights,stats=allocations(ys,arm)
    steps=[];mass=[F(0),F(0)]
    offset=0
    for step in clean:
        records=[]
        for j in range(0,len(step),4):
            group=step[j:j+4];w=weights[offset];offset+=1
            for k0,column in enumerate((1,2)):
                lengths=[len(rec[column]) for rec in group]
                amount=sum(u*v0 for u,v0 in zip(w,lengths,strict=True))
                if arm=="Flat" or arm[:-1] in GROUPS[:3]:
                    assert amount==F(sum(lengths),4)
                    # Every input token has zero count in the signed interaction.
                    assert Counter(group[0][column]+group[3][column])==Counter(group[1][column]+group[2][column])
                mass[k0]+=amount
            for (k0,x,y,_),val in zip(group,w,strict=True):
                records.append((k0,x,y,float(val)))
        steps.append(records)
    assert offset==common["n"]==len(ys)
    bill=l.summarize(steps)
    assert abs(bill["mass"]-offset)<1.e-8 and stats["positive"]==bill["nonzero"]
    return steps,dict(**common,**stats,step_hash=hx(steps),weighted=[str(t) for t in mass])
def prep(tk,b,book,source,m,s,a):
    h,arm=split(a)
    source_tk=q.r.CachedSize(c.get_tokenizer(h)) if m!=h else tk
    data=streams(tk,source_tk,b,book,source,h,"94301")
    steps,j=trainset(data,arm)
    ev,info=panel(tk,b)
    return steps,ev,info,dict(**j,eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,source,sig=context(m,s,a)
    assert not c.dest(1052,m,s,a).exists()
    folder=c.folder(1052,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ev,info,details=prep(q.r.CachedSize(engine.tok),b,book,source,m,s,a)
    print(m,a,l.summarize(rows),details["agreement"],flush=True)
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
    folder=c.folder(1052,m,s,a,job)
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
    c.certify(folder,c.dest(1052,m,s,a),result,job)


def pre(m,h,s="94301"):
    b,w,book,folders,sig=context(m,s,h+"_JointT")
    tk=q.r.CachedSize(c.get_tokenizer(m));other=q.r.CachedSize(c.get_tokenizer(h)) if m!=h else tk
    data=streams(tk,other,b,book,folders,h,"94301")
    ev,info=panel(tk,b)
    records={}
    for arm in ARMS:
        steps,j=trainset(data,arm)
        records[arm]=j
        if arm.startswith("Log"):assert j["positive"]<=4*j["n"]
        if arm!="Flat" and arm[:-1] in ("Ind","Log"):
            ref=origin.trainset((data[0],np.array(data[1],float).reshape(-1,2,2,2),data[2]),"T"+arm)[0]
            for row,expected in zip(sum(steps,[]),sum(ref,[]),strict=True):
                assert row[:3]==expected[:3] and abs(row[3]-expected[3])<1e-15
        print(m,h,arm,j["n"],round(j["agreement"],4),j["positive"],j["minimum"],flush=True)
    for g in GROUPS[:3]:
        for t in "TI":
            j=records[g+t]
            assert j["weighted"]==records["Flat"]["weighted"] and j["positive"]==4*j["n"]
            assert records["Joint"+t]["distribution"]==records["Level"+t]["distribution"]
    print(m,h,s,"passed",records["Flat"]["mean"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

