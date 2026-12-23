"""Select one context for each distinct literal answer under a fixed request and current client."""
import sys,os,sqlite3,time,math
from pathlib import Path
import numpy as np
import all1099 as full
import score1110 as prev
from score1110 import t,c,br,ap,sha,put,read,hx,color,ROOT,q,l,rule,st,measure
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1112_pre.md"
TAG="111201"
POLICIES=("High","Low","Random")
def context(m,s,a):
    assert s==TAG and a=="Pair"
    by,sig=prev.context(m,prev.TAG,a)
    sig=dict(sig,seed=s)
    sig["files"].update(c.pins([HERE,DOC,full.HERE,full.DOC]))
    return by,sig
def patterns(z,texts,idx):
    table=texts[t.SOURCE]
    original=z["design"]["targets"]
    key=z["design"]["keys"]
    locked=[];tied=[];unique=[];shuffled=[];different=0;both=0;covered=0;total=0
    for i in idx:
        vs=[int(bool(v)) for v in table[4*i:4*i+4]]
        assert vs==z["masks"][t.SOURCE][i]
        total+=sum(vs)
        row=vs[:]
        for cur in range(2):
            j=4*i+2*cur
            pair=table[j:j+2]
            assert len(pair)==2 and original[j]==original[j+1]
            if not any(pair):continue
            covered+=1
            for val in dict.fromkeys(pair):
                if val:
                    unique.append([key[i],cur,val])
            if all(pair):
                both+=1
                if pair[0]==pair[1]:
                    assert pair[0]==original[j]
                    tied.append([i,cur])
                    shuffled.append(int(hx([1112,key[i],cur,pair[0]]),16)%2)
                    row[2*cur:2*cur+2]=[0,0]
                else:different+=1
        locked.append(row)
    stats=[len(idx),total,covered,both,different,len(unique),len(tied)]
    assert stats==([256,1001,512,489,0,512,489] if z["domain"]==1095 else [733,2167,1245,922,6,1251,916]),stats
    assert len(unique)==len({tuple(r) for r in unique})
    assert len(unique)==sum(map(sum,locked))+len(tied) and total==len(unique)+len(tied)
    return dict(stats=stats,keys=hx(unique),order=idx,locked=locked,tied=tied,random=shuffled)
def preparation(tk,seed,z,data,w,texts):
    idx,bundle,_,_=full.units(tk,z,seed,data)
    plan=patterns(z,texts,idx)
    bank=dict(zip(idx,bundle,strict=True))
    items=[]
    for i,cur in plan["tied"]:
        pair=bank[i][2*cur:2*cur+2]
        assert len(pair)==2 and pair[0][2]==pair[1][2] and pair[0][1]!=pair[1][1]
        assert all(len(x+y)<=4096 and y[-1]==tk.eos_token_id for k,x,y in pair)
        items.extend(pair)
    assert len(items)==len(plan["tied"])*2
    plan.update(pack=hx(items),schedule=hx(bundle),tokens=[len(y) for _,x,y in items])
    return items,plan
def decisions(z,info,values):
    assert len(values)==len(info["tokens"])==2*len(info["tied"])
    assert all(len(v)==n and all(math.isfinite(x) and x<=.0001 for x in v) for v,n in zip(values,info["tokens"]))
    scores=[math.fsum(v)/len(v) for v in values]
    contrast=[x-y for x,y in zip(scores[::2],scores[1::2],strict=True)]
    out=dict(margin=contrast,near4=sum(abs(d)<.0001 for d in contrast),near3=sum(abs(d)<.001 for d in contrast),
             n=len(info["tied"]),ties=contrast.count(0.))
    for pol in POLICIES:
        ordered=info["order"];by={i:row[:] for i,row in zip(ordered,info["locked"],strict=True)}
        active=[]
        for (i,j),r,d in zip(info["tied"],info["random"],contrast,strict=True):
            xx=r if pol=="Random" or d==0 else int(d<0) if pol=="High" else int(d>0)
            assert by[i][2*j:2*j+2]==[0,0]
            by[i][2*j+xx]=1
            active.append(xx==j)
        weights=[by[i] for i in ordered]
        assert all(not w or z["masks"][t.SOURCE][i][j] for i,row in by.items() for j,w in enumerate(row))
        cells=np.asarray(weights,int).sum(0).tolist()
        assert sum(cells)==info["stats"][5]
        out[pol]=dict(weights=weights,cells=cells,agree=cells[0]+cells[3],first=cells[0]+cells[2],
                      count=sum(cells),flex_agree=sum(active))
    assert len(set([d["count"] for p,d in out.items() if p in POLICIES]))==1
    return out
def pack(tk,by):
    items={};info={}
    for k,context0 in by.items():items[k],info[k]=preparation(tk,*context0)
    return items,info
def pre(m):
    by,sig=context(m,TAG,"Pair")
    items,info=pack(q.r.CachedSize(c.get_tokenizer(m)),by)
    for k,v in items.items():
        data=by[k]
        example=[[-.1 if i%2==0 else -.5]*len(r[2]) for i,r in enumerate(v)]
        d=decisions(data[1],info[k],example)
        assert d["High"]["first"]-d["Low"]["first"]==d["n"]
        print("passed",m,k,info[k]["stats"],sum(info[k]["tokens"]),flush=True)
def assets(f):return c.pins([f/"environment.json",f/"scores.json"])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic();by,sig=context(m,s,a)
    assert not c.dest(1112,m,s,a).exists()
    out=c.folder(1112,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,by["G"][0],out,by["G"][3])
    items,info=pack(q.r.CachedSize(r.tok),by)
    initial={};scores={};stats={}
    for k in "GD":
        ap.core.loadweights(r,by[k][3]);initial[k]=color.initial(r)
        scores[k]=measure(r,items[k])
        assert initial[k]==color.initial(r)
        stats[k]=decisions(by[k][1],info[k],scores[k])
        print(m,k,len(scores[k]),round(time.monotonic()-tic,2),flush=True)
    put(out/"scores.json",scores)
    assert context(m,s,a)[1]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=assets(out),initial=initial,info=info,decisions=stats,
             seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    by,sig=context(m,s,a)
    out=c.folder(1112,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and seal["hashes"]==assets(out)
    items,info=pack(q.r.CachedSize(c.get_tokenizer(m)),by)
    scores=read(out/"scores.json")
    assert seal["info"]==info and set(scores)==set("GD")
    stats={k:decisions(by[k][1],info[k],scores[k]) for k in "GD"}
    assert stats==seal["decisions"]
    c.certify(out,c.dest(1112,m,s,a),dict(model=m,seed=s,arm=a,initial=seal["initial"],info=info,
            decisions=stats,seconds=seal["seconds"]),job)
def history(m):
    s=TAG;a="Pair";pins={}
    by,sig=context(m,s,a);pins.update(sig["files"])
    b=st.check(1112,m,s,a,pins)
    pr=read(c.dest(1112,m,s,a)/"checked.json")
    out=c.folder(1112,m,s,a,pr["gpu"]);seal=read(out/"sealed.json")
    assert pr["sealed"]==sha(out/"sealed.json") and seal["sig"]==sig and seal["hashes"]==assets(out)
    assert seal["info"]==b["info"] and seal["initial"]==b["initial"]
    scores=read(out/"scores.json")
    assert b["decisions"]==seal["decisions"]=={k:decisions(by[k][1],b["info"][k],scores[k]) for k in "GD"}
    pins.update(assets(out));pins.update(c.pins([out/"sealed.json"]))
    return b,pins
def lock(tag,mm):
    all0={};src=c.pins([HERE,DOC,Path(st.__file__)])
    for m in mm.split(","):
        a,files=history(m);src.update(files);all0[m]=a
        print(m,[(k,d["n"],d["High"]["agree"],d["near4"]) for k,d in a["decisions"].items()],flush=True)
    st.export(c.P/"1112"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,values=all0))
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre,"lock":lock}[sys.argv[1]](*sys.argv[2:])

