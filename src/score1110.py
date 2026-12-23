"""At a fixed target response, which approved pair of training prompts fits the incoming learner?"""
import sys,os,sqlite3,time,math
from pathlib import Path
import numpy as np
import single1106 as t
from single1106 import c,br,ap,sha,put,read,hx,color,ROOT,q,l,rule,st
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1110_pre.md"
TAG="111001"
def context(m,s,a):
    assert s==TAG and a=="Pair"
    by={};sig=dict(model=m,seed=s,arm=a,files=c.pins([HERE,DOC]),origins={})
    for k in "GD":
        seed=rule.SEEDS[rule.DOMAIN[k]]
        z,data,w,sub,texts=t.setup(m,seed,k+"_Min")
        assert sub["initial"]==sha(w)
        sig["origins"][k]=sub
        sig["files"].update(sub["files"])
        by[k]=(seed,z,data,w,texts)
    return by,sig
def eligible(z):
    return [i for i in z["groups"][z["task"]]["kept"] if all(z["masks"][t.SOURCE][i])]
def preparation(tk,seed,z,data,w,texts):
    units,_,meta=t.bank(tk,z,seed,data)
    lookup=dict(zip(rule.selected(z,seed),units,strict=True))
    keys=eligible(z);assert len(keys)==(229 if z["domain"]==1095 else 114)
    low=t.alternate(z,texts,"Min")[1]
    high=t.alternate(z,texts,"Max")[1]
    assert high["literal"]==low["literal"] and high["updated"]==keys
    rows=[];lens=[]
    for i in keys:
        obs=lookup[i]
        assert obs[0][2]==obs[1][2] and obs[2][2]==obs[3][2]
        assert all(y[-1]==tk.eos_token_id and len(p)+len(y)<=4096 for _,p,y in obs)
        rows.extend(obs);lens.extend(len(r[2]) for r in obs)
    assert len(rows)==4*len(keys)
    return rows,dict(ids=keys,literal=low["literal"],tokens=lens,pack=hx(rows),schedule=hx(units))
def measure(r,items):
    import torch
    data=[]
    r.net.eval()
    with torch.inference_mode():
        for batch in ap.core.stepsizes(items,tokens=min(4096,r.budget)):
            ids,target,owner,pos=ap.core.pack(r.tok,batch)
            hidden=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
            scores=-torch.nn.functional.cross_entropy(l.readout(r,hidden[owner,pos]).float(),target,reduction="none")
            idx=0
            vec=scores.cpu().tolist()
            for k,x,y in batch:
                data.append(vec[idx:idx+len(y)])
                idx+=len(y)
            assert idx==len(vec)
            del ids,hidden,target,scores,owner,pos
    return data
def decisions(z,info,values):
    assert len(values)==len(info["tokens"])==len(info["ids"])*4
    assert all(len(v)==n and all(math.isfinite(x) and x<=.0001 for x in v) for v,n in zip(values,info["tokens"]))
    sums=np.asarray([math.fsum(v) for v in values])
    avg=sums/np.asarray(info["tokens"],float)
    def contrast(x):
        f=x.reshape(-1,4)
        return ((f[:,0]-f[:,1])+(f[:,3]-f[:,2]))/2.
    dif=contrast(avg);raw=contrast(sums)
    assert info["ids"]==eligible(z)
    table=dict(zip(info["ids"],dif))
    plan=z["groups"][z["task"]];n=plan["n"]
    assignments={}
    for name in ("High","Low"):
        vs=[]
        for i,coin in zip(plan["kept"],plan["preferred"],strict=True):
            v=table.get(i)
            u=0 if v is None else int(v<0) if name=="High" else int(v>0)
            vs.append(coin if v==0 else u)
        assert t.assignment(z,t.SOURCE,vs)==vs and len(vs)==n
        assignments[name]=vs
    f=avg.reshape(-1,4)
    return dict(assignment=assignments,n=len(dif),high_agree=len(dif)-sum(assignments["High"]),
          low_agree=len(dif)-sum(assignments["Low"]),margin=dif.tolist(),sum_margin=raw.tolist(),
          mean=float(dif.mean()),median=float(np.median(dif)),ties=int((dif==0).sum()),
          near4=int((abs(dif)<=.0001).sum()),near3=int((abs(dif)<=.001).sum()),
          disagree=int((np.sign(dif)!=np.sign(raw)).sum()),
          single=[int((f[:,u]>f[:,v]).sum()) for u,v in [(0,1),(3,2)]],
          single_ties=[int((f[:,u]==f[:,v]).sum()) for u,v in [(0,1),(3,2)]])
def pack(tk,by):
    items={};info={}
    for k,context0 in by.items():items[k],info[k]=preparation(tk,*context0)
    return items,info
def pre(m):
    by,sig=context(m,TAG,"Pair")
    items,info=pack(q.r.CachedSize(c.get_tokenizer(m)),by)
    for k,v in items.items():
        data=by[k];example=[[-.1 if i%4 in (0,3) else -.6]*len(r[2]) for i,r in enumerate(v)]
        d=decisions(data[1],info[k],example)
        assert d["high_agree"]==d["n"] and d["low_agree"]==0
        print("passed",m,k,len(v),len(info[k]["ids"]),sum(info[k]["tokens"]),flush=True)
def assets(f):return c.pins([f/"environment.json",f/"scores.json"])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic();by,sig=context(m,s,a)
    assert not c.dest(1110,m,s,a).exists()
    out=c.folder(1110,m,s,a,job);out.mkdir(exist_ok=False)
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
    out=c.folder(1110,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and seal["hashes"]==assets(out)
    items,info=pack(q.r.CachedSize(c.get_tokenizer(m)),by)
    scores=read(out/"scores.json")
    assert seal["info"]==info and set(scores)==set("GD")
    stats={k:decisions(by[k][1],info[k],scores[k]) for k in "GD"}
    assert stats==seal["decisions"]
    c.certify(out,c.dest(1110,m,s,a),dict(model=m,seed=s,arm=a,initial=seal["initial"],info=info,
            decisions=stats,seconds=seal["seconds"]),job)
def history(m):
    s=TAG;a="Pair";pins={}
    by,sig=context(m,s,a);pins.update(sig["files"])
    b=st.check(1110,m,s,a,pins)
    pr=read(c.dest(1110,m,s,a)/"checked.json")
    out=c.folder(1110,m,s,a,pr["gpu"]);seal=read(out/"sealed.json")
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
        print(m,[(k,d["n"],d["high_agree"],d["near4"]) for k,d in a["decisions"].items()],flush=True)
    st.export(c.P/"1110"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,values=all0))
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre,"lock":lock}[sys.argv[1]](*sys.argv[2:])
