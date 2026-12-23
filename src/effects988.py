"""Counterfactual sources of the first divergent method and API key token."""
import sqlite3,os,sys,itertools,time
from pathlib import Path
from collections import Counter
import numpy as np
import carry981 as transfer
import edit985 as edits
import state983 as token
from edit985 import r,h,q,p,c,v,br,ap,l,read,put,ROOT,hx,sha,CAP,dump
DOC=ROOT/"notes/988_pre.md"
LEVELS=("2","3")
GRID=list(itertools.product(LEVELS,repeat=2))
MARKS=("method","key2","key3")

def weights(m,s,a):
    h.register(m)
    if a.startswith("Edit-"):return edits.weights(m,s,a[5:])
    if a.startswith("Token-"):return token.weights(m,s,a[6:])
    return transfer.weights(m,s,a)
def context(m,s,a):
    w,proof=weights(m,s,a)
    b=p.benchmark(s)
    files=[Path(__file__),DOC,Path(transfer.__file__),Path(edits.__file__),Path(token.__file__),
           Path(r.__file__),r.DOC,Path(h.__file__),Path(v.__file__),*v.files(m),*proof]+([w] if w else [])
    return b,w,dict(model=m,seed=s,arm=a,files=c.pins(files))

def design(b):
    bs=b["books"]
    menus={t:p.declarations(b,4,bs[t]) for t in LEVELS}
    raw,info,_=r.render(b)
    ps=[];meta=[];candidates=[]
    for i,x in enumerate(b["dev_eval"]):
        act=x["action"]
        ops=[bs[t][act]["action"] for t in LEVELS]
        assert len(set(ops))==2
        cols=[bs[t][act]["fields"] for t in LEVELS]
        allowed=[role for role in x["args"] if cols[0][role]!=cols[1][role]]
        role=min(allowed,key=lambda k:hx(["988-key",x["key"],k])) if allowed else None
        docs=p.retrieval(b,x,4)
        info_i=info[i]
        assert info_i["retrieved"]==[z["key"] for z in docs]
        blocks={t:v.block(docs,bs[t]) for t in LEVELS}
        for m,d in GRID:
            z="\n\n".join([p.HEAD,menus[m],blocks[d],"Dialogue:\n"+p.history(x)])
            if m==info_i["version"]:
                assert z==raw["current"][i*len(r.VIEWS)+r.VIEWS.index("C" if m==d else "X")]
            ps.append(z)
        stats=dict(item=x["key"],key=role,method=[op for op in ops],has=bool(role),
            method_shown=any(a["action"]==act for a in docs),
            no_method=all(op not in {v.shift(a,bs[t])["action"] for t in LEVELS for a in docs} for op in ops))
        assert stats["method_shown"]!=stats["no_method"]
        if role:
            keys=[col[role] for col in cols]
            labels={k for t in LEVELS for a in docs for k in v.shift(a,bs[t])["args"]}
            stats.update(key_shown=any(role in a["args"] and a["service"]==x["service"] for a in docs),
                         no_key=not set(keys)&labels,first=all(k==min(col[role0] for role0 in x["args"])
                         for col,k in zip(cols,keys)),labels=keys)
        else:
            keys=[None,None]
            stats.update(key_shown=False,no_key=False,first=False,labels=[])
        # Continuations terminate before the first value. Only the first divergent token is scored.
        cands=[[name+" {"+(dump(k)+":" if k else "}") for k in keys] for name in ops]
        candidates.append(cands);meta.append(stats)
    assert len(set(ps))==len(ps)==2920
    return ps,meta,candidates

def diverge(x,y):
    j=next(i for i,(u,v0) in enumerate(zip(x,y)) if u!=v0)
    assert x[:j]==y[:j]
    return j,[x[j],y[j]]

def encode(tk,b):
    ps,meta,cs=design(b)
    chats=[l.chat(tk,z) for z in ps]
    prompts=tk(chats,add_special_tokens=False).input_ids
    choices=[s for names in cs for alts in names for s in alts]
    tokenized=tk(choices,add_special_tokens=False).input_ids
    # Exact boundaries for all prompt/label combinations, including the unobserved cells.
    for j in range(0,len(ps),96):
        pairs=[(i,k) for i in range(j,min(j+96,len(ps))) for k in range(4*(i//4),4*(i//4+1))]
        full=tk([chats[i]+choices[k] for i,k in pairs],add_special_tokens=False).input_ids
        for seq,(i,k) in zip(full,pairs,strict=True):assert prompts[i]+tokenized[k]==seq,(i,k)
    rows=[];positions=[];sig=[]
    for i,d in enumerate(meta):
        z=tokenized[4*i:4*i+4]
        start,mt=diverge(z[0],z[2])
        assert diverge(z[1],z[3])==(start,mt)
        assert z[0][:start]==z[1][:start]==z[2][:start]==z[3][:start]
        meta[i]["token"]=dict(method=mt)
        for a0 in range(2 if d["has"] else 1):
            head=z[a0*2]
            if d["has"]:
                idx,tok=diverge(head,z[a0*2+1]);assert idx>start
                d["token"][MARKS[1+a0]]=tok
            else:idx=start
            for j0 in range(4):
                prompt=prompts[4*i+j0]
                seq=prompt+head[:idx]
                k=len(rows);rows.append(seq)
                if not a0:positions.append((i,0,j0,k,len(prompt)+start-1,mt))
                if d["has"]:positions.append((i,a0+1,j0,k,len(seq)-1,tok))
                assert len(prompt)-1<=len(seq)-1<4096
                sig.append([i,a0,j0,len(seq)])
    assert len(positions)==2920+8*sum(d["has"] for d in meta)
    assert all(0<=i2<len(rows[k]) for i,a0,j0,k,i2,tok in positions)
    return rows,positions,meta,dict(positions=hx(positions),rows=hx(rows),layout=hx(sig),meta=hx(meta),prompts=hx(ps),
        n=len(rows),decisions=len(positions),tokens=sum(map(len,rows)),longest=max(map(len,rows)))

def compute(engine,rows,pos):
    import torch
    out=[None]*len(pos)
    engine.net.eval()
    entries=[[] for _ in rows]
    for j,(_,_,_,row,k,ids) in enumerate(pos):entries[row].append((j,k,ids))
    budget=8192 if engine.name in ("o332","ms24") else 16384
    work=sorted(range(len(rows)),key=lambda j:len(rows[j]))
    start=0
    with torch.inference_mode():
        while start<len(work):
            end=start+1
            while end<len(work) and (end-start+1)*len(rows[work[end]])<=budget:end+=1
            batch=work[start:end]
            z=np.full((len(batch),len(rows[batch[-1]])),engine.tok.pad_token_id,dtype=np.int64)
            indices=[];labels=[];order=[]
            for j,k in enumerate(batch):
                z[j,:len(rows[k])]=rows[k]
                for a,tok,ids in entries[k]:order.append(a);indices.append((j,tok));labels.append(ids)
            last=engine.decoder(input_ids=torch.as_tensor(z,device="cuda"),use_cache=False).last_hidden_state
            ix=torch.as_tensor(indices,device="cuda")
            scores=l.readout(engine,last[ix[:,0],ix[:,1]]).float()
            select=scores.gather(1,torch.as_tensor(labels,device="cuda"))
            top=scores.argmax(1)
            mass=torch.logsumexp(scores,dim=1)
            for k,sub,t,total in zip(order,select.tolist(),top.tolist(),mass.tolist(),strict=True):
                assert out[k] is None
                out[k]=[sub[0],sub[1],total,t]
            start=end
    assert all(z is not None for z in out)
    return out

def analyze(meta,positions,obs):
    base=np.zeros((len(meta),3,4,5));seen=np.zeros(base.shape[:3],dtype=int)
    for (i,k,u,row,loc,ids),(a,b,z,t) in zip(positions,obs,strict=True):
        assert z>=max(a,b)-1e-5 and t>=0 and isinstance(t,int) and ids==meta[i]["token"][MARKS[k]]
        assert a<=b or t!=ids[1]
        assert b<=a or t!=ids[0]
        support=np.exp(a-z)+np.exp(b-z)
        assert 0<=support<=1.00002 and np.isfinite([a,b,z]).all()
        base[i,k,u]=[a-b,support,float(t==ids[0]),float(t==ids[1]),float(a==b)]
        seen[i,k,u]+=1
    has=np.array([o["has"] for o in meta],dtype=int)
    assert (seen[:,0]==1).all() and (seen[:,1:]==has[:,None,None]).all()
    keys=["method_shown","no_method","has","key_shown","no_key","first"]
    count={k:sum(int(x[k]) for x in meta) for k in keys}
    print("N",count,"means",base[:,0,:,0].mean(0).round(3),base[has==1,1:,:,0].mean((0,1)).round(3),flush=True)
    return dict(data=base.tolist(),items=meta,counts=count,grid=GRID,columns=["margin","mass","top2","top3","tie"])
def assets(folder):return c.pins([folder/"environment.json",folder/"probes.json"])

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,sig=context(m,s,a)
    assert not c.dest(988,m,s,a).exists()
    folder=c.folder(988,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,pos,meta,j=encode(q.r.CachedSize(engine.tok),b)
    print("plan",j,flush=True)
    obs=compute(engine,rows,pos)
    analyze(meta,pos,obs)
    put(folder/"probes.json",obs)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=j,hashes=assets(folder),seconds=time.monotonic()-t0,
        peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    b,w,sig=context(m,s,a)
    folder=c.folder(988,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    rows,pos,meta,j=encode(q.r.CachedSize(c.get_tokenizer(m)),b)
    assert j==z["details"]
    result=analyze(meta,pos,read(folder/"probes.json"))
    result.update(model=m,seed=s,arm=a,details=j,seconds=z["seconds"],peak=z["peak"])
    c.certify(folder,c.dest(988,m,s,a),result,job)
def pre(m,s="94301"):
    b,w,sig=context(m,s,"B")
    rows,pos,meta,j=encode(q.r.CachedSize(c.get_tokenizer(m)),b)
    print("plan",j,flush=True)
    analyze(meta,pos,[[1.,0.,1.5,idx[0]] for i,k,g,src,place,idx in pos])
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
