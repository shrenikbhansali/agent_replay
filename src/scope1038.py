"""Follow-ups requiring historical scope resolution and current routing. Synthetic workspaces only."""
import os,sys,time,sqlite3,itertools,json,math
from pathlib import Path
import numpy as np
import handle1031 as agent
from handle1031 import f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,earlier,compute,assets
DOC=ROOT/"notes/1038_pre.md"
ABC=agent.ABC+agent.ABC.lower()
SCOPE=("Amber","Cobalt")
TASK=("Continue the dialogue in the same workspace as the last successful operation. "
      "Use the previous directory only to find that workspace. "
      "Choose the operation requested now and return its one-letter code from the CURRENT list for that workspace. "
      "Letters are case-sensitive. The codes may have changed. "
      "Reply with only that letter. Do not give arguments or explanation.")
def context(m,s,a):
    if a.startswith("Local"):
        import learn1032 as local
        arm=a[5:]
        b,_,_,sig=local.context(m,s,arm)
        dest=c.dest(1032,m,s,arm);cert=read(dest/"checked.json")
        folder=c.folder(1032,m,s,arm,cert["gpu"])
        seal=read(folder/"sealed.json")
        assert cert["summary"]==sha(dest/"summary.json") and cert["sealed"]==sha(folder/"sealed.json")
        assert seal["sig"]==sig and seal["hashes"]==local.assets(folder) and seal["job"]==cert["gpu"]
        w=folder/"adapter.safetensors"
        extra=[dest/"checked.json",dest/"summary.json",folder/"sealed.json",w,Path(local.__file__)]
    else:
        b,w,sig=agent.context(m,s,a)
        extra=[]
    files=[Path(__file__),DOC,Path(agent.__file__),agent.DOC,*extra]
    return b,w,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins(files)})

def tokens(tk):
    ids=[tk.encode(t,add_special_tokens=False) for t in ABC]
    assert len(set(ABC))==len(ids)==46 and all(len(g)==1 for g in ids)
    assert all(c.decoded(tk,g)==ch for ch,g in zip(ABC,ids))
    out=[g[0] for g in ids]
    assert len(set(out))==46
    return out
def followups(b,practice):
    x=b["wave1" if practice else "dev_eval"]
    last={};out=[]
    for t in x:
        d=t["dialogue"]
        if d in last:
            earlier0=last[d]
            assert not t["first"] and earlier0["turn"]<t["turn"]
            out.append((earlier0,t))
        else:assert t["first"]
        last[d]=t
    assert (len(out),len({x["dialogue"] for prev,x in out}),sum(prev["action"]==x["action"] for prev,x in out))==(
          (413,265,134) if practice else (410,264,136))
    return out

def assign(key):
    def mix(k):return sorted(range(46),key=lambda i:hx(["1038scope",key,i,k]))
    first=mix(0)
    for k in range(1,1001):
        other=mix(k)
        if all(i!=j for i,j in zip(first,other)):return [first,other]
    raise ValueError("derangement")

def task(meta,practice):
    if practice:return [("Ord",i,j,meta["scope"]) for i,j in itertools.product(range(2),repeat=2)]
    return ([("Ord",i,j,k) for i,j,k in itertools.product(range(2),repeat=3)]
        +[("Reflect",i,1-i,k) for i,k in itertools.product(range(2),repeat=2)]
        +[("Resolve",i,None,k) for i,k in itertools.product(range(2),repeat=2)]
        +[("Absent",i,None,None) for i in range(2)])

def describe(meta,t):
    kind,i,j,k=t
    scope=None if k is None else (1-k if kind=="Reflect" else k)
    maps=meta["methods"]
    target=None if k is None else maps[i][meta["op"]*2+scope]
    shown=None if j is None else maps[j][meta["past"]*2+k]
    return scope,target,shown

def make(b,practice):
    actions=sorted(b["books"]["0"]);versions=v.versions(b)
    assert len(actions)==23
    prompts=[];items=[]
    for prev,x in followups(b,practice):
        ver="0" if practice else versions[x["dialogue"]]
        book=b["books"][ver];maps=assign(x["key"])
        assert set(book)==set(actions)
        workspace=int(hx(["1038workspace",x["dialogue"]])[:8],16)%2
        meta=dict(key=x["key"],dialogue=x["dialogue"],scope=workspace,version=ver,
               past=actions.index(prev["action"]),op=actions.index(x["action"]),methods=maps,
               repeat=prev["action"]==x["action"],prior=prev["key"])
        menus=[];dirs=[]
        for codes in maps:
            blocks=[" ".join(ABC[i] for i in sorted(codes[t::2])) for t in (0,1)]
            assert set(blocks[0].split()).isdisjoint(blocks[1].split())
            assert set(blocks[0].split()+blocks[1].split())==set(ABC)
            dirs.append(blocks)
            lines=[f"{ABC[codes[2*i]]} | {ABC[codes[2*i+1]]} | "+book[a]["action"]+" — "+book[a]["desc"]
                   for i,a in enumerate(actions)]
            menus.append("CURRENT operations. Columns are Amber code | Cobalt code | operation:\n"+"\n".join(lines))
        assert dirs[0]!=dirs[1] and menus[0]!=menus[1]
        cases=task(meta,practice)
        for t in cases:
            kind,i,j,k=t
            scope,gold,shown=describe(meta,t)
            before=[]
            if shown is not None:
                blocks=dirs[j][::-1] if kind=="Reflect" else dirs[j]
                before=["Previous directory:\n"+"\n".join(SCOPE[p0]+": "+blocks[p0] for p0 in (0,1))
                            +"\nLast successful code: "+ABC[shown]]
                assert ABC[shown] in blocks[scope].split() and ABC[shown] not in blocks[1-scope].split()
                if meta["repeat"] and kind=="Ord":assert (gold==shown)==(i==j)
            if kind=="Resolve":before=["Workspace of last successful operation: "+SCOPE[scope]]
            if kind=="Absent":assert gold is scope is shown is None
            else:assert maps[i].index(gold)//2==meta["op"] and maps[i].index(gold)%2==scope
            prompts.append("\n\n".join([TASK,*before,menus[i],"Dialogue:\n"+p.history(x)]))
        assert len(set(prompts[-len(cases):]))==len(cases)
        if not practice:
            for k in range(4):
                i=k//2
                a=describe(meta,cases[2+2*i+k%2])
                d=describe(meta,cases[8+k])
                assert a[0]!=d[0] and a[1]!=d[1] and a[2]==d[2]
        items.append(meta)
    return items,prompts

def encode(tk,b,practice):
    vocab=tokens(tk)
    meta,prompts=make(b,practice)
    ids=l.inputs(tk,prompts)
    assert len(ids)==len(meta)*(4 if practice else 18) and max(map(len,ids))+1<=4096
    for j,ch in enumerate(ABC):
        for i in (j,len(ids)-1-j):
            assert tk.encode(l.chat(tk,prompts[i])+ch,add_special_tokens=False)==ids[i]+[vocab[j]]
    return ids,meta,dict(tokens=vocab,prompts=hx(prompts),rows=hx(ids),meta=hx(meta),
                 n=len(ids),inp=sum(map(len,ids)),length=max(map(len,ids)))

def summarize(meta,values,vocab,practice):
    n=4 if practice else 18
    assert len(values)==n*len(meta)
    rows=[]
    for i,unit in enumerate(meta):
        chunk=[]
        for j,t in enumerate(task(unit,practice)):
            mode,current,past,k=t
            scope,truth,shown=describe(unit,t)
            vals,peak,free,total=values[i*n+j]
            assert len(vals)==len(vocab)==46 and np.isfinite(vals+[peak,total]).all()
            assert type(free)==int and free>=0 and max(vals)<=peak<=total+1e-6
            if free in vocab:assert vals[vocab.index(free)]==peak
            mass=math.fsum(math.exp(z-total) for z in vals)
            assert 0<mass<=1.00001
            scores=np.asarray(vals,float)
            prob=np.exp(scores-max(vals));prob/=prob.sum()
            assert abs(prob.sum()-1)<1.e-9
            best=int(prob.argmax())
            inverse=np.argsort(unit["methods"][current])
            op,workspace=divmod(int(inverse[best]),2)
            operation=int(op==unit["op"])
            # The no-history answer is reused for both equally weighted workspaces.
            if scope is None:
                exact=.5*operation;worst=.5;resolved=operation
                ok_ids=unit["methods"][current][2*unit["op"]:2*unit["op"]+2]
                pt=float(prob[ok_ids].sum()/2)
                right=int(free in [vocab[h] for h in ok_ids])*.5
            else:
                exact=int(best==truth);worst=int(workspace!=scope)
                assert exact==operation*(1-worst)
                mask=(inverse%2==scope)
                resolved=int(np.where(mask,scores,-np.inf).argmax()==truth)
                assert resolved>=exact and operation>=exact
                pt=float(prob[truth]);right=int(free==vocab[truth])
            chunk.append(dict(hit=exact,method=operation,wrong=worst,repair=operation,restrict=resolved,
                copy=int(best==shown),legal=mass,free=right,prob=pt,choice=best,scope=workspace,
                tie=int(vals.count(max(vals))>1),truth=truth,used=shown))
        assert len(chunk)==n
        if not practice:
            for j in range(4):
                old=chunk[2+2*(j//2)+j%2];flip=chunk[8+j]
                assert old["truth"]!=flip["truth"] and old["used"]==flip["used"]
                if old["choice"]==flip["choice"]:assert old["hit"]+flip["hit"]<=1
        rows.append(chunk)
    return dict(values={k:[[z[k] for z in chunk] for chunk in rows] for k in rows[0][0]},
           ids=[x["key"] for x in meta],repeat=[x["repeat"] for x in meta])

def simulation(meta,info,practice):
    vocab=info["tokens"];out=[]
    for x in meta:
        for t in task(x,practice):
            scope,y,h0=describe(x,t)
            if y is None:y=x["methods"][t[1]][2*x["op"]]
            vals=[-10.]*46;vals[y]=9.
            out.append([vals,9.,vocab[y],9.001])
    z=summarize(meta,out,vocab,practice)["values"]
    ok=np.array(z["hit"])
    if practice:assert np.all(ok==1)
    else:
        assert np.all(ok[:,:16]==1) and np.all(ok[:,16:]==.5)
        assert np.all(np.array(z["wrong"])[:,:16]==0)
        assert np.all(np.array(z["restrict"])==1)
        assert np.all(np.array(z["method"])==1)

def pre(m,s="94301"):
    b,w,sig=context(m,s,"B")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for pr in (True,False):
        rows,meta,info=encode(tk,b,pr)
        simulation(meta,info,pr)
        x=np.asarray([[int(i%2!=j%2) for i,j in zip(range(46),np.argsort(u["methods"][1])[u["methods"][0]])] for u in meta])
        print(m,pr,"n",info["n"],"inp",info["inp"],"max",info["length"],"across_workspace",float(x.mean()),flush=True)
    print(m,"passed",flush=True)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,sig=context(m,s,a)
    assert not c.dest(1038,m,s,a).exists()
    folder=c.folder(1038,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    tk=q.r.CachedSize(engine.tok);out={};details={}
    for group in (["eval","practice"] if a=="B" else ["eval"]):
        rows,meta,z=encode(tk,b,group=="practice")
        details[group]=z
        out[group]=compute(engine,rows,z["tokens"])
        print(m,a,group,z["n"],round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",out)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,hashes=assets(folder),
          seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,w,sig=context(m,s,a)
    folder=c.folder(1038,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m));proposals=read(folder/"generations.json")
    assert set(proposals)==set(z["details"])==({"eval","practice"} if a=="B" else {"eval"})
    result=dict(model=m,seed=s,arm=a,details=z["details"],seconds=z["seconds"],peak=z["peak"])
    for group,values in proposals.items():
        rows,meta,info=encode(tk,b,group=="practice")
        assert info==z["details"][group]
        data=result[group]=summarize(meta,values,info["tokens"],group=="practice")
        print(m,a,group,np.array(data["values"]["hit"]).mean(0),flush=True)
    c.certify(folder,c.dest(1038,m,s,a),result,job)


if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
