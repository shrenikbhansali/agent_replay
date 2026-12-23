"""Disentangle a position shortcut from the name of the workspace."""
import os,sys,time,sqlite3,itertools,json,math
from pathlib import Path
import numpy as np
import scope1038 as agent
from scope1038 import c,r,l,ap,br,q,hx,ROOT,put,read,sha,compute,assets
DOC=ROOT/"notes/1041_pre.md"
S=agent.SCOPE
HEAD="CURRENT operations. Columns are Amber code | Cobalt code | operation:"
def context(m,s,a):
    if a.startswith("Learn"):
        import dispatch1039 as worker
        arm=a[5:]
        b,_,_,sig=worker.context(m,s,arm)
        dest=c.dest(1039,m,s,arm);cert=read(dest/"checked.json")
        folder=c.folder(1039,m,s,arm,cert["gpu"])
        seal=read(folder/"sealed.json")
        assert cert["summary"]==sha(dest/"summary.json") and cert["sealed"]==sha(folder/"sealed.json")
        assert seal["sig"]==sig and seal["hashes"]==worker.assets(folder) and seal["job"]==cert["gpu"]
        w=folder/"adapter.safetensors"
        proof=[dest/"checked.json",dest/"summary.json",folder/"sealed.json",w,Path(worker.__file__)]
    else:
        b,w,sig=agent.context(m,s,a)
        _,proof=agent.earlier.w10.previous(1038,m,s,a,sig,False)
    files=[Path(__file__),DOC,Path(agent.__file__),agent.DOC,*proof]
    return b,w,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins(files)})

def change(text,old=0,current=0,rename=0,resolved=False,compress=False):
    assert all(z in (0,1) for z in (old,current,rename))
    header,pre,menu,dialogue=text.split("\n\n",3)
    assert header==agent.TASK and dialogue.startswith("Dialogue:\n")
    if resolved:
        assert pre.startswith("Workspace of last successful operation: ") and old==0
        k=S.index(pre.split(": ")[1])
        before="Workspace of last successful operation: "+S[k^rename]
    else:
        one,left,right,last=pre.split("\n")
        assert one=="Previous directory:" and last.startswith("Last successful code: ")
        code=last.split(": ")[1]
        assert len(code)==1
        lists=[]
        for j,line in enumerate((left,right)):
            name,letters=line.split(": ")
            assert name==S[j] and len(letters.split())==23
            lists.append(letters)
        matches=[j for j,d in enumerate(lists) if code in d.split()]
        assert len(matches)==1
        if compress:before="Workspace of last successful operation: "+S[matches[0]^rename]
        else:
            before="\n".join([one]+[S[j^rename]+": "+lists[j] for j in (old,old^1)]+[last])
    rows=menu.split("\n")
    assert rows[0]==HEAD and len(rows)==24
    order=(current,current^1)
    top="CURRENT operations. Columns are "+" | ".join(S[j^rename]+" code" for j in order)+" | operation:"
    ops=[]
    for row in rows[1:]:
        a,b,d=row.split(" | ",2)
        assert a in agent.ABC and b in agent.ABC and a!=b and len(a)==len(b)==1
        ops.append(" | ".join([(a,b)[j] for j in order]+[d]))
    new="\n\n".join([header,before,"\n".join([top]+ops),dialogue])
    if not (old or current or rename or compress):assert new==text
    return new
def direction(req):return int(hx(["1041direction",req["dialogue"]])[:8],16)%2
def cells(req):
    # Entries are 1038 source, previous rows reversed, current columns reversed.
    i=direction(req)
    return ([(2+2*i+k,h,t) for h,t,k in itertools.product(range(2),repeat=3)]
          +[(12+2*i+k,0,t) for t,k in itertools.product(range(2),repeat=2)]
          +[(6*i+k,0,0) for k in range(2)]+[(8+2*i+k,0,0) for k in range(2)])

def encode(tk,b):
    meta,texts=agent.make(b,False)
    vocab=agent.tokens(tk)
    prompts=[];fixed=[]
    for i,req in enumerate(meta):
        group=cells(req)
        assert len(group)==16
        for j,(sid,h,t) in enumerate(group):
            original=texts[i*18+sid]
            now=change(original,h,t,resolved=8<=j<12)
            if h==t==0:
                assert now==original
                fixed.append((len(prompts),original))
            if j<8:
                assert change(original,0,t,compress=True)==change(texts[i*18+12+2*direction(req)+(j%2)],0,t,resolved=True)
            prompts.append(now)
        assert len(set(prompts[-16:]))==16
    ids=l.inputs(tk,prompts)
    check=l.inputs(tk,[z for k,z in fixed])
    assert all(ids[k]==raw for (k,_),raw in zip(fixed,check,strict=True))
    assert len(ids)==6560 and max(map(len,ids))+1<=4096
    for j,ch in enumerate(agent.ABC):
        assert tk.encode(l.chat(tk,prompts[j])+ch,add_special_tokens=False)==ids[j]+[vocab[j]]
    return ids,meta,dict(tokens=vocab,prompts=hx(prompts),rows=hx(ids),fixed=hx(check),meta=hx(meta),
                 n=len(ids),inp=sum(map(len,ids)),length=max(map(len,ids)))

def summarize(meta,values,vocab):
    assert len(values)==len(meta)*16
    rows=[]
    for i,req in enumerate(meta):
        cases=agent.task(req,False);chunk=[]
        for j,(sid,h,t) in enumerate(cells(req)):
            tri=cases[sid];ws,truth,shown=agent.describe(req,tri)
            assert ws in (0,1) and tri[1]==direction(req)
            vals,peak,free,total=values[16*i+j]
            assert len(vals)==len(vocab)==46 and np.isfinite(vals+[peak,total]).all()
            assert type(free)==int and max(vals)<=peak<=total+1.e-6
            if free in vocab:assert vals[vocab.index(free)]==peak
            mass=math.fsum(math.exp(v0-total) for v0 in vals)
            assert 0<mass<=1.00001
            best=int(np.argmax(vals));inv=np.argsort(req["methods"][tri[1]])
            op,scope=divmod(int(inv[best]),2)
            win=int(best==truth)
            assert win==int(op==req["op"] and scope==ws)
            constrained=int(np.where(inv%2==ws,np.array(vals,float),-np.inf).argmax()==truth)
            assert constrained>=win
            chunk.append(dict(hit=win,method=int(op==req["op"]),wrong=int(scope!=ws),copy=int(best==shown),
                  scope=scope,amber=int(scope==0),first=int(scope==t),goal_first=int(ws==t),legal=mass,
                  restrict=constrained,choice=best,truth=truth,free=int(free==vocab[truth]),cell=sid))
        assert len(chunk)==16
        for k in range(2):assert len({t["truth"] for t in chunk[k:14:2]})==1 and chunk[k]["truth"]!=chunk[14+k]["truth"]
        rows.append(chunk)
    return dict(values={k:[[v0[k] for v0 in row] for row in rows] for k in rows[0][0]},
        ids=[req["key"] for req in meta],repeat=[req["repeat"] for req in meta],direction=[direction(req) for req in meta])

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,sig=context(m,s,a)
    assert not c.dest(1041,m,s,a).exists()
    folder=c.folder(1041,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    ev,meta,details=encode(q.r.CachedSize(engine.tok),b)
    out=compute(engine,ev,details["tokens"])
    put(folder/"generations.json",dict(eval=out))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,hashes=assets(folder),
          seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    b,w,sig=context(m,s,a)
    folder=c.folder(1041,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,meta,details=encode(tk,b)
    assert details==z["details"]
    data=summarize(meta,read(folder/"generations.json")["eval"],details["tokens"])
    study,arm=(1039,a[5:]) if a.startswith("Learn") else (1038,a)
    before=read(c.dest(study,m,s,arm)/"summary.json")["eval"]
    assert before["ids"]==data["ids"]
    wins=[[int(data["values"]["choice"][i][j]==before["values"]["choice"][i][sid])
           for j,(sid,h,k) in enumerate(cells(req)) if h==k==0] for i,req in enumerate(meta)]
    assert np.shape(wins)==(410,8)
    print(m,a,"repeats",float(np.mean(wins)),np.mean(data["values"]["hit"],0),flush=True)
    c.certify(folder,c.dest(1041,m,s,a),dict(model=m,seed=s,arm=a,details=details,eval=data,
          repeats=wins,seconds=z["seconds"],peak=z["peak"]),job)
def simulate(meta,info):
    vocab=info["tokens"];out=[]
    for req in meta:
        for j,(sid,h,t) in enumerate(cells(req)):
            w,y,z=agent.describe(req,agent.task(req,False)[sid])
            logits=[-9.]*46;logits[y]=9.
            out.append([logits,9.,vocab[y],9.001])
    val=summarize(meta,out,vocab)["values"]
    assert np.all(np.array(val["hit"])==1) and np.mean(val["first"])==.5
    assert np.all(np.array(val["wrong"])==0) and np.mean(val["amber"])==.5
def pre(m,s="94301"):
    b,w,sig=agent.context(m,s,"B")
    rows,meta,info=encode(q.r.CachedSize(c.get_tokenizer(m)),b)
    simulate(meta,info)
    print(m,"passed",info["n"],info["inp"],info["length"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

