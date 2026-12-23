"""Random per-request action handles. All 23 choices dispatch a valid operation."""
import os,sys,time,sqlite3,itertools,math
from collections import Counter
from pathlib import Path
import numpy as np
import probe1021 as earlier
import exchange1030 as literal
from exchange1030 import f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx
from filter1000 import assets
DOC=ROOT/"notes/1031_pre.md"
ABC="ABCDEFGHIJKLMNOPQRSTUVW"
TASK=("Choose the next operation for the dialogue. Return only its one-letter code from the current list. "
      "Codes are assigned separately for each session. Earlier examples may use different codes. "
      "Use the current list to determine the correct code. Do not output any arguments or explanation.")
CELLS=((0,0),(0,1),(1,0),(1,1),(0,None),(1,None))
def context(m,s,a):
    if a in ("Cold","B"):
        b,_,w,book,source=r.context(m,s,a)
    elif "_" in a:
        b,_,_,_,sig=literal.context(m,s,a)
        folder,proof=earlier.w10.previous(1030,m,s,a,sig)
        w=folder/"adapter.safetensors"
        source=dict(files={**sig["files"],**c.pins([*proof,w])})
    else:b,w,source=earlier.context(m,s,a)
    files=[Path(__file__),DOC,Path(earlier.__file__),Path(literal.__file__),Path(f.__file__),Path(r.__file__)]
    return b,w,dict(model=m,seed=s,arm=a,files={**source["files"],**c.pins(files)})

def letters(tk):
    choices=[tk.encode(ch,add_special_tokens=False) for ch in ABC]
    assert all(len(row)==1 for row in choices)
    ids=[row[0] for row in choices]
    assert len(ids)==len(set(ids))==len(ABC)==23
    assert all(c.decoded(tk,[i])==ch for ch,i in zip(ABC,ids))
    return ids

def assign(key,actions):
    primary=sorted(actions,key=lambda name:hx(["1031first",key,name]))
    for i in range(1000):
        secondary=sorted(actions,key=lambda name:hx(["1031other",key,i,name]))
        if all(a!=b for a,b in zip(primary,secondary)):break
    else:raise ValueError("permutation")
    return [dict(zip(names,range(23))) for names in (primary,secondary)]

def design(b,practice):
    versions=v.versions(b)
    records=b["wave1" if practice else "dev_eval"]
    actions=sorted(b["books"]["0"])
    assert len(records)==(733 if practice else 730) and len(actions)==23
    prompts=[];meta=[]
    for x in records:
        version="0" if practice else versions[x["dialogue"]]
        book=b["books"][version]
        assert set(actions)==set(book)
        pair=assign(x["key"],actions)
        docs=p.retrieval(b,x,4)
        assert len(docs)==2
        menus=[];blocks=[]
        for link in pair:
            lines=sorted(ABC[link[a]]+"  "+book[a]["action"]+" — "+book[a]["desc"] for a in actions)
            menus.append("Current operations:\n"+"\n".join(lines))
            text=[p.history(z)+"\nChosen code: "+ABC[link[z["action"]]] for z in docs]
            blocks.append("Earlier examples:\n"+"\n\n".join(text))
        assert menus[0]!=menus[1] and blocks[0]!=blocks[1]
        groups=CELLS[:4] if practice else CELLS
        for m,e in groups:
            parts=[TASK,menus[m]]+([] if e is None else [blocks[e]])+["Dialogue:\n"+p.history(x)]
            prompts.append("\n\n".join(parts))
        assert len(set(prompts[-len(groups):]))==len(groups)
        meta.append(dict(key=x["key"],dialogue=x["dialogue"],version=version,
              target=[link[x["action"]] for link in pair],
              methods=[[link[a] for a in actions] for link in pair],
              examples=[[link[z["action"]] for z in docs] for link in pair],
              docs=[z["key"] for z in docs],count=sum(z["action"]==x["action"] for z in docs)))
    return prompts,meta
def encode(tk,b,practice):
    prompts,meta=design(b,practice)
    vocab=letters(tk)
    rows=l.inputs(tk,prompts)
    assert max(map(len,rows))+1<=4096
    for j,tok in enumerate(vocab):
        for i in (j,len(rows)-1-j):
            assert tk.encode(l.chat(tk,prompts[i])+ABC[j],add_special_tokens=False)==rows[i]+[tok]
    for x in meta:
        assert x["target"][0]!=x["target"][1]
        for i in (0,1):assert x["examples"][i].count(x["target"][i])==x["count"]
    return rows,meta,dict(tokens=vocab,prompts=hx(prompts),rows=hx(rows),meta=hx(meta),
                 n=len(rows),inp=sum(map(len,rows)),counts={str(i):sum(z["count"]==i for z in meta) for i in range(3)})
def compute(engine,rows,vocab):
    import torch
    engine.net.eval()
    out=[None]*len(rows)
    budget=8192 if engine.name in ("o332","ms24") else 16384
    order=sorted(range(len(rows)),key=lambda i:len(rows[i]))
    vid=torch.as_tensor(vocab,device="cuda")
    start=0
    with torch.inference_mode():
        while start<len(order):
            end=start+1
            while end<len(order) and (end-start+1)*len(rows[order[end]])<=budget:end+=1
            chunk=order[start:end];lasts=[]
            a=np.full((len(chunk),len(rows[chunk[-1]])),engine.tok.pad_token_id,dtype=np.int64)
            for j,k in enumerate(chunk):
                a[j,:len(rows[k])]=rows[k];lasts.append(len(rows[k])-1)
            h=engine.decoder(input_ids=torch.as_tensor(a,device="cuda"),use_cache=False).last_hidden_state
            scores=l.readout(engine,h[torch.arange(len(chunk),device="cuda"),torch.as_tensor(lasts,device="cuda")]).float()
            legal=scores[:,vid]
            vals,ix=scores.max(1)
            logz=torch.logsumexp(scores,dim=1)
            for idx,s0,peak,t0,total in zip(chunk,legal.tolist(),vals.tolist(),ix.tolist(),logz.tolist(),strict=True):
                assert out[idx] is None
                out[idx]=[s0,peak,t0,total]
            start=end
    assert all(z is not None for z in out)
    return out

def summarize(meta,values,tokens,practice):
    cells=CELLS[:4] if practice else CELLS
    assert len(values)==len(meta)*len(cells)
    rows=[]
    for i,request in enumerate(meta):
        q0=[]
        for j,(m,e) in enumerate(cells):
            a,peak,unrestricted,total=values[i*len(cells)+j]
            assert len(a)==len(tokens)==23 and np.isfinite(a+[peak,total]).all()
            assert type(unrestricted)==int and unrestricted>=0
            assert max(a)<=peak<=total+1e-6
            if unrestricted in tokens:assert a[tokens.index(unrestricted)]==peak
            mass=math.fsum(math.exp(v0-total) for v0 in a)
            assert 0<mass<=1.00001
            prob=np.exp(np.array(a,float)-max(a));prob/=prob.sum()
            assert abs(prob.sum()-1)<1e-9
            best=int(prob.argmax());truth=request["target"][m];wrong=request["target"][1-m]
            shown=request["examples"][e] if e is not None else []
            assert truth!=wrong
            q0.append(dict(hit=int(best==truth),prob=float(prob[truth]),wrong=int(best==wrong),
                rival=float(prob[wrong]),displayed=int(best in shown),mass=mass,free=int(unrestricted==tokens[truth]),
                allowed=int(unrestricted in tokens),choice=best,tie=int(a.count(max(a))>1),
                margin=float(a[truth]-a[wrong]),nll=float(-np.log(max(1e-100,prob[truth])))))
        rows.append(q0)
    keys=list(rows[0][0])
    return dict(views=CELLS[:len(cells)],values={k:[[c0[k] for c0 in row] for row in rows] for k in keys},
         targets=[v0["target"] for v0 in meta],shown=[v0["count"] for v0 in meta],ids=[v0["key"] for v0 in meta])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,sig=context(m,s,a)
    assert not c.dest(1031,m,s,a).exists()
    folder=c.folder(1031,m,s,a,job);folder.mkdir(exist_ok=False)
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
    folder=c.folder(1031,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m));proposals=read(folder/"generations.json")
    assert set(proposals)==set(z["details"])==({"eval","practice"} if a=="B" else {"eval"})
    result=dict(model=m,seed=s,arm=a,details=z["details"],seconds=z["seconds"],peak=z["peak"])
    for group,values in proposals.items():
        rows,meta,info=encode(tk,b,group=="practice")
        assert info==z["details"][group]
        data=result[group]=summarize(meta,values,info["tokens"],group=="practice")
        print(m,a,group,np.array(data["values"]["hit"]).mean(0),flush=True)
    c.certify(folder,c.dest(1031,m,s,a),result,job)

def pre(m,s="94301"):
    b,w,sig=context(m,s,"B")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for pr in (True,False):
        rows,meta,info=encode(tk,b,pr)
        tokens=info["tokens"]
        cells=CELLS[:4] if pr else CELLS
        full=[]
        for x in meta:
            for i,j in cells:
                y=x["target"][i];raw=[-10.]*23;raw[y]=8.
                full.append([raw,8.,tokens[y],8.001])
        test=summarize(meta,full,tokens,pr)["values"]
        assert np.mean(test["hit"])==np.mean(test["free"])==1 and np.mean(test["wrong"])==0
        print(m,pr,info["inp"],info["counts"],flush=True)
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
