"""Score correspondence options directly, with uniform permutation averaging."""
import sqlite3
import os,sys,itertools,time
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import metadata955 as meta
from metadata955 import a,b,p,c,ROOT,OUT,VERSIONS
from binding951 import br,l,put,read,hx,sha
import support955 as support
DOC=ROOT/"notes/955_judge.md"
MODES=("short","full")

def menu(pub,fields,dom,mode):
    lines=[s for s in pub.splitlines()[1:] if s.startswith(dom+".")]
    assert lines==sorted(lines)
    if mode=="full":
        lines+=["Field descriptions:"]+[k+": "+v for k,v in sorted(fields[dom].items())]
    return "\n".join(lines)

def tasks(menus,fields):
    result=[];info=[]
    prev=a.parse(menus["0"])
    domains=sorted(set(map(a.domain,prev)))
    for v,mode in itertools.product(VERSIONS,MODES):
        cur=a.parse(menus[v])
        for d in domains:
            t=a.orbit(a.structures(prev,cur,d))
            old=menu(menus["0"],fields["0"],d,mode)
            now=menu(menus[v],fields[v],d,mode)
            head=("The tools below have been renamed. Each method and argument has the same meaning as before. "
                  "A question mark marks an optional argument. Choose the current name with the same role as the requested old name.\n\n"
                  "OLD\n"+old+"\n\nCURRENT\n"+now+"\n\n")
            for kind in ["methods","fields"]:
                for original,candidates in sorted(t[kind].items()):
                    if len(candidates)==1:continue
                    assert 2<=len(candidates)<=3
                    for perm in itertools.permutations(candidates):
                        options="\n".join("ABC"[j]+". "+item for j,item in enumerate(perm))
                        spec="method" if kind=="methods" else "argument"
                        query=f"Which current {spec} matches the old {spec} '{original}'?\n{options}\nRespond with ONLY the letter of the best option."
                        result.append([dict(role="system",content="You compare API documentation. Follow the requested format exactly."),
                                    dict(role="user",content=head+query)])
                        info.append((v,mode,d,kind,original,list(perm)))
    return result,info

def encode(tk,prompts):
    seqs=l.inputs(tk,prompts)
    assert max(map(len,seqs))<4096
    letters=[]
    for v in "ABC":
        variants=[]
        for mark in [v," "+v]:
            enc=c.encode(tk,mark)
            if len(enc)==1 and c.decoded(tk,enc).strip()==v:variants.append(enc[0])
        letters.append(sorted(set(variants)))
    width=min(map(len,letters))
    assert width>0 and len({x for q in letters for x in q})==sum(map(len,letters))
    if len(set(map(len,letters)))!=1:
        ids=[c.encode(tk,v) for v in "ABC"]
        assert all(len(q)==1 for q in ids)
        letters=ids
    return seqs,letters

def predict(engine,seqs,letters):
    import torch
    outputs=[None]*len(seqs)
    engine.net.eval()
    budget=8192 if engine.name in ("o332","ms24") else 16384
    ids=torch.tensor(letters,device="cuda")
    with torch.inference_mode():
        work=sorted(enumerate(seqs),key=lambda z:len(z[1]))
        while work:
            n=1
            while n<len(work) and len(work[n][1])*(n+1)<=budget:n+=1
            batch=work[:n];del work[:n]
            z=np.full((n,len(batch[-1][1])),engine.tok.pad_token_id,dtype=np.int64)
            pos=[]
            for k,(_,seq) in enumerate(batch):
                z[k,:len(seq)]=seq;pos.append(len(seq)-1)
            h=engine.decoder(input_ids=torch.as_tensor(z,device="cuda"),use_cache=False).last_hidden_state
            scores=l.readout(engine,h[torch.arange(n,device="cuda"),torch.tensor(pos,device="cuda")]).float()
            values=torch.logsumexp(scores[:,ids],dim=2)
            for (idx,_),x in zip(batch,values.tolist(),strict=True):outputs[idx]=x
    assert all(q is not None for q in outputs)
    return outputs

def assign(menus,info,scores):
    predictions={v:{} for v in VERSIONS}
    vals=defaultdict(list)
    for spec,y in zip(info,scores,strict=True):
        v,mode,d,kind,old,perm=spec
        y=np.array(y[:len(perm)],float)
        assert np.isfinite(y).all()
        for new,x in zip(perm,y-y.mean(),strict=True):
            vals[v,mode,d,kind,old,new].append(float(x))
    src=a.parse(menus["0"])
    for v,mode in itertools.product(VERSIONS,MODES):
        dest=a.parse(menus[v])
        out={}
        for d in sorted(set(map(a.domain,src))):
            def get(kind,k,u):
                row=vals.get((v,mode,d,kind,k,u),[])
                assert len(row) in (0,2,6)
                return sum(row)/len(row) if row else 0.
            choices=a.structures(src,dest,d)
            methods,slots=a.best(choices,lambda x,y:get("methods",x,y),lambda x,y,_:get("fields",x,y))
            for op,method in methods.items():
                out[op]=dict(action=method,fields={k:slots[k] for k in src[op]["fields"]})
        predictions[v][mode]=out
    return predictions

def context(m,s,mode):
    assert mode=="Judge" and str(s)=="94301"
    u=meta.sources()
    u.update(c.pins([*br.files(m),Path(__file__),Path(support.__file__),DOC]))
    data=p.benchmark(s);menus=b.public(data)
    fields={v:meta.fields(v) for v in menus}
    prompts,info=tasks(menus,fields)
    return data,menus,prompts,info,dict(model=m,seed=str(s),files=u,menus=hx(menus),slots=hx(fields),
                                      prompts=hx(prompts),queries=hx(info))

def run(m,s,mode):
    import torch
    t=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    _,_,prompts,info,sig=context(m,s,mode)
    assert not c.dest(955,m,s,mode).exists()
    folder=c.folder(955,m,s,mode,job)
    folder.mkdir(exist_ok=False)
    eng=br.init(m,s,folder,None)
    ids,letters=encode(eng.tok,prompts)
    print(len(ids),max(map(len,ids)),letters,flush=True)
    y=predict(eng,ids,letters)
    put(folder/"options.json",y)
    assert sig==context(m,s,mode)[-1]
    put(folder/"sealed.json",dict(job=job,sig=sig,ids=hx([ids,letters]),seconds=time.monotonic()-t,
            peak=torch.cuda.max_memory_allocated(),hashes=c.pins([folder/"environment.json",folder/"options.json"])),True)

def verify(job,m,s,mode):
    data,menus,prompts,info,sig=context(m,s,mode)
    folder=c.folder(955,m,s,mode,job)
    z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job
    assert z["hashes"]==c.pins([folder/"environment.json",folder/"options.json"])
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    ids,letters=encode(tk,prompts)
    assert hx([ids,letters])==z["ids"]
    y=read(folder/"options.json")
    pred=assign(menus,info,y)
    orbits={v:{d:a.orbit(a.structures(a.parse(menus["0"]),a.parse(menus[v]),d))
              for d in meta.fields(v)} for v in VERSIONS}
    quality={v:{k:meta.quality(q,data["books"][v],orbits[v]) for k,q in h.items()} for v,h in pred.items()}
    q=dict(job=job,model=m,seed=s,seconds=z["seconds"],pred=pred,quality=quality,cost={})
    for tag in MODES:
        rows=[len(seq) for seq,i in zip(ids,info) if i[1]==tag]
        q["cost"][tag]=dict(prompts=len(rows),tokens=sum(rows))
    if (c.dest(943,m,s,"B")/"checked.json").exists():
        src={}
        _,tokens=support.trace.callfile(943,m,s,"B",src)
        orc,t,names,scores=support.scores(data,tokens["dev_eval"],tk,pred,orbits)
        q["comparison"]=dict(oracle=orc,stats={k:t[h] for k,h in names.items()},scores={k:scores[h] for k,h in names.items()},source=src)
        print(m,sum(orc),q["comparison"]["stats"],flush=True)
    c.certify(folder,c.dest(955,m,s,mode),q,job)

def pre(*models):
    for m in models:
        data,menus,prompts,info,sig=context(m,"94301","Judge")
        tk=br.replay.CachedSize(c.get_tokenizer(m))
        ids,letters=encode(tk,prompts)
        print(m,len(ids),max(map(len,ids)),letters,flush=True)
    # A constant response-letter preference must cancel exactly.
    maps=assign(menus,info,[[2.,1.,.5]]*len(info))
    for v,d in maps.items():
        assert all(x==a.solve(menus["0"],menus[v],[],"Structure")[0] for x in d.values())
    print("constant option bias cancelled across all choices")
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
