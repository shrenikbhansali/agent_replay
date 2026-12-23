"""Feed each accepted output back as the next state. Reconstruct every transition on CPU."""
import os,sys,sqlite3,time,json
from collections import Counter
from pathlib import Path
import numpy as np
import roll1014 as dataset
import read1009 as get
from read1009 import c,br,l,ROOT,sha,hx,read,put,CAP,r,d0,p,base,cheap,full,prior
DOC=ROOT/"notes/1019_pre.md"
CONDITIONS=[(v,k) for v in ("C","X") for k in (0,1)]
def context(m,s,a):
    if a=="Parent":
        _,folder,proof=p.verified(m,s)
        w=folder/"parent.safetensors"
    else:w,proof=get.load(m,s,a)
    files=[Path(j.__file__) for j in (get,base,cheap,full,prior,get.t)]
    files+=[Path(__file__),DOC,dataset.MAN,*p.files(m),*proof,w]
    episodes=dataset.checked()
    return episodes,w,dict(model=m,seed=s,arm=a,files={**dataset.pins(),**c.pins(files)})
def encode(s,z,v):
    ordered=dict(sorted(z.items(),key=lambda item:r.fields(s,v)[item[0]]))
    return r.form(s,ordered,v)
def instruction(before,k,exchange):
    system,user=exchange
    return "\n\n".join([r.HEAD,r.menu(k),"Previous state:\n"+before,
                        "Dialogue:\nSystem: "+system+"\nUser: "+user])
def transition(state,k,action):
    # The previous accepted method identifies the current service. No reference fields or values.
    service,v,held=state
    op,args=action
    denied=(state,False)
    if op!=r.method(service,k) or args is None:return denied
    rev={surface:role for role,surface in r.fields(service,k).items()}
    if not set(args)<=set(rev) or any(type(z)!=str for z in args.values()):return denied
    return (service,k,{rev[key]:value for key,value in args.items()}),True
def same(z,goal):
    return set(z)==set(goal) and all(val in goal[role] for role,val in z.items())
def state0(x,v,k):
    s=x["service"];prior=k if v=="C" else 1-k
    return s,prior,dict(x["first"])
def validate(s,k,action,accepted,nextstate):
    # Independently test structural acceptability from the current public schema.
    op,args=action
    legal=bool(args is not None and op==r.method(s,k) and set(args)<=set(r.fields(s,k).values())
               and all(isinstance(value,str) for value in args.values()))
    assert accepted==legal
    if legal:assert (s,k,r.translate(s,k,op,args))==nextstate
def run_steps(xs,tk,get_answer):
    current={(i,v,k):state0(x,v,k) for i,x in enumerate(xs) for v,k in CONDITIONS}
    log={key:[] for key in current}
    for i,x in enumerate(xs):
        for k in (0,1):
            s,v,data=current[i,"X",k]
            # Registered conversion only for checking that the known-map starting point is C.
            assert (s,k,data)==current[i,"C",k]
    lengths=[len(x["events"]) for x in xs]
    trace=[];inputs=outputs=0;raw=[]
    for depth in range(max(lengths)):
        which=[key for key in current if lengths[key[0]]>depth]
        shown=[encode(*[current[key][j] for j in (0,2,1)]) for key in which]
        prompts=[instruction(before,k,xs[i]["events"][depth]["exchange"]) for (i,v,k),before in zip(which,shown)]
        ids=l.inputs(tk,prompts)
        assert max(map(len,ids))+CAP<=4096
        ys=get_answer(depth,ids)
        assert len(ys)==len(which)
        inputs+=sum(map(len,ids));outputs+=sum(map(len,ys));raw.append(ys)
        passed=0
        for key,z in zip(which,ys):
            i,v,k=key
            old=current[key]
            action=r.parse(l.answer(tk,z,cap=CAP))
            new,ok=transition(old,k,action)
            validate(old[0],k,action,ok,new)
            if not ok:assert old==new
            current[key]=new;passed+=int(ok)
            log[key].append((ok,new))
        trace.append(dict(n=len(which),addresses=hx(which),prior=hx(shown),prompts=hx(ids),accepted=passed,maxlen=max(map(len,ids))))
    assert sum(t["n"] for t in trace)==6256
    return raw,log,dict(inputs=inputs,outputs=outputs,trace=trace)
def outcomes(xs,log):
    blocks={}
    for v,k in CONDITIONS:
        scores=[];turns=[]
        for i,x in enumerate(xs):
            stats=[];hist=log[i,v,k]
            assert len(hist)==len(x["events"])
            for ev,(ok,state) in zip(x["events"],hist):
                s,ver,z=state
                assert s==x["service"]
                content=same(z,ev["answers"]);active=(ver==k)
                issued=bool(ok and active and content)
                assert (not ok) or active
                stats.append(dict(action=issued,current=active and content,content=content,
                    rejected=not ok,wrong=ok and not issued,obsolete=not active,accepted=ok))
            assert all(int(z["action"])+int(z["rejected"])+int(z["wrong"])==1 for z in stats)
            t=stats[-1];first=stats[0]
            counts={q:sum(y[q] for y in stats) for q in stats[0]}
            n=len(stats)
            z=dict(terminal=t["current"],content=t["content"],obsolete=t["obsolete"],last=t["action"],
                   all=counts["action"]==n,any=counts["action"]>0,current_all=counts["current"]==n,
                   first=first["action"],early_wrong=first["wrong"],early_reject=first["rejected"],
                   original=stats[x["which"]]["action"],original_current=stats[x["which"]]["current"],
                   any_wrong=counts["wrong"]>0,any_reject=counts["rejected"]>0,none_accepted=not counts["accepted"],
                   recovered=not first["action"] and t["current"],after_reject=first["rejected"] and t["current"],
                   after_wrong=first["wrong"] and t["current"],declined=first["action"] and not t["current"])
            assert int(z["terminal"])-int(z["first"])==int(z["recovered"])-int(z["declined"])
            if v=="C":assert not t["obsolete"]
            else:assert t["obsolete"]==z["none_accepted"]
            for w,cnt in counts.items():z["fraction_"+w]=cnt/n
            z["later_actions"]=(counts["action"]-int(first["action"]))/max(n-1,1)
            scores.append({u:float(w) for u,w in z.items()});turns+=stats
        levels={u:[z[u] for z in scores] for u in scores[0]}
        blocks[v+str(k)]=dict(levels=levels,turns={u:[int(z[u]) for z in turns] for u in turns[0]})
    return blocks
def assets(f):return c.pins([f/"environment.json",f/"generations.json"])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    xs,w,sig=context(m,s,a)
    assert not c.dest(1019,m,s,a).exists()
    f=c.folder(1019,m,s,a,job);f.mkdir(exist_ok=False)
    eng=br.init(m,s,f,w)
    def generate(i,ids):
        print(m,a,i,len(ids),round(time.monotonic()-t0,1),flush=True)
        return l.generate(eng,ids,cap=CAP)
    gens,log,cost=run_steps(xs,br.replay.CachedSize(eng.tok),generate)
    put(f/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(f/"sealed.json",dict(job=job,sig=sig,cost=cost,hashes=assets(f),seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    xs,w,sig=context(m,s,a)
    f=c.folder(1019,m,s,a,job);z=read(f/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(f)
    ys=read(f/"generations.json")
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    gens,log,cost=run_steps(xs,tk,lambda i,ids:ys[i])
    assert gens==ys and z["cost"]==cost
    blocks=outcomes(xs,log)
    result=dict(job=job,model=m,seed=s,arm=a,keys=[x["key"] for x in xs],scores=blocks,cost=cost,seconds=z["seconds"],peak=z["peak"])
    print(m,a,{t:sum(b["levels"]["terminal"]) for t,b in blocks.items()},flush=True)
    c.certify(f,c.dest(1019,m,s,a),result,job)
def pre(m,s="99101"):
    xs,w,sig=context(m,s,"Auto_OneCross_Free")
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    def oracle(depth,ids):
        wanted=[encode(x["service"],{k:y[0] for k,y in x["events"][depth]["answers"].items()},k0)
                for x in xs if len(x["events"])>depth for v,k0 in CONDITIONS]
        return [a+[tk.eos_token_id] for a in tk(wanted,add_special_tokens=False).input_ids]
    raw,log,cost=run_steps(xs,tk,oracle)
    assert all(all(z["levels"]["all"]) for z in outcomes(xs,log).values())
    err=lambda depth,ids:[[tk.eos_token_id] for _ in ids]
    raw,log,cost=run_steps(xs,tk,err)
    assert all(all(z["levels"]["none_accepted"]) for z in outcomes(xs,log).values())
    print(m,"passed",len(xs),len(raw),sum(map(len,raw)),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
