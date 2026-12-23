"""Live, bounded scripted rollouts on the 940 subset. The policy sees only its own actions."""
import sqlite3
from collections import Counter
import os,sys,time
from pathlib import Path
from copy import deepcopy
import numpy as np
import transfer940 as x
import revise945 as dialogue
from transfer940 import br,c,l,env,read,put,ROOT,sha,hx,CAP
DOC=ROOT/"notes/950_pre.md"
LIMIT=8
MODES=("feedback","masked")
HEAD=('For the current request respond with ONLY the next needed tool call in the exact format: '
      'tool_name {"param": value}\nIf all necessary calls for the current request have already succeeded, '
      'respond with ONLY the single word DONE. No explanations or extra text.')
class Session:
    def __init__(self,spec):
        self.domains=tuple(spec["domains"]);self.identity=spec["id"]
        self.world=env.World(self.domains,spec["state"])
        self.messages=spec["turns"];self.t=0;self.exchanges=[]
        self.past=[];self.last=None;self.traces=[];self.cur=[]
    def key(self):
        return (self.identity,self.t,len(self.cur))
    def active(self):return self.t<len(self.messages)
    def current(self,start=0):
        return "\n".join(["Request: "+self.messages[self.t]]+self.exchanges[start:])
    def prompt(self,v="F",before=0,within=0):
        return x.request(self.domains,v,self.past[before:],self.current(within),HEAD)
    def step(self,call,raw,mode,drops):
        old=self.world.mark()
        done=call is not None and call[0]=="DONE"
        label=env.render(call) if call else raw.strip()[:384]
        if done:
            ok=False;answer=None
        else:
            ok,answer=self.world.act(call)
        new=self.world.mark()
        equal=(label,answer)==self.last
        self.last=(label,answer)
        reason="done" if done else ("repeat" if equal and old==new else ("limit" if len(self.cur)+1==LIMIT else ""))
        self.cur.append(dict(name=call[0] if call else "",text=label,ok=bool(ok),reply=hx(answer),
                             before=old,after=new,stop=reason,drops=drops))
        if not done:
            obs=env.dump(answer)
            if len(obs)>550:obs=obs[:545]+"[...]"
            if mode=="masked":obs="[reply hidden]"
            self.exchanges.append("Call: "+label+"\nResult: "+obs)
        if reason:
            self.traces.append(self.cur)
            self.past.append(self.current())
            self.t+=1;self.last=None;self.exchanges=[];self.cur=[]

def encode(tk,agents,v="F"):
    texts=[a.prompt(v) for a in agents]
    ids=l.inputs(tk,texts)
    counts=[]
    for i,(a,seq) in enumerate(zip(agents,ids,strict=True)):
        first=inner=0
        while len(seq)+CAP>4096:
            if first<len(a.past):first+=1
            elif inner<len(a.exchanges):inner+=1
            else:raise ValueError("request too long")
            seq=l.inputs(tk,[a.prompt(v,first,inner)])[0]
        ids[i]=seq
        counts.append([first,inner])
    return ids,counts

def strip_keys(tasks):
    return [{k:t[k] for k in ("id","domains","turns","state")} for t in tasks]

def play(tk,tasks,mode,generate,view="F"):
    assert mode in MODES
    actors=[Session(q) for q in strip_keys(tasks)]
    prev=[];n_in=n_out=0
    for n in range(LIMIT*max(len(a.messages) for a in actors)):
        now=[a for a in actors if a.active()]
        if not now:break
        ids,drops=encode(tk,now,view)
        keys=[a.key() for a in now]
        out=generate(ids,keys,n)
        assert len(out)==len(ids)
        prev.append(dict(config=hx([keys,ids]),generations=out))
        n_in+=sum(map(len,ids));n_out+=sum(map(len,out))
        for a,y,drop in zip(now,out,drops,strict=True):
            decoded=l.answer(tk,y,cap=CAP)
            call=env.parse(decoded["text"]) if decoded["stopped"] and not decoded["special"] else None
            a.step(call,decoded["text"],mode,drop)
    assert all(not a.active() and len(a.traces)==len(a.messages) for a in actors)
    traces={a.identity:a.traces for a in actors}
    return dict(mode=mode,view=view,rounds=prev,inputs=n_in,outputs=n_out,trace=hx(traces)),traces

def include(reference,actual):
    pool=list(actual)
    for z in reference:
        if z not in pool:return False
        pool.remove(z)
    return True

def grade(tasks,traces):
    table=[];scripts=[];reasons=Counter()
    for t in tasks:
        ref=env.World(t["domains"],t["state"]);actual=env.World(t["domains"],t["state"])
        turns=[]
        for j,(target,pred) in enumerate(zip(t["steps"],traces[t["id"]],strict=True)):
            gt=[env.reference(z) for z in target]
            expected=[env.render(z) for z in gt]
            assert len(gt)>0 and 0<len(pred)<=LIMIT
            before=ref.mark();replies=[]
            for call in gt:
                ok,ans=ref.act(call)
                assert ok
                replies.append(ans)
            obs=[];calls=[];prefix=False;stopped=pred[-1]["stop"]
            assert stopped in ("repeat","limit","done")
            assert all(not row["stop"] for row in pred[:-1])
            reasons[stopped]+=1
            useful=0
            for i,r in enumerate(pred):
                assert actual.mark()==r["before"]
                if r["name"]=="DONE":
                    assert r["stop"]=="done" and r["before"]==r["after"]
                    continue
                call=env.parse(r["text"]) if r["name"] else None
                if r["name"]:assert call[0]==r["name"]
                ok,ans=actual.act(call)
                assert ok==r["ok"] and hx(ans)==r["reply"] and actual.mark()==r["after"]
                calls.append(r["text"])
                if ok:obs.append(ans);useful+=1
                prefix=prefix or (ref.public()==actual.public() and include(replies,obs))
            same=ref.public()==actual.public()
            covered=include(replies,obs)
            hit=same and covered
            assert not hit or prefix
            turns.append(dict(id=t["id"],j=j,hit=int(hit),state=int(same),replies=int(covered),
               exact=int(expected==calls),prefix=int(prefix),lost=int(prefix and not hit),
               done=int(stopped=="done"),stop=stopped,done_hit=int(hit and stopped=="done"),n=len(calls),
               requests=len(pred),dispatched=useful,gold=len(gt),changed=int(before!=ref.mark()),
               first=int(bool(calls) and calls[0]==expected[0]),
               clipped=int(any(sum(r["drops"])>0 for r in pred))))
        scripts.append(dict(id=t["id"],n=len(turns),success=int(all(r["hit"] for r in turns)),
                         done_success=int(all(r["done_hit"] for r in turns)),
                         all_exact=int(all(r["exact"] for r in turns))))
        table.extend(turns)
    assert len(scripts)==48 and len(table)==169
    def report(rows):
        return {k:sum(r[k] for r in rows) for k in rows[0] if k not in ("id","stop","j")}
    return dict(script_rows=scripts,turn_rows=table,totals=report(table),scripts=report(scripts),
                first_turn=report([r for r in table if not r["j"]]),stops=dict(reasons))

def context(m,seed,arm):
    # Never enroll a BFCL-tuned model in this transfer study.
    if 93801<=int(seed)<93900:
        weights,parents=br.bundle(m,seed,arm)
    elif 94301<=int(seed)<94400:
        weights,parents=dialogue.bundle(m,seed,arm)
        if weights:parents=[*parents,weights]
    else:raise ValueError(seed)
    tasks=env.development()
    src=[*br.files(m),*parents,Path(__file__),Path(x.__file__),x.DOC,env.SPLIT,DOC,
        Path(env.__file__),Path(env.fetchbfcl.__file__),Path(dialogue.__file__)]
    return tasks,weights,dict(files=c.pins(src),wheel=env.fetchbfcl.DIGEST,tasks=hx(tasks),
                                model=m,seed=str(seed),arm=arm)

def run(m,seed,arm):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    tasks,weights,sig=context(m,seed,arm)
    assert not c.dest(950,m,seed,arm).exists()
    d=c.folder(950,m,seed,arm,job);d.mkdir(exist_ok=False)
    engine=br.init(m,seed,d,weights)
    tk=br.replay.CachedSize(engine.tok)
    records={}
    for mode in MODES:
        gen=lambda ids,keys,r:l.generate(engine,ids,cap=CAP)
        record,_=play(tk,tasks,mode,gen)
        records[mode]=record
        print(mode,"rounds",len(record["rounds"]),"seconds",round(time.monotonic()-t0,2),flush=True)
    put(d/"rollouts.json",records)
    assert context(m,seed,arm)[-1]==sig
    put(d/"sealed.json",dict(job=job,sig=sig,hashes=c.pins([d/"environment.json",d/"rollouts.json"]),
             seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,seed,arm):
    tasks,weights,sig=context(m,seed,arm)
    d=c.folder(950,m,seed,arm,job);z=read(d/"sealed.json")
    assert z["job"]==job and z["sig"]==sig
    assert z["hashes"]==c.pins([d/"environment.json",d/"rollouts.json"])
    records=read(d/"rollouts.json")
    assert set(records)==set(MODES)
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    result=dict(model=m,seed=seed,arm=arm,seconds=z["seconds"])
    for mode in MODES:
        def gen(ids,keys,i):
            row=records[mode]["rounds"][i]
            assert row["config"]==hx([keys,ids])
            return row["generations"]
        got,traces=play(tk,tasks,mode,gen)
        assert got==records[mode]
        r=result[mode]=grade(tasks,traces)
        r.update(inputs=got["inputs"],outputs=got["outputs"])
        print(mode,r["totals"],r["scripts"],flush=True)
    a,b=[records[t]["rounds"][0] for t in MODES]
    assert a["config"]==b["config"]
    result["first_identical"]=sum(q==r for q,r in zip(a["generations"],b["generations"],strict=True))
    c.certify(d,c.dest(950,m,seed,arm),result,job)

def pre(*models):
    tasks=env.development()
    refs={a["id"]:[[env.render(env.reference(c)) for c in turn]+["DONE"] for turn in a["steps"]] for a in tasks}
    for m in models:
        tk=br.replay.CachedSize(c.get_tokenizer(m))
        def teacher(ids,keys,r):
            return [c.encode(tk,refs[name][j][i])+[tk.eos_token_id] for name,j,i in keys]
        for mode in MODES:
            record,traces=play(tk,tasks,mode,teacher)
            result=grade(tasks,traces)
            assert result["scripts"]["done_success"]==48 and result["scripts"]["all_exact"]==48
        for invalid in ("DONE","No call."):
            def blank(ids,keys,r):return [c.encode(tk,invalid)+[tk.eos_token_id] for k in keys]
            record,traces=play(tk,tasks,"feedback",blank)
            result=grade(tasks,traces)
            assert result["totals"]["hit"]==0
        print(m,"teacher and invalid passed",flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

