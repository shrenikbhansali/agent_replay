"""Teacher force accepted L calls under counterfactual displays. No other generations for ranking."""
import sqlite3
import os,sys,time,json,collections,re
from pathlib import Path
import numpy as np
import parent943 as p
from parent943 import br,c,ap,l,read,put,ROOT,hx,sha
from grade712 import parse,dump
DOC=ROOT/"notes/947_pre.md"
VIEWS=l.VIEWS
ROLES="MKV."
def annotations(text,nm):
    labels=["."]*len(text)
    a=text.index(nm)
    labels[a:a+len(nm)]="M"*len(nm)
    i=text.index("{",a+len(nm))+1
    decoder=json.JSONDecoder()
    def skip(j):
        while j<len(text) and text[j].isspace():j+=1
        return j
    i=skip(i)
    while text[i]!="}":
        key,end=decoder.raw_decode(text,i);assert isinstance(key,str)
        labels[i+1:end-1]="K"*(end-2-i)
        i=skip(end);assert text[i]==":"
        i=skip(i+1)
        value,end=decoder.raw_decode(text,i)
        a,b=(i+1,end-1) if isinstance(value,str) else (i,end)
        labels[a:b]="V"*(b-a)
        i=skip(end)
        if text[i]==",":i=skip(i+1)
    assert len(labels)==len(text)
    return labels

def roles(tk,ids,nm,text):
    assert ids[-1]==tk.eos_token_id and c.decoded(tk,ids[:-1])==text
    labels=annotations(text,nm)
    prev=0;role=[]
    for j in range(1,len(ids)):
        sub=c.decoded(tk,ids[:j])
        end=len(os.path.commonprefix((sub,text)))
        assert end>=prev
        x=labels[prev:end]
        role.append(next((r for r in ROLES if r in x),"."))
        prev=end
    assert prev==len(text) and "M" in role
    return "".join(role)+"."

def context(m,seed,task):
    assert task in ("api","sgd")
    if task=="api":
        d,q=br.parent.verified(m,seed);b=br.parent.benchmark(seed);cap=96
    else:
        d,q=p.verified(m,seed);b=p.benchmark(seed);cap=p.CAP
    files=[Path(__file__),DOC,*p.files(m),q,d/"sealed.json",q.with_name("summary.json")]
    sig=dict(task=task,seed=str(seed),model=m,files=c.pins(files))
    return b,d,q,cap,sig

def inputs(b,tk,task):
    texts=l.panel(b["wave1"],b) if task=="api" else [p.prompt(b,x,v) for x in b["wave1"] for v in VIEWS]
    return l.inputs(tk,texts)

def prepare(tk,b,d,q,task,cap):
    flag=[x[3] for x in read(q.with_name("summary.json"))["wave1"]["grades"]["strict"]]
    proposed=read(d/"generations.json")["wave1"][3::4]
    seqs=inputs(b,tk,task)
    rows=[];samples=[]
    for i,(record,y,use) in enumerate(zip(b["wave1"],proposed,flag,strict=True)):
        if not use:continue
        z=l.answer(tk,y,cap)
        op,args=parse(z)
        assert op and args is not None
        labels=roles(tk,y,op,z["text"])
        assert len(labels)==len(y)
        samples.append(dict(i=i,key=record["key"],action=op,roles=labels,target=y))
        rows.extend((len(rows),seqs[4*i+j],y) for j in range(4))
    assert len(rows)==4*len(samples) and len(samples)>0
    return rows,samples

def forward(engine,rows):
    import torch
    out=[None]*len(rows)
    engine.net.eval()
    budget=4096 if engine.name=="o332" else 8192
    with torch.inference_mode():
        for batch in ap.core.stepsizes(sorted(rows,key=lambda x:len(x[1])+len(x[2])),tokens=budget):
            ids,target,owner,pos=ap.core.pack(engine.tok,batch)
            y=engine.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
            logit=l.readout(engine,y[owner,pos]).float()
            t=logit.gather(1,target[:,None]).squeeze(1)
            win=logit.argmax(1)
            loss=torch.nn.functional.cross_entropy(logit,target,reduction="none")
            logit.scatter_(1,target[:,None],-torch.inf)
            margin=t-logit.max(1).values
            values=torch.stack((loss,margin),dim=1).cpu().tolist()
            choices=win.cpu().tolist()
            start=0
            for index,prompt,answer in batch:
                stop=start+len(answer)
                assert out[index] is None
                out[index]=[choices[start:stop],values[start:stop]]
                start=stop
            assert start==len(choices)
            del logit,y
    assert all(out)
    return out

def extract(samples,outputs,vocab):
    assert len(outputs)==4*len(samples)
    features=[]
    for i,z in enumerate(samples):
        rows=outputs[4*i:4*i+4]
        y=np.asarray(z["target"]);role=np.array(list(z["roles"]))
        win=np.array([r[0] for r in rows],dtype=int)
        f=np.array([r[1] for r in rows])
        assert win.shape==(4,len(y)) and f.shape==(4,len(y),2)
        assert win.min()>=0 and win.max()<vocab
        nll=f[:,:,0];margin=f[:,:,1]
        assert np.isfinite(f).all() and (nll>=0).all()
        assert (nll+1e-4>=-margin).all()
        assert (margin[win==y]>=0).all() and (margin[win!=y]<=0).all()
        assert (nll[win!=y]>=np.log(2)-1e-4).all()
        d_loss,f_loss,r_loss,l_loss=nll
        err=np.flatnonzero(win[0]!=y)
        j=int(err[0]) if len(err) else len(y)
        fields=np.isin(role,["M","K"])
        gap=d_loss-l_loss
        stats=dict(n=len(y),d_loss=d_loss.mean(),d_sum=d_loss.sum(),l_loss=l_loss.mean(),
                   gap=gap.mean(),d_max=d_loss.max(),max_gap=gap.max(),
                   regret=max(0.,-margin[0].min()),first=j,first_regret=-margin[0,j] if len(err) else 0.,
                   first_role=z["roles"][j] if len(err) else "none",
                   errors=int(len(err)),loss_decisions=d_loss[fields].sum(),
                   aid_decisions=np.maximum(gap[fields],0).sum(),
                   aid_value=np.maximum(gap[role=="V"],0).sum(),
                   weak_margin=-margin[3].min(),d_margin=-margin[0].min(),
                   field_errors=int(((win[0]!=y)&fields).sum()),
                   view_nll=nll.mean(1).tolist(),view_match=(win==y).all(1).astype(int).tolist())
        features.append(dict(i=z["i"],key=z["key"],action=z["action"],**stats))
    return features

def diagnostic(samples,outputs,d,q,features):
    # Access the other observed rollouts for this audit only. No results feed back into features.
    ids=read(d/"generations.json")["wave1"]
    ok=read(q.with_name("summary.json"))["wave1"]["grades"]["strict"]
    out={}
    for j,v in enumerate(VIEWS):
        failures=[];token=[];pref=[];tf=[]
        for i,x in enumerate(samples):
            row=4*x["i"]+j
            ids1=ids[row];ids2=x["target"]
            n=len(os.path.commonprefix((ids1,ids2)))+1
            wins=outputs[4*i+j][0]
            token.append(ids1==ids2)
            assert not token[-1] or ok[x["i"]][j]
            failures.append(not ok[x["i"]][j])
            pref.append(ids1[:n]==wins[:n])
            tf.append(features[i]["view_match"][j])
        assert v!="L" or all(token)
        fail=np.array(failures,bool);same=np.array(token,bool);tf=np.array(tf,bool)
        out[v]=dict(n=len(tf),failed=int(fail.sum()),identical=int(same.sum()),equivalent_other=int((~fail&~same).sum()),
           match_forced=int(tf.sum()),first_agree=sum(pref),match_vs_actual=int((same==tf).sum()),
           missed_error=int((fail&tf).sum()),false_warning=int((~fail&~tf).sum()))
    return out

def run(m,seed,task):
    import torch
    t=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    b,d,q,cap,sig=context(m,seed,task)
    assert not c.dest(947,m,seed,task).exists()
    folder=c.folder(947,m,seed,task,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,seed,folder,d/"parent.safetensors")
    tk=br.replay.CachedSize(engine.tok)
    rows,samples=prepare(tk,b,d,q,task,cap)
    print("accepted",len(samples),"tokens",sum(len(a)+len(y) for i,a,y in rows),flush=True)
    outputs=forward(engine,rows)
    put(folder/"outputs.json",outputs)
    assert context(m,seed,task)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,rows=hx(rows),samples=samples,
        hashes=c.pins([folder/"environment.json",folder/"outputs.json"]),
        seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,seed,task):
    b,d,q,cap,sig=context(m,seed,task)
    folder=c.folder(947,m,seed,task,job)
    z=read(folder/"sealed.json");assert z["job"]==job and z["sig"]==sig
    assert z["hashes"]==c.pins([folder/"environment.json",folder/"outputs.json"])
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    rows,samples=prepare(tk,b,d,q,task,cap)
    assert hx(rows)==z["rows"] and samples==z["samples"]
    outputs=read(folder/"outputs.json")
    feats=extract(samples,outputs,len(tk))
    report=diagnostic(samples,outputs,d,q,feats)
    print("L",report["L"],"D",report["D"],flush=True)
    bill={v:sum(len(a)+len(y) for k,a,y in rows if k%4==j) for j,v in enumerate(VIEWS)}
    c.certify(folder,c.dest(947,m,seed,task),dict(model=m,seed=seed,task=task,seconds=z["seconds"],
                      features=feats,diagnostic=report,bill=bill),job)

def pre(task,*models):
    for m in models:
        seed="93801" if task=="api" else "94301"
        b,d,q,cap,sig=context(m,seed,task)
        tk=br.replay.CachedSize(c.get_tokenizer(m))
        rows,samples=prepare(tk,b,d,q,task,cap)
        dummy=[[y,[[0.1,3.0]]*len(y)] for k,prompt,y in rows]
        feats=extract(samples,dummy,len(tk))
        assert all(f["first_role"]=="none" for f in feats)
        print(m,task,len(samples),len(rows),flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

