"""Direct migration and historical probes on the disposable retail simulator.
The official command map is used for C only, and in scoring.
"""
import sqlite3
import sys,os,time,json,re
from pathlib import Path
from functools import lru_cache
from collections import Counter
import bridge940 as br
from bridge940 import c,l,ROOT,read,put,hx,sha
import retail952 as r
import outcome952 as effect
from bf940 import parse as callparse
import bf940
DOC=ROOT/"notes/953_pre.md"
VERSIONS=("nest","behavior","merged","deprec")
CAP=224
HEAD=("Translate the legacy order edit below into ONE executable call to the current API. Preserve the exact intended effect. "
      "The customer has authorized this edit and all confirmations and checks have already passed in this simulation. "
      "Use the current method and argument names, types and value conventions. Read the descriptions carefully, "
      "including any replacement, swapped role, or required flag. Ignore any method superseded by a replacement. "
      "Output ONLY the call in this exact format: method_name {\"field\": \"value\"}. No markdown or explanation.\n"
      "Signatures show nested objects with {}, lists with [], optional keys with ?, and constraints in parentheses.")
def fmt(a):return a.name+" "+r.dump(a.kwargs)
def schema(s):
    assert set(s)<={"type","properties","required","items","enum","default","description"}
    tp=s["type"]
    if tp=="object":
        parts=[k+("" if k in s.get("required",()) else "?")+": "+schema(v) for k,v in sorted(s["properties"].items())]
        text="{"+", ".join(parts)+"}"
    elif tp=="array":text="["+schema(s["items"])+"]"
    else:text=tp
    attrs=[]
    if "enum" in s:attrs.append("one of "+r.dump(s["enum"]))
    if "default" in s:attrs.append("default "+r.dump(s["default"]))
    if s.get("description"):attrs.append(" ".join(s["description"].split()))
    return text+(" ("+" / ".join(attrs)+")" if attrs else "")
def spec(d):
    return d["name"]+" "+schema(d["parameters"])+"\n"+" ".join(d["description"].split())
@lru_cache(None)
def catalog(v):
    return "\n\n".join(spec(d) for d in r.docs(v).values())
@lru_cache(None)
def panel(split):
    ref=read(r.OUT/"semantics.json")
    for f,d in ref["pins"].items():assert sha(ROOT/f)==d
    hist=r.usable(split)
    assert len(hist)==ref["results"][split]["old"]["n"]
    return hist

@lru_cache(None)
def examples():
    by={}
    for op,d in r.docs("old").items():
        rows=[x for x in panel("history") if x["old"].name==op]
        enums=[k for k,t in d["parameters"]["properties"].items() if "enum" in t]
        used=set();chosen=[]
        while len(chosen)<8:
            def rank(row):
                kw=row["old"].kwargs
                values={(k,kw[k]) for k in enums}
                values.update((k,len(v)) for k,v in kw.items() if isinstance(v,list))
                return (len(values-used),values)
            best=min(rows,key=lambda x:(-rank(x)[0],hx(["953archive",x["key"]])))
            used.update(rank(best)[1])
            chosen.append(best)
            rows.remove(best)
        by[op]=chosen
    return by

def prompt(old,v,view):
    assert v in VERSIONS and view in ("F","O","C","P")
    parts=[HEAD]
    if view=="O":
        parts.append("Former method:\n"+spec(r.docs("old")[old.name]))
    parts.append("Current methods:\n"+catalog(v))
    if view=="C":
        demos=[]
        for row in examples()[old.name][:2]:
            a=row["old"]
            demos.append("Legacy: "+fmt(a)+"\nMigrated: "+fmt(r.official(v,a)))
        parts.append("Migration examples:\n"+"\n\n".join(demos))
    parts.append("Legacy: "+fmt(old)+"\nMigrated:")
    return "\n\n".join(parts)
def design(view):
    if view=="P":
        rows=[x for op,choices in sorted(examples().items()) for x in choices]
    else:
        assert view in ("F","O","C")
        rows=panel("evaluation")
    result=[];info=[]
    for v in VERSIONS:
        for x in rows:
            result.append(prompt(x["old"],v,view))
            info.append(dict(version=v,key=x["key"],op=x["old"].name))
    assert len(rows)==(48 if view=="P" else 229)
    return result,info

def interpret(text):
    pair=callparse(text)
    return r.Action(*pair) if pair and pair[0]!="DONE" else None

def lenient(text):
    s=text.strip()
    s=re.sub(r"^" + chr(96)*3 + r"(?:json|python)?\s*","",s,flags=re.I)
    s=s.removesuffix(chr(96)*3).strip()
    try:
        m=re.search(r"([A-Za-z][A-Za-z0-9_]{0,79})\s*(\{)",s,re.S)
        if m:
            obj,n=json.JSONDecoder(object_pairs_hook=bf940.unique).raw_decode(s[m.start(2):])
            bf940.bounded(obj)
            return r.Action(m[1],obj)
    except (ValueError,TypeError,OverflowError,RecursionError,UnicodeError):pass
    return None

def parse(tk,y):
    answer=l.answer(tk,y,cap=CAP)
    text=answer["text"]
    pred=interpret(text) if answer["stopped"] and not answer["special"] else None
    return pred,pred or lenient(text),int(answer["stopped"])

def summarize(items):
    keys=items[0].keys()
    return dict(n=len(items),totals={k:sum(x[k] for x in items) for k in keys})

def score(tk,info,gens):
    grades=[]
    for ident,y in zip(info,gens,strict=True):
        v=ident["version"];key=ident["key"]
        call,loose,stopped=parse(tk,y)
        z=effect.grade(v,key,call)
        z.update(stopped=stopped,lenient=(z["success"] if loose==call else effect.grade(v,key,loose)["success"]))
        assert z["success"]<=z["lenient"]
        grades.append(z)
    metrics={"all":summarize(grades)}
    for v in VERSIONS:
        metrics[v]=summarize([g for g,i in zip(grades,info) if i["version"]==v])
    return grades,metrics

def context(m,seed,view):
    assert m in l.MODELS and str(seed)=="95301"
    rows,info=design(view)
    src=effect.pins()
    src.update(c.pins([*br.files(m),DOC,Path(__file__),Path(bf940.__file__),r.OUT/"semantics.json"]))
    return rows,info,dict(files=src,model=m,view=view,seed=str(seed),prompts=hx(rows),panel=hx(info))

def run(m,seed,view):
    import torch
    start=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    rows,info,sig=context(m,seed,view)
    assert not c.dest(953,m,seed,view).exists()
    folder=c.folder(953,m,seed,view,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,seed,folder,None)
    seqs=l.inputs(engine.tok,rows)
    print(m,view,len(seqs),sum(map(len,seqs)),max(map(len,seqs)),flush=True)
    assert max(map(len,seqs))+CAP<=4096
    gens=l.generate(engine,seqs,cap=CAP)
    put(folder/"generations.json",gens)
    assert sig==context(m,seed,view)[-1]
    put(folder/"sealed.json",dict(sig=sig,job=job,ids=hx(seqs),hashes=c.pins(
        [folder/"environment.json",folder/"generations.json"]),seconds=time.monotonic()-start,
        peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,seed,view):
    rows,info,sig=context(m,seed,view)
    folder=c.folder(953,m,seed,view,job)
    z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job
    assert z["hashes"]==c.pins([folder/"environment.json",folder/"generations.json"])
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    seqs=l.inputs(tk,rows)
    assert hx(seqs)==z["ids"] and max(map(len,seqs))+CAP<=4096
    gens=read(folder/"generations.json")
    g,metrics=score(tk,info,gens)
    result=dict(model=m,seed=seed,view=view,inputs=sum(map(len,seqs)),outputs=sum(map(len,gens)),info=info,
            seconds=z["seconds"],grades=g,metrics=metrics)
    print(m,view,{k:v["totals"]["success"] for k,v in metrics.items()},flush=True)
    c.certify(folder,c.dest(953,m,seed,view),result,job)

def pre(*models):
    histories=panel("history");evaluated=panel("evaluation")
    assert not {x["customer"] for x in histories}&{x["customer"] for x in evaluated}
    assert not {x["key"] for x in histories}&{x["key"] for x in evaluated}
    for v in VERSIONS:
        print(v,len(catalog(v)),flush=True)
    P=[design(v) for v in "FOCP"]
    assert P[0][1]==P[1][1]==P[2][1]
    assert len(set(q["key"] for q in P[3][1]))==48
    assert interpret('op {"a":1,"a":2}') is None
    allinfo=P[0][1]+P[-1][1]
    refs=[fmt(effect.reference(q["version"],q["key"])[0]) for q in allinfo]
    for m in models:
        tk=br.replay.CachedSize(c.get_tokenizer(m))
        mx=[max(map(len,l.inputs(tk,w))) for w,_ in P]
        gen=[ids+[tk.eos_token_id] for ids in tk(refs,add_special_tokens=False).input_ids]
        print(m,"max",mx,"out",max(map(len,gen)),flush=True)
        assert max(mx)+CAP<=4096 and max(map(len,gen))<=CAP
        gs,metrics=score(tk,allinfo,gen)
        assert all(g["success"] and g["exact"] and g["valid"] and g["same_current"] for g in gs)
        print("passed",m,metrics["all"],flush=True)
if __name__=="__main__":
    {"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
