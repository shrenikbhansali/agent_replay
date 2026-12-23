"""Old schema only. Study 997 MultiWOZ field synonyms."""
import sqlite3,os,sys
from pathlib import Path
from collections import Counter
import time
import invent973 as original
from invent973 import registration,parse,resolve,norm,c,l,ROOT,read,put,hx,sha,CAP,SYSTEM
import fetch980 as loader
DOC=ROOT/"notes/997_pre.md"
def context(m,s,arm):
    registration(m)
    assert m in l.MODELS and s=="99701" and arm=="Alias"
    path=loader.BASE/"schema.json";manifest=loader.BASE/"pinned.json"
    assert loader.files()["files"]["schema.json"]["sha256"]==sha(path)
    keys=[];prompts=[]
    selected=("attraction","hotel","restaurant","taxi","train")
    table={d["service_name"]:d for d in read(path)}
    for service in selected:
        d=table[service]
        names={name for t in d["intents"] for name in list(t["optional_slots"])+list(t["required_slots"])}
        info={q["name"].split("-",1)[1]:q["description"] for q in d["slots"] if q["name"] in names}
        assert len(names)==len(info)
        docs="\n".join(k+" means "+info[k] for k in sorted(info))
        for key in sorted(info):
            request=(f"Design a new version of a {service} search interface. Its fields are:\n{docs}\n\n"
                     f"Rename the field called {key}. Keep its meaning, but use different words. "
                     "Give three distinct alternatives, each a short English identifier, with underscores between words. "
                     "Return only a JSON array of three strings. No explanation.")
            prompts.append([dict(role="system",content=SYSTEM),dict(role="user",content=request)])
            keys.append([service,"field",key])
    assert len(keys)==len(prompts)==30
    files=[Path(__file__),DOC,path,manifest,Path(loader.__file__),Path(original.__file__),Path(original.a.__file__),
           Path(l.__file__),*c.basefiles(m)]
    return keys,prompts,dict(model=m,seed=s,arm=arm,files=c.pins(files),queries=hx([keys,prompts]))

def run(m,s,arm):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    keys,prompts,sig=context(m,s,arm)
    assert not c.dest(997,m,s,arm).exists()
    path=c.folder(997,m,s,arm,job);path.mkdir(exist_ok=False)
    agent=l.init(m,s,path)
    bs=[v for k,v in agent.net.named_parameters() if "lora_B" in k]
    assert bs and all(not torch.count_nonzero(v).item() for v in bs)
    ids=l.inputs(agent.tok,prompts);assert max(map(len,ids))+CAP<=4096
    preds=l.generate(agent,ids,cap=CAP)
    put(path/"generations.json",preds)
    assert context(m,s,arm)[2]==sig
    put(path/"sealed.json",dict(job=job,sig=sig,queries=hx(ids),seconds=time.monotonic()-t0,
        hashes=c.pins([path/"generations.json",path/"environment.json"])),True)
def verify(job,m,s,arm):
    keys,prompts,sig=context(m,s,arm)
    path=c.folder(997,m,s,arm,job);z=read(path/"sealed.json")
    assert z["sig"]==sig and z["job"]==job
    assert z["hashes"]==c.pins([path/"generations.json",path/"environment.json"])
    tk=c.get_tokenizer(m)
    ids=l.inputs(tk,prompts);assert z["queries"]==hx(ids)
    gens=read(path/"generations.json")
    assert len(gens)==len(keys)
    proposed=[parse(l.answer(tk,y,cap=CAP)) for y in gens]
    result,log=resolve(keys,proposed)
    fallbacks=Counter(x["kind"] for x in log if x["fallback"])
    for domain,d in result.items():
        for kind,t in d.items():
            assert len(t)==len({norm(n) for n in t.values()})
            assert not {norm(n) for n in t.values()}&{norm(n) for n in t}
    summary=dict(model=m,seed=s,arm=arm,crosswalk=result,logs=log,fallbacks=dict(fallbacks),seconds=z["seconds"],
                 inputs=sum(map(len,ids)),outputs=sum(map(len,gens)))
    print(m,"fallbacks",dict(fallbacks),"cost",summary["inputs"],summary["outputs"],flush=True)
    c.certify(path,c.dest(997,m,s,arm),summary,job)
def dictionary(m):
    s="99701";a="Alias"
    cert=c.dest(997,m,s,a)/"checked.json";z=read(cert)
    path=c.folder(997,m,s,a,z["gpu"])
    assert z["sealed"]==sha(path/"sealed.json") and z["summary"]==sha(cert.with_name("summary.json"))
    seal=read(path/"sealed.json")
    assert seal["sig"]==context(m,s,a)[2] and seal["job"]==z["gpu"]
    assert seal["hashes"]==c.pins([path/"generations.json",path/"environment.json"])
    table=read(cert.with_name("summary.json"))["crosswalk"]
    return {s:{k:"input_"+y for k,y in vals["field"].items()} for s,vals in table.items()},[cert,cert.with_name("summary.json"),path/"sealed.json"]
def pre():
    keys,ps,sig=context("o37","99701","Alias")
    example=parse(dict(stopped=True,special=False,text='["place", "location", "position"]'))
    x,log=resolve(keys,[example]*len(keys))
    assert len(log)==30 and any(t["fallback"] for t in log)
    print("passed",len(keys),len(x),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
