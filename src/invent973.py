"""Generate one alternate dictionary on public v0 text. No dialogue reader or label file is needed."""
import sqlite3,os,sys,re,json,time
from pathlib import Path
from collections import Counter
import align951 as a
import cxlearn938 as l
from cxlearn938 import c,ROOT,read,put,sha,hx
SOURCE=c.P/"973"/"historical.json"
DOC=ROOT/"notes/973_pre.md"
SYSTEM="You design English programming interfaces. Return only the requested machine-readable list."
CAP=80

def tasks(menu):
    store=a.parse(menu)
    lines=menu.splitlines()[1:]
    prompts=[];keys=[]
    for domain in sorted({a.domain(n) for n in store}):
        methods=sorted(n for n in store if a.domain(n)==domain)
        fields=sorted({k for n in methods for k in store[n]["fields"]})
        docs="\n".join(x for x in lines if x.split(".",1)[0]==domain)
        for kind,names in [("method",[a.ident(n) for n in methods]),("field",fields)]:
            for name in names:
                request=(f"Design a new version of these {domain} functions. A question mark marks an optional field.\n"
                     f"{docs}\n\nRename the {kind} called {name}. Keep its meaning, but use different words. "
                     "Give three distinct alternatives, each a short English identifier, with underscores between words. "
                     "Omit the service prefix. Return only a JSON array of three strings. No explanation.")
                prompts.append([dict(role="system",content=SYSTEM),dict(role="user",content=request)])
                keys.append([domain,kind,name])
    assert len(keys)==len(prompts)==80
    return keys,prompts

def parse(z):
    if z["special"] or not z["stopped"]:return []
    text=z["text"].strip()
    text=re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$","",text,flags=re.I)
    try:y=json.loads(text)
    except ValueError:y=[x.strip().strip(" '\"\x60") for x in re.split(r"[,\n]",text)]
    if not isinstance(y,list):return []
    return [t.strip() for t in y[:3] if isinstance(t,str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{1,47}",t.strip())]

def norm(s):return a.words(s).replace(" ","").lower()

def resolve(keys,suggestions):
    output={};log=[]
    avoid={"none","null","method","field","name1","newname","alternative","example","true","false"}
    for domain,kind,name in keys:
        z=output.setdefault(domain,{}).setdefault(kind,{})
        blocked={norm(x) for d,k,x in keys if (d,k)==(domain,kind)}|{norm(x) for x in z.values()}|avoid
        proposed=suggestions[len(log)]
        picked=None
        for candidate in proposed:
            words=[t for t in a.words(candidate).split() if t]
            if not words:continue
            value="_".join(words) if kind=="field" else "".join(w.capitalize() for w in words)
            if norm(value) not in blocked and len(value)>=2 and value[0].isalpha():
                picked=value;break
        fallback=picked is None
        if fallback:
            picked=("alt_"+name if kind=="field" else "Alt"+name)
            while norm(picked) in blocked:picked="alt_"+picked
        assert norm(picked) not in blocked
        z[name]=picked
        log.append(dict(name=name,kind=kind,domain=domain,proposed=proposed,fallback=fallback,chosen=picked))
    return output,log

def registration(m):
    if m in ("ms24","phi14"):
        import wide956
        wide956.register()

def context(m,s,arm):
    registration(m)
    assert m in l.MODELS and s=="97301" and arm=="Alias"
    source=read(SOURCE)
    for k,h in source["pins"].items():assert sha(ROOT/k)==h
    keys,prompts=tasks(source["menu"])
    pins=c.pins([Path(__file__),SOURCE,DOC,Path(a.__file__),Path(l.__file__),*c.basefiles(m)])
    return keys,prompts,dict(model=m,seed=s,arm=arm,files=pins,queries=hx([keys,prompts]))

def run(m,s,arm):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    keys,prompts,sig=context(m,s,arm)
    assert not c.dest(973,m,s,arm).exists()
    path=c.folder(973,m,s,arm,job);path.mkdir(exist_ok=False)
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
    path=c.folder(973,m,s,arm,job);z=read(path/"sealed.json")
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
    c.certify(path,c.dest(973,m,s,arm),summary,job)
def pre():
    keys,ps,sig=context("o37","97301","Alias")
    example=parse(dict(stopped=True,special=False,text='["find_records", "lookup_records", "search"]'))
    assert example==["find_records","lookup_records","search"]
    x,log=resolve(keys,[example]*len(keys))
    assert len(log)==80 and any(y["fallback"] for y in log)
    print("passed",len(keys),len(x),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
