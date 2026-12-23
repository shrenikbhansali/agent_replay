"""Metadata-only aliases for 955. Learn assignments from unordered public text."""
import os,sys,math
from pathlib import Path
from functools import lru_cache
import numpy as np
import align951 as a
import binding951 as b
import cxstats as st
from binding951 import c,p
ROOT=st.ROOT
DOC=ROOT/"notes/955_pre.md";OUT=st.RESULTS/"955"
ENC=("minilm","e5base")
VERSIONS=("2","3")

def sources():
    return c.pins([Path(__file__),Path(a.__file__),Path(b.__file__),Path(p.__file__),Path(p.data.__file__),DOC,
        p.data.OUT/"checked.json",Path(st.__file__),b.DOC])

def fields(v):
    # Separate parsing and sorting per domain, with no old-new index link.
    services=p.data.verified_source("sgd_x/data/v"+v+"/train/schema.json") if v!="0" else p.data.raw.read("train/schema.json")
    out={}
    for domain in services:
        name=domain["service_name"]
        if v!="0":
            if not name.endswith(v):continue
            name=name[:-len(v)]
        if name.lower() not in p.data.SERVICES:continue
        key=name.partition("_")[0]
        assert key not in out
        out[key]={t["name"]:t["description"] for t in sorted(domain["slots"],key=lambda x:x["name"])}
    assert len(out)==10
    return dict(sorted(out.items()))

def docs(menu,labels):
    d={}
    for op,v in sorted(menu.items()):
        domain=a.domain(op)
        d[op]=(a.words(a.ident(op)),v["desc"])
        for k in sorted(v["fields"]):
            d[(domain,k)]=(a.words(k),labels[domain][k])
    return d

def embed(alias,texts,pins):
    import torch
    from transformers import AutoModel,AutoTokenizer
    folder=ROOT/"models"/alias
    cfg=ROOT/"env"/(alias+".json")
    pins.update(c.pins([cfg]))
    for k,label in c.read(cfg)["files"].items():
        assert st.sha(folder/k)==label["sha256"]
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,use_safetensors=True)
    model.eval()
    d={}
    with torch.inference_mode():
        for offset in range(0,len(texts),64):
            keys=texts[offset:offset+64]
            xs=[("query: "+s if alias=="e5base" else s) for s in keys]
            z=tok(xs,padding=True,return_tensors="pt")
            assert z.input_ids.shape[1]<=512
            h=model(**z).last_hidden_state
            y=torch.nn.functional.normalize((h*z.attention_mask[:,:,None]).sum(1),dim=1)
            d.update(zip(keys,y.float().numpy()))
    print("encoded",alias,len(d),flush=True)
    return d

def map_text(old,new,info1,info2,emb,method,use_desc):
    match={}
    def sim(a1,b1):
        u,d=info1[a1];v,e=info2[b1]
        use=use_desc or isinstance(a1,str)
        x=a.sim(u,v)
        if use:x=(x+a.sim(d,e))/2
        if method=="lexical":return x
        enc=method.split("_")[0]
        vecs=emb[enc]
        y=float(vecs[u]@vecs[v])
        if use:y=(y+float(vecs[d]@vecs[e]))/2
        return (x+y)/2 if method.endswith("_mix") else y
    for domain in sorted(set(map(a.domain,old))):
        opts=a.structures(old,new,domain)
        perm,slots=a.best(opts,sim,lambda x,y,_:sim((domain,x),(domain,y)))
        for op,dest in perm.items():
            match[op]=dict(action=dest,fields={k:slots[k] for k in sorted(old[op]["fields"])})
    return match

def quality(predicted,book,ambiguity):
    from collections import Counter
    q=Counter()
    distinct={};occurrences={}
    for op,target in book.items():
        domain=a.domain(op);sent=predicted[op]
        aok=sent["action"]==target["action"]
        orbit=ambiguity[domain]
        assert target["action"] in orbit["methods"][op]
        q["methods"]+=1;q["method_ok"]+=int(aok)
        q["amb_methods"]+=int(len(orbit["methods"][op])>1)
        assert set(sent["fields"])==set(target["fields"])
        for k,gold in target["fields"].items():
            got=sent["fields"][k]
            opts=orbit["fields"][k]
            assert got in opts and gold in opts
            correct=got==gold
            q["entries"]+=1;q["entries_ok"]+=int(correct and aok)
            q["unresolved_entries"]+=int(len(opts)>1)
            value=(correct,len(opts)>1)
            assert distinct.setdefault((domain,k),value)==value
            if len(opts)==1:assert correct
    q["fields"]=len(distinct);q["field_ok"]=sum(z[0] for z in distinct.values())
    q["ambiguous"]=sum(z[1] for z in distinct.values())
    q["amb_ok"]=sum(z[1] and z[0] for z in distinct.values())
    assert q["entries"]==89 and q["methods"]==23
    return dict(q)

def run():
    pins=sources()
    dataset=p.benchmark(94301);menus=b.public(dataset)
    parsed={k:a.parse(text) for k,text in menus.items()}
    labels={k:fields(k) for k in parsed}
    info={k:docs(v,labels[k]) for k,v in parsed.items()}
    vocab=sorted({u for di in info.values() for q in di.values() for u in q})
    representations={k:embed(k,vocab,pins) for k in ENC}
    pred={};orbits={}
    for v in VERSIONS:
        methods={}
        for method in ["lexical",*ENC,*[k+"_mix" for k in ENC]]:
            for use_desc in [False,True]:
                name=method+("_full" if use_desc else "_short")
                methods[name]=map_text(parsed["0"],parsed[v],info["0"],info[v],representations,method,use_desc)
        for name in ["Structure","Lexical"]:
            methods[name],amb=a.solve(menus["0"],menus[v],[],name)
        assert methods["Lexical"]==methods["lexical_short"]
        orbits[v]=amb;pred[v]=methods
    stats={v:{k:quality(d,dataset["books"][v],orbits[v]) for k,d in methods.items()} for v,methods in pred.items()}
    for v,rows in stats.items():
        print(v,rows["Structure"],flush=True)
        print(v,{k:d["entries_ok"] for k,d in rows.items()},flush=True)
    st.export(OUT/"metadata.json",dict(job=os.environ["SLURM_JOB_ID"],pins=pins,menu=c.hx(menus),
         descriptions=c.hx(labels),predictions=pred,orbits=orbits,quality=stats))
if __name__=="__main__":run()
