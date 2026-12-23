"""Released-menu alignment from published strings and a 40-example archive.
Training-free. The aligner receives no internal alignment labels. See notes/951_pre.md.
"""
import sqlite3,os,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
import align951 as alg
import revise945 as rev
from revise945 import p,q,br,c,ap,l,read,put,ROOT,hx,sha,CAP,parse,dump
DOC=ROOT/"notes/951_pre.md"
VERSIONS=("2","3")
VIEWS="DFRL"

def public(b):
    return {"0":b["menus"][4],**{v:p.declarations(b,4,b["books"][v]) for v in VERSIONS}}

def lookup(b):
    return sorted(b["archive"],key=lambda x:hx(["951",x["key"]]))

def design(archive,menus):
    return ["\n\n".join([p.HEAD,menus[v],"Dialogue:\n"+p.history(x)]) for v in VERSIONS for x in archive]

def infer(tk,menus,archive,gen):
    assert len(gen)==len(archive)*len(VERSIONS)==80
    matches={};constraints={};obs={}
    for i,v in enumerate(VERSIONS):
        anchors=[]
        for x,y in zip(archive,gen[40*i:40*(i+1)],strict=True):
            op,u=parse(l.answer(tk,y,cap=CAP))
            anchors.append((x["action"],x["args"],op,u))
        matches[v]={}
        for mode in alg.MODES:
            result,limits=alg.solve(menus["0"],menus[v],anchors,mode)
            if v in constraints:assert constraints[v]==limits
            constraints[v]=limits
            matches[v][mode]=result
        obs[v]=hx(anchors)
    return matches,constraints,obs

def context(m,seed,arm):
    assert arm!="Cold"
    weights,proof=rev.bundle(m,seed,arm)
    b=p.benchmark(seed)
    menus=public(b)
    archive=lookup(b)
    assert len(archive)==40
    inputs=design(archive,menus)
    files=[*rev.files(m),*proof,weights,Path(__file__),Path(alg.__file__),DOC]
    return weights,b,inputs,dict(files=c.pins(files),model=m,seed=str(seed),arm=arm,menus=hx(menus),prompts=hx(inputs))

def saved(m,seed,arm):
    study=(943 if arm=="B" else 944)
    proof=c.dest(study,m,seed,arm)/"checked.json"
    z=read(proof)
    d=c.folder(study,m,seed,arm,z["gpu"])
    assert sha(d/"sealed.json")==z["sealed"] and sha(proof.with_name("summary.json"))==z["summary"]
    path=d/"generations.json"
    assert read(d/"sealed.json")["hashes"][str(path.relative_to(ROOT))]==sha(path)
    scores=read(proof.with_name("summary.json"))
    gen=read(path)
    if arm=="B":return gen["dev_eval"],scores["dev_eval"]
    return gen,scores

def compare(predicted,gold):
    ok=0;slots=0;total=0
    for k,d in gold.items():
        rm=predicted[k]["action"]==d["action"]
        ok+=int(rm)
        for n,v in d["fields"].items():
            total+=1
            slots+=int(rm and predicted[k]["fields"][n]==v)
    return dict(methods=ok,fields=slots,of_methods=len(gold),of_fields=total)

def transform(meth,obj,lookup):
    # Strict legacy calls: refuse unrecognized source names/keys.
    if meth not in lookup or obj is None:return None,None
    rule=lookup[meth]
    if set(obj)-set(rule["fields"]):return None,None
    y={rule["fields"][k]:v for k,v in obj.items()}
    return rule["action"],y

def assess(tk,b,source,grades,predicted):
    vmap=rev.versions(b);rows=[];dev=b["dev_eval"]
    assert len(source)==4*len(dev)
    accuracy={v:{mode:compare(g,b["books"][v]) for mode,g in choices.items()} for v,choices in predicted.items()}
    for i,y in enumerate(source):
        item=dev[i//4];v=vmap[item["dialogue"]]
        true=b["books"][v];target=rev.shift(item,true)
        meth,args=parse(l.answer(tk,y,cap=CAP))
        levels=[]
        for lookup in [*(predicted[v][k] for k in alg.MODES),true]:
            name,obj=transform(meth,args,lookup)
            right=name==target["action"]
            keys=right and set(obj)==set(target["args"])
            exact=keys and dump(obj)==dump(target["args"])
            levels.append([right,keys,exact])
        assert int(levels[-1][-1])==grades["grades"]["strict"][i//4][i%4]
        rows.append(levels)
    mat=np.array(rows,int).reshape(len(dev),4,len(alg.MODES)+1,3)
    out={}
    for i,kind in enumerate([*alg.MODES,"Oracle"]):
        raw={k:mat[:,:,i,j] for j,k in enumerate(["method","keys","exact"])}
        out[kind]=dict(levels=l.report(raw,dev),grades={k:a.tolist() for k,a in raw.items()})
    return out,accuracy

def run(m,seed,arm):
    import torch
    t=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    w,b,inputs,sig=context(m,seed,arm)
    d=c.folder(951,m,seed,arm,job);d.mkdir(exist_ok=False)
    assert not c.dest(951,m,seed,arm).exists()
    eng=br.init(m,seed,d,w)
    seqs=l.inputs(eng.tok,inputs)
    gen=l.generate(eng,seqs,cap=CAP)
    put(d/"generations.json",gen)
    assert sig==context(m,seed,arm)[-1]
    put(d/"sealed.json",dict(job=job,sig=sig,inputs=hx(seqs),
            hashes=c.pins([d/"environment.json",d/"generations.json"]),
            seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,seed,arm):
    w,b,inputs,sig=context(m,seed,arm)
    d=c.folder(951,m,seed,arm,job)
    z=read(d/"sealed.json")
    assert job==z["job"] and sig==z["sig"]
    assert z["hashes"]==c.pins([d/"environment.json",d/"generations.json"])
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    seqs=l.inputs(tk,inputs)
    assert z["inputs"]==hx(seqs)
    gen=read(d/"generations.json")
    # Compute the entire mapping from the menus and history before seeing
    # any saved development outputs or current labels.
    matches,ambiguity,obs=infer(tk,public(b),lookup(b),gen)
    calls,grade=saved(m,seed,arm)
    effect,quality=assess(tk,b,calls,grade,matches)
    result=dict(model=m,seed=seed,arm=arm,alignment=matches,ambiguity=ambiguity,obs=obs,
            quality=quality,results=effect,inputs=sum(map(len,seqs)),outputs=sum(map(len,gen)),seconds=z["seconds"])
    for k,v in effect.items():print(k,v["levels"]["all"]["exact"],flush=True)
    c.certify(d,c.dest(951,m,seed,arm),result,job)

def pre(m,seed,arm):
    w,b,inputs,sig=context(m,seed,arm)
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    menus=public(b);archive=lookup(b);alg.test()
    # Test reproducibility using no current prediction.
    dummy=[[tk.eos_token_id]]*80
    maps,counts,obs=infer(tk,menus,archive,dummy)
    for v in VERSIONS:
        assert maps[v]["Structure"]==maps[v]["Values"]
        assert maps[v]["Lexical"]==maps[v]["Both"]
        print(v,{k:d["maps"] for k,d in counts[v].items()},flush=True)
    assert len(l.inputs(tk,inputs))==80
    print("passed ambiguous structure and missing observations")
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

