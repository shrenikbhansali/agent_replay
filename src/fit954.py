"""Select migration plans only from old archive records and optional frozen LM probes.
No official transformation, current answer labels or evaluation queries in selection.
"""
from pathlib import Path
import os,sys,time,json
import numpy as np
import rules954 as rules
import migrate953 as lm
from migrate953 import r,effect,c,l,br
import cxstats as st
ROOT=st.ROOT;OUT=st.RESULTS/"954";DOC=ROOT/"notes/954_pre.md"
BUDGETS=(2,4,8,16,32,64)
DEPTH=(1,2,8)
def pfile(model):
    return OUT/"plans"/(model+".json")

def extra():
    return {**effect.pins(),**c.pins([Path(__file__),Path(rules.__file__),Path(rules.names.__file__),
             Path(lm.__file__),Path(l.__file__),Path(c.__file__),Path(lm.bf940.__file__),DOC,lm.DOC,
             r.OUT/"semantics.json"])}

def calls(model,src):
    """Recover strict generations. Deliberately never open the 953 scored summary."""
    if model=="lexical":return {}
    proof=c.dest(953,model,"95301","P")/"checked.json"
    cert=lm.read(proof)
    folder=c.folder(953,model,"95301","P",cert["gpu"])
    sig=folder/"sealed.json";path=folder/"generations.json"
    meta=lm.read(sig)
    assert st.sha(sig)==cert["sealed"] and meta["hashes"][str(path.relative_to(ROOT))]==st.sha(path)
    rows,info,s=lm.context(model,"95301","P")
    assert s==meta["sig"]
    src.update(c.pins([proof,sig,path]))
    gens=lm.read(path)
    tk=br.replay.CachedSize(c.get_tokenizer(model))
    assert lm.hx(l.inputs(tk,rows))==meta["ids"]
    return {(v["version"],v["key"]):lm.parse(tk,y)[0] for v,y in zip(info,gens,strict=True)}

def apply(rule,old):
    y=rules.emit(rule,*old)
    return r.Action(*y) if y else None

def label(v,record,hypothesis,criterion):
    new=apply(hypothesis,record["old"])
    if new is None:return False
    obs=r.run(v,new)
    if criterion=="write":return bool(obs["ok"])
    assert criterion=="effect"
    return effect.goal(record["observed"],obs)

def search(v,ordered,archive,criterion,depth):
    """Greedy program testing. The oracle returns one Boolean answer per receipt."""
    cache={};trace=[];selected=None
    for rank,(_,rule) in enumerate(ordered):
        passed=True
        for idx,x in enumerate(archive[:depth]):
            proposal=apply(rule,x["old"])
            if proposal is None:
                passed=False;break
            key=(idx,r.hx(proposal))
            if key not in cache:
                if len(cache)==max(BUDGETS):return None,trace
                cache[key]=label(v,x,rule,criterion)
                trace.append(dict(row=idx,proposal=key[1],rank=rank+1,yes=cache[key]))
            if not cache[key]:
                passed=False;break
        if passed:
            selected=rank+1;break
    return selected,trace

def fit(model,src):
    pred=calls(model,src)
    old=r.docs("old")
    archive=lm.examples()
    bank={};tables={}
    def remember(plan):
        if plan is None:return None
        h=r.hx(plan)
        if h in bank:assert bank[h]==plan
        bank[h]=plan
        return h
    for v in lm.VERSIONS:
        dest=r.docs(v)
        tables[v]={}
        for op,examples in sorted(archive.items()):
            assert len(examples)==8 and all(x["split"]=="history" and x["old"].name==op for x in examples)
            hist=[dict(key=x["key"],old=x["old"],observed=r.run("old",x["old"])) for x in examples]
            assert all(x["observed"]["ok"] for x in hist)
            guesses=[pred[v,x["key"]] for x in hist] if pred else None
            start=time.monotonic()
            ordered=rules.ranked(old,op,[x["old"].kwargs for x in hist],dest,guesses)
            first=remember(ordered[0][1] if ordered else None)
            methods={"prior":dict(plan=first,queries=0)}
            logs={}
            for depth in DEPTH:
                for criterion in ["effect","write"]:
                    name=f"{criterion}{depth}"
                    index,trace=search(v,ordered,hist,criterion,depth)
                    logs[name]=dict(index=index,trace=trace)
                    for budget in BUDGETS:
                        chosen=remember(ordered[index-1][1]) if index and len(trace)<=budget else None
                        methods[name+"_"+str(budget)]=dict(plan=chosen,queries=min(len(trace),budget))
            tables[v][op]=dict(records=[x["key"] for x in hist],n=len(ordered),plans=methods,logs=logs)
            print(v,op,len(ordered),round(time.monotonic()-start,2),"seconds",logs["effect2"]["index"],
                    len(logs["effect2"]["trace"]),flush=True)
            del ordered
    return bank,tables
def main(model):
    rules.tests()
    src=extra()
    bank,tables=fit(model,src)
    st.export(pfile(model),dict(model=model,pins=src,job=os.environ["SLURM_JOB_ID"],plans=bank,operations=tables))
if __name__=="__main__":main(*sys.argv[1:])
