"""Identify leakage-free in-domain teaching options from previously downloaded MultiWOZ training shards."""
import os,sys
from collections import Counter
from pathlib import Path
import roles981 as r
from roles981 import a,st,hx,ROOT,read
DOC=ROOT/"notes/989_pre.md"
OUT=st.RESULTS/"989"
MANIFEST=OUT/"census.json"
SERVICES=sorted(r.ALT)
def pins():
    return {**r.inputs(),**{str(p.relative_to(ROOT)):st.sha(p) for p in [
        r.MANIFEST,a.MANIFEST,Path(__file__),DOC,Path(st.__file__)]}}
def signature(x):
    utterance=tuple(a.norm(t) for t in x["after"])
    values=tuple(sorted((k,a.norm(v)) for k,v in x["before"].items()))
    return utterance,(x["service"],utterance,values)
def stats(rows):
    out={}
    for service in SERVICES+["all"]:
        q=[x for x in rows if service=="all" or x["service"]==service]
        out[service]=dict(n=len(q),dialogues=len({x["dialogue"] for x in q}),swaps=sum(x["swap"] for x in q),
            origin=sum("departure" in x["hidden"] for x in q),destination=sum("destination" in x["hidden"] for x in q),
            roles=dict(Counter(k for x in q for k in x["answers"])),hidden=dict(Counter(t for x in q for t in x["hidden"])))
    return out

def plan():
    cases,names=a.checked()
    panels=r.select(cases,names)
    manifest=read(r.MANIFEST)
    assert manifest["pins"]==r.inputs()
    assert all([x["key"] for x in v]==manifest["panels"][k]["order"] for k,v in panels.items())
    alltest=sum(panels.values(),[])
    banned={x["dialogue"] for x in alltest}
    assert len(alltest)==len(banned)==1319
    u_test,t_test=map(set,zip(*(signature(x) for x in alltest)))
    remainder=[x for x in cases if x["dialogue"] not in banned and x["service"] in SERVICES]
    assert not any(x["swap"] for x in remainder)
    drop=Counter();strict=[];seen=set()
    for x in sorted(remainder,key=lambda y:hx(["989",y["key"]])):
        u,t=signature(x)
        if t in t_test:drop["input_collision"]+=1;continue
        if u in u_test:drop["dialogue_turn_collision"]+=1;continue
        if u in seen:drop["within_pool"]+=1;continue
        seen.add(u);strict.append(x)
    assert len(remainder)==len(strict)+sum(drop.values())
    domains={}
    for x in strict:domains.setdefault(x["dialogue"],set()).add(x["service"])
    mono=[x for x in strict if len(domains[x["dialogue"]])==1]
    result=dict(raw=stats(remainder),strict=stats(strict),single=stats(mono),attrition=dict(drop),
        forbidden=len(banned),available=[x["key"] for x in strict],pool_hash=hx(strict))
    return strict,panels,result

def main():
    src=pins();available,panels,z=plan()
    assert pins()==src
    print("excluded test dialogues",z["forbidden"],"removed",z["attrition"],flush=True)
    for k in ("raw","strict","single"):
        print(k,{s:[row[q] for q in ("n","dialogues","origin","destination")] for s,row in z[k].items()},flush=True)
    st.export(MANIFEST,dict(job=os.environ["SLURM_JOB_ID"],pins=src,census=z))
def checked():
    j=read(MANIFEST)
    assert j["pins"]==pins()
    rows,panels,census=plan()
    assert j["census"]==census
    return rows,panels
if __name__=="__main__":main()
