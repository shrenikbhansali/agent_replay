"""Apply the two explicitly documented representation normalizations in 952_metric."""
import math,sys,collections,os,json
from pathlib import Path
from functools import lru_cache
import retail952 as r
import cxstats as st
METRIC=st.ROOT/"notes/952_metric.md"
AUDIT=r.OUT/"audit.json"
def pins():
    return {**r.sources(),**{str(p.relative_to(st.ROOT)):st.sha(p) for p in [Path(__file__),METRIC,AUDIT]}}
def normalize(y,key=None):
    if isinstance(y,dict):return {k:normalize(v,k) for k,v in y.items()}
    if isinstance(y,list):
        if key=="return_items":
            return [str(x).zfill(10) if type(x) is int and 0<=x<10**10 else x for x in y]
        return [normalize(x) for x in y]
    if type(y) is float and key=="amount" and abs(y-round(y,2))<1e-8:return round(y,2)
    return y

def agree(a,b):
    return a==b or normalize(a)==normalize(b)

def goal(original,new):
    return bool(original["ok"] and new["ok"] and agree(original["diff"],new["diff"]) and agree(original["reply"],new["reply"]))

def valid(o,spec):
    types={"number":(float,int),"integer":(int,),"boolean":(bool,),"string":(str,),
           "object":(dict,),"array":(list,),"null":(type(None),)}
    if "type" in spec and type(o) not in types[spec["type"]]:return False
    if "enum" in spec and o not in spec["enum"]:return False
    if type(o) is dict:
        allowed=spec.get("properties",{})
        if not (set(spec.get("required",[]))<=set(o)<=set(allowed)):return False
        return all(valid(v,allowed[k]) for k,v in o.items())
    if type(o) is list:return all(valid(z,spec.get("items",{})) for z in o)
    return True
def legal(v,act):
    table=r.tools()[0][v]
    return bool(act is not None and act.name in table and valid(act.kwargs,table[act.name][1]["parameters"]))

@lru_cache(None)
def original_by_key():
    return {q["key"]:q["old"] for qs in r.panels().values() for q in qs}
@lru_cache(None)
def target(key):
    return r.run("old",original_by_key()[key])
@lru_cache(None)
def reference(v,key):
    act=r.official(v,original_by_key()[key])
    return act,r.run(v,act)
def grade(v,key,act):
    truth=target(key)
    assert truth["ok"]
    gold,mapped=reference(v,key)
    proposal=r.run(v,act)
    ok=goal(truth,proposal)
    return dict(success=int(ok),exact=int(act==gold),valid=int(legal(v,act)),method=int(bool(act and act.name==gold.name)),
        write=int(bool(proposal["diff"])),executed=int(proposal["ok"]),strict=int(r.equivalent(truth,proposal)),
        same_current=int(r.equivalent(mapped,proposal)),state=int(agree(truth["diff"],proposal["diff"])),
        reply=int(agree(truth["reply"],proposal["reply"])),
        wrong=int(bool(proposal["diff"]) and not agree(truth["diff"],proposal["diff"])),
        parser=int(bool(act)),silent=int(bool(proposal["ok"]) and not ok))
def main():
    raw=json.loads(AUDIT.read_bytes())
    for rel,digest in raw["pins"].items():assert st.sha(st.ROOT/rel)==digest
    assert raw["hash"]==r.hx(r.panels()) and raw["database"]==r.hx(r.data())
    assert all(len(i["item_id"])==10 and i["item_id"].isdigit() for z in r.data()["orders"].values() for i in z["items"])
    assert not agree({"amount":1.1},{"amount":1.11})
    assert not agree({"amount":1.1},{"amount":1.100001})
    assert not agree({"item_ids":[1]},{"item_ids":["0000000001"]})
    assert agree({"return_items":[1]},{"return_items":["0000000001"]})
    out={}
    for s in r.SPLITS:
        records=r.usable(s)
        ref=raw["panels"][s]
        assert len(records)==ref["summary"]["accepted"]
        result=out[s]={}
        for v in r.VARS:
            stats={};details={}
            for tag in ("mapped","unchanged"):
                scores=[]
                for q in records:
                    a=q["old"]
                    if tag=="mapped":a=r.official(v,a)
                    grades=grade(v,q["key"],a)
                    scores.append(grades)
                    if (tag=="mapped" and (not grades["success"] or not grades["valid"])) or grades["wrong"]:
                        details[q["key"]+tag]=dict(operation=q["old"].name,scoring=grades)
                totals=stats[tag]={k:sum(g[k] for g in scores) for k in scores[0]}
                assert totals["strict"]==ref["versions"][v]["official_match" if tag=="mapped" else "old_match"]
            result[v]=dict(n=len(records),totals=stats,exceptions=details)
            print(s,v,len(records),[(z["success"],z["valid"],z["wrong"]) for z in stats.values()],flush=True)
    st.export(r.OUT/"semantics.json",dict(job=os.environ["SLURM_JOB_ID"],pins=pins(),results=out))
if __name__=="__main__":main()
