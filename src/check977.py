"""Restricted CPU readout of dialogue fingerprints for versioned SQL queries.
Only the verifier sees query-result hashes, after output sealing.
"""
import os,sys,zipfile,sqlite3
from collections import Counter
from pathlib import Path
import chat977 as chat
from chat977 import d,r,raw,st,load,hx,ROOT,OLD,VIEWS
import draftexec as de
from functools import lru_cache
GRADED="6158b179bb80b67c7408164f68fe15ada2f27a80cd46d0a71f1858b4f16c5f61"

def inputs():
    assert st.sha(OLD/"graded.json")==GRADED
    entry=load(OLD/"graded.json")
    for k in ("seal.json","board.json"):assert st.sha(OLD/k)==entry["source"][k]
    for k in ("draftexec.py","schema_load.py"):
        assert entry["source"][k]==st.sha(ROOT/"src"/k)
    for k in ("private/targets.json","verdicts.json"):
        assert st.sha(OLD/k)==entry["files"][k]
    private=load(OLD/"private/targets.json")
    known=load(OLD/"verdicts.json")
    assert private["files"]==entry["source"] and known["seal"]==chat.SEAL
    assert len(private["targets"])==len(known["results"])==2886
    return private["targets"],known["results"]

def test(goal,value):
    return int(bool(goal) and value is not None and value[goal[0]]==goal[1])

def evaluate(data,bundle,queries):
    r.checkguard()
    truth,check=inputs()
    turns,records,prompts,layout=bundle
    assert set(queries)=={x["uid"] for x in turns}
    assert st.sha(raw.SRC)==d.corpus()["zipsha"]
    rows=[]
    with zipfile.ZipFile(raw.SRC) as arch:
        for db in sorted({x["db"] for x in turns}):
            spec=data[db];maps=spec["maps"];cross={v:d.mapping(spec,v) for v in ("R","N")}
            with r.worlds(arch,db,spec["meta"],spec["catalog"],maps) as w:
                @lru_cache(None)
                def solve(ver,sql):return de.solve(w[ver],sql)
                for x in turns:
                    if x["db"]!=db:continue
                    key=x["uid"];last=x["last"];z=records[key];goal=truth[key]
                    status,prev=solve("source",x["sql"])
                    assert test(truth[last],prev)==check[last]
                    if z["programs"]:
                        assert prev is not None
                        for v,sql in z["programs"].items():assert solve(v,sql)[1]==prev
                    def measure(ver,sql):
                        n,a=solve(ver,sql);y=test(goal,a)
                        past=test(goal,solve("H",sql)[1])
                        live=int(a is not None)
                        assert y<=live
                        return dict(exact=y,executed=live,invalid=1-live,wrong=live-y,historical=past,
                                    silent=(live-y)*past,detected=(1-live)*past,stale=(1-y)*past,status=n[0])
                    response=queries[key]
                    out={v:measure(v[0],response[v]) for v in VIEWS}
                    for v in ("R","N"):
                        choice=v+"E" if out[v+"E"]["executed"] else v+"0"
                        out[v+"retry"]=dict(out[choice],extra=int(choice==v+"0" and bool(z["programs"])))
                        moved=r.rewrite({k:k for k in cross[v]},cross[v],response["H2"])
                        out[v+"map"]=measure(v,moved)
                        if not z["programs"]:
                            assert all(out[v+k]==out[v+"0"] for k in "ECK")
                    assert all(y["silent"]+y["detected"]==y["stale"] for y in out.values())
                    rows.append(dict(uid=key,db=db,corpus=x["corpus"],group=x["group"],turn=x["turn"],
                         scorable=int(goal is not None),memory=int(bool(z["programs"])),changed=z["changed"],
                         prior_ok=check[last],grades=out))
                solve.cache_clear()
    assert len(rows)==367
    return rows

def pre():
    data=d.checked();bundle=chat.checked(data)
    turns,records,_,_=bundle
    empty={x["uid"]:{v:"" for v in VIEWS} for x in turns}
    rows=evaluate(data,bundle,empty)
    assert not any(z["executed"] for row in rows for z in row["grades"].values())
    print("counts",dict(Counter((y["scorable"],y["changed"],y["prior_ok"]) for y in rows)),flush=True)
    dummy={x["uid"]:{v:(records[x["uid"]]["programs"] or {"H":""})["H"] for v in VIEWS} for x in turns}
    scores=evaluate(data,bundle,dummy)
    print("repeat",{v:sum(x["grades"][v]["exact"] for x in scores) for v in VIEWS},flush=True)
if __name__=="__main__":pre()
