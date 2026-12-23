"""Evaluate frozen commands after operational plans have been stored."""
from pathlib import Path
from collections import Counter
import json,os,sys
import fit954 as f
from fit954 import lm,effect,st,r,c,ROOT

def assess(model):
    file=f.pfile(model)
    stored=json.loads(file.read_bytes())
    assert model==stored["model"]
    for path,digest in stored["pins"].items():assert st.sha(ROOT/path)==digest
    src={**stored["pins"],**c.pins([Path(__file__),file,Path(f.__file__)])}
    bank=stored["plans"]
    for key,rule in bank.items():assert key==r.hx(rule)
    ops=stored["operations"]
    assert set(ops)==set(lm.VERSIONS)
    archive=lm.examples();examples=lm.panel("evaluation")
    assert len(examples)==229 and {x["old"].name for x in examples}==set(r.ORDERS)
    names=None
    decisions={};queries={};approved={};plan_samples={}
    for v in lm.VERSIONS:
        for op in r.ORDERS:
            y=ops[v][op];hist=archive[op]
            assert [x["key"] for x in hist]==y["records"]
            assert not set(y["records"])&{x["key"] for x in examples}
            # Re-check every selected plan on exactly the historical interactions used.
            for name,z in y["plans"].items():
                h=z["plan"]
                if h is not None:
                    plan=bank[h]
                    assert plan["from"]==op and plan["to"] in r.docs(v)
                if name!="prior":
                    method,budget=name.split("_")
                    crit=method[:-1];depth=int(method[-1])
                    assert z["queries"]<=int(budget)
                    trace=y["logs"][method]["trace"]
                    assert len({(a["row"],a["proposal"]) for a in trace})==len(trace)
                    assert z["queries"]==min(len(trace),int(budget))
                    if h:
                        assert len(trace)<=int(budget)
                        for idx,x in enumerate(hist[:depth]):
                            matches=[a for a in trace if a["row"]==idx and a["proposal"]==r.hx(f.apply(plan,x["old"]))]
                            assert len(matches)==1 and matches[0]["yes"]
                            rec=dict(x,observed=r.run("old",x["old"]))
                            assert f.label(v,rec,plan,crit)
                decisions.setdefault(name,{}).setdefault(v,{})[op]=h
                queries.setdefault(name,{}).setdefault(v,{})[op]=z["queries"]
                if h:approved.setdefault((v,op),set()).add(h)
                if h:plan_samples[h]=(v,op)
            if names is None:names=set(y["plans"])
            assert set(y["plans"])==names
    tests={};info=[];scores={k:[] for k in names}
    for v in lm.VERSIONS:
        for x in examples:
            a=x["old"];op=a.name
            info.append(dict(version=v,key=x["key"],op=op))
            this={}
            for name in sorted(names):
                h=decisions[name][v][op]
                if h not in this:
                    action=f.apply(bank[h],a) if h else None
                    this[h]=dict(effect.grade(v,x["key"],action),selected=int(h is not None))
                scores[name].append(this[h])
    report={}
    for name in sorted(names):
        row=report[name]={}
        for cond in ["all",*lm.VERSIONS]:
            groups=[v for v in lm.VERSIONS if cond in ("all",v)]
            a=[x for x,g in zip(scores[name],info,strict=True) if g["version"] in groups]
            coverage=sum(bool(decisions[name][v][op]) for v in groups for op in r.ORDERS)
            cost=sum(queries[name][v][op] for v in groups for op in r.ORDERS)
            row[cond]=dict(**lm.summarize(a),queries=cost,programs=coverage)
        if name in ["prior","effect2_2","effect2_4","effect2_8","effect2_16","effect2_64","write2_16","effect8_64"]:
            t=row["all"]
            print(name,t["queries"],t["programs"],{k:t["totals"][k] for k in ("write","wrong","success","valid","exact")},flush=True)
    st.export(f.OUT/"score"/(model+".json"),dict(model=model,pins=src,job=os.environ["SLURM_JOB_ID"],
                training=stored["job"],scores=scores,decisions=decisions,queries=queries,info=info,report=report))

if __name__=="__main__":assess(*sys.argv[1:])
