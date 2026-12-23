"""Count the services used in the actual selected targets, examples, menus and acquisition."""
import os,sys,sqlite3
from pathlib import Path
import numpy as np
from collections import Counter
import service1133 as serv
from service1133 import f,c,read,st,sha,hx,ROOT,p,S,KEYS
import parent943 as par
import match974 as lang
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1134_pre.md"
def coverage(v):
    z,(b,book)=v[:2]
    info,lab,grp=serv.design(v)
    indices=f.f.rule.selected(z,S)
    rows=[b["wave1"][i] for i in indices]
    steps,_=lang.encode(b,[(x,None,x["call"]) for x in rows],book,.5)
    calls=[t for group in steps for t in group]
    assert [hx(t[1]) for t in calls]==[z["design"]["indices"][4*i+j] for i in indices for j in range(4)]
    assert [hx(t[2]) for t in calls]==[z["design"]["targets"][4*i+j] for i in indices for j in range(4)]
    assert len(rows)==164 and len(calls)==656
    books=b["books"];lookup={x["action"]:x["service"] for book in books.values() for x in book.values()}
    assert len(lookup)==92 and book==books["1"]
    seen=Counter();distinct={s:set() for s in info["services"]}
    target=Counter();other=Counter();archive=Counter();total=Counter()
    for x in b["teach"]:target[x["service"]]+=1
    for x in b["archive"]:archive[x["service"]]+=1
    for step in range(5):
        for batch in par.stage(b,S,step):
            for name,prompt,answer,weight in batch:
                assert weight==.25
                total[lookup[answer.split()[0]]]+=1
    for j,x in enumerate(rows):
        examples=par.retrieval(b,x,4)
        for e in examples:
            seen[e["service"]]+=1;distinct[e["service"]].add(e["key"])
        for r in range(4):
            _,text,answer,weight=calls[4*j+r]
            assert lookup[answer.split()[0]]==x["service"]
            words={books[str(r//2)][a]["action"] for a in book}
            assert all(k+"(" in text for k in words)
            assert all(books[str(r%2)][e["action"]]["action"] in text for e in examples)
            for k in ("2","3"):
                for item in books[k].values():
                    if item["action"] in text:other[item["service"]]+=1
    missing=sorted(set(lab)-set(info["training"]))
    assert missing==["events_2","music_2"] and sum(seen.values())==328
    largest=read(f.f.LOCK)["plan"]["selected"]["Large"]
    focal=b["wave1"][largest]
    assert focal["service"]=="banks_1"
    coverage={k:dict(acquisition_unique=target[k],acquisition_rows=total[k],archive=archive[k],
           eligible=info["training"].get(k,0),approved_rows=2*info["training"].get(k,0),menus=328,
           example_appearances=seen[k],example_ids=len(distinct[k]),later_name_substrings=other[k],
           test=info["test"][k]) for k in info["services"]}
    shown=[e["service"] for e in par.retrieval(b,focal,4)]
    return dict(coverage=coverage,missing=missing,bank_examples=shown),np.asarray(lab),grp
def main(tag,mm,arms):
    students=mm.split(",");names=arms.split(",")
    assert names in [["Large"],["Large","Small"],["Large","Small","AL","LA"]]
    assert len(students)==len(set(students))
    pins=c.pins([HERE,DOC,serv.HERE,serv.DOC,Path(par.__file__),Path(lang.__file__),f.HERE,f.fix.HERE,
               f.oldreport.HERE,f.f.LOCK,f.f.DOC,f.old.HERE,Path(st.__file__),Path(p.__file__)])
    checks={};tables={};fixed={}
    for m in students:
        v,sig=f.fix.context(m,S,"FixedAgree")
        pins.update(sig["files"])
        info,labels,groups=coverage(v)
        assert fixed.setdefault("data",hx([info,labels.tolist(),groups]))==hx([info,labels.tolist(),groups])
        rows,record,masks=f.load(m,names,pins);checks[m]=record
        for key,q in f.effects(rows).items():
            tables.setdefault(key,[]).append({n:q[n] for n in KEYS})
        print("checked",m,info["missing"],info["bank_examples"],flush=True)
    values={k:p.combine(rows) for k,rows in tables.items()}
    missing=np.isin(labels,info["missing"]);bank=labels=="banks_1";others=~(bank|missing)
    assert int(bank.sum())==97 and int(missing.sum())==148 and int(others.sum())==485
    report={}
    for key,mask in (("missing",missing),("bank",bank),("other",others)):
        report[key]={a:p.batch(groups,mask,d,seed=11342026) for a,d in values.items()}
    st.export(c.P/"1134"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,students=students,
              checks=checks,design=info,report=report))
if __name__=="__main__":main(*sys.argv[1:])
