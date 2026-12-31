"""Masked HotpotQA enrollment. Exclude answer and support offsets at the IO boundary."""
from collections import Counter
import json,math,os,re,sys
from pathlib import Path
from rank2 import span_enroll as prev,span_stage,helm_enroll as h,helm_stage as text
from rank2.acquire import ROOT,sha
from rank2.decision import save

BASE=ROOT/".bench/rank2"
PIN="1908d6afbbead072334abe2965f91bd2709910ab"
URL="https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/"+PIN+"/distractor/validation-00000-of-00001.parquet"
RAW=BASE/"hotpot/validation.parquet"
DIGEST="c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
PLAN=ROOT/"prereg/rank2_hotpot_design.md"
MANIFEST=ROOT/"rank2/evidence/hotpot_stage.json"
SALT="rank2-hotpot-split-1"


def pins():
    paths=[Path(__file__),Path(prev.__file__),Path(span_stage.__file__),Path(h.__file__),
           Path(text.__file__),prev.MANIFEST,span_stage.MANIFEST,PLAN]
    return {str(p.resolve().relative_to(ROOT)):sha(p) for p in paths}


def check_raw():
    assert __debug__ and RAW.stat().st_size==27452575 and sha(RAW)==DIGEST
    assert DIGEST in PLAN.read_text() and PIN in PLAN.read_text()


def masked():
    import pyarrow.parquet as pq
    check_raw()
    cols=["id","question","type","supporting_facts.title","context"]
    d=pq.ParquetFile(RAW).read(columns=cols,use_threads=False)
    assert len(d)==7405 and d.column_names==["id","question","type","supporting_facts","context"]
    u=d.to_pylist()
    assert len(set(row["id"] for row in u))==len(u)
    assert all(set(row["supporting_facts"])=={"title"} for row in u)
    return u


def words(s):
    return re.findall(r"\w+",text.norm(s))


def retrieve(q,docs):
    tf=[Counter(words(title+" "+body)) for title,body in docs]
    dl=[sum(x.values()) for x in tf]
    n=len(docs)
    av=sum(dl)/n
    assert n>=2 and av>0
    terms=sorted(set(words(q)))
    count={t:sum(t in x for x in tf) for t in terms}
    idf={t:math.log1p((n-d+.5)/(d+.5)) for t,d in count.items()}
    score=[sum(idf[t]*(x[t]*2.2)/(x[t]+1.2*(.25+.75*length/av)) for t in terms)
           for x,length in zip(tf,dl)]
    return sorted(range(n),key=lambda i:(-score[i],i))


def filter_row(row):
    doc=row["context"]
    titles,lines=doc["title"],doc["sentences"]
    assert len(titles)==len(lines)
    docs=[(title,"".join(body)) for title,body in zip(titles,lines)]
    support=set(row["supporting_facts"]["title"])
    if not row["question"].strip():
        return "no_question"
    if len(support)!=2:
        return "not_two"
    if any(titles.count(t)!=1 for t in support):
        return "missing_or_multiple"
    if any(not docs[titles.index(t)][1].strip() or not t.strip() for t in support):
        return "empty_support"
    if len({text.identifier(b) for t,b in docs if b.strip()})<2:
        return "insufficient"
    order=retrieve(row["question"],docs)
    return dict(docs=docs,r=order[:2],e=[i for i in order if titles[i] in support])


def render(docs,order):
    assert len(order)==len(set(order))==2
    return "\n\n".join(docs[i][0]+"\n"+docs[i][1] for i in order)


def links(rows,banks,which):
    graph=h.Components(len(rows))
    graph.link_equal([text.identifier(r["question"]) for r in rows])
    seen={}
    for i,z in enumerate(banks):
        for j in sorted(set(j for k in which for j in z[k])):
            for field,s in enumerate(z["docs"][j]):
                if s.strip():
                    graph.union(i,seen.setdefault((field,text.identifier(s)),i))
    return graph.names("hotpot-connected",[r["id"] for r in rows])


def split(groups):
    choices=sorted(set(groups),key=lambda g:(h.key(SALT,g),g))
    fit=set(choices[:(len(choices)+1)//3])
    return [g in fit for g in groups]


def counters(xs):
    m=Counter(xs)
    return dict(groups=len(m),max=max(m.values()),singleton=sum(b==1 for b in m.values()),
                effective=len(xs)**2/sum(x*x for x in m.values()))


def prior():
    old,ps=prev.prior_banks()
    squad,_=span_stage.verify()
    old["squad"]=[r.question for r in squad]
    return old,ps+[r.context for r in squad]


def build():
    rows=masked()
    z=[filter_row(r) for r in rows]
    keep=[i for i,b in enumerate(z) if isinstance(b,dict)]
    inputs=[rows[j]["question"] for j in keep]
    s=h.Screen(inputs)
    old,passages=prior()
    report={}
    exclude,near=set(),set()
    for name,qs in old.items():
        e,f,report[name]=s.previous(qs)
        exclude.update(e)
        near.update(f)
        print(name,report[name]["unique"],len(e),flush=True)
    inds=[i for j,i in enumerate(keep) if j not in exclude]
    panels=[z[i] for i in inds]
    valid=[rows[i] for i in inds]
    groups=links(valid,panels,"e")
    select=split(groups)
    before={text.identifier(a) for a in passages}
    cross=[any(text.identifier(b["docs"][j][1]) in before for j in b["e"]) for b in panels]
    record=dict(indices=inds,select=select,groups=groups,near=[j in near for j in range(len(keep)) if j not in exclude],
                questions=[r["question"] for r in valid],cross=cross,
                r=[render(b["docs"],b["r"]) for b in panels],e=[render(b["docs"],b["e"]) for b in panels],
                r_index=[b["r"] for b in panels],e_index=[b["e"] for b in panels])
    assert all(len(field)==len(inds) for field in record.values())
    sides={}
    for name,side in [("all",None),("history",True),("assessment",False)]:
        ix=[j for j,k in enumerate(select) if side is None or side==k]
        hist=lambda xs:dict(sorted(Counter(str(x) for x in xs).items()))
        sides[name]=dict(n=len(ix),**counters([groups[j] for j in ix]),
            type=hist(valid[j]["type"] for j in ix),
            context_size=hist(len(panels[j]["docs"]) for j in ix),
            support_retrieved=hist(len(set(panels[j]["e"])&set(panels[j]["r"])) for j in ix),
            near=sum(record["near"][j] for j in ix),support_overlap=sum(cross[j] for j in ix),
            duplicate_titles=sum(len({t for t,_ in panels[j]["docs"]})!=len(panels[j]["docs"]) for j in ix))
    # Count extra history/assessment links induced by retrieved distractors.
    all_links=links(valid,panels,"er")
    extra=set(g for g,x in zip(all_links,select) if x)&set(g for g,x in zip(all_links,select) if not x)
    strict=[k in extra for k in all_links]
    record["shared"]=strict
    info=dict(prior=report,source=len(rows),structural=dict(Counter(t for t in z if isinstance(t,str))),
              excluded_exact=len(exclude),rows=len(inds),panels=sides,linking_retrieved=counters(all_links),
              history_assessment_collision=sum(strict),assessment_collision=sum(a and not b for a,b in zip(strict,select)))
    return record,info


def read(path=MANIFEST):
    f=json.loads(path.read_bytes())
    check_raw()
    assert f["pins"]==pins() and f["sha"]==DIGEST and f["url"]==URL and f["salt"]==SALT
    p=BASE/f["job"]/"hotpot.json"
    assert f["bank"]==sha(p)
    u=json.loads(p.read_bytes())
    assert all(len(x)==f["screen"]["rows"] for x in u.values())
    assert u["select"]==split(u["groups"]) and u["indices"]==sorted(set(u["indices"]))
    return f,u


def main(*args):
    assert args in [(),("verify",)]
    d=prev.private()
    job=os.environ["SLURM_JOB_ID"]
    pp=pins()
    z,meta=build()
    save(d/"hotpot.json",z)
    r=dict(job=job,pins=pp,salt=SALT,url=URL,sha=DIGEST,screen=meta,bank=sha(d/"hotpot.json"))
    if args:
        base,data=read()
        assert base==dict(r,job=base["job"]) and z==data
    save(d/MANIFEST.name,r)
    assert read(d/MANIFEST.name)==(r,z)
    print("PASS",meta["rows"],meta["panels"]["all"],flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
