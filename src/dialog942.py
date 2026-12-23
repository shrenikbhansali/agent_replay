"""Training-only SGD calls for the independent interface revision panel.
Derived content CC BY-SA 4.0. See notes/942_pre.md for source and split.
"""
import sqlite3
import collections,sys,os,hashlib,json
from pathlib import Path
import dialog687 as raw
from trace499 import norm
import cx937 as c
from cx937 import ROOT,hx,sha,put,read
from grade712 import dump
DOC=ROOT/"notes/942_pre.md"
OUT=ROOT/"results/program/942"
SERVICES="banks_1 buses_2 calendar_1 events_2 flights_2 hotels_2 movies_1 music_2 rentalcars_1 services_2".split()
def pins():
    return c.pins([Path(__file__),Path(raw.__file__),ROOT/"src/trace499.py",Path(c.__file__),
        ROOT/"src/grade712.py",DOC,raw.DB,raw.BASE/"LICENSE.txt",raw.BASE/"sgd_x/generate_sgdx_dialogues.py"])

def verified_source(key):
    assert key in [f"sgd_x/data/v{v}/train/schema.json" for v in (1,2,3)]
    z=read(raw.DB);assert z["commit"]==raw.REV
    content=(raw.BASE/key).read_bytes()
    assert hashlib.sha1(b"blob "+str(len(content)).encode()+b"\0"+content).hexdigest()==z["materialized"][key]
    return json.loads(content)

def catalog():
    sg=raw.read("train/schema.json")
    variant={str(v):verified_source(f"sgd_x/data/v{v}/train/schema.json") for v in (1,2,3)}
    assert not set(SERVICES)&set(raw.projection()["1"])
    books={}
    for key,alt in {"0":sg,**variant}.items():
        book={}
        for old,new in zip(sg,alt,strict=True):
            name=old["service_name"]
            s=name.lower()
            if s not in SERVICES:continue
            assert new["service_name"]==name+("" if key=="0" else key)
            prefix=name.split("_")[0]+"."
            xref={i["name"]:j["name"] for i,j in zip(old["slots"],new["slots"],strict=True)}
            assert len(xref)==len(set(xref.values()))==len(old["slots"])
            for i,j in zip(old["intents"],new["intents"],strict=True):
                req=set(i["required_slots"]); opt=set(i["optional_slots"])
                assert {xref[k] for k in req}==set(j["required_slots"]),(s,key,i["name"])
                assert {xref[k] for k in opt}==set(j["optional_slots"]),(s,key,i["name"])
                method=prefix+i["name"]
                assert method not in book
                book[method]=dict(service=s,action=prefix+j["name"],desc=j["description"],
                    fields={k:xref[k] for k in sorted(req|opt)},required=sorted(req))
        assert len(book)==len(set(t["action"] for t in book.values()))==23
        books[key]=book
    return books

def group():
    by=collections.defaultdict(list)
    openers=set();prompts=set();skip=collections.Counter()
    docs=[]
    for d in raw.dialogues():
        if len(d["services"])==1 and d["services"][0].lower() in SERVICES:
            docs.append(d)
    for d in sorted(docs,key=lambda d:hx([942,"dialogue",d["dialogue_id"]])):
        s=d["services"][0].lower()
        events=list(raw.calls(d))
        if not events or any(not x["unique"] or x["extra"] or x["unknown"] for x in events):
            skip[s+"_bad"]+=1;continue
        keys=set(map(raw.key,events))
        opener=norm(events[0]["prefix"][0][1])
        if len(keys)!=len(events) or keys&prompts or opener in openers:
            skip[s+"_repeat"]+=1;continue
        openers.add(opener);prompts.update(keys)
        by[s].append(events)
    return by,dict(skip)

def prepare(e,book):
    src=e["source"]
    p=raw.schema()[src]["service_name"].split("_")[0]+"."
    op=p+e["method"]
    spec=book[op]
    assert spec["service"]==src
    args=e["parameters"]
    assert all(isinstance(a,str) for a in args.values()) and set(args)<=set(spec["fields"])
    assert spec["action"]==op and spec["fields"]=={k:k for k in spec["fields"]}
    assert e["prefix"][-1][0]=="USER"
    return dict(service=src,dialogue=hx(["dialog942",e["id"]]),key=raw.key(e),turn=e["turn"],first=e["first"],
            history=[list(s) for s in e["prefix"]],missing=e["required"],action=op,args=args,call=op+" "+dump(args))

def make():
    books=catalog()
    by,skip=group()
    print("eligible dialogs",{s:len(v) for s,v in by.items()},"skips",skip)
    least=min(len(by[s]) for s in SERVICES)
    assert least>=80,least
    cuts={"teach":16,"wave1":32,"dev_eval":32,"wave2":min(least-80,24)}
    results={k:[] for k in cuts}
    rest={}
    for s in SERVICES:
        i=0
        for k,n in cuts.items():
            for dialog in by[s][i:i+n]:
                results[k].extend(prepare(e,books["0"]) for e in dialog)
            i+=n
        rest[s]=len(by[s])-i
    archive=[]
    for s in SERVICES:
        rows=sorted((x for x in results["teach"] if x["service"]==s),key=lambda x:hx(["archive942",x["key"]]))
        chosen=[]
        for x in rows:
            if x["action"] not in {q["action"] for q in chosen}:chosen.append(x)
        assert 0<len(chosen)<=4<=len(rows)
        archive.extend((chosen+[x for x in rows if x not in chosen])[:4])
    known={x["call"] for k in ("teach","wave1","wave2") for x in results[k]}
    for x in results["dev_eval"]:x["novel_strict"]=int(bool(x["args"]) and x["call"] not in known)
    return dict(books=books,archive=archive,**results),dict(skip=skip,cuts=cuts,reserved=rest)

def audit(b):
    rows=[x for k in ("teach","wave1","wave2","dev_eval") for x in b[k]]
    assert len({x["key"] for x in rows})==len(rows)
    ids=collections.defaultdict(set)
    first=collections.defaultdict(int)
    seen=set()
    report={}
    for k in ("teach","wave1","wave2","dev_eval"):
        a=b[k]
        for x in a:
            ids[x["dialogue"]].add(k)
            first[x["dialogue"]]+=x["first"]
            if x["first"]:
                opener=norm(x["history"][0][1])
                assert opener not in seen
                seen.add(opener)
            assert x["key"]==raw.hx([(s,norm(t)) for s,t in x["history"]])
            assert x["turn"]==len(x["history"])
            for book in b["books"].values():
                lookup=book[x["action"]]["fields"]
                inv={v:k for k,v in lookup.items()}
                assert {inv[lookup[k]]:v for k,v in x["args"].items()}==x["args"]
        report[k]=dict(dialogues=len(set(x["dialogue"] for x in a)),calls=len(a),
            missing=sum(bool(x["missing"]) for x in a),novel=sum(x.get("novel_strict",0) for x in a),
            nonempty=sum(bool(x["args"]) for x in a),multi=sum(len(x["args"])>=2 for x in a),
            methods=dict(collections.Counter(x["action"] for x in a)),
            max_history=max([sum(len(t) for s,t in x["history"]) for x in a]+[0]),
            max_output=max([len(x["call"]) for x in a]+[0]))
    assert all(len(q)==1 for q in ids.values()) and all(n==1 for n in first.values())
    assert len(b["archive"])==40 and all(x in b["teach"] for x in b["archive"])
    return report

def verified():
    proof=read(OUT/"checked.json")
    assert proof["source"]==pins()
    assert proof["stream"]==sha(OUT/"stream.json") and proof["summary"]==sha(OUT/"summary.json")
    b=read(OUT/"stream.json")
    assert audit(b)==read(OUT/"summary.json")["report"]
    return b

if __name__=="__main__":
    b,stats=make()
    report=audit(b)
    for k,v in report.items():print(k,{a:c for a,c in v.items() if a!="methods"})
    print(stats["cuts"])
    if sys.argv[1]=="run":
        OUT.mkdir(exist_ok=False)
        put(OUT/"stream.json",b)
        put(OUT/"summary.json",dict(report=report,**stats),True)
        q=dict(stream=sha(OUT/"stream.json"),summary=sha(OUT/"summary.json"),source=pins(),cpu=os.environ["SLURM_JOB_ID"])
        put(OUT/"checked.json",q,True)
        assert verified()==b
        print("VERIFIED",q["stream"])

