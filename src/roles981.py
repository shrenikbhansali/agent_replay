"""MultiWOZ study 981. Two task-specific role vocabularies, no calls into the outside world."""
import os,sys,sqlite3,json,re
from collections import Counter
from pathlib import Path
import numpy as np
import travel980 as a
from travel980 import ROOT,BASE,st,hx,read,PAIR
from grade712 import parse,dump
DOC=ROOT/"notes/981_pre.md";OUT=st.RESULTS/"981";MANIFEST=OUT/"panels.json"
ALT={
 "attraction":dict(area="neighborhood",name="sight",type="category"),
 "train":dict(departure="from_station",destination="to_station",arriveby="latest_arrival",leaveat="earliest_departure",
             day="travel_day",bookpeople="passengers"),
 "taxi":dict(departure="pickup",destination="dropoff",arriveby="arrival_deadline",leaveat="pickup_time"),
 "restaurant":dict(area="location",bookday="reservation_day",bookpeople="diners",booktime="reservation_time",
                   food="cuisine",name="venue",pricerange="budget"),
 "hotel":dict(area="district",bookday="checkin_day",bookpeople="guests",bookstay="nights",internet="wifi",
              name="property",parking="car_space",pricerange="price_band",stars="star_rating",type="lodging_kind")}
VERB=("SaveState","UpdateCriteria")
VIEWS=("F","C","X")
HEAD=("Update the travel search after the last user message. Return the complete new state as ONE call, "
      "using only the names in the current list of methods. Start with the previous state if present. "
      "Keep all its constraints unless the conversation changes them. A previous state may use an earlier interface. "
      "Use string values and omit unspecified fields. Output the method name, a space and a JSON object. "
      "No explanations, notes or markdown.")

def inputs():
    return {**a.pins(),**{str(p.relative_to(ROOT)):st.sha(p) for p in
        [DOC,Path(__file__),a.MANIFEST,ROOT/"src/grade712.py",ROOT/"src/prompt710.py"]}}

def method(service,ver):return service.capitalize()+"."+VERB[ver]
def fields(service,ver):return ALT[service] if ver else {k:k for k in ALT[service]}
def menu(ver):
    return "Available methods (? marks optional fields):\n"+"\n".join(
        method(s,ver)+"("+", ".join(k+"?" for k in sorted(fields(s,ver).values()))+")"
        for s in sorted(ALT))

def select(rows,chosen):
    idx={x["key"]:x for x in rows}
    q=[idx[k] for k in chosen]
    assert len(q)==819 and all(x["swap"] for x in q)
    pools={s:[x for x in q if x["service"]==s] for s in ("taxi","train")}
    head={"train":160,"taxi":40}
    panels={"A":[x for s,v in pools.items() for x in v[:head[s]]],"B":[x for s,v in pools.items() for x in v[head[s]:]]}
    seen={x["dialogue"] for x in q};assert len(seen)==819
    order=sorted(ALT,key=lambda s:(len({x["dialogue"] for x in rows if x["service"]==s}-seen),s))
    natural=[]
    for service in order:
        count=0
        for x in sorted((x for x in rows if x["service"]==service),key=lambda t:hx(["981natural",t["key"]])):
            if x["dialogue"] in seen:continue
            seen.add(x["dialogue"]);natural.append(x);count+=1
            if count==100:break
        assert count==100
    panels["Natural"]=natural
    assert len(seen)==1319
    return {k:sorted(v,key=lambda t:hx(["981order",t["key"]])) for k,v in panels.items()}

def world(x,w):
    prior=x["before"].copy();target=x["answers"].copy()
    if w:
        assert x["swap"] and w==1
        i,j=PAIR
        for vals in (prior,target):vals[i],vals[j]=vals[j],vals[i]
    return prior,target

def serial(x,w,o,natural):
    before,answer=world(x,w)
    if natural:
        assert w==o==0
        return {k:before[k] for k in sorted(before)}
    keys=list(PAIR)[::(-1 if o else 1)]+sorted(set(before)-set(PAIR))
    return {k:before[k] for k in keys}

def form(s,row,v):
    out={fields(s,v)[k]:u for k,u in row.items()}
    return method(s,v)+" "+json.dumps(out,ensure_ascii=False,separators=(",",":"))

def prompt(x,k,v,w,o,natural):
    body=[HEAD,menu(k)]
    if v!="F":
        prev=k if v=="C" else 1-k
        body.append("Previous state:\n"+form(x["service"],serial(x,w,o,natural),prev))
    system,user=x["after"]
    body.append("Dialogue:\nSystem: "+system+"\nUser: "+user)
    return "\n\n".join(body)

def layout(panel,rows):
    natural=panel=="Natural"
    specs=[(w,o) for w in range(2) for o in range(2)] if not natural else [(0,0)]
    ps=[];groups=[];hashes={}
    for x in rows:
        cells=[]
        for k in range(2):
            m={}
            for v in VIEWS:
                ids=[]
                for w,o in specs:
                    text=prompt(x,k,v,w,o,natural)
                    key=hx(text)
                    if key not in hashes:
                        hashes[key]=len(ps);ps.append(text)
                    j=hashes[key];assert ps[j]==text
                    ids.append(j)
                assert len(set(ids))==(1 if v=="F" else len(specs))
                m[v]=ids
            cells.append(m)
        groups.append(cells)
    return ps,groups

def translate(s,menu,name,args):
    if args is None or name not in [method(s,0),method(s,1)]:return None
    rev={value:k for k in ALT[s] for value in [k,ALT[s][k]]}
    out={}
    for key,v in args.items():
        if key not in rev or rev[key] in out:return None
        out[rev[key]]=v
    return out

def grade(x,k,w,proposed,natural):
    n,args=proposed;s=x["service"]
    prior,want=world(x,w)
    fmap=fields(s,k);legal=set(fmap.values())
    methodok=n==method(s,k) and args is not None
    valid=bool(methodok and set(args)<=legal and all(isinstance(u,str) for u in args.values()))
    def check(u,goal):
        return bool(u is not None and set(u)==set(goal) and all(q in want[t] for t,q in u.items()))
    ok=bool(methodok and set(args)=={fmap[t] for t in want} and all(args[fmap[t]] in options for t,options in want.items()))
    repaired=translate(s,k,n,args)
    full=check(repaired,want)
    assert not ok or (valid and full)
    def meets(which):
        return bool(methodok and all(args.get(fmap[t]) in want[t] for t in which))
    edits=meets(x["changed"])
    carry=meets(x["hidden"])
    prev=n==method(s,1-k) and args is not None
    stale=bool(args is not None and set(fields(s,1-k).values())&set(args))
    out=dict(exact=ok,valid=valid,reconciled=full,carry=carry,edit=edits,method=methodok,old=prev,foreign=stale,
             bindings=full and not ok,parsed=args is not None,keys=methodok and set(args)=={fmap[t] for t in want})
    if not natural:
        i,j=PAIR
        out["roles"]=meets(PAIR)
        out["fixed_roles"]=bool(repaired is not None and all(repaired.get(t) in want[t] for t in PAIR))
        out["switched"]=bool(methodok and args.get(fmap[i]) in want[j] and args.get(fmap[j]) in want[i])
        out["present"]=bool(args is not None and all(any(val in want[t] for val in args.values()) for t in PAIR))
        assert int(ok)<=int(out["roles"])<=int(out["present"])
        assert int(full)<=int(out["fixed_roles"])
        assert not(out["roles"] and out["switched"])
    assert not ok or (edits and carry)
    return {k:int(u) for k,u in out.items()}

def parse_text(text):return parse(dict(text=text,stopped=True,special=False))

def test(x,natural):
    s=x["service"]
    worlds=[0] if natural else [0,1]
    for k in (0,1):
        for w in worlds:
            before,after=world(x,w)
            answer={t:values[0] for t,values in after.items()}
            y=parse_text(form(s,answer,k))
            assert grade(x,k,w,y,natural)["exact"]
            if not natural:
                assert not grade(x,k,1-w,y,natural)["exact"]
                assert not grade(x,k,1-w,y,natural)["roles"]
                assert grade(x,k,1-w,y,natural)["switched"]
                # Across swapped worlds, paired serializations give the identical value sequence.
                for o in [0,1]:
                    old=serial(x,w,o,natural);other=serial(x,1-w,1-o,natural)
                    assert list(old.values())==list(other.values()) and set(old)==set(other)
                    assert old!=other
            oldname=parse_text(form(s,answer,1-k))
            diag=grade(x,k,w,oldname,natural)
            assert not diag["exact"] and diag["reconciled"]
            assert not grade(x,k,w,parse_text(form(s,before,k)),natural)["exact"]

def pre():
    src=inputs();rows,chosen=a.checked();panels=select(rows,chosen)
    schema={q["service_name"]:{k.split("-",1)[1] for t in q["intents"] for k in list(t["optional_slots"])+list(t["required_slots"])}
            for q in read(BASE/"schema.json")}
    for s,items in ALT.items():
        assert schema[s]==set(items)
        assert not set(items)&set(items.values()) and len(set(items.values()))==len(items)
    assert [len(panels[k]) for k in ("A","B","Natural")]==[200,619,500]
    details={}
    for panel,items in panels.items():
        ps,ix=layout(panel,items)
        for x in items:test(x,panel=="Natural")
        details[panel]=dict(n=len(items),prompts=len(ps),services=dict(Counter(x["service"] for x in items)),
              hash=hx([items,ps,ix]),order=[x["key"] for x in items])
        print(panel,len(items),len(ps),details[panel]["services"],flush=True)
    assert src==inputs()
    st.export(MANIFEST,dict(job=os.environ["SLURM_JOB_ID"],pins=src,panels=details))

def checked(panel):
    manifest=read(MANIFEST)
    assert manifest["pins"]==inputs()
    rows,chosen=a.checked()
    items=select(rows,chosen)[panel]
    ps,ix=layout(panel,items)
    assert manifest["panels"][panel]["hash"]==hx([items,ps,ix])
    return items,ps,ix

if __name__=="__main__":pre()
