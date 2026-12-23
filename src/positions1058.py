"""Two route conventions with identical legal languages. Validate linkage to train searches."""
import itertools,os,sqlite3
from pathlib import Path
from collections import Counter
import menu990 as d
import query1007 as q
from menu990 import st,hx,read,r,ROOT,dump
from grade712 import parse
DOC=ROOT/"notes/1058_pre.md"
OUT=st.RESULTS/"1058"/"census.json"
SERVICES=("taxi","train")
ENDS=r.PAIR
VERSIONS=("departure, destination","destination, departure")
NAME={s:r.method(s,0) for s in SERVICES}
OTHER={s:sorted(set(r.fields(s,0))-set(ENDS)) for s in SERVICES}
HEAD=("Update the travel search after the last user message. Return the entire new state as one call. "
      "Keep prior constraints unless the dialogue changes them. Use the current route order for the new call. "
      "Output only a method name, a space and a JSON object. The required route field is an array of exactly "
      "two strings. Use an empty string for a missing endpoint. Other fields are optional strings.")
def pins():
    h=[Path(__file__),DOC,Path(d.__file__),d.DOC,d.MANIFEST,q.MANIFEST,ROOT/"src/inspect708.py"]
    return {**d.pins(),**q.sources(),**{str(u.relative_to(ROOT)):st.sha(u) for u in h}}
def groups():
    tr,panels=d.checked()
    result={}
    for key in ("teach","practice","A","Natural"):
        pool=(tr if key in tr else panels)[key]
        result[key]=[x for x in pool if x["service"] in SERVICES]
    assert [len(g) for g in result.values()]==[112,232,200,200]
    assert len({x["dialogue"] for g in result.values() for x in g})==744
    assert all(not x["swap"] for key in ("teach","practice") for x in result[key])
    return result
def slots(version):
    assert version in (0,1)
    return ENDS[::-1] if version else ENDS
def menu(cur):
    return "Current route order: ["+VERSIONS[cur]+"]\n"+"\n".join(
        NAME[s]+"("+", ".join(["route"]+[u+"?" for u in OTHER[s]])+")" for s in SERVICES)
def form(service,args,order):
    assert set(args)<=set(r.fields(service,0))
    rest={k:v for k,v in args.items() if k not in ENDS}
    assert all(type(u)==str and u for u in args.values())
    return NAME[service]+" "+dump(dict(**rest,route=[args.get(k,"") for k in slots(order)]))
def decode(pair,order):
    method,args=pair
    s=next((x for x in SERVICES if NAME[x]==method),None)
    if not s or args is None or not isinstance(args,dict):return None
    route=args.get("route")
    if not (type(route)==list and len(route)==2 and all(type(u)==str for u in route)):return None
    rest={k:v for k,v in args.items() if k!="route"}
    if not set(rest)<=set(OTHER[s]) or not all(type(v)==str for v in rest.values()):return None
    rest.update({k:v for k,v in zip(slots(order),route,strict=True) if v!=""})
    return s,rest
def prompt(x,cur,prev,world=0):
    before,_=r.world(x,world)
    raw="Previous route order: ["+VERSIONS[prev]+"]\nPrevious state:\n"+form(x["service"],before,prev)
    return "\n\n".join((HEAD,menu(cur),raw,"Dialogue:\nSystem: "+x["after"][0]+"\nUser: "+x["after"][1]))
def target(x,w=0):
    prior,want=r.world(x,w)
    return {k:prior[k] if k in prior and prior[k] in t else t[0] for k,t in want.items()}
def correct(args,keys,want):
    return all((args.get(k) in want[k] if k in want else k not in args) for k in keys)
def grade(x,w,cur,prop):
    before,want=r.world(x,w)
    parsed=decode(prop,cur);valid=parsed is not None
    reverse=decode(prop,1-cur);assert (reverse is not None)==valid
    method=valid and parsed[0]==x["service"]
    args=parsed[1] if method else {}
    alt=reverse[1] if method else {}
    roles=method and correct(args,ENDS,want)
    flipped=method and correct(alt,ENDS,want) and not roles
    extra=method and correct(args,OTHER[x["service"]],want)
    exact=roles and extra
    checked=bool(method and set(args)==set(want) and all(q0 in want[k] for k,q0 in args.items()))
    assert exact==checked
    naive=method and all(args.get(k)==before.get(k) for k in ENDS)
    return {k:int(v) for k,v in dict(valid=valid,method=method,roles=roles,reversed=flipped,other=extra,exact=exact,
          invert=flipped and extra,valid_wrong=valid and not exact,kept=naive,
          edit=method and correct(args,x["changed"],want),carry=method and correct(args,x["hidden"],want)).items()}
def lookup(executor,x,w,cur,proposal,sets):
    assert x["service"]=="train" and all(sets)
    parsed=decode(proposal,cur)
    ok=bool(parsed and parsed[0]=="train")
    result=executor.query("train",parsed[1]) if ok else 0
    match=bool(result and result in sets[w])
    wrong=bool(result and not match)
    opposite=bool(wrong and len(sets)>1 and result in sets[1-w])
    want=r.world(x,w)[1]
    booking=match and correct(parsed[1],q.BOOK["train"],want)
    return {k:int(v) for k,v in dict(result=match,wrong=wrong,opposite=opposite,empty=ok and not result,
                       rejected=not ok,full=booking).items()}
def structure(x,panel,sets,engine):
    s=x["service"];both=panel=="A"
    old=x["before"];now=target(x)
    result=dict(n=1,prior_any=int(bool(set(old)&set(ENDS))),current_any=int(bool(set(now)&set(ENDS))),
          prior_two=int(set(ENDS)<=set(old)),current_two=int(set(ENDS)<=set(now)),
          old_diff=int(old.get(ENDS[0])!=old.get(ENDS[1])),new_diff=int(now.get(ENDS[0])!=now.get(ENDS[1])),
          hidden_one=int(len(set(ENDS)&set(x["hidden"]))==1),hidden_two=int(len(set(ENDS)&set(x["hidden"]))==2),
          edited=int(bool(set(x["changed"])&set(ENDS))),linked=int(bool(sets) and all(sets)))
    prompts=[];answers=[]
    for world in ([0,1] if both else [0]):
        before,want=r.world(x,world)
        for order in range(2):
            text=form(s,target(x,world),order)
            true=r.parse_text(text)
            assert decode(true,order)==(s,target(x,world))
            assert decode(r.parse_text(form(s,before,order)),order)==(s,before)
            bits=grade(x,world,order,true)
            assert bits["exact"] and bits["method"] and bits["carry"] and bits["edit"]
            opposite=grade(x,world,1-order,true)
            assert opposite["valid"]
            if both:
                assert opposite["reversed"] and opposite["invert"]
                assert grade(x,1-world,1-order,true)["exact"]
            if result["linked"]:
                key=lookup(engine,x,world,order,true,sets)
                if key["result"]:assert key["full"]
                if both and key["result"] and lookup(engine,x,world,1-order,true,sets)["opposite"]:
                    result["gold_usable_both"]=result.get("gold_usable_both",0)+1
            answers.append(text)
            for prev in range(2):
                text0=prompt(x,order,prev,world)
                if both:
                    other=prompt(x,order,1-prev,1-world)
                    mask=lambda z:[t for t in z.splitlines() if not t.startswith("Previous route order: ")]
                    assert mask(text0)==mask(other) and text0!=other
                prompts.append(text0)
    assert len(set(prompts))==len(prompts)
    if both:assert result["hidden_two"] and len(set(answers))==2
    result["gold_usable_both"]=int(result.get("gold_usable_both",0)==4)
    return result,hx([x["key"],prompts,answers])
def validate(group):
    engine=q.Catalog()
    selection={}
    for k in ("A","Natural"):
        rows,_,_=r.checked(k)
        chosen,_=q.checked(engine,rows,k)
        assert [x["key"] for x in rows if x["service"] in SERVICES]==[x["key"] for x in group[k]]
        selection[k]={x["key"]:sets for _,x,sets in chosen if x["service"]=="train"}
    out={}
    for k,rows in group.items():
        labels={s:Counter() for s in SERVICES}
        hashes=[]
        for x in rows:
            sets=selection.get(k,{}).get(x["key"])
            assert bool(sets)==(k in ("A","Natural") and x["service"]=="train")
            stats,digest=structure(x,k,sets,engine)
            labels[x["service"]].update(stats);hashes.append(digest)
        out[k]=dict(services={s:dict(t) for s,t in labels.items()},hash=hx(hashes),records=hx(rows))
    assert out["A"]["services"]["train"]["linked"]==154
    for s in SERVICES:
        for t in [None,0,[],[""],[None,None],["a","b","c"],{"a":"b"}]:
            assert decode((NAME[s],{"route":t}),0) is None
        assert decode((NAME[s],{"route":["a","b"],"origin":"a"}),1) is None
    return out
def checked():
    z=read(OUT)
    assert z["pins"]==pins()
    group=groups()
    for k,v in group.items():assert z["panels"][k]["records"]==hx(v)
    return group
def main():
    src=pins();rows=groups();panels=validate(rows)
    for k,record in panels.items():print(k,record["services"],flush=True)
    assert pins()==src
    st.export(OUT,dict(job=os.environ["SLURM_JOB_ID"],pins=src,panels=panels))
if __name__=="__main__":main()
