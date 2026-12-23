"""One historical decision per conversation and a purely mechanical name augmentation."""
import os,sys,json
from collections import Counter
from pathlib import Path
import split989 as pool
from split989 import ROOT,st,read,r,hx,SERVICES
from grade712 import dump
OUT=st.RESULTS/"990"
MANIFEST=OUT/"panels.json"
DOC=ROOT/"notes/990_pre.md"
QUOTA=dict(taxi=(16,40),attraction=(64,128),train=(96,192),restaurant=(96,192),hotel=(96,192))
def pins():
    return {**pool.pins(),**{str(p.relative_to(ROOT)):st.sha(p) for p in [pool.MANIFEST,DOC,Path(__file__)]}}

def select(rows,panels):
    order=sorted(QUOTA,key=lambda s:(len({x["dialogue"] for x in rows if x["service"]==s}),s))
    used=set()
    groups={k:[] for k in ("teach","practice","archive")}
    for s in order:
        cohort=[]
        for x in sorted((x for x in rows if x["service"]==s),key=lambda x:hx(["990pick",s,x["key"]])):
            if x["dialogue"] in used:continue
            used.add(x["dialogue"]);cohort.append(x)
            if len(cohort)==sum(QUOTA[s]):break
        i,j=QUOTA[s]
        if len(cohort)<i+j:
            i=len(cohort)//3;j=2*i
            for x in cohort[i+j:]:used.remove(x["dialogue"])
        assert i>=8
        groups["teach"].extend(cohort[:i]);groups["practice"].extend(cohort[i:i+j])
        groups["archive"].extend(sorted(cohort[:i],key=lambda x:hx(["990archive",x["key"]]))[:8])
    chosen=groups["teach"]+groups["practice"]
    assert len(used)==len(chosen)
    evaluation=sum(panels.values(),[])
    assert not used & {x["dialogue"] for x in evaluation}
    assert len({pool.signature(x)[0] for x in chosen})==len(chosen)
    assert not {pool.signature(x)[0] for x in chosen}&{pool.signature(x)[0] for x in evaluation}
    assert not any(x["swap"] for x in chosen)
    assert len(groups["archive"])==40
    for k,v in groups.items():v.sort(key=lambda x:hx(["990order",k,x["key"]]))
    return groups
def fields(service,v):
    base=r.fields(service,0)
    if v=="H":return base
    assert v=="A"
    return {k:"input_"+k for k in base}
def method(service,v):
    assert v in ("H","A")
    return r.method(service,0) if v=="H" else service.capitalize()+".RecordState"
def menu(v,domains=SERVICES):
    spec="Available methods (? marks optional fields):\n"+"\n".join(
        method(s,v)+"("+", ".join(k+"?" for k in sorted(fields(s,v).values()))+")" for s in sorted(domains))
    if set(domains)==set(SERVICES) and v=="H":assert spec==r.menu(0)
    return spec
def form(s,args,v):
    key=fields(s,v)
    return method(s,v)+" "+dump({key[k]:val for k,val in args.items()})
def prompt(x,m="H",d="H",domains=SERVICES):
    s=x["service"]
    assert s in domains
    text=[r.HEAD,menu(m,domains)]
    if d is not None:text.append("Previous state:\n"+form(s,x["before"],d))
    text.append("Dialogue:\nSystem: "+x["after"][0]+"\nUser: "+x["after"][1])
    value="\n\n".join(text)
    if m==d=="H" and set(domains)==set(SERVICES):assert value==r.prompt(x,0,"C",0,0,True)
    return value
def teacher(x):
    return {k:x["before"][k] if x["before"].get(k) in v else v[0] for k,v in x["answers"].items()}
def grade(x,proposal):return r.grade(x,0,0,proposal,True)
def report(groups):
    return {k:dict(n=len(g),items=[x["key"] for x in g],hash=hx(g),per_service=dict(Counter(x["service"] for x in g)),
              changed=sum(len(x["changed"]) for x in g),hidden=sum(len(x["hidden"]) for x in g)) for k,g in groups.items()}

def main():
    src=pins();rows,panels=pool.checked()
    groups=select(rows,panels)
    for x in groups["teach"]+groups["practice"]:
        s=x["service"];args=teacher(x)
        assert grade(x,r.parse_text(form(s,args,"H")))["exact"]
        assert not grade(x,r.parse_text(form(s,x["before"],"H")))["exact"]
        assert not grade(x,r.parse_text(form(s,args,"A")))["exact"]
        assert len({prompt(x,m,d) for m in ("H","A") for d in ("H","A")})==4
    for s in SERVICES:
        assert method(s,"A")!=r.method(s,1)
        assert not set(fields(s,"A").values())&set(r.fields(s,1).values())
    details=report(groups)
    for k,v in details.items():print(k,v["n"],v["per_service"],flush=True)
    assert src==pins()
    st.export(MANIFEST,dict(job=os.environ["SLURM_JOB_ID"],pins=src,details=details,menus={k:hx(menu(k)) for k in "HA"}))
def checked():
    m=read(MANIFEST)
    assert m["pins"]==pins()
    rows,panels=pool.checked()
    groups=select(rows,panels)
    assert m["details"]==report(groups) and m["menus"]=={k:hx(menu(k)) for k in "HA"}
    return groups,panels
if __name__=="__main__":main()
