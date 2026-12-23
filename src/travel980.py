"""Study 980 discovery panel. No model or label generation in selection.
Each row is a synthetic state edit prompted by one real user turn.
"""
import os,sys,itertools,json,re,unicodedata
from collections import defaultdict,Counter
from pathlib import Path
import cxstats as st
import fetch980 as src
from fetch980 import BASE,ROOT,DOC,SHARDS
from cx937 import hx,read
OUT=st.RESULTS/"980"
MANIFEST=OUT/"panel.json"
PAIR=("departure","destination")
def pins():
    src.files()
    return {str(p.relative_to(ROOT)):st.sha(p) for p in (Path(__file__),DOC,BASE/"pinned.json",
            Path(src.__file__),ROOT/"src"/"cx937.py",Path(st.__file__))}

def norm(x):
    return "".join(c for c in unicodedata.normalize("NFKD",x).casefold() if c.isalnum())

def frames(t):
    return {f["service"]:f["state"] for f in t["frames"] if f["state"]["active_intent"]!="NONE"}
def state(s,z):
    raw=z["slot_values"]
    assert all(k.startswith(s+"-") for k in raw)
    assert all(isinstance(u,list) and all(isinstance(w,str) for w in u) for u in raw.values())
    return {k[len(s)+1:]:list(dict.fromkeys(u)) for k,u in raw.items()}

def labels(sets):
    return {k:{norm(x) for x in v} for k,v in sets.items()}

def keep(s,x,y,ctx,allowed):
    start=state(s,x);end=state(s,y)
    if not start or not end:return None,"empty"
    if not all(norm(v) for t in (start,end) for values in t.values() for v in values) or not all(
        values for t in (start,end) for values in t.values()):return None,"empty_value"
    if not set(start)|set(end)<=allowed[s]:return None,"unlisted"
    old=labels(start);new=labels(end)
    common=sorted(k for k in old if k in new and old[k]&new[k])
    edits=sorted(k for k in new if k not in common)
    if not edits:return None,"no_edit"
    # When several validated forms are available, prefer a common form for carried roles.
    before={k:v[0] for k,v in start.items()}
    for k in common:
        exact=[u for u in start[k] if u in end[k]]
        if exact:before[k]=exact[0]
    hidden=[]
    for k in common:
        possible=old[k]|new[k]
        if not (set(start[k])&set(end[k])):continue
        if any(v in ctx for v in possible):continue
        if possible&{"notmentioned","none","dontcare","any","unknown"}:continue
        if any(v in possible for z in (old,new) for j,vs in z.items() if j!=k for v in vs):continue
        hidden.append(k)
    if not hidden:return None,"no_hidden"
    swap=s in ("taxi","train","bus") and set(PAIR)<=set(hidden)
    if swap:
        assert not (old[PAIR[0]]|new[PAIR[0]])&(old[PAIR[1]]|new[PAIR[1]])
        assert before[PAIR[0]]!=before[PAIR[1]]
    return dict(before=before,answers=end,changed=edits,hidden=hidden,removed=sorted(set(start)-set(end)),
            swap=int(swap),prev_intent=x["active_intent"],intent=y["active_intent"]),"ok"

def panel():
    schema=read(BASE/"schema.json")
    allowed={q["service_name"]:{k.split("-",1)[1] for t in q["intents"] for k in list(t["optional_slots"])+list(t["required_slots"])} for q in schema}
    cases=[];stats=Counter();coverage=Counter();seen=set()
    for name in SHARDS:
        for x in read(BASE/name):
            assert x["dialogue_id"] not in seen;seen.add(x["dialogue_id"])
            group=hx(["980",x["dialogue_id"]])
            turns=x["turns"];stats["dialogs"]+=1
            for j,z in enumerate(turns):
                if z["speaker"]!="USER" or j<2:continue
                stats["follow"]+=1
                if turns[j-2]["speaker"]!="USER" or turns[j-1]["speaker"]!="SYSTEM":
                    stats["layout"]+=1;continue
                last=frames(turns[j-2]);current=frames(z)
                if len(current)!=1:
                    stats["no_unique_current"]+=1;continue
                s=next(iter(current))
                if s not in last:
                    stats["changed_domain"]+=1;continue
                msg=[turns[j-1]["utterance"],z["utterance"]]
                ctx=norm(" ".join(msg))
                kept,reason=keep(s,last[s],current[s],ctx,allowed)
                stats[reason]+=1
                if kept:
                    key=hx(["980turn",group,j,s])
                    cases.append(dict(**kept,service=s,turn=j,dialogue=group,after=msg,key=key))
                    coverage[s]+=1
    assert stats["follow"]==sum(v for k,v in stats.items() if k not in ("dialogs","follow"))
    assert len({x["key"] for x in cases})==stats["ok"]
    return sorted(cases,key=lambda x:x["key"]),dict(stats),dict(coverage),allowed

def subset(cases):
    groups=set();selected=[]
    for x in sorted(cases,key=lambda t:hx(["980select",t["key"]])):
        if x["swap"] and x["dialogue"] not in groups:
            groups.add(x["dialogue"]);selected.append(x["key"])
    return selected

def main():
    files=pins()
    rows,a,b,allowed=panel()
    chosen=subset(rows)
    dual=[x for x in rows if x["swap"]]
    stats=dict(flow=a,services=b,dialogues=len({x["dialogue"] for x in rows}),eligible=len(dual),
        chosen=len(chosen),swap_services=dict(Counter(x["service"] for x in dual)),
        swaps_by_intent=dict(Counter(x["intent"] for x in dual)),
        edits=dict(Counter(k for x in dual for k in x["changed"])),
        equivalent= sum(int(any(len(v)>1 for v in x["answers"].values())) for x in dual))
    print(stats,flush=True)
    print("allowed",{k:sorted(v) for k,v in allowed.items()},flush=True)
    st.export(MANIFEST,dict(job=os.environ["SLURM_JOB_ID"],pins=files,stats=stats,records=rows,swap=chosen))

def checked():
    d=read(MANIFEST)
    assert pins()==d["pins"]
    return d["records"],d["swap"]

if __name__=="__main__":main()
