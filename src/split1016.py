"""Dialogue-disjoint old decision data, natural follow-up tests, no changes in shared role values during learning."""
import os,sys,sqlite3,json,re,itertools
from collections import Counter,defaultdict,deque
from pathlib import Path
import natural1015 as d
from natural1015 import ROOT,hx,st,read,t,norm
from grade712 import dump
DOC=ROOT/"notes/1016_pre.md";MAN=st.RESULTS/"1016"/"split.json"
HEAD=("Return the next movie ticketing API call after the last user turn. Use the latest request and keep "
      "still relevant information from the previous call. A new request can change earlier details. Use only "
      "the available methods and fields. Output ONE method name followed by a space and a JSON object with "
      "string values. Omit unspecified fields. No explanations or markdown.")
TEST=("Overwrite","Weak","Stable","General")
def pins():
    return {**d.pins(),**{str(p.relative_to(ROOT)):st.sha(p) for p in
        [DOC,Path(__file__),d.CENSUS,ROOT/"src/grade712.py",ROOT/"src/inspect708.py"]}}
def menu():
    api=t.ontology()
    def entry(k):
        z=api[k]["args"];keys=sorted(z.get("all_of",[]))+[u+"?" for u in sorted(z.get("any_of",[]))]
        return k+"("+", ".join(keys)+")"
    return "Available methods (? marks optional fields):\n"+"\n".join(entry(k) for k in sorted(api))
def serial(m,z):return m+" "+dump(z)
def target(x):return serial(x["action"],x["args"])
def chat(x):
    speaker={"A":"Assistant","U":"User"}
    return "\n".join(speaker[t]+": "+line for t,line in x["after"])
def prompt(x,prev=True,header=HEAD):
    lines=[header,menu_text]
    if prev is True:prev=serial(x["prior"],x["before"])
    if prev:lines.append("Previous call:\n"+prev)
    lines.append("Dialogue:\n"+chat(x))
    return "\n\n".join(lines)
menu_text=menu()

def no_change(x):
    return all(x["before"][k]==x["args"][k] for k in set(x["before"])&set(x["args"]))
def fingerprint(x):
    # Compare only the specific call and text. The header and schema are invariant.
    return hx([x["prior"],{k:norm(v) for k,v in sorted(x["before"].items())},
                [(who,norm(text)) for who,text in x["after"]]])
def suitable(x):
    return bool(x["study"]["valid"] and all(k.strip() and v.strip() for z in (x["before"],x["args"]) for k,v in z.items())
            and x["action"].strip() and x["prior"].strip() and len(prompt(x))<=2400)
def rotate(rows,role):
    bins=defaultdict(deque)
    for x in rows:bins[role(x)].append(x)
    while bins:
        for k in sorted(bins):
            yield bins[k].popleft()
            if not bins[k]:del bins[k]

def select(xs):
    pool=[x for x in xs if suitable(x)]
    clash=defaultdict(set)
    for x in pool:clash[fingerprint(x)].add(target(x))
    candidates=[x for x in pool if len(clash[fingerprint(x)])==1]
    counts=Counter();used=set();past=set();keys=set()
    training={"Teach","Practice"}
    def take(kind,limit,pred,role=None,priority=None):
        rows=sorted((x for x in candidates if pred(x)),key=lambda x:(
          priority(x) if priority else 0,hx(["1016",kind,x["key"]])))
        counts[kind+"_start"]=len(rows)
        out=[]
        for x in (rotate(rows,role) if role else rows):
            fp=fingerprint(x)
            if x["dialogue"] in used or fp in past:continue
            assert x["key"] not in keys
            out.append(x);used.add(x["dialogue"]);past.add(fp);keys.add(x["key"])
            if kind in training:assert not x["changed"] and no_change(x)
            if len(out)==limit:break
        return sorted(out,key=lambda y:hx(["1016order",kind,y["key"]]))
    groups={}
    groups["Overwrite"]=take("Overwrite",None,lambda x:"swap" in x["groups"])
    groups["Weak"]=take("Weak",400,lambda x:"weak" in x["groups"])
    groups["Stable"]=take("Stable",400,lambda x:"control" in x["groups"],priority=lambda x:bool(x["study"]["checks"]))
    groups["General"]=take("General",500,lambda x:True)
    def field(x):return min(x["study"]["checks"],key=lambda k:hx(["1016field",x["key"],k]))
    groups["Practice"]=take("Practice",1024,lambda x:x["study"]["checks"] and no_change(x),field)
    groups["Teach"]=take("Teach",512,no_change,lambda x:x["action"])
    assert len(used)==len(keys)==len(past)==sum(map(len,groups.values()))
    known={target(x) for k in training for x in groups[k]}
    old={serial(x["prior"],x["before"]) for k in training for x in groups[k]}
    pairs={(serial(x["prior"],x["before"]),target(x)) for k in training for x in groups[k]}
    prior_msg={norm(chat(x)) for k in training for x in groups[k]}
    for k,z in groups.items():
        for x in z:
            previous=serial(x["prior"],x["before"])
            x["novel"]=int(target(x) not in known)
            x["new_both"]=int(target(x) not in known|old)
            x["known_pair"]=int((previous,target(x)) in pairs)
            x["new_text"]=int(norm(chat(x)) not in prior_msg)
            if k=="Practice":x["role"]=field(x)
    return groups,dict(pool=len(pool),candidates=len(candidates),counts=dict(counts))
def levels(x):
    c=Counter()
    for k in ("novel","new_both","known_pair","new_text"):c[k]=sum(y[k] for y in x)
    for k in ("silent","spoken","overwrite","repeat","checks"):c[k]=sum(bool(y["study"][k]) for y in x)
    c["same"]=sum(y["prior"]==y["action"] for y in x)
    c["changed"]=sum(bool(y["changed"]) for y in x)
    return dict(n=len(x),counts=dict(c),actions=dict(Counter(y["action"] for y in x)),
           fields=dict(Counter(y["role"] for y in x if "role" in y)),max_chars=max(len(prompt(y)) for y in x),
           roles=dict(Counter(k for y in x for k in y["study"]["overwrite"])))
def checked():
    m=read(MAN);assert m["pins"]==pins()
    z=m["rows"]
    assert hx(z)==m["hash"]
    assert {k:levels(v) for k,v in z.items()}==m["support"]
    return z
def main():
    src=pins();rows=d.checked();groups,tally=select(rows)
    table={k:levels(v) for k,v in groups.items()}
    for k,v in table.items():print(k,v["n"],v["counts"],v["fields"],flush=True)
    st.export(MAN,dict(job=os.environ["SLURM_JOB_ID"],pins=src,rows=groups,tally=tally,hash=hx(groups),support=table))
    assert len(checked())==6
if __name__=="__main__":main()
