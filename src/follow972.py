"""972 natural edited follow-ups. One controlled pair per selected dialogue.
Derived dialogue data stay local under the terms in 942_pre.md.
"""
import sqlite3
import json,sys,re,os,unicodedata
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import cxstats as st
import cross959 as cross
from cross959 import p,v,c,hx,dump,ROOT,CAP
from cx937 import read,sha
OUT=st.RESULTS/"972"
DOC=ROOT/"notes/972_pre.md"
MANIFEST=OUT/"data.json"
VIEWS=("F","E0","E1","X","C","L")
GUIDE=(p.HEAD+"\nThe dialogue continues from an earlier service call. The software version may have changed. "
       "Use the names from the available methods now. Preserve relevant details from the earlier call unless updated in the dialogue.")

def canonical(t):
    return "".join(c for c in unicodedata.normalize("NFKC",str(t)).casefold() if c.isalnum())

def kind(t):
    t=t.strip().lower()
    if t in ("true","false"):return "bool"
    if re.fullmatch("[+-]?[0-9]+",t):return "int"
    if re.fullmatch("[+-]?[0-9]+[.][0-9]+",t):return "float"
    return "text"

def swap(x,k,w):
    args=dict(x["args"]);assert args[k]!=w
    args[k]=w
    return dict(x,args=args,call=x["action"]+" "+dump(args))

def source(b):
    vmap=v.versions(b)
    values=defaultdict(set)
    for x in b["teach"]:
        for k,val in x["args"].items():values[x["service"],k].add(val)
    prior={};events=[];possible=defaultdict(list);reasons=Counter()
    for x in b["dev_eval"]:
        session=x["dialogue"]
        previous=prior.get(session);prior[session]=x
        if not previous:continue
        a=previous;prefix=len(a["history"])
        assert x["history"][:prefix]==a["history"] and a["service"]==x["service"]
        after=x["history"][prefix:]
        assert after and after[-1][0]=="USER" and x["key"]!=a["key"]
        text=canonical(" ".join(t for k,t in after))
        changes={k for k,val in x["args"].items() if a["args"].get(k)!=val}
        if not changes:
            reasons["no_edit"]+=1;continue
        ver=vmap[session]
        menu=b["books"][ver]
        cols=menu[x["action"]]["fields"];oldcols=menu[a["action"]]["fields"]
        eligible=[];candidates=[]
        sx=[canonical(y) for y in x["args"].values()]
        sa=[canonical(y) for y in a["args"].values()]
        for k,val in sorted(x["args"].items()):
            sn=canonical(val)
            if (not sn or a["args"].get(k)!=val or sx.count(sn)!=1 or sa.count(sn)!=1 or sn in text or
                cols[k]==k or oldcols[k]==k):continue
            assert oldcols[k]==cols[k]
            eligible.append(k)
            if "date" in k or "time" in k:continue
            for y in sorted(values[x["service"],k]):
                sy=canonical(y)
                if not sy or kind(y)!=kind(val) or sy in sx or sy in sa or sy in text:continue
                if y.lower() in ("dontcare","none","any","not mentioned","unknown"):continue
                candidates.append((k,y))
        if not eligible:
            reasons["no_unspoken_value"]+=1;continue
        idx=len(events)
        events.append(dict(dialogue=session,service=x["service"],before=a["key"],now=x["key"],
            same=a["action"]==x["action"],ver=ver,carry=eligible,edited=sorted(changes)))
        if candidates:
            for k,y in candidates:possible[session].append((idx,k,y))
    selected=[]
    for session,opts in sorted(possible.items()):
        # Pick a record and role independently of how many possible replacement strings it admits.
        i,k=min(set((i,k) for i,k,y in opts),key=lambda t:hx(["972role",session,*t]))
        new=min((y for j,a,y in opts if i==j and a==k),key=lambda y:hx(["972value",session,k,y]))
        selected.append(dict(index=i,field=k,alt=new))
    assert len(selected)==len({events[q["index"]]["dialogue"] for q in selected})
    assert sum(reasons.values())+len(events)==410
    return dict(events=events,selected=selected,reasons=dict(reasons))

def content(b,s):
    xs={x["key"]:x for x in b["dev_eval"]};records=[]
    for event in s["events"]:
        a=xs[event["before"]];x=xs[event["now"]]
        after=x["history"][len(a["history"]):]
        records.append((a,x,after,event))
    n=len(records)
    for q in s["selected"]:
        a,x,after,e=records[q["index"]]
        k=q["field"];y=q["alt"]
        alt=swap(x,k,y);prev=swap(a,k,y)
        assert alt["args"][k]==prev["args"][k] and a["args"][k]==x["args"][k]
        assert all(prev["args"].get(j)==a["args"].get(j) for j in a["args"] if j!=k)
        records.append((prev,alt,after,e))
    assert len(records)==n+len(s["selected"])
    return records

def display(b,record,view,menus):
    a,x,after,e=record
    current=e["ver"]
    alt="2" if current=="3" else "3"
    invite="0" if view=="L" else current
    previous={"F":None,"E0":"0","E1":"1","X":alt,"C":current,"L":"0"}[view]
    parts=[GUIDE,menus[invite]]
    if previous is not None:parts.append("Earlier successful call:\n"+v.shift(a,b["books"][previous])["call"])
    parts.append("Dialogue:\n"+p.history(dict(history=after)))
    return "\n\n".join(parts)

def design(b,s):
    menus={k:p.declarations(b,4,book) for k,book in b["books"].items()}
    records=content(b,s);n=len(s["events"])
    queries=[];layout=[]
    for i,record in enumerate(records):
        lookup={}
        for view in VIEWS:
            z=display(b,record,view,menus)
            if i>=n:
                j=s["selected"][i-n]["index"]
                assert (queries[layout[j][view]]==z)==(view=="F")
                if view=="F":
                    lookup[view]=layout[j][view];continue
            lookup[view]=len(queries);queries.append(z)
        layout.append(lookup)
    assert len(queries)==len(VIEWS)*n+(len(VIEWS)-1)*len(s["selected"])
    return records,queries,layout

def translate(b,x,ver,proposal):
    """Recover recognized equivalent field names without changing any value.
    Prefer the action's own spelling when role names collide. No intervention on unseen identifiers."""
    nm,args=proposal
    if not nm or args is None:return None,None
    versions=[ver,"0","1","3" if ver=="2" else "2"]
    books=b["books"]
    matches=[(k,old) for k in versions for old,d in books[k].items() if nm==d["action"]]
    assert len(matches)<=1
    if not matches:return None,None
    key,op=matches[0]
    sources=[{val:role for role,val in books[t][op]["fields"].items()} for t in [key]+versions]
    target=books[ver][op];new={}
    for k,w in args.items():
        role=next((s[k] for s in sources if k in s),None)
        if role is None:return target["action"],None
        label=target["fields"][role]
        if label in new:return target["action"],None
        new[label]=w
    return target["action"],new

def grade(b,record,view,proposal,pairfield=None):
    before,x,after,e=record
    ver=e["ver"];books=b["books"]
    goal=v.shift(x,books[ver])
    n,a=proposal
    if view=="L":
        # Whole policy is in H0; this baseline uses the known H0-to-current correspondence only.
        if n in books["0"] and a is not None and set(a)<=set(books["0"][n]["fields"]):
            moved=v.shift(dict(action=n,args=a),books[ver])
            n,a=moved["action"],moved["args"]
        else:n,a=None,None
    method=n==goal["action"] and a is not None
    z,u=translate(b,x,ver,proposal)
    eq=bool(method and dump(a)==dump(goal["args"]))
    full=bool(z==goal["action"] and u is not None and dump(u)==dump(goal["args"]))
    assert not eq or full
    names=books[ver][x["action"]]["fields"]
    has=lambda k:bool(method and a.get(names[k])==x["args"][k])
    samevals=bool(a is not None and sorted(map(dump,a.values()))==sorted(map(dump,goal["args"].values())))
    old=bool(proposal[1] is not None and proposal[0]==x["action"])
    g=dict(exact=eq,reconciled=full,method=method,old_method=old,
           values=samevals,carry=all(map(has,e["carry"])),edited=all(map(has,e["edited"])))
    if pairfield is not None:
        value=x["args"][pairfield]
        g.update(slot=has(pairfield),aligned_slot=z==goal["action"] and u is not None and u.get(names[pairfield])==value,
                 present=bool(a is not None and value in a.values()))
    return {k:int(y) for k,y in g.items()}

def pins():
    return c.pins([Path(__file__),DOC,Path(cross.__file__),Path(v.__file__),Path(p.__file__),
                  p.data.OUT/"checked.json",p.data.OUT/"stream.json"])
def build():
    b=p.benchmark("94301");s=source(b)
    records,queries,layout=design(b,s)
    a=s["events"];q=s["selected"]
    for record in records:
        before,x,after,e=record
        for k in ("0","1","2","3"):
            action=v.shift(x,b["books"][k])
            g=grade(b,record,"E0",(action["action"],action["args"]))
            assert g["reconciled"] and g["exact"]==int(k==e["ver"])
        assert not grade(b,record,"L",(before["action"],before["args"]))["exact"]
    stats=dict(dialogues=len({x["dialogue"] for x in a}),n=len(a),same=sum(x["same"] for x in a),
        paired=len(q),paired_same=sum(a[z["index"]]["same"] for z in q),
        fields=dict(Counter(z["field"] for z in q)),services=dict(Counter(a[z["index"]]["service"] for z in q)),
        total=len(queries))
    print("stats",stats,"excluded",s["reasons"],flush=True)
    st.export(MANIFEST,dict(job=os.environ["SLURM_JOB_ID"],pins=pins(),stats=stats,content=s,inputs=hx([queries,layout])))
def checked():
    q=read(MANIFEST)
    assert q["pins"]==pins()
    b=p.benchmark("94301");s=source(b)
    assert q["content"]==s
    records,queries,layout=design(b,s)
    assert q["inputs"]==hx([queries,layout])
    return b,s,records,queries,layout
if __name__=="__main__":build()
