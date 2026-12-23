"""Study 1014. Natural contiguous segments containing the original 981 pair."""
import os,sys,json,sqlite3
from pathlib import Path
from collections import Counter
import roles981 as r
from roles981 import a,ROOT,BASE,st,hx,read
DOC=ROOT/"notes/1014_pre.md"
OUT=st.RESULTS/"1014";MAN=OUT/"episodes.json"
def pins():
    return {**r.inputs(),**{str(p.relative_to(ROOT)):st.sha(p) for p in [Path(__file__),DOC,r.MANIFEST]}}
def step(turns,i,s,unique=True):
    if i<0 or i>=len(turns) or turns[i]["speaker"]!="USER":return
    if i>0 and turns[i-1]["speaker"]!="SYSTEM":return
    v=a.frames(turns[i])
    if s not in v or (unique and len(v)!=1):return
    vals=a.state(s,v[s])
    if not vals or set(vals)-set(r.ALT[s]) or not all(values and all(a.norm(z) for z in values) for values in vals.values()):return
    return vals
def episode(x,turns,panel):
    s=x["service"];j=x["turn"]
    initial=step(turns,j-2,s,False)
    assert initial and set(initial)==set(x["before"]) and all(v in initial[k] for k,v in x["before"].items())
    assert step(turns,j,s)==x["answers"]
    start=j-2
    while step(turns,start,s) and step(turns,start-2,s):start-=2
    prev=step(turns,start,s,False)
    first=dict(x["before"]) if start==j-2 else {k:v[0] for k,v in prev.items()}
    events=[];idx=start+2
    while (curr:=step(turns,idx,s)) is not None:
        old=a.labels(prev);current=a.labels(curr)
        revised=[k for k in sorted(old.keys()&current.keys()) if old[k].isdisjoint(current[k])]
        aa=[turns[idx-1]["utterance"],turns[idx]["utterance"]]
        events.append(dict(turn=idx,exchange=aa,answers=curr,changed=revised,
            added=sorted(set(curr)-set(prev)),dropped=sorted(set(prev)-set(curr))))
        if idx==j:assert aa==x["after"]
        prev=curr;idx+=2
    target=(j-start)//2-1
    assert events[target]["turn"]==j
    return dict(dialogue=x["dialogue"],key=x["key"],service=s,panel=panel,first=first,
        start=start,which=target,events=events)
def summarize(xs):
    counts=Counter();turns=Counter();length=Counter();depth=Counter();domains=Counter()
    for x in xs:
        ev=x["events"];idx=x["which"];n=len(ev)
        domains[x["service"]]+=1;length[n]+=1;depth[idx]+=1
        counts["episodes"]+=1;counts["multiple"]+=int(n>1);counts["pre"]+=int(idx>0)
        counts["post"]+=int(idx<n-1);counts["both"]+=int(0<idx<n-1)
        counts["any_change"]+=int(any(e["changed"] for e in ev))
        counts["several_edits"]+=int(sum(bool(e["changed"] or e["added"] or e["dropped"]) for e in ev)>1)
        for e in ev:
            turns["decisions"]+=1;turns["change"]+=int(bool(e["changed"]))
            turns["added"]+=int(bool(e["added"]));turns["dropped"]+=int(bool(e["dropped"]))
            turns["same"]+=int(not(e["changed"] or e["added"] or e["dropped"]))
    return dict(conversations=dict(counts),turns=dict(turns),services=dict(domains),
                length={str(k):v for k,v in length.items()},before={str(k):v for k,v in depth.items()})
def make():
    wanted={}
    for group in ("Natural","A"):
        rows,_,_=r.checked(group)
        for x in rows:
            assert x["dialogue"] not in wanted
            wanted[x["dialogue"]]=(x,group)
    assert len(wanted)==700
    keep=[]
    for name in a.SHARDS:
        for x in read(BASE/name):
            key=hx(["980",x["dialogue_id"]])
            if key not in wanted:continue
            row,group=wanted.pop(key)
            keep.append(episode(row,x["turns"],group))
    assert not wanted and len(keep)==700
    return sorted(keep,key=lambda t:hx(["1014",t["key"]]))
def checked():
    manifest=read(MAN)
    assert manifest["pins"]==pins()
    xs=make()
    assert hx(xs)==manifest["ids"] and summarize(xs)==manifest["counts"]["all"]
    return xs
def main():
    src=pins();xs=make()
    stats={k:summarize([x for x in xs if k=="all" or x["panel"]==k]) for k in ("all","A","Natural")}
    print(stats["all"],flush=True)
    st.export(MAN,dict(job=os.environ["SLURM_JOB_ID"],pins=src,counts=stats,ids=hx(xs)))
if __name__=="__main__":main()
