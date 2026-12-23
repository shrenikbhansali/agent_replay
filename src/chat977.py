"""Study 977 panel of committed prior queries and public dialogue turns.
No targets, scores or fingerprints here. Text and schema metadata only.
"""
import sqlite3,os,sys,zipfile,json,re
from pathlib import Path
from collections import Counter
import db971 as d
from db971 import ROOT,st,r,raw,load,hx
DOC=ROOT/"notes/977_pre.md";OLD=st.RESULTS/"496"
SEAL="ad654bdc838927f686aaff390881dec2368e491eb5fb661505888f58e5384812"
OUT=st.RESULTS/"977";MANIFEST=OUT/"panel.json"
VIEWS=("H0","H2","R0","RE","RC","RK","N0","NE","NC","NK")
GUIDE=(d.HEAD+" Interpret the final question using the earlier questions. An earlier query, if shown, is an agent draft. "
       "It may contain mistakes or column names from an earlier version. Use the current catalog for your answer.")

def pins():
    return {str(p.relative_to(ROOT)):st.sha(p) for p in (DOC,Path(__file__),OLD/"board.json",OLD/"responses.json",
           OLD/"seal.json",d.MANIFEST,Path(d.__file__),Path(r.__file__),Path(r.guard.__file__),Path(raw.__file__))}

def visible(data):
    assert st.sha(OLD/"seal.json")==SEAL
    z=load(OLD/"seal.json")
    assert z["digest"]==st.sha(OLD/"responses.json") and z["inputs"]["board.json"]==st.sha(OLD/"board.json")
    records=load(OLD/"board.json")["cases"]
    drafts=load(OLD/"responses.json")
    assert len(records)==934 and len(drafts)==2886
    turns=[]
    for dialog,x in sorted(records.items()):
        db=x["db"]
        if db not in data:continue
        messages=x["messages"]
        for j,u in enumerate(x["ids"]):
            if j==0:continue
            prev=x["ids"][j-1]
            q=drafts[prev]["sql"]
            turns.append(dict(db=db,group=dialog,turn=j,corpus=x["corpus"],past=messages[:j],ask=messages[j],
                         last=prev,uid=u,sql=q))
    assert len(turns)==367 and len({x["db"] for x in turns})==4
    assert len(set(x["uid"] for x in turns))==len(turns)
    return turns

def remap(x,worlds,spec):
    q=x["sql"]
    if not q:return None,"missing"
    before,rows=r.result(worlds["source"],q)
    if rows is None:return None,"source_"+before
    maps=spec["maps"];outputs={}
    for v in r.REV:
        try:cur=r.reference(q,maps[v])
        except ValueError as exc:return None,str(exc)
        if v!="H" and r.normalize(r.rewrite(maps["H"],maps[v],outputs["H"]))!=r.normalize(cur):
            return None,"ambiguous"
        if not r.evaluate(worlds[v],cur,rows,True)["exact"]:return None,"result_"+v
        outputs[v]=cur
    assert (outputs["H"]==outputs["N"])==(outputs["H"]==outputs["R"])
    return outputs,"ok"

def blueprint(data,turns):
    stores={x["db"] for x in turns}
    out=[]
    with zipfile.ZipFile(raw.SRC) as archive:
        for db in sorted(stores):
            spec=data[db]
            for v in ("R","N"):d.mapping(spec,v)
            with r.worlds(archive,db,spec["meta"],spec["catalog"],spec["maps"]) as w:
                for x in turns:
                    if x["db"]!=db:continue
                    proposals,reason=remap(x,w,spec)
                    changed=int(bool(proposals) and proposals["H"]!=proposals["R"])
                    out.append(dict(uid=x["uid"],programs=proposals,status=reason,changed=changed))
    assert len({x["uid"] for x in out})==len(turns)
    return {x["uid"]:{k:v for k,v in x.items() if k!="uid"} for x in out}

def render(t,z,spec,v):
    ver,style=v
    catalog=r.declarations(spec["catalog"],spec["maps"][ver])
    prior="\n".join(f"{n+1}. {q}" for n,q in enumerate(t["past"]))
    body=[GUIDE,"Current catalog:\n"+catalog,"Earlier questions:\n"+prior]
    if style!="0" and z["programs"]:
        q=z["programs"][ver if style=="C" else "H"]
        body.append("Previous draft:\n"+q)
        if style=="K" and z["changed"]:
            lookup=d.mapping(spec,ver)
            tokens={x.strip('"').lower() for x in r.TOKEN.findall(q)}
            used=sorted(set(lookup)&tokens)
            rules=[f"{k} -> {lookup[k]}" for k in used]
            assert rules and any(k!=lookup[k] for k in used)
            body.append("Draft codes -> current codes:\n"+"\n".join(rules))
    body.append("Question: "+t["ask"])
    return [dict(role="system",content=d.SYS),dict(role="user",content="\n\n".join(body))]

def design(data,turns,records):
    assignments=[];prompts=[];memo={}
    for t in turns:
        z=records[t["uid"]];spec=data[t["db"]]
        row={}
        for v in VIEWS:
            pr=render(t,z,spec,v);h=hx(pr)
            if h not in memo:
                memo[h]=len(prompts)
                prompts.append(pr)
            assert pr==prompts[memo[h]]
            row[v]=memo[h]
            if not z["programs"]:assert row[v]==row[v[0]+"0"]
        for ver in ("N","R"):
            assert (row[ver+"C"]!=row[ver+"E"])==bool(z["changed"])
        assignments.append(row)
    return prompts,assignments

def build():
    r.checkguard()
    data=d.checked();turns=visible(data)
    assert st.sha(raw.SRC)==d.corpus()["zipsha"]
    z=blueprint(data,turns)
    prompts,layout=design(data,turns,z)
    stats=dict(questions=len(turns),dialogs=len({x["group"] for x in turns}),
         prompts=len(prompts),statuses=dict(Counter(x["status"] for x in z.values())),
         changed=sum(x["changed"] for x in z.values()),db=dict(Counter(x["db"] for x in turns)),
         corpora=dict(Counter(x["corpus"] for x in turns)))
    print(stats,flush=True)
    st.export(MANIFEST,dict(job=os.environ["SLURM_JOB_ID"],pins=pins(),stats=stats,records=z,
            keys=hx(turns),design=hx([prompts,layout])))

def checked(data):
    manifest=load(MANIFEST)
    assert pins()==manifest["pins"]
    turns=visible(data);assert hx(turns)==manifest["keys"]
    prompts,layout=design(data,turns,manifest["records"])
    assert hx([prompts,layout])==manifest["design"]
    return turns,manifest["records"],prompts,layout

if __name__=="__main__":build()
