"""Historical acquisition crossed with a separately assigned retrieval vocabulary.
Design, labels and assignment checks for 959. Only original dialogue-split data.
"""
import sqlite3
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
import revise945 as v
from revise945 import p,q,br,ap,l,c,hx,ROOT,CAP,parse,dump
DOC=ROOT/"notes/959_pre.md"
DISPLAYS=["F","E0","E1","C"]
TASKS=("H0","H1","Cold")

def oldbook(b):
    """The learner sees the same dialogues and blocks, with v1 in every historical display."""
    d=b["books"]["1"]
    out=dict(b,menus=[p.declarations(b,j,d) for j in range(5)])
    for source in ["archive","teach"]:
        out[source]=[v.shift(e,d) for e in b[source]]
        for before,after in zip(b[source],out[source],strict=True):
            assert before["key"]==after["key"] and before["call"]!=after["call"]
            assert sorted(before["args"].values())==sorted(after["args"].values())
    return out

def declarations(b):
    return {j:p.declarations(b,4,b["books"][j]) for j in ("2","3")}

def design(b):
    menus=declarations(b)
    ids=v.versions(b)
    rows,info=v.design(b)
    new={k:[] for k in DISPLAYS}
    assert len(rows)==len(info)*4
    old=b["books"]["0"];alt=b["books"]["1"]
    for j,x in enumerate(b["dev_eval"]):
        ver=ids[x["dialogue"]]
        assert ver==info[j]["version"]
        rend={"E0":old,"E1":alt,"C":b["books"][ver]}
        examples=p.retrieval(b,x,4)
        assert info[j]["retrieved"]==[e["key"] for e in examples]
        for display in DISPLAYS:
            parts=[p.HEAD,menus[ver]]
            if display!="F":parts.append(v.block(examples,rend[display]))
            parts.append("Dialogue:\n"+p.history(x))
            prompt="\n\n".join(parts)
            if display!="E1":assert rows[4*j+{"F":0,"E0":1,"C":2}[display]]==prompt
            new[display].append(prompt)
        assert len({ps[-1] for ps in new.values()})==4
    return new,info

def paired_stage(b,other,seed,j):
    orig=p.stage(b,seed,j);alt=p.stage(other,seed,j)
    for a,b2 in zip(orig,alt,strict=True):
        for left,right in zip(a,b2,strict=True):
            # Prompts without retrieval or menu are identical across acquisitions.
            k,p0,t0,mass=left
            assert k==right[0] and mass==right[3]
            assert (p0==right[1])==(k.endswith("_D"))
            op,args=parse(dict(text=t0,stopped=True,special=False))
            assert t0==op+" "+dump(args)
            assert v.shift(dict(action=op,args=args),b["books"]["1"])["call"]==right[2]
    return orig,alt,hx([[(k,w) for k,pr,tgt,w in step] for step in orig])

@lru_cache(None)
def present(text):
    return frozenset(re.findall(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*",text))
def probe(x,ver,books,prompt,nm,args):
    """No answers from the target are inspected when converting a proposal.
    Identify the semantic method from a declared spelling. Prefer its vocabulary
    on collisions, then the current menu. Hold every provided value fixed.
    """
    line=[books[tag][x["action"]] for tag in ("0","1",ver)]
    methods=[op["action"] for op in line]
    assert len(set(methods))==3
    slots=[{new:old for old,new in op["fields"].items()} for op in line]
    assert all(len(slot)==len(line[j]["fields"]) for j,slot in enumerate(slots))
    unique=[set(slot)-set().union(*(set(y) for j,y in enumerate(slots) if i!=j)) for i,slot in enumerate(slots)]
    names=[{op["fields"][k] for k in x["args"]}&sel for op,sel in zip(line,unique,strict=True)]
    good=args is not None and bool(nm)
    method=methods.index(nm) if good and nm in methods else -1
    keys=set(args or {})
    corrected=None
    if method>=0:
        translated={}
        for k,w in args.items():
            image=next((slots[j][k] for j in [method,2,0,1] if k in slots[j]),None)
            if image is None or image in translated:break
            translated[image]=w
        else:corrected=translated
    aligned=corrected is not None and dump(corrected)==dump(x["args"])
    exact=[]
    for i in range(3):
        truth={line[i]["fields"][k]:w for k,w in x["args"].items()}
        exact.append(method==i and dump(args)==dump(truth))
    assert sum(exact)<=int(aligned)
    legal=False
    if good:
        target=next((item for item in books[ver].values() if item["action"]==nm),None)
        if target:
            req={target["fields"][k] for k in target["required"]}
            legal=req<=keys<=set(target["fields"].values()) and all(type(a)==str for a in args.values())
    assert not exact[2] or legal
    spans=present(prompt)
    any_hits=[int(bool(sel&keys)) for sel in unique]
    targeted=[int(bool(sel&keys)) for sel in names]
    vocab=set(j for j,a in enumerate(any_hits) if a)
    if method>=0:vocab.add(method)
    out=dict(direct=exact[2],legal=legal,reconciled=aligned,
             mixed=len(vocab)>1,unrecovered=not aligned,binding=aligned and not exact[2],
             method=method>=0,valid=good,method_current=method==2,
             corrected_keys=corrected is not None and set(corrected)==set(x["args"]),
             values=method>=0 and sorted(map(dump,args.values()))==sorted(map(dump,x["args"].values())),
             key_current=targeted[2],mixed_correct=aligned and not any(exact))
    for j in [0,1]:
        measures=dict(exact=exact[j],method=method==j,key=targeted[j],key_any=any_hits[j],
             key_with_method=targeted[j] and method>=0,absent_method=methods[j] not in spans,
             absent_key=bool(names[j]) and not bool(names[j]&spans),
             key_unseen=bool((names[j]-spans)&keys),method_unseen=method==j and methods[j] not in spans,
             key_eligible=bool(names[j]))
        out.update({k+str(j):val for k,val in measures.items()})
    return {k:int(v) for k,v in out.items()}

def grades(b,prompts,info,gens,tk):
    metrics={}
    for disp in DISPLAYS:
        cols=metrics[disp]={}
        for x,q0,pr,y in zip(b["dev_eval"],info,prompts[disp],gens[disp],strict=True):
            response=l.answer(tk,y,cap=CAP)
            g=probe(x,q0["version"],b["books"],pr,*parse(response))
            g["stopped"]=int(response["stopped"])
            for k,val in g.items():cols.setdefault(k,[]).append(val)
        assert all(len(z)==730 and set(z)<={0,1} for z in cols.values())
        for k in ("direct","reconciled","method","key0","key1","method0","method1"):
            assert len(cols[k])==730
    return metrics

def test(seed):
    b=p.benchmark(seed);other=oldbook(b)
    for j in range(5):paired_stage(b,other,seed,j)
    prompts,info=design(b)
    n=0
    for x,z,pr in zip(b["dev_eval"],info,prompts["F"],strict=True):
        vcur=z["version"]
        for i,vers in enumerate(["0","1",vcur]):
            y=v.shift(x,b["books"][vers])
            g=probe(x,vcur,b["books"],pr,y["action"],y["args"])
            assert g["direct"]==int(i==2) and g["reconciled"] and g["method"]
            if i<2:assert g["exact"+str(i)]==1
            payload=dict(y["args"])
            payload["invalid_test_name"]="error"
            q=probe(x,vcur,b["books"],pr,y["action"],payload)
            assert not q["legal"] and not q["reconciled"]
            q=probe(x,vcur,b["books"],pr,y["action"],None)
            assert not q["method"] and not q["reconciled"]
            n+=1
    print("passed",n,"round trips and",2*n,"negative calls",flush=True)

if __name__=="__main__":
    import sys
    test(sys.argv[1])
