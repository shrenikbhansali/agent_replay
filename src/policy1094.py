"""Shared rules for the seven-collector study, with exact per-item and per-step checks."""
from collections import Counter
from pathlib import Path
import matrix1094 as mat
from matrix1094 import hx,MODELS,paired
from inherit1093 import l,old
HERE=Path(__file__).resolve()
DOMAIN=dict(S=1094,G=1095,D=1096)
SEEDS={1094:"107301",1095:"106601",1096:"94301"}
EXTRA=("Coin","Soft","Agree","Opposite")
def label(arm):
    area,policy=arm.split("_",1)
    assert area in DOMAIN
    key=policy.removeprefix("Shuffle_")
    assert policy in EXTRA or key in MODELS
    return DOMAIN[area],policy
def selected(z,s):
    st=z["domain"];k=z["task"];p=z["groups"][k]
    ids=z["design"]["keys"]
    return sorted(p["kept"],key=lambda i:hx(["1093 training" if st==1094 else str(st)+" order",s,ids[i]]))
def distribute(z,s,policy):
    p=z["groups"][z["task"]]
    indices=selected(z,s)
    teacher=policy.removeprefix("Shuffle_")
    n=p["n"]
    assert n==len(indices)>=4
    if teacher in MODELS:
        values=p["assignment"][teacher]
        for j,i in enumerate(p["kept"]):
            permitted=paired.options(z["masks"][teacher][i])
            preferred=p["preferred"][j]
            assert values[j]==(preferred if preferred in permitted else 1-preferred)
            assert values[j] in permitted
    elif policy=="Coin":values=p["preferred"]
    else:values=[{"Soft":.5,"Agree":0,"Opposite":1}[policy]]*n
    coords=dict(zip(p["kept"],values,strict=True))
    ordered=[float(coords[i]) for i in indices]
    val=list(ordered)
    if policy.startswith("Shuffle_"):
        for j in range(0,n,4):
            order=sorted(range(j,min(j+4,n)),key=lambda i:hx(["permute",z["domain"],s,j,i]))
            val[j:j+4]=[ordered[i] for i in order]
            assert sorted(val[j:j+4])==sorted(ordered[j:j+4])
    assert sum(val)==sum(values)
    audit=dict(full_order=hx(indices),assign=hx(val),moved=sum(x!=y for x,y in zip(val,ordered)),
        bystep=hx([sum(val[i:i+4]) for i in range(0,n,4)]),n=n,conversion=sum(val),agreement=n-sum(val),
        paired=teacher in MODELS and teacher==policy)
    return val,audit
def bank(units):
    previous=set();kept=set()
    for rows in units:
        assert len(rows)==4 and len({k for k,pi,y in rows})==4
        assert rows[0][2]==rows[1][2] and rows[2][2]==rows[3][2] and rows[0][2]!=rows[2][2]
        assert Counter(rows[0][1]+rows[3][1])==Counter(rows[1][1]+rows[2][1])
        for k,pi,y in rows:
            assert pi and y and len(pi+y)<=4096
            assert k not in previous and tuple(pi) not in kept
            previous.add(k);kept.add(tuple(pi))
    assert len(previous)==4*len(units)
    return dict(physical=hx(units),answers=hx([[r[0][2],r[2][2]] for r in units]),unique=len(kept))
def allocate(units,z,s,policy):
    val,meta=distribute(z,s,policy)
    assigned=[];failed=0;weights=Counter()
    for i,(current,j,u) in enumerate(zip(units,selected(z,s),val,strict=True)):
        if i%4==0:assigned.append([])
        wt=[1-u,u,u,1-u]
        for b in ([0,1],[2,3],[0,2],[1,3]):assert sum(wt[k] for k in b)==1
        for k,(r,t) in enumerate(zip(current,wt,strict=True)):
            assigned[-1].append((*r,t))
            weights[str(t)]+=1
            if policy.removeprefix("Shuffle_") in MODELS and t:
                if not z["masks"][policy.removeprefix("Shuffle_")][j][k]:failed+=1
    if meta["paired"]:assert failed==0
    cost=l.summarize(assigned);n=len(units)
    assert n==meta["n"] and cost["n"]==4*n and cost["mass"]==2*n and cost["steps"]==(n+3)//4
    assert cost["nonzero"]==4*n if policy=="Soft" else cost["nonzero"]==2*n
    hist=hx([old.fingerprint(b,True) for b in assigned])
    targets=hx([[hx(t) for k,x,t,m in b if m for _ in range(int(2*m))] for b in assigned])
    return assigned,dict(**meta,hist=hist,targets=targets,failed=failed,weights=dict(weights))
def prepare(units,z,s,policy):
    shared=bank(units)
    rows,meta=allocate(units,z,s,policy)
    ref,base=allocate(units,z,s,"Coin")
    for field in ("n","full_order","targets","hist"):assert meta[field]==base[field]
    for field in ("n","steps","inp","out","mass"):assert l.summarize(rows)[field]==l.summarize(ref)[field]
    for rep in ({policy.removeprefix("Shuffle_")} if policy.startswith("Shuffle_") else set()):
        raw,unshuffled=allocate(units,z,s,rep)
        assert unshuffled["bystep"]==meta["bystep"] and len(raw)==len(rows)
    return rows,dict(**shared,**meta)
def preflight(units,z,s):
    bank(units)
    saved={};costs={};track={}
    for role in [*EXTRA,*MODELS,*["Shuffle_"+m for m in MODELS]]:
        rows,md=allocate(units,z,s,role)
        k=md["assign"]
        digest=hx(rows)
        assert track.setdefault(k,digest)==digest
        for field in ("n","hist","targets","full_order"):assert saved.setdefault(field,md[field])==md[field]
        if role.startswith("Shuffle_"):assert md["bystep"]==costs[role[8:]]["bystep"]
        costs[role]=dict(bystep=md["bystep"],assign=k,step=digest,n=md["n"],changed=md["moved"])
    p=z["groups"][z["task"]]
    for name,rep in p["representatives"].items():assert costs[name]["step"]==costs[rep]["step"]
    return costs
