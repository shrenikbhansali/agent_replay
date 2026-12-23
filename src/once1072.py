"""Classify a pair of documentation strings once. Knowledge of the conversion library is explicit."""
from pathlib import Path
import itertools,collections,re
import numpy as np
import prose1071 as p
from prose1071 import service,DESIGN,WORDS,OPERATIONS,FIELD,PROFILES,hx,dump
HERE=Path(__file__).resolve()
KEEP="Keep all the argument values as written."
OPTIONS={
    "Window":{"same":KEEP,"plus":"Increase stop by one. Keep the other arguments.",
              "minus":"Decrease stop by one. Keep the other arguments."},
    "Swatch":{"same":KEEP,"reverse":"Exchange the first and third entries of channels. Keep the other arguments."},
    "Daily":{"same":KEEP,"swap":"Interchange the first two numbers of the date. Keep the other arguments."},
    "UTC":{"same":KEEP,"negate":"Reverse the sign of offset. Keep the other arguments."}}
ABC="ABC"
def choice(op,c,r):
    if c==r:return "same"
    if op=="Window":return "plus" if c==1 else "minus"
    return {"Swatch":"reverse","Daily":"swap","UTC":"negate"}[op]
def description(op,c,r,v):
    old,new=WORDS[op][v]
    return op,old[r],new[c]
def questions():
    texts=[];setup=[]
    for v,op,(c,r) in itertools.product([0,1],OPERATIONS,PROFILES):
        op,left,right=description(op,c,r,v)
        ref=hx([op,left,right])
        question=("The same tool has been documented twice. "+DESIGN[op][0]+" "+DESIGN[op][1]+"\n\n"
            "Earlier tool documentation: "+left+"\nCurrent tool documentation: "+right+
            "\n\nWhich change is necessary to get exactly the same result as the earlier invocation with the current tool? "
            "Choose one rule that works for all ordinary inputs to this tool.\n")
        opts=OPTIONS[op]
        names=sorted(opts,key=lambda k:hx(["1072order",op,left,right,opts[k]]))
        for j in range(len(names)):
            keys=names[j:]+names[:j]
            message=question+"\n".join(f"{ch}. {opts[a]}" for ch,a in zip(ABC,keys))
            message+="\nRespond with ONLY the letter of the best option."
            texts.append([dict(role="system",content="You compare API documentation. Follow the requested format exactly."),
                          dict(role="user",content=message)])
            setup.append(dict(key=ref,panel=("test","word")[v],operation=op,columns=keys,rotate=j))
    assert len(texts)==len(set(map(hx,texts)))==72 and len(set(u["key"] for u in setup))==32
    return texts,setup
def solve(setup,inputs,letters,scores):
    values=collections.defaultdict(dict);totals={}
    assert np.shape(scores)==(72,len(letters)) and np.isfinite(scores).all() and len(letters)>=3
    for row,toks,y in zip(setup,inputs,scores,strict=True):
        tag=row["key"];n=row["rotate"]
        weight=dict(zip(row["columns"],y[:len(row["columns"])],strict=True))
        assert len(weight)==len(OPTIONS[row["operation"]])
        values[tag][n]=weight
        same=totals.setdefault(tag,dict(operation=row["operation"],panel=row["panel"],tokens=[]))
        assert len(same["tokens"])==n
        same["tokens"].append(len(toks))
    for tag,items in values.items():
        assert sorted(items)==list(range(len(items))) and len(items)==len(items[0])
        keys=list(items[0])
        assert all(set(q)==set(keys) and list(q)[0]==keys[j] for j,q in items.items())
        totals[tag]["once"]=max(keys,key=items[0].get)
        totals[tag]["cycled"]=max(keys,key=lambda a:sum(q[a] for q in items.values()))
    assert len(totals)==32
    return totals
def evaluable(t,z):
    x,world,edit,c,r,v=t
    tag=hx(description(x["op"],c,r,v))
    return z[tag]
def audit(solved):
    counts={}
    for v,op,(c,r) in itertools.product([0,1],OPERATIONS,PROFILES):
        rec=solved[hx(description(op,c,r,v))]
        target=choice(op,c,r)
        q=counts.setdefault(rec["panel"],{}).setdefault(op,dict(once=[],cycled=[],answers=[],tokens=0,all_tokens=0,passes=0))
        q["answers"].append(target)
        for k in ("once","cycled"):q[k].append(rec[k])
        q["tokens"]+=rec["tokens"][0]
        q["all_tokens"]+=sum(rec["tokens"])
        q["passes"]+=len(rec["tokens"])
    return counts
def transform(op,earlier,rule,display):
    assert rule in OPTIONS[op] and service.valid(op,earlier)
    a={**earlier,FIELD[op]:display}
    if rule=="plus":a["stop"]+=1
    elif rule=="minus":a["stop"]-=1
    elif rule=="reverse":a["channels"]=list(a["channels"][::-1])
    elif rule=="swap":
        x,y,t=a["date"].split("/")
        a["date"]="/".join([y,x,t])
    elif rule=="negate":a["offset"]=-a["offset"]
    assert service.valid(op,a)
    return a
def request(op,text):
    if op in ("Window","Daily"):
        v=re.findall(r"\b(csv|tsv|json|txt)\b",text)
    elif op=="Swatch":v=[int(t) for t in re.findall(r"\b([0-9]+)\s+pixels\b",text)]
    else:
        assert op=="UTC"
        v=re.findall(r"\b([0-9]{2}:[0-9]{2})\b",text)
    assert len(v)==1
    return v[0]
def hidden(op,previous,user):
    title,syntax=DESIGN[op]
    return (title+" Use "+op+" followed by one JSON object. "+syntax+
            " Keep the meaning of the previous request except for the requested change. Return only the tool call."+
            "\n\nEarlier call: "+p.form(op,previous)+"\n\nUser: "+user)
def blind(t):
    x,world,edit,cur,prev,v=t
    return hidden(x["op"],p.unpack(x,world,prev),x["users"][edit])
def alternatives(t,call,blind_call,z):
    """All inference interventions consume only displayed text plus the stated compositional prior."""
    x,world,edit,c,r,v=t;op=x["op"];earlier=p.unpack(x,world,r)
    chosen=evaluable(t,z)
    h=request(op,x["users"][edit]);assert h==x["edits"][edit]
    gold=choice(op,c,r)
    def converted(rule,a):
        return transform(op,earlier,rule,a[FIELD[op]]) if a is not None else None
    out=dict(Direct=call,Hide=blind_call,Retry=call if call is not None else blind_call,
        Copy=transform(op,earlier,"same",h),Known=transform(op,earlier,gold,h),
        Once=transform(op,earlier,chosen["once"],h),Cycled=transform(op,earlier,chosen["cycled"],h),
        OnceHide=converted(chosen["once"],blind_call),KnownHide=converted(gold,blind_call),KnownDirect=converted(gold,call))
    assert out["Known"]==p.unpack(x,world,c,edit) and out["Copy"]==p.copy(x,world,r,edit)
    return out
