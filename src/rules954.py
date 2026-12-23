"""Finite migration grammar.
Inputs are public function JSON, historical calls and optional public-menu predictions.
No evaluation data, mappings, old or new simulator or benchmark access here.
"""
from itertools import product,permutations
from functools import lru_cache
import re,json
import align951 as names
ARRAY="[]"

def paths(s,prefix=()):
    """Enumerate all available target layouts, including optional-object subsets."""
    if s["type"]=="array":
        assert ARRAY not in prefix
        return paths(s["items"],prefix+(ARRAY,))
    if s["type"]!="object":return [[(prefix,s)]]
    choices=[]
    for k,g in sorted(s["properties"].items()):
        assert k!=ARRAY
        opt=paths(g,prefix+(k,))
        if k not in s.get("required",[]):opt=[[],*opt]
        choices.append(opt)
    return [[u for q in co for u in q] for co in product(*choices) if any(co)]

def stable(obj):return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))

def shape(path,source,old,dest,records):
    if (ARRAY in path)!=(old["type"]=="array"):return
    if old["type"]=="array":old=old["items"]
    if old["type"]==dest["type"]:cast="identity"
    elif old["type"]=="string" and dest["type"]=="integer":cast="int"
    else:return
    base=dict(key=source,cast=cast,drop="",table=None)
    if "enum" in dest:
        if "enum" not in old:return
        a,b=sorted(old["enum"]),sorted(dest["enum"])
        if len(a)!=len(b) or len(a)>6:return
        for target in permutations(b):yield dict(base,table=list(zip(a,target)))
        return
    yield base
    if old["type"]=="string" and ARRAY not in path and records:
        unique={x[source][:1] for x in records}
        if len(unique)==1:
            letter=next(iter(unique))
            if letter and not letter.isalnum():yield dict(base,drop=letter)

def output(symbol,args):
    if "const" in symbol:return symbol["const"]
    def convert(a):
        if symbol["drop"]:
            if not a.startswith(symbol["drop"]):raise ValueError("missing delimiter")
            a=a[1:]
        if symbol["cast"]=="int":a=int(a)
        if symbol["table"] is not None:a=dict(symbol["table"])[a]
        return a
    v=args[symbol["key"]]
    return list(map(convert,v)) if isinstance(v,list) else convert(v)

def place(obj,path,val):
    assert path
    for k in path[:-1]:obj=obj.setdefault(k,{})
    assert path[-1] not in obj
    obj[path[-1]]=val

def emit(plan,op,args):
    if not plan or op!=plan["from"] or set(args)!=set(plan["keys"]):return None
    result={};lists={}
    try:
        for path,symbol in plan["writes"]:
            val=output(symbol,args)
            if ARRAY not in path:place(result,path,val)
            else:
                t=path.index(ARRAY)
                left=tuple(path[:t]);right=path[t+1:]
                if not right:place(result,left,val)
                else:
                    group=lists.setdefault(left,[{} for _ in val])
                    if len(group)!=len(val):return None
                    for dest,x in zip(group,val):place(dest,right,x)
        for left,v in lists.items():place(result,left,v)
    except (TypeError,ValueError,KeyError,AttributeError,OverflowError):return None
    return plan["to"],result

def getleaf(obj,path):
    if not path:return obj
    k,rest=path[0],path[1:]
    if k==ARRAY:
        if not isinstance(obj,list):raise ValueError("array")
        return [getleaf(x,rest) for x in obj]
    return getleaf(obj[k],rest)

@lru_cache(None)
def lexical(a,path):
    terms=[s for s in path if s!=ARRAY]
    return max(names.sim(a,terms[-1]),names.sim(a,"_".join(terms)))

def options(src,op,records,dest,guesses):
    if guesses is None:guesses=[None]*len(records)
    assert records and len(records)==len(guesses)
    inputs=src["parameters"]["properties"]
    assert all(set(args)==set(inputs) for args in records)
    ix={n:1<<i for i,n in enumerate(sorted(inputs))}
    active=sum(ix.values())
    for new,d in sorted(dest.items()):
        # A public replacement notice that names this former method is evidence.
        label=names.sim(op,new)+.5*names.sim(src["description"],d["description"])
        mentioned=bool(re.search(r"(?<![A-Za-z0-9_])"+re.escape(op)+r"(?![A-Za-z0-9_])",d["description"],re.I))
        observed=[(x,None if y is None or y[0]!=new else y[1]) for x,y in zip(records,guesses)]
        prior=label+1.75*mentioned+1.5*sum(y is not None for _,y in observed)/len(records)
        local={}
        def terms(path,s):
            if path in local:return local[path]
            t=[]
            for key,h in sorted(inputs.items()):
                for variant in shape(path,key,h,s,records):
                    bonus=lexical(key,path)
                    bonus-=.25*bool(variant["drop"])+.05*(variant["cast"]!="identity")
                    if variant["table"]:
                        bonus+=sum(names.sim(k,v) for k,v in variant["table"])/len(variant["table"])
                    t.append((ix[key],bonus,variant))
            if ARRAY not in path:
                if s["type"]=="boolean":t.append((0,0.,dict(const=True)))
                for val in s.get("enum",[]):t.append((0,.5*names.sim(op,val),dict(const=val)))
            z=[]
            for bit,base,sym in t:
                votes=0
                for old,pred in observed:
                    if pred is None:continue
                    try:
                        if stable(getleaf(pred,path))==stable(output(sym,old)):votes+=1
                    except (TypeError,ValueError,KeyError,OverflowError):pass
                z.append((bit,base+1.5*votes/len(observed),sym))
            local[path]=z
            return z
        for layout in paths(d["parameters"]):
            if len(layout)<len(inputs):continue
            fixed=[(path,terms(path,s)) for path,s in layout]
            if not all(c for _,c in fixed):continue
            if not len(layout)-sum(any(bit==0 for bit,b,t in c) for _,c in fixed)<=len(inputs):continue
            fixed.sort(key=lambda v:(len(v[1]),v[0]))
            def choose(i,used,cost,values):
                if i==len(fixed):
                    if used==active:
                        yield (round(cost,10),dict(to=new,**{"from":op},keys=sorted(inputs),writes=sorted(values)))
                    return
                if (active^used).bit_count()>len(fixed)-i:return
                path,choices=fixed[i]
                for bit,bonus,sym in choices:
                    if bit&used:continue
                    yield from choose(i+1,used|bit,cost+bonus,values+[(path,sym)])
            yield from choose(0,0,prior,[])

def ranked(old,op,records,current,guesses=None):
    # Stable enumeration of destination, paths and keys breaks score ties.
    assert old[op]["name"]==op and all(n==d["name"] for n,d in current.items())
    return sorted(options(old[op],op,records,current,guesses),key=lambda x:-x[0])

def tests():
    def desc(n,props):return dict(name=n,description="Example action",parameters=dict(
         type="object",properties=props,required=sorted(props)))
    a={"type":"array","items":{"type":"string"}}
    inputs={"a":a,"b":a,"key":{"type":"string"}}
    obj=dict(type="object",required=["x","y"],properties={"x":{"type":"integer"},"y":{"type":"integer"}})
    outs={"pairs":dict(type="array",items=obj),"id":dict(type="string"),"consented":dict(type="boolean")}
    old={"old":desc("old",inputs)};new={"new":desc("new",outs)}
    x={"a":["01","02"],"b":["03","04"],"key":"!9"}
    truth=("new",dict(pairs=[{"x":3,"y":1},{"x":4,"y":2}],id="9",consented=True))
    q=ranked(old,"old",[x],new,[truth])
    assert len(q)==4 and emit(q[0][1],"old",x)==truth
    assert emit(q[0][1],"old",dict(x,b=["03"])) is None
    assert emit(q[0][1],"old",dict(x,key="9")) is None
    assert emit(json.loads(stable(q[0][1])),"old",x)==truth
    assert getleaf(truth[1],("pairs",ARRAY,"x"))==[3,4]
    d=desc("run",{"tag":dict(type="string",enum=["up","down"])})
    new=desc("apply",{"mode":dict(type="string",enum=["step1","step2"])})
    out=ranked({"run":d},"run",[{"tag":"up"}],{"apply":new},[("apply",{"mode":"step1"})])
    assert len(out)==2 and emit(out[0][1],"run",{"tag":"down"})==("apply",{"mode":"step2"})
    print("passed zip, rename, cast, flags, delimiter, enum, length, serialization")
if __name__=="__main__":tests()
