"""Small, deterministic BFCL-v4 multi-turn execution subset. See notes/940_split.md.
The only Python modules loaded from the checksum-pinned wheel are the six local
simulators below, plus literal long_context constants. No generated code runs.
"""
import ast, collections, datetime, functools, hashlib, inspect, json, math, os, re, time
from copy import deepcopy
import fetchbfcl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CLASSES=dict(MessageAPI="message_api", TwitterAPI="posting_api",TicketAPI="ticket_api",
          TradingBot="trading_bot",TravelAPI="travel_booking",VehicleControlAPI="vehicle_control")
CODE="bfcl_eval/eval_checker/multi_turn_eval/func_source_code/"
BASE="BFCL_v4_multi_turn_base.json"
DOC="bfcl_eval/data/multi_turn_func_doc/"
SPLIT=ROOT/"notes/940_split.md"

def hx(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()
def dump(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
def split_key(identity):
    return hashlib.sha256(("bfcl940-dev-v1|"+identity).encode()).hexdigest()

def development():
    with fetchbfcl.archive() as z:
        raw=z.read("bfcl_eval/data/"+BASE).splitlines()
        by_id={}
        for i,row in enumerate(raw):
            x=json.loads(row)
            if set(x["involved_classes"]).issubset(CLASSES):
                by_id[x["id"]]=i
        assert len(by_id)==137
        ids=sorted(by_id,key=split_key)[:48]
        del x
        # The rest of the references are never parsed or returned.
        answer={}
        for row in z.read("bfcl_eval/data/possible_answer/"+BASE).splitlines():
            ident=re.search(rb'"id"\s*:\s*"(multi_turn_base_\d+)"',row).group(1).decode()
            if ident in ids:
                y=json.loads(row)
                assert y["id"]==ident and ident not in answer
                answer[ident]=y["ground_truth"]
        out=[]
        for ident in ids:
            obj=json.loads(raw[by_id[ident]])
            assert obj["id"]==ident and not obj.get("excluded_function")
            assert len(obj["question"])==len(answer[ident])
            assert all(len(turn)==1 and turn[0]["role"]=="user" for turn in obj["question"])
            out.append(dict(id=ident,domains=obj["involved_classes"],state=obj["initial_config"],
                            turns=[a[0]["content"] for a in obj["question"]],steps=answer[ident]))
        return out

class Calendar(datetime.datetime):
    @classmethod
    def today(cls):return cls(2026,12,22)

@functools.lru_cache(None)
def catalog():
    # Deterministic trading timestamps; freeze the travel age calculation too.
    os.environ["TZ"]="UTC"
    time.tzset()
    defs={};functions={}
    with fetchbfcl.archive() as z:
        if hashlib.sha256(fetchbfcl.PATH.read_bytes()).hexdigest()!=fetchbfcl.DIGEST:
            raise RuntimeError("wheel digest")
        const={}
        for stmt in ast.parse(z.read(CODE+"long_context.py")).body:
            assert isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name)
            const[stmt.targets[0].id]=ast.literal_eval(stmt.value)
        for domain,file in CLASSES.items():
            # Import no package initializers or user code. Review is tied to the
            # exact wheel digest. Only the vendored simulator implementations run.
            src=CODE+file+".py"
            tree=ast.parse(z.read(src),filename=src)
            selected=[]
            space={"__name__":"bf940_"+file}
            for node in tree.body:
                assert isinstance(node,(ast.Import,ast.ImportFrom,ast.ClassDef,ast.Assign))
                if isinstance(node,ast.Import):
                    assert all(a.name=="random" for a in node.names)
                elif isinstance(node,ast.ImportFrom):
                    if node.module==CODE.replace("/",".")+"long_context":
                        for a in node.names:space[a.name]=const[a.name]
                        continue
                    assert node.module in {"typing","copy","datetime"}
                elif isinstance(node,ast.ClassDef):
                    assert node.name==domain
                selected.append(node)
            tree.body=selected
            exec(compile(tree,src,"exec"),space)
            if domain=="TravelAPI":space["datetime"]=Calendar
            cls=space[domain];defs[domain]=cls
            docs=[json.loads(l) for l in z.read(DOC+file+".json").splitlines()]
            assert {d["name"] for d in docs}=={n for n,fn in inspect.getmembers(cls,inspect.isfunction)
                                                  if not n.startswith("_")}
            for d in docs:
                nm=d["name"]
                assert nm not in functions and nm.isidentifier() and not nm.startswith("_")
                fn=vars(cls)[nm] # static dispatch table, never dynamic lookup from model
                sig=inspect.signature(fn)
                assert set(sig.parameters)=={"self",*d["parameters"]["properties"]}
                functions[nm]=(domain,d,fn,sig)
    assert len(functions)==93
    return defs,functions

def clean(x):
    if isinstance(x,set):return sorted((clean(z) for z in x),key=dump)
    if isinstance(x,(list,tuple)):return [clean(z) for z in x]
    if isinstance(x,dict):
        a={str(k):clean(v) for k,v in x.items()}
        if len(a)!=len(x):raise ValueError("dict key collision")
        return a
    if isinstance(x,(datetime.date,datetime.time)):return x.isoformat()
    if isinstance(x,float) and not math.isfinite(x):raise ValueError("float")
    if x is not None and not isinstance(x,(int,float,bool,str)):raise ValueError("type")
    return x

def unique(pairs):
    d=dict(pairs)
    if len(d)!=len(pairs):raise ValueError("duplicate")
    return d

def bounded(obj,depth=0):
    if depth>6:raise ValueError("depth")
    if isinstance(obj,dict):
        if len(obj)>32:raise ValueError("size")
        for k,v in obj.items():
            if not isinstance(k,str) or len(k)>100:raise ValueError("dict")
            bounded(v,depth+1)
    elif isinstance(obj,list):
        if len(obj)>128:raise ValueError("count")
        for v in obj:bounded(v,depth+1)
    elif isinstance(obj,str):
        if len(obj)>2048:raise ValueError("length")
        obj.encode("utf8")
    elif isinstance(obj,(int,float)):
        if not abs(obj)<=1e16:raise ValueError("range")
    elif obj is not None:raise ValueError("type")

def parse(text):
    if not isinstance(text,str) or len(text)>4096:return None
    try:
        text=text.strip()
        if text=="DONE":return ("DONE",{})
        m=re.fullmatch(r"([a-zA-Z][a-zA-Z0-9_]{0,80})\s+(\{.*\})",text,re.S)
        if not m or m[1]=="DONE":return None
        args=json.loads(m[2],object_pairs_hook=unique)
        bounded(args)
        return (m[1],args)
    except (ValueError,TypeError,RecursionError,OverflowError,UnicodeError):return None

def reference(text):
    assert isinstance(text,str) and len(text)<=4096
    call=ast.parse(text,mode="eval").body
    assert isinstance(call,ast.Call) and isinstance(call.func,ast.Name)
    assert all(k.arg and k.arg.isidentifier() for k in call.keywords)
    params=list(catalog()[1][call.func.id][3].parameters)[1:]
    assert len(call.args)<=len(params)
    args=unique([(params[i],ast.literal_eval(val)) for i,val in enumerate(call.args)]+
                [(k.arg,ast.literal_eval(k.value)) for k in call.keywords])
    bounded(args)
    return call.func.id,args

def render(call):
    return call[0]+" "+dump(call[1]) if call[0]!="DONE" else "DONE"

class World:
    def __init__(self,domains,state):
        classes,funcs=catalog()
        assert set(domains)<=set(CLASSES) and len(domains)==len(set(domains))>0
        self.instances={n:classes[n]() for n in domains}
        for n,obj in self.instances.items():
            obj._load_scenario(deepcopy(state.get(n,{})),long_context=False)
        self.allowed={k:v for k,v in funcs.items() if v[0] in domains}
    def public(self):
        return {k:deepcopy({a:b for a,b in vars(c).items() if not a.startswith("_")}) for k,c in self.instances.items()}
    def mark(self):
        return hx(clean(self.public()))
    def act(self,call):
        if not call or call[0] not in self.allowed:return False,{"format_error":"unrecognized action"}
        name,args=call
        dom,doc,fn,sig=self.allowed[name]
        obj=self.instances[dom]
        try:
            bounded(args)
            if not isinstance(args,dict) or set(args)-doc["parameters"]["properties"].keys():
                raise ValueError("argument keys")
            sig.bind(obj,**args)
        except (ValueError,TypeError,OverflowError,UnicodeError):
            return False,{"format_error":"invalid arguments"}
        before=deepcopy(obj)
        try:
            response=deepcopy(fn(obj,**deepcopy(args)))
            response=clean(response)
            self.mark()
            if len(dump(response))>100000:raise ValueError("oversize response")
            return True,response
        except Exception as err:
            self.instances[dom]=before # no partial state changes on execution exception
            return False,{"execution_error":type(err).__name__}

def reference_run(task):
    w=World(task["domains"],task["state"])
    rows=[]
    for i,steps in enumerate(task["steps"]):
        turn=[]
        for text in steps:
            c=reference(text); assert parse(render(c))==c
            old=w.mark()
            ok,reply=w.act(c)
            turn.append(dict(call=render(c),before=old,after=w.mark(),ok=ok,response=reply))
        rows.append(turn)
    return rows

def test():
    assert all(parse(t) is None for t in ('bad','X {"a":1,"a":2}','DONE {}','X {"a":NaN}',
              'X {"a":1e90}', 'X {"a":{}} y','_load_scenario {}','foo {} \nbar {}'))
    dev=development()
    rows=[reference_run(t) for t in dev]
    assert rows==[reference_run(t) for t in dev]
    out=[r for x in rows for turn in x for r in turn]
    errors=[(t["id"],r["call"].split(" ")[0],r["response"]) for t,a in zip(dev,rows)
           for turn in a for r in turn if not r["ok"]]
    print(len(dev),sum(len(x) for x in rows),len(out),sum(r["before"]!=r["after"] for r in out),
          sum("error" in str(r["response"]).lower() for r in out),"errors",errors[:10])
    print("tasks",hx(dev),"references",hx(rows))
    print("distinct actions",len({r["call"].split(" ")[0] for r in out}))
    print("most common response keys",collections.Counter(k for r in out if isinstance(r["response"],dict)
          for k in r["response"]).most_common(8))
    print("max response chars",max(len(dump(r["response"])) for r in out))
if __name__=="__main__":test()

