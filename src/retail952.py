"""Only the pinned EvolTool order writers. See notes/952_pre.md.
MIT simulator and data by Sierra / Chen et al. See external/cx_evoltool/LICENSE.
All executions are on disposable local snapshots, with static dispatch.
"""
import ast,collections,hashlib,functools,inspect,json
from pathlib import Path
from typing import Any,Dict,List,NamedTuple
from copy import deepcopy
import fetch_evoltool as ev
import cxstats as st
ROOT=st.ROOT
DOC=ROOT/"notes/952_pre.md"
OUT=st.RESULTS/"952"
PACK=ev.ROOT/"pinned.json"
DIGEST="ac6a98a03e1274593db11daabca44f95d69e0dde8b55e9014cea1e93fb02945e"
ORDERS=("cancel_pending_order","exchange_delivered_order_items","modify_pending_order_address",
        "modify_pending_order_items","modify_pending_order_payment","return_delivered_order_items")
VARS={"old":"","nest":"SignModified","behavior":"BehaviorModification","merged":"Merged",
      "deprec":"VersionConfusionUpdated"}
SPLITS=("history","pilot","evaluation")

def dump(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)
def hx(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()
def sources():
    return {str(f.relative_to(ROOT)):st.sha(f) for f in [Path(__file__),DOC,PACK,Path(ev.__file__),Path(st.__file__)]}

def file(name):
    assert st.sha(PACK)==DIGEST
    z=json.loads(PACK.read_bytes())
    assert z["rev"]==ev.REV and z["repo"]==ev.REPO
    key=ev.P+name
    assert ev.eligible(key) and key in z["files"]
    raw=(ev.ROOT/key).read_bytes()
    assert ev.digest(raw)==z["files"][key]
    return raw.decode()

class Action(NamedTuple):
    name:str
    kwargs:dict

class Tool:
    @staticmethod
    def map(action):return action

def classname(op):return "".join(x.capitalize() for x in op.split("_"))

@functools.lru_cache(None)
def tools():
    space=dict(__name__="cx_evoltool_retail",json=json,Any=Any,List=List,Dict=Dict,Action=Action,Tool=Tool)
    permitted={"get","dumps","startswith","count","invoke","pop","get_info","append","extend",
               "issubset","zfill","lower","kwargs","name"}
    builtins={"Action","isinstance","round","len","sorted","int","zip","format_item_id","str",
        "abs","all","Exception","ValueError"}
    for name in (*ORDERS,"merged_tools"):
        fn="tools/"+name+".py"
        tree=ast.parse(file(fn),filename=fn)
        pick=[]
        for c in tree.body:
            if not isinstance(c,ast.ClassDef):continue
            if name=="merged_tools":
                if c.name not in ("OrderManage","ModifyPendingOrder"):continue
            else:assert c.name in {classname(name)+s for s in [*VARS.values(),"VersionConfusionDeprecated"]}
            assert len(c.bases)==1 and c.bases[0].id=="Tool" and not c.decorator_list
            for n in ast.walk(c):
                assert not isinstance(n,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal,ast.While))
                if isinstance(n,ast.Attribute):assert n.attr in permitted,n.attr
                if isinstance(n,ast.Call):assert isinstance(n.func,ast.Attribute) or (
                        isinstance(n.func,ast.Name) and n.func.id in builtins)
            pick.append(c)
        tree.body=pick
        exec(compile(tree,fn,"exec"),space)
    registry={};maps={}
    for version,suffix in VARS.items():
        table={};routing={}
        def add(cls):
            spec=cls.get_info()["function"]
            op=spec["name"]
            assert op.isidentifier() and not op.startswith("_")
            if op in table:assert table[op][0] is cls
            table[op]=(cls,spec)
        for op in ORDERS:
            if version=="merged":
                cls=space["OrderManage"] if op in ORDERS[:2] else (
                     space["ModifyPendingOrder"] if op in ORDERS[2:5] else space[classname(op)])
            else:cls=space[classname(op)+suffix]
            add(cls)
            routing[op]=cls.map
            if version=="deprec":add(space[classname(op)+"VersionConfusionDeprecated"])
        assert len(table)=={"merged":3,"deprec":12}.get(version,6),(version,sorted(table))
        registry[version]=table
        maps[version]=routing
    assert sorted(registry["old"])==list(ORDERS)
    return registry,maps

def docs(version):
    return {name:deepcopy(v[1]) for name,v in sorted(tools()[0][version].items())}

def official(version,old):
    """Privileged crosswalk. Only invoke for audits, reference scoring and named oracle controls."""
    new=tools()[1][version][old.name](deepcopy(old))
    assert isinstance(new,Action) and new.name in tools()[0][version] and isinstance(new.kwargs,dict)
    return new

@functools.lru_cache(None)
def data():
    return {k:json.loads(file("data/"+k+".json")) for k in ("orders","users","products")}

def value(t):
    if isinstance(t,ast.Call):
        assert t.func.id in ("Action","Task") and not t.args
        return {k.arg:value(k.value) for k in t.keywords}
    if isinstance(t,ast.List):return [value(q) for q in t.elts]
    return ast.literal_eval(t)

@functools.lru_cache(None)
def panels():
    mod=ast.parse(file("tasks_train.py"))
    node=mod.body[-1]
    assert isinstance(node,ast.Assign) and node.targets[0].id=="TASKS_TRAIN"
    ts=value(node.value)
    assert len(ts)==500 and all(t["annotator"]=="synthetic" for t in ts)
    key=lambda u:hashlib.sha256(("cx952|"+u).encode()).hexdigest()
    names=sorted(set(x["user_id"] for x in ts),key=key)
    assert len(names)==271
    assignment={u:s for split,users in enumerate((names[:100],names[100:146],names[146:231]))
                for u in users for s in [SPLITS[split]]}
    owners={};seen={}
    for i,t in enumerate(ts):
        u=t["user_id"]
        if u not in assignment:continue
        for j,q in enumerate(t["actions"]):
            a=Action(**q)
            assert a.name in ORDERS
            order=a.kwargs["order_id"]
            assert data()["orders"][order]["user_id"]==u
            assert owners.setdefault(order,u)==u
            identifier=hx(a)
            record=seen.setdefault(identifier,dict(key=identifier,old=a,customer=key(u),split=assignment[u],source=[]))
            assert record["customer"]==key(u) and record["old"]==a
            record["source"].append((i,j))
    return {s:sorted([x for x in seen.values() if x["split"]==s],key=lambda x:x["key"]) for s in SPLITS}

class Snapshot(dict):
    """Copy accessed top-level records only. The audited writers never iterate over the store."""
    def __init__(self,base):
        super().__init__()
        self.base=base
    def __contains__(self,k):return k in self.base
    def __missing__(self,k):
        if k not in self.base:raise KeyError(k)
        v=self[k]=deepcopy(self.base[k])
        return v
    def get(self,k,default=None):return self[k] if k in self.base else default
    def __iter__(self):raise RuntimeError("unexpected database iteration")
    def __len__(self):raise RuntimeError("unexpected database length")
    def keys(self):raise RuntimeError("unexpected key iteration")
    def values(self):raise RuntimeError("unexpected value iteration")
    def diff(self):
        return {k:v for k,v in dict.items(self) if v!=self.base[k]}

def changes(db,full):
    if full:
        assert all(x.keys()==data()[k].keys() for k,x in db.items())
        rec={k:{a:v for a,v in x.items() if v!=data()[k][a]} for k,x in db.items()}
    else:rec={k:x.diff() for k,x in db.items()}
    return {k:v for k,v in rec.items() if v}

def run(version,a,full=False):
    """Never commit a write. Compare the complete resulting state, including erroneous side effects."""
    registry=tools()[0][version]
    if a is None or a.name not in registry or not isinstance(a.kwargs,dict) or "data" in a.kwargs:
        return dict(reply=None,diff={},error="unknown",ok=False)
    db=deepcopy(data()) if full else {k:Snapshot(t) for k,t in data().items()}
    fn=registry[a.name][0].invoke
    result=None;error=None
    try:
        kwargs=deepcopy(a.kwargs)
        inspect.signature(fn).bind(db,**kwargs)
        response=fn(db,**kwargs)
        if not isinstance(response,str):error="malformed_reply"
        elif response.strip().lower().startswith("error"):error=response[:220]
        else:result=json.loads(response)
    except (ValueError,ArithmeticError,TypeError,AttributeError,KeyError,IndexError,AssertionError,StopIteration) as ex:
        error=type(ex).__name__
    except Exception as ex:
        if type(ex) is Exception:error="exception"
        else:raise
    change=changes(db,full)
    return dict(reply=result,diff=change,error=error,ok=bool(isinstance(result,dict) and change and error is None))

def equivalent(src,dst):
    return bool(src["ok"] and dst["ok"] and src["reply"]==dst["reply"] and src["diff"]==dst["diff"])

def audit(version,old,action):
    truth=run("old",old);obs=run(version,action)
    assert truth["ok"]
    same=equivalent(truth,obs)
    return dict(executed=int(obs["ok"]),match=int(same),state=int(obs["diff"]==truth["diff"]),
        reply=int(obs["reply"]==truth["reply"]),wrong_write=int(bool(obs["diff"]) and truth["diff"]!=obs["diff"]),
        altered=int(bool(obs["diff"])),exception=obs["error"])

def usable(split):
    return [x for x in panels()[split] if run("old",x["old"])["ok"]]

