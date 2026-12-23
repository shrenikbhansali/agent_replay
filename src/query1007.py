"""Lookup semantics for existing MultiWOZ train and venue calls. No predictions for support selection."""
import json,os,sys,itertools,re,sqlite3
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import roles981 as r
import tables1007 as t
from tables1007 import ROOT,BASE,DOMAINS
from roles981 import hx,read,st
from travel980 import norm
DOC=ROOT/"notes/1007_contract.md"; MANIFEST=st.RESULTS/"1007"/"support.json"
SEARCH={"train":("departure","destination","day","leaveat","arriveby"),
        "restaurant":("area","food","name","pricerange"),
        "attraction":("area","name","type"),
        "hotel":("area","internet","name","parking","pricerange","stars","type")}
BOOK={"train":("bookpeople",),"restaurant":("bookday","bookpeople","booktime"),
      "attraction":(),"hotel":("bookday","bookpeople","bookstay")}
TIMES=("leaveat","arriveby")
def sources():
    t.verify()
    files=(DOC,t.DOC,t.MANIFEST,Path(t.__file__),Path(__file__),r.MANIFEST)
    return {**r.inputs(),**{str(x.relative_to(ROOT)):st.sha(x) for x in files}}
def value(k,v):
    assert isinstance(v,str)
    x=norm(v)
    if x in ("dontcare","notmentioned"):return None
    if k in TIMES:
        m=re.fullmatch(r"([0-9]{1,2}):([0-5][0-9])",v.strip())
        if not m or int(m.group(1))>24:return ""
        return 60*int(m.group(1))+int(m.group(2))
    return x

class Catalog:
    def __init__(self):
        t.verify()
        self.db=sqlite3.connect(":memory:")
        self.index=defaultdict(int);self.time=defaultdict(set);self.entire={};self.count={}
        for s in DOMAINS:
            assert sorted(SEARCH[s]+BOOK[s])==sorted(r.fields(s,0))
            fields=SEARCH[s]
            self.db.execute(f"CREATE TABLE {s}(rid INTEGER PRIMARY KEY,"+
                ",".join(f"{k} "+("INTEGER" if k in TIMES else "TEXT") for k in fields)+")")
            rows=read(BASE/(s+"_db.json"))
            self.count[s]=len(rows);self.entire[s]=(1<<len(rows))-1
            for i,raw in enumerate(rows):
                lookup={k.casefold():z for k,z in raw.items()}
                vals=[]
                for k in fields:
                    v=value(k,str(lookup[k]))
                    if k in TIMES:
                        assert isinstance(v,int)
                        self.time[s,k].add(v)
                    vals.append(v)
                    self.index[s,k,v]|=1<<i
                self.db.execute(f"INSERT INTO {s} VALUES ("+",".join(["?"]*(1+len(fields)))+")",[i,*vals])
        self.db.commit()
    def filters(self,s,args):
        assert s in SEARCH and set(args)<=set(SEARCH[s]+BOOK[s]) and all(isinstance(v,str) for v in args.values())
        vals=tuple((k,value(k,args[k])) for k in SEARCH[s] if k in args)
        return tuple((k,v) for k,v in vals if v is not None)
    @lru_cache(None)
    def threshold(self,s,k,v):
        if v=="":return 0
        assert k in TIMES and isinstance(v,int)
        return sum(self.index[s,k,t0] for t0 in self.time[s,k] if (t0>v if k=="leaveat" else t0<v))
    @lru_cache(None)
    def intersection(self,s,pairs):
        result=self.entire[s]
        for k,v in pairs:
            if v=="":return 0
            result&=self.threshold(s,k,v) if k in TIMES else self.index.get((s,k,v),0)
        return result
    def sql(self,s,pairs):
        clauses=[];bind=[]
        for k,v in pairs:
            if v=="":return 0
            assert k in SEARCH[s]
            op={"leaveat":">","arriveby":"<"}.get(k,"=")
            clauses.append(f"{k} {op} ?")
            bind.append(v)
        assert s in DOMAINS
        sql=f"SELECT rid FROM {s}"+(" WHERE "+" AND ".join(clauses) if clauses else "")
        return sum(1<<row[0] for row in self.db.execute(sql,bind))
    def query(self,s,args,both=False):
        filters=self.filters(s,args)
        result=self.intersection(s,filters)
        if both:assert result==self.sql(s,filters)
        return result
def worlds(panel):
    assert panel in ("Natural","A","B")
    return [0] if panel=="Natural" else [0,1]
def support(executor,x,panel):
    s=x["service"];results=[];first=[];previous=[];examples=[]
    for w in worlds(panel):
        prev,gold=r.world(x,w)
        fields=[k for k in SEARCH[s] if k in gold]
        alternatives=[]
        for values in itertools.product(*(gold[k] for k in fields)):
            args=dict(zip(fields,values,strict=True))
            alternatives.append(executor.query(s,args,True))
        first.append(bool(alternatives[0]))
        sets=sorted(set(alternatives)-{0})
        before=executor.query(s,prev,True)
        results.append(sets)
        previous.append(before in sets);examples.append(len(alternatives))
    if len(results)==2:
        assert all(a&b==0 for a in results[0] for b in results[1]),x["key"]
    linked=all(results)
    return results,dict(key=x["key"],service=s,linked=bool(linked),changed=bool(linked and not all(previous)),
        previous=all(previous),canonical=all(first),nsets=list(map(len,results)),combos=examples,
        counts=[[q.bit_count() for q in row] for row in results],results=hx(results))
def select(executor,rows,panel):
    chosen=[];info=[];stats={}
    for i,x in enumerate(rows):
        if x["service"] not in DOMAINS:continue
        sets,meta=support(executor,x,panel)
        chosen.append((i,x,sets));info.append(meta)
    for s in DOMAINS:
        sample=[x for x in info if x["service"]==s]
        if not sample:continue
        stats[s]=dict(total=len(sample),multi=sum(max(q["nsets"])>1 for q in sample),
                  **{k:sum(x[k] for x in sample) for k in ("linked","changed","previous","canonical")})
    assert len(chosen)=={"Natural":400,"A":160,"B":563}[panel]
    return chosen,dict(stats=stats,items=info)
def path(panel):return MANIFEST if panel!="B" else MANIFEST.with_name("supportB.json")
def checked(executor,rows,panel):
    selection,meta=select(executor,rows,panel)
    data=read(path(panel))
    assert sources()==data["sources"] and meta==data["panels"][panel]
    return selection,meta
def main(which="pilot"):
    assert which in ("pilot","scale")
    sig=sources();executor=Catalog()
    print(executor.count,flush=True)
    panels=["A","Natural"] if which=="pilot" else ["B"]
    meta={}
    for k in panels:
        rows=r.checked(k)[0]
        chosen,meta[k]=select(executor,rows,k)
        print(k,meta[k]["stats"],flush=True)
    assert sig==sources()
    st.export(path(panels[0]),dict(sources=sig,job=os.environ["SLURM_JOB_ID"],panels=meta,count=executor.count))
if __name__=="__main__":main(*sys.argv[1:])
