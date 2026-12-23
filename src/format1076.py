"""A permissive, single JSON payload diagnostic. Only previously whitelisted parameters reach execution."""
import os,json,sqlite3,itertools,sys,collections
from pathlib import Path
import numpy as np
import report1072 as b
from report1072 import w,c,d,e,st,read,hx,sha
from inspect708 import payload,check,reject
DOC=w.ROOT/"notes/1076_pre.md"
HERE=Path(__file__).resolve()
DEC=json.JSONDecoder(object_pairs_hook=check,parse_constant=reject)
def extract(op,answer,strict):
    if strict is not None:return strict,"strict"
    if not answer["stopped"]:return None,"truncated"
    if answer["special"]:return None,"special"
    text=answer["text"];j=0
    candidates=[]
    while True:
        i=text.find("{",j)
        if i<0:break
        try:
            obj,stop=DEC.raw_decode(text,i)
            assert payload(text[i:stop])==obj
            j=stop
            candidates.append(obj)
        except (ValueError,TypeError,RecursionError,OverflowError,UnicodeError):
            # Do not parse a substring inside an unfinished/invalid second object.
            return None,"not_unique"
    if len(candidates)!=1:return None,"not_unique"
    a=candidates[0]
    if not e.valid(op,a):return None,"invalid_payload"
    return a,"wrapper"
def main(m):
    src={**b.pins(),**c.pins([HERE,DOC,w.ROOT/"src/inspect708.py"])}
    z=b.load(1072,m,"107201","Cold",src)
    proof=read(c.dest(1072,m,"107201","Cold")/"checked.json")
    folder=c.folder(1072,m,"107201","Cold",proof["gpu"])
    raw=read(folder/"generations.json")
    fixture,sig=w.context(m,"107201","Cold")
    tk=w.q.r.CachedSize(c.get_tokenizer(m))
    seq=w.sequences(fixture)
    cases={};census={};example=collections.defaultdict(list);used=[]
    for name,items in seq.items():
        strict=z["panels"][name]["Direct"];data=cases[name]=[];counts=census[name]=collections.defaultdict(collections.Counter)
        for j,(t,y) in enumerate(zip(items,raw[name],strict=True)):
            op=t[0]["op"];o=w.l.answer(tk,y,cap=w.CAP)
            v=w.valid(tk,op,y)
            assert e.key(*w.action(t,v))==strict["transactions"][j]
            a,status=extract(op,o,v)
            data.append(a);used.append(w.action(t,a));counts[op][status]+=1
            if len(example[op+"_"+status])<3:
                example[op+"_"+status].append(dict(panel=name,index=j,prompt=d.prompt(*t),completion=o))
    records=w.invoke(fixture,used)
    panels={}
    for name,items in seq.items():
        strict=z["panels"][name]["Direct"]
        tab=w.score(items,cases[name],strict["budget"],fixture,records)
        if name=="practice":
            out=b.logstats(items,tab)
        else:
            xs=fixture["groups"]["test"];out={}
            for op in d.OPERATIONS:
                use=np.array([x["op"]==op for x in xs])
                out[op]={a:{k:round(float(100*v[use].mean()),4) for k,v in vv.items()} for a,vv in 
                     b.rows(xs,dict(Strict=strict,Single=tab),[("Single","Strict")]).items()}
        panels[name]=out
        for metric in ("valid","success","approved","wrong"):
            assert np.all(np.array(tab["grades"][metric])>=np.array(strict["grades"][metric]))
        print(name,m,dict(census[name]),flush=True)
    job=os.environ["SLURM_JOB_ID"]
    path=w.ROOT/"results/program/1076"/("transactions_"+m+"_"+job+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    w.put(path,records);assert read(path)==records
    src.update(c.pins([path]))
    st.export(path.parent/(m+".json"),dict(model=m,job=job,pins=src,counts=census,samples=example,report=panels))
if __name__=="__main__":main(*sys.argv[1:])
