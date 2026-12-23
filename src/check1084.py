"""Repeat the native checker, normalizing exactly one outer tuple loaded from JSON."""
import sqlite3,sys
from pathlib import Path
from clients1084 import context,c,q,read,assets,prep,hx,l,service,grade,w,ROOT
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1084_check.md"
def verify(job,m,s,a):
    fixture,f,z,trail,sig=context(m,s,a)
    folder=c.folder(1084,m,s,a,job);proof=read(folder/"sealed.json")
    assert proof["sig"]==sig and proof["job"]==job and proof["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,pack,meta,grid=prep(tk,m,s,a,fixture,f,z,trail)
    assert proof["steps"]==hx(rows)
    assert {k for k,v in meta.items() if proof["details"][k]!=v}=={"names"}
    assert type(meta["names"]) is tuple and all(type(t) is list for t in meta["names"])
    meta["names"]=list(meta["names"])
    assert proof["details"]==meta
    l.checkbill(proof["bill"],rows)
    audit=service(grid,fixture)
    panels,records=grade(tk,pack,fixture,meta,read(folder/"generations.json"))
    body=dict(details=meta,panels=panels,train=proof["train"],seconds=proof["seconds"],peak=proof["peak"],
        cost=l.summarize(rows),padded=proof["bill"]["padded"],rendered=audit)
    tx=w.receipt(folder,body,records)
    c.certify(folder,c.dest(1084,m,s,a),dict(model=m,seed=s,arm=a,executed=tx,calls=len(records),**body),
              job,dict(executed=tx,registration=c.pins([HERE,DOC])))
if __name__=="__main__":verify(*sys.argv[1:])
