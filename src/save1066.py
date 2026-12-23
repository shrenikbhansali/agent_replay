"""Repeat the complete original verifier, with the CPU receipt filename correctly joined."""
import sqlite3,sys,os
from pathlib import Path
import maps1066 as mod
from maps1066 import c,ROOT,read,put,sha
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1066_check.md"
def save(folder,body,rendered):
    path=folder/("executed_"+os.environ["SLURM_JOB_ID"]+".json")
    unique={t for k,info in body["panels"].items() for t in info["transactions"] if t}
    assert set(rendered)==unique
    put(path,rendered)
    assert read(path)==rendered
    return c.pins([path])
def register(folder,study,job,m,s,a,body,rendered):
    tx=save(folder,body,rendered)
    c.certify(folder,c.dest(study,m,s,a),dict(model=m,seed=s,arm=a,calls=len(rendered),
              executed=tx,**body),job,dict(executed=tx,registration=c.pins([HERE,DOC])))
if __name__=="__main__":
    mod.register=register
    mod.verify(*sys.argv[1:])
