"""Compare blind and metadata assignments, with no extra model fits or outcome duplication."""
import os,sys,sqlite3,itertools
from pathlib import Path
import observed1068 as b
from observed1068 import ROOT,DOC,st,c,read,sha
def main(tag,mm,ss):
    models,seeds=mm.split(","),ss.split(",")
    assert all(x and len(set(x))==len(x) for x in (models,seeds))
    src=c.pins([Path(__file__),b.HERE,DOC,Path(st.__file__)])
    audit={};totals={}
    for m,s in itertools.product(models,seeds):
        path=st.RESULTS/"1068/audit"/(m+"_"+s+".json")
        record=read(path)
        assert (m,s)==(record["model"],record["seed"])
        assert all(sha(ROOT/k)==v for k,v in record["pins"].items())
        src.update(c.pins([path]))
        a=record["primary"];v=record["visible"]
        con=record["controls"]
        assert all(t["identical"]==(t["prior"]==t["step_hash"]) for t in con.values())
        base=st.check(1030,m,s,"One_Block",src)
        assert base["details"]["step_hash"]==con["One_Block"]["prior"]
        assert a["moved"]==v["moved"]
        assert record["n"]==base["cost"]["n"]
        valid=a["exact"] and all(t["identical"] for t in con.values())
        n=dict(approved=record["n"],histories=1,checks=sum(t["identical"] for t in con.values()),
           reassign=a["moved"],identical=int(valid),different=a["diff"],collisions=a["mixed_items"],
           wrong=a["wrong_identity"],inconsistent=a["compatibility_errors"],visible_wrong=v["wrong_identity"],
           tie_changed=v["diff"],tie_active=v["unique_difference"],ambiguous=a["ambiguous"])
        audit[m+"_"+s]=dict(job=record["job"],counts=n,primary=a,visible=v)
        for k,val in n.items():totals[k]=totals.get(k,0)+val
    print(totals,flush=True)
    st.export(st.RESULTS/"1068"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,checks=audit,totals=totals))
if __name__=="__main__":main(*sys.argv[1:])
