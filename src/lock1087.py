"""Read only the predeclared probe scores and adapter fingerprints. Lock rankings before any comparison."""
import sys,sqlite3,os,itertools
from pathlib import Path
import sense1087 as t
import cxstats as st
from sense1087 import c,hx,read,sha,ROOT
HERE=Path(__file__).resolve()
OUT=st.RESULTS/"1087"/"locked.json"
STRATA=list(itertools.product(("phi14","olmo13"),("106601","106602")))
def frame(m,s,arm,src):
    z=st.check(1087,m,s,arm,src)
    proof=read(c.dest(1087,m,s,arm)/"checked.json")
    f=c.folder(1087,m,s,arm,proof["gpu"])
    assert sha(f/"sealed.json")==proof["sealed"]
    r=read(f/"sealed.json")
    assert r["job"]==proof["gpu"] and r["hashes"]==t.assets(f) and r["design"]==z["design"]
    names=t.split(arm)[1];sig=r["sig"]
    assert (m,s,arm)==(sig["model"],sig["seed"],sig["arm"])==(z["model"],z["seed"],z["arm"])
    assert all(sig["files"][k]==v for k,v in c.pins([t.DOC,t.HERE]).items())
    assert z["forecast"]==t.score(names,read(f/"scores.json"),z["design"])
    src.update(r["hashes"]);src.update(c.pins([f/"sealed.json"]))
    entry=z["forecast"].copy()
    entry.update(design=hx(z["design"]),eligible=z["design"]["eligible"],cases=z["design"]["cases"],
              tokens=z["design"]["tokens"],seconds=z["seconds"],initial=sig["initial"],batches=sig["batches"],
              paths={k:v for k,v in sig["files"].items() if k.endswith("adapter.safetensors") and "/cx1079_" in k})
    assert len(entry["paths"])==len(names)
    return entry
def make():
    src=c.pins([t.HERE,t.DOC,HERE,Path(st.__file__)])
    values={}
    for m,s in STRATA:
        entry=frame(m,s,"I_Mix",src)
        assert all(set(v)==set(t.SAMPLES) for v in entry["ranks"].values())
        assert len(entry["scores"])==6
        values[m+"_"+s]=entry
    return dict(pins=src,probes=values)
def main():
    frozen=make()
    st.export(OUT,dict(job=os.environ["SLURM_JOB_ID"],**frozen))
    for k,t0 in frozen["probes"].items():print(k,t0["ranks"]["Primary"],t0["ranks"]["Full"])
if __name__=="__main__":main()
