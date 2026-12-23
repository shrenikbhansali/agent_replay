"""Size of numerical changes when rerunning a reference block on H100."""
from pathlib import Path
import numpy as np
import os,sys,sqlite3
import device1129 as dev
from device1129 import c,g,read,sha,hx,st,geo,q,SEED as S
import report1107 as old
HERE=Path(__file__).resolve()
def main():
    pins=c.pins([HERE,dev.DOC,dev.HERE,old.HERE,Path(st.__file__)])
    results={};tx={}
    for m in ("gr8","o37"):
        a="H100";z,data,w,sig,texts,units,source=dev.context(m,S,a)
        body=st.check(1129,m,S,a,pins)
        proof=read(c.dest(1129,m,S,a)/"checked.json")
        out=c.folder(1129,m,S,a,proof["gpu"]);seal=read(out/"sealed.json")
        assert seal["sig"]==sig and seal["job"]==proof["gpu"] and sha(out/"sealed.json")==proof["sealed"]
        assert seal["hashes"]==g.assets(out)
        pins.update(g.assets(out));pins.update(sig["files"]);pins.update(c.pins([out/"sealed.json"]))
        tk=q.r.CachedSize(c.get_tokenizer(m))
        rows,tests,_,meta=dev.f.prepare(tk,z,data,texts,units,source)
        orig=c.folder(1107,m,S,"P00",source["job"])
        control=st.check(1107,m,S,"P00",pins)
        new=read(out/"generations.json");prior=read(orig/"generations.json")
        assert meta==seal["meta"] and dev.check(seal["fits"],new,rows,out,source)==body["comparisons"]==seal["comparisons"]
        checks=[]
        for i,(tag,t) in enumerate(zip("AO",new,strict=True)):
            panels,images=geo.maps.collect(tk,*data,{"Dual":tests},{"Dual":t})
            f0=control["fits"][i]
            assert f0["outputs"]==hx(prior[i])
            u=panels["Dual"];v=f0["panel"]
            p=old.metric(u);b=old.metric(v)
            for k,img in images.items():assert tx.setdefault(k,img)==img
            count=lambda a,b:sum(x!=y for x,y in zip(a,b,strict=True))
            different=count(t,prior[i]);params=count(u["transactions"],v["transactions"])
            diff={k:int((np.asarray(u["grades"][k])!=np.asarray(v["grades"][k])).sum()) for k in u["grades"]}
            assert max(diff.values())<=params<=different
            checks.append(dict(arm=tag,raw=different,params=params,cells=diff,h100=p,h200=b,
                       delta={k:round(p[k]-b[k],6) for k in p},transactions=u["transactions"],job=proof["gpu"]))
            print(m,tag,different,params,diff["pixel"],checks[-1]["delta"],flush=True)
        results[m]=dict(old=source["job"],gpu=proof["gpu"],cpu=proof["cpu"],fits=checks,comparison=body["comparisons"])
    st.export(c.P/"1129/changes.json",dict(pins=pins,job=os.environ["SLURM_JOB_ID"],results=results,renders=tx))
if __name__=="__main__":main()
