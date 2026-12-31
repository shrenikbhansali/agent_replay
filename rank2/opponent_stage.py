"""Read WMT22 filenames and coverage only. Use the prior campaign tar."""
from pathlib import Path
import os
import tarfile
import json

from rank2.mt_stage import ROOT,DATA,sha
from rank2.mt_screen import STAGE,mask,save

LPS=("en-de","en-ru","zh-en")
HERE=ROOT/"prereg/rank2_opponent_stage.md"
OUT=ROOT/"rank2/evidence/opponent_stage.json"
SOURCE="6708eec9aaa8a9deca5e370bdd0e23db4881aeca129f29d5281575eaa66c7e10"


def keep(s):
    if len(s)<4 or s[0]!="mt-metrics-eval-v2" or s[1]!="wmt22" or s[3].split(".")[0] not in LPS:
        return False
    if s[2] in ("human-scores","metric-scores"):
        return s[-1].endswith(".seg.score")
    if s[2]=="human-ratings":
        return s[3].startswith("en-de.")
    return s[2] in ("sources","documents","system-outputs","references")


def run():
    store=Path(os.environ["RANK_PRIVATE"])
    raw=DATA/"mtme.tar.gz"
    assert not OUT.exists() and SOURCE==json.loads(STAGE.read_bytes())["source"]==sha(raw)
    inventory={}
    with tarfile.open(raw,"r|gz") as tar:
        for f in tar:
            if not f.isfile():
                continue
            s=f.name.split("/")
            if not keep(s):
                continue
            assert all(x not in (".","..","") for x in s) and 0<f.size<90_000_000
            dest=store.joinpath(*s[2:])
            dest.parent.mkdir(exist_ok=True,parents=True)
            with tar.extractfile(f) as src,dest.open("xb") as target:
                target.write(src.read())
            assert dest.stat().st_size==f.size
            inventory[str(dest.relative_to(store))]=dict(size=f.size,sha=sha(dest))
    counts={}
    for lp in LPS:
        n=len((store/"documents"/(lp+".docs")).read_bytes().splitlines())
        assert n=={"en-de":2037,"en-ru":2037,"zh-en":1875}[lp]
        values=mask(store/"human-scores"/(lp+".mqm.seg.score"),n)
        candidates=sorted(p.stem for p in (store/"system-outputs"/lp).glob("*.*")
                        if not p.name.startswith("ref") and (lp!="en-de" or p.stem!="M2M100_1.2B-B4"))
        metrics={}
        for p in sorted((store/"metric-scores"/lp).glob("*-src.seg.score")):
            v=mask(p,n)
            metrics[p.name]=sum(t in v and all(v[t]) for t in candidates)
        counts[lp]=dict(n=n,systems=candidates,ratings={k:sum(v) for k,v in values.items()},
                         scores=metrics)
        print(lp,n,len(candidates),len(metrics),flush=True)
    assert len(inventory)>20
    save(store/OUT.name,dict(job=os.environ["SLURM_JOB_ID"],source=SOURCE,plan=sha(HERE),program=sha(Path(__file__)),
        counts=counts,inventory=inventory))
    print("PASS",OUT.name,len(inventory),flush=True)


if __name__=="__main__":
    run()
