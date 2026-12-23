"""Reference and simulator checks before the adaptation studies."""
import sys,os,collections
import retail952 as r
import cxstats as st
from pathlib import Path

def audit():
    results={};src=r.sources()
    src[str(Path(__file__).relative_to(st.ROOT))]=st.sha(Path(__file__))
    h=r.hx(r.data());registry=r.tools()[0]
    cov=collections.Counter();nfull=0
    assert r.run("old",None)==dict(reply=None,diff={},error="unknown",ok=False)
    tocheck=[];seen=set()
    for split,records in r.panels().items():
        counts=collections.Counter()
        aggregate=collections.Counter()
        grouped={k:collections.Counter() for k in registry}
        errors={k:collections.Counter() for k in registry}
        rows=[]
        for item in records:
            u=item["customer"]
            identifier=item["key"]
            assert identifier not in seen
            seen.add(identifier)
            old=item["old"]
            method=old.name
            assert r.official("old",old)==old
            srcres=r.run("old",old)
            aggregate["total"]+=1
            counts[method]+=1
            success=srcres["ok"]
            aggregate["accepted"]+=int(success)
            row=dict(key=identifier,customer=u,method=method,source=item["source"],ok=success,
               old=r.hx(srcres),error=srcres["error"],versions={})
            rows.append(row)
            if not success:continue
            for version in registry:
                tab=grouped[version]
                action=r.official(version,old)
                expected=r.run(version,action)
                replay=r.run(version,old)
                if cov[version,method]<2:
                    tocheck.append((version,action,expected))
                    tocheck.append((version,old,replay))
                    cov[version,method]+=1
                eq=r.equivalent(srcres,expected)
                same=r.equivalent(srcres,replay)
                tab["accepted"]+=1
                tab["official_match"]+=eq
                tab["official_state"]+=srcres["diff"]==expected["diff"]
                tab["official_reply"]+=srcres["reply"]==expected["reply"]
                tab["old_match"]+=same
                tab["old_wrong_write"]+=bool(replay["diff"]) and srcres["diff"]!=replay["diff"]
                tab["old_executed"]+=bool(replay["ok"])
                tab["official_executed"]+=bool(expected["ok"])
                if not eq:errors[version][method+"|"+str(expected["error"])[:90]]+=1
                row["versions"][version]=dict(map=r.hx(action),expected=r.hx(expected),unchanged=r.hx(replay),
                    exact=(action==old),official_match=eq,old_match=same,official_ok=expected["ok"],
                    old_ok=replay["ok"],old_changed=bool(replay["diff"]))
        print(split,dict(aggregate),dict(counts))
        for v,d in grouped.items():print(v,dict(d),errors[v].most_common(6),flush=True)
        results[split]=dict(counts=counts,summary=aggregate,rows=rows,versions=grouped,errors=errors,
                     customers=len(set(x["customer"] for x in records)))
    assert len(cov)==len(r.ORDERS)*len(registry)
    for version,a,result in tocheck:
        assert r.run(version,a,full=True)==result==r.run(version,a),(version,a.name)
        nfull+=1
    assert r.hx(r.data())==h
    schemas={k:r.hx(r.docs(k)) for k in registry}
    st.export(r.OUT/"audit.json",dict(job=os.environ["SLURM_JOB_ID"],database=h,panels=results,
           pins=src,schemas=schemas,full_snapshot_tests=nfull,hash=r.hx(r.panels())))
if __name__=="__main__":audit()
