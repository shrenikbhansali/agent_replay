"""Paired correspondence comparisons, keeping every solver and every random prefix."""
import json,os,sys
from pathlib import Path
import numpy as np
import cxstats as st
import cxpanel as stats
import dialog942 as data

def main(tag,modelstring,seed="94301"):
    models=modelstring.split(",")
    assert len(models)==len(set(models))
    pins={}
    def get(p):
        pins[str(p.relative_to(st.ROOT))]=st.sha(p)
        return json.loads(p.read_bytes())
    for f in (Path(__file__),Path(st.__file__),Path(stats.__file__)):
        pins[str(f.relative_to(st.ROOT))]=st.sha(f)
    out=st.RESULTS/"955"
    xs=data.verified()["dev_eval"]
    samples=[];cost={};fields={}
    for m in models:
        x=get(out/m/seed/"B.json")
        assert x["arm"]=="B" and x["model"]==m and str(x["seed"])==seed
        for k,h in x["pins"].items():
            if k not in pins:pins[k]=st.sha(st.ROOT/k)
            assert pins[k]==h
        j=st.check(955,m,seed,"Judge",pins)
        b=st.check(951,m,seed,"B",pins)
        assert j["comparison"]["oracle"]==x["oracle"]
        vals={"oracle":np.array(x["oracle"],float)}
        table={}
        def y(k):return np.array(x["scores"][x["names"][k]],float)
        for k,h in x["names"].items():
            if not k[0].isalpha():continue
            vals[k]=y(k);table[k]=x["records"][h]
        for k,rec in x["curve"].items():
            v="random_"+k
            vals[v]=np.mean([y(f"{lab}_{k}") for lab in range(x["reps"])],axis=0)
            table[v]=rec["random"]
            assert np.isclose(vals[v].sum(),table[v]["records"])
        for mode,a in j["comparison"]["scores"].items():
            vals["judge_"+mode]=np.array(a,float)
            table["judge_"+mode]=j["comparison"]["stats"][mode]
        assert all(len(v)==len(xs) for v in vals.values())
        assert all(np.isclose(vals[k].sum(),t["records"]) for k,t in table.items())
        assert np.array_equal(vals["Lexical"],vals["active_0"])
        assert np.array_equal(vals["active_40"],vals["random_40"])
        assert np.array_equal(vals["oracle"],[r[3] for r in b["results"]["Oracle"]["grades"]["exact"]])
        fields[m]=table
        cost[m]=dict(judge=j["cost"],s_judge=j["seconds"],s_probes=b["seconds"],
                     probes_in=b["inputs"],probes_out=b["outputs"])
        tests=[("active_"+k,"random_"+k) for k in x["curve"]]
        tests += [(hi,lo) for hi in ("judge_full","judge_short","active_8","active_40") for lo in
                  ("Lexical","Structure","oracle","minilm_full","e5base_full")]
        tests += [("judge_full","active_8"),("judge_short","active_8"),("judge_full","judge_short"),
                  ("active_8","active_40")]
        samples.append({**vals,**{a+"-"+b:vals[a]-vals[b] for a,b in tests}})
    res=stats.all_panels(xs,stats.combine(samples),seed=9552026)
    for k in ["Structure","Lexical","lexical_full","e5base_full","minilm_full","active_8","random_8",
              "active_8-random_8","active_40","judge_short","judge_full","oracle"]:
        print(k,res["all"]["levels"][k],flush=True)
    st.export(out/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,seed=seed,models=models,report=res,
              quality=fields,cost=cost))
if __name__=="__main__":main(*sys.argv[1:])
