"""Frozen 937 analysis. Bootstrap seeds are fixed fits, tools are resampled as pairs."""
import sys
import numpy as np
import cxstats as cs
import schema937 as s
from pathlib import Path

def evaluate():
    pins={}
    seeds=[92101,92102,92103]
    data=[cs.check(937,"olmo7",z,"B",pins) for z in seeds]
    for d in data:
        assert list(s.FIELDS)==d["fields"]
    b=s.ap.build_apigen_stream()
    ev=b["dev_eval"]
    tools=np.array([x["action"] for x in ev])
    novel=np.array([x["novel_strict"] for x in ev],bool)
    multi=np.array([len(x["args"])>=2 for x in ev],bool)
    assert len(ev)==256 and novel.sum()==162
    levels={};same={}
    for k in data[0]["scores"]:
        a=np.stack([d["scores"][k] for d in data]).astype(float)
        mat={j:a[:,:,i] for i,j in enumerate(s.FIELDS)}
        y,good,bag=mat["joint"],mat["keyset"],mat["bag"]
        assert np.all(y<=good) and np.all(y<=bag)
        mat.update(fallback=y-mat["strict"],keys_wrong_values_right=bag*(1-good),
                   keys_right_values_wrong=good*(1-bag),binding=good*bag-y,
                   other_failure=(1-bag)*(1-good))
        levels[k]=mat
        if "same_text" in data[0]["summary"][k]:
            same[k]={f:[256-d["summary"][k][f] for d in data] for f in ("same_text","same_joint")}
    res={}
    for name,mask in [("all",np.ones_like(novel)),("novel",novel),("seen",~novel),("novel_multi",novel&multi)]:
        p=cs.Paired(tools,mask)
        lev={k:{**{j:p(v) for j,v in mat.items()},
             "value_given_keys":p.ratio(mat["joint"],mat["keyset"])} for k,mat in levels.items()}
        diffs={}
        for mode,views in [("free","DNKFWV"),("tool","DNKFWVPA")]:
            for label,high,low in [("U-T","U2","T2"),("T-B","T2","0"),("U-B","U2","0")]:
                for v in views:
                    x,y=(levels[t+"_"+v+"_"+mode] for t in (high,low))
                    diffs[label+"_"+v+"_"+mode]={j:p(x[j]-y[j]) for j in x}
                    diffs[label+"_"+v+"_"+mode].update(
                        wins=p(x["joint"]*(1-y["joint"])),losses=p(y["joint"]*(1-x["joint"])))
            for a,b in [("K","N"),("N","D"),("K","D"),("F","K"),("V","W"),("W","F"),("P","K"),("A","K")]:
                if a not in views:continue
                dif={}
                for t in s.ADAPTERS:
                    x,y=(levels[t+"_"+v+"_"+mode] for v in (a,b))
                    dif[t]={j:x[j]-y[j] for j in x}
                    diffs[t+"_"+a+"-"+b+"_"+mode]={j:p(q) for j,q in dif[t].items()}
                diffs["U-T_"+a+"-"+b+"_"+mode]={j:p(q-dif["T2"][j]) for j,q in dif["U2"].items()}
        res[name]=dict(info=p.info,levels=lev,diffs=diffs)
    return dict(seeds=seeds,pins=pins,analysis={f.name:cs.sha(f) for f in [Path(__file__),Path(cs.__file__)]},
                differences_from_old=same,panels=res)

if __name__=="__main__":
    result=evaluate()
    for name,panel in result["panels"].items():
        print(name,panel["info"])
        for k in ("U-T_D_free","U-T_N_tool","U-T_K_tool","U-T_K-N_tool","U-T_A_tool","0_V-W_free"):
            print(k,panel["diffs"][k]["joint"])
    cs.export(sys.argv[1],result)

