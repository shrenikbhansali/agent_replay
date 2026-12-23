"""Frozen-checkpoint transfer across map layers."""
import numpy as np
from collections import Counter

def tables(api):
    result,table,row,entry,show=[api[k] for k in ("result","table","row","entry","show")]
    students=api["MODELS"]
    original=result("1106/seven")
    z=result("1131/seven")
    example=result("1130/segments")
    tests=example["task"]["Dual"]
    assert len(tests)==len({v["key"] for v in tests})==72
    assert set(Counter(v["edit"] for v in tests).values())=={18}
    assert all(not float(x).is_integer() for v in tests for x in v["area"])
    assert z["students"]==original["students"]==students
    assert len(z["sizes"])==29 and max(z["sizes"])==8 and sum(z["sizes"])==72
    for m,arms in z["checks"].items():
        for a,record in arms.items():
            old=original["checks"][m]["arms"][a]
            assert record["adapter"]==old["adapter"] and record["parent"]==old["gpu"]
    fields=("other_pixel_X","pixel_X","pixel_M","valid","digits","display","pixel_all","repair_all")
    reports=z["report"]
    rows=[];sens=[]
    for view in ("Layer","User","Both"):
        for key,label in (("Min",r"\agree"),("One",r"\oneflip"),("Coin",r"\coin")):
            record=reports[key][view]
            assert record["info"]["clusters"]==72
            for k in fields:
                a=record["levels"][k]
                assert np.isclose(a["mean"],np.mean(a["by_fit"]),atol=.00003)
            rows.append(row(view,label,*(entry(record,k,n=2) for k in fields)))
        for key,label in (("One-Min",r"\oneflip"),("Coin-Min",r"\coin")):
            a=reports[key][view]
            b=z["feature"][key][view]
            assert b["info"]["clusters"]==29
            cells=[]
            for k,sign in (("other_pixel_X",-1),("pixel_X",1),("pixel_all",1)):
                mu=a["levels"][k]["mean"]
                q=b["levels"][k]
                assert np.isclose(mu,q["mean"])
                lo,hi=sorted(sign*q[k0] for k0 in ("lo","hi"))
                cells.extend([show(sign*mu),"["+show(lo)+", "+show(hi)+"]"])
            sens.append(row(view,label,*cells))
    table("rivers",rows)
    table("riverintervals",sens)
    table("riverlearners",[row(lab,*(entry(reports[arm]["Layer"],k,i,2) for k in ("other_pixel_X","pixel_X","pixel_all") for arm in original["arms"])) for i,lab in enumerate(api["LABEL"])])
