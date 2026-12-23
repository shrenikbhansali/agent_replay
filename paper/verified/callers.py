"""Exact policy controls on the matching-client benchmark and declaration variants."""
import numpy as np

def tables(api):
    result,table,row,entry,show=[api[k] for k in ("result","table","row","entry","show")]
    data=result("1145/policies")["results"]
    ref=result("1106/seven");study=data["1106"];r=study["report"]
    assert study["students"]==ref["students"]
    answer=[]
    for k,name in zip(("Min","One","Coin"),("Agree","One","Coin"),strict=True):
        source=ref["report"][k]["levels"]
        val=r[k]["levels"]
        for p in ("pixel_all","pixel_X","pixel_M","pixel"):
            assert np.allclose(val[p]["by_fit"],source[p]["by_fit"])
        assert np.allclose(val["pixel_in_all"]["by_fit"],source["pixel_allM"]["by_fit"])
        for a,s in (("Unaided",""),("Convert input","_in"),("Restore output","_out")):
            fields=["exact"+s+"_X","exact"+s+"_all"]
            cols=["valid"+(s if s!="_out" else "")+"_X"]
            answer.append(row(name,a,*(entry(r[k],j,n=2) for j in fields+cols),
                       "--" if s=="_out" else entry(r[k],"other_pixel"+s+"_X",n=2)))
    table("conversion",answer)
    named=result("1138/five");study=data["1138"]
    assert study["students"]==named["students"]
    out=[]
    for rule in ("Original","Position","Name","Vote"):
        for k in "EOA":
            v=study["report"][k]
            assert v["levels"]["Original_pixel_all"]["by_fit"]==named["report"][k]["levels"]["all32"]["by_fit"]
            for m,control in study["checks"].items():
                assert named["checks"][m]["arms"][k]["gpu"]==control[k]["gpu"]
                assert sum(control[k]["vote"].values())==1600
            out.append(row(rule,k,*(entry(v,rule+"_"+key,n=2) for key in
                            ("pixel_M","pixel_X","pixel","other_pixel","valid","pixel_all"))))
        for name in ("A-E","A-O","O-E"):
            a,b=name.split("-")
            for k in ("pixel","pixel_all"):
                cols=[study["report"][x]["levels"][rule+"_"+k]["by_fit"] for x in (a,b,name)]
                # The report rounds each operand and the difference to five decimal places.
                assert np.allclose(np.subtract(*cols[:2]),cols[2],rtol=0,atol=1.51e-5)
    table("canonical",out)

    ties=result("1146/ties")
    assert ties["students"]==study["students"]
    details=[]
    for k in "EOA":
        vals=ties["report"][k]
        for t in ("Position","Name","Vote","Uniform"):
            choice="Original" if t=="Uniform" else t
            for q in ("pixel","valid","other_pixel"):
                assert vals[t]["levels"][q]["by_fit"]==study["report"][k]["levels"][choice+"_"+q]["by_fit"]
        deltas=["Valid-Uniform","Plurality-Valid","Vote-Plurality"]
        for q in ("pixel","other_pixel","pixel_all"):
            total=np.sum([vals[t]["levels"][q]["by_fit"] for t in deltas],axis=0)
            assert np.allclose(total,vals["Vote-Uniform"]["levels"][q]["by_fit"],atol=2.1e-5,rtol=0)
        details.append(row(k,*(entry(vals[t],"pixel",n=2) for t in
                                ["Uniform",*deltas,"Vote","Ceiling","Descending","Longitude"])))
    table("tiebreak",details)
