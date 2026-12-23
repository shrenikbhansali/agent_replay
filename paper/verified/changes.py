"""Additional verified comparisons for language, numerics and dialogue."""
from pathlib import Path
import numpy as np
LARGE="1124/moment7"
SERVICE="1133/moment7"
COVERAGE="1134/moment7"
CLAUSE="1121/seven"
WORDS="1115/sevencoin"

def tables(api):
    result,table,row,entry,show,number=[api[k] for k in ("result","table","row","entry","show","number")]
    labels=api["LABEL"];models=api["MODELS"]
    first=["gr8","phi14","olmo13"]
    z=result(LARGE);services=result(SERVICE);exposure=result(COVERAGE)
    assert z["students"]==services["students"]==exposure["students"]
    assert z["students"] in (first,models)
    assert z["choice"]["step"]==4 and z["choice"]["Large"]==81
    for m in z["students"]:
        for arm in ("Large","Agree","Small","AL","LA"):
            assert z["checks"][m][arm]["gpu"]==services["checks"][m][arm]["gpu"]==exposure["checks"][m][arm]["gpu"]
    s=services["design"];cov=exposure["design"]["coverage"]
    assert sum(s["training"].values())==164 and sum(s["test"].values())==730
    assert s["chosen"]["Large"]["service"]=="banks_1" and s["chosen"]["Large"]["test_operation"]==65
    assert exposure["design"]["missing"]==["events_2","music_2"] and exposure["design"]["bank_examples"]==["banks_1"]*2
    metrics=["primary","X","legal_error","alignedX","C","D"]
    for k in metrics:
        baseline=z["report"]["Large-Agree"]["levels"][k]["mean"]
        rebuilt=sum(s["test"][service]*services["report"][service]["Large-Agree"][k]["mean"] for service in s["services"])/730
        assert abs(baseline-rebuilt)<.00003
    rows=[]
    names=["Banking","Buses","Calendar","Events","Flights","Hotels","Movies","Music","Rental cars","Services"]
    assert [k.split("_")[0] for k in s["services"]]==["banks","buses","calendar","events","flights","hotels","movies","music","rentalcars","services"]
    for name,k in zip(names,s["services"]):
        item=cov[k];assert s["test"][k]==item["test"] and s["training"].get(k,0)==item["eligible"]
        y=services["report"][k]["Large-Agree"]
        rows.append(row(name,item["acquisition_unique"],item["eligible"],item["example_appearances"],
                        item["test"],*(number(y[m]["mean"]) for m in metrics)))
    table("bank",rows)
    rows=[]
    for key,name in [("bank","Banking"),("other","Other retained"),("missing","Events and music")]:
        h=exposure["report"][key]
        for j,arm in enumerate(("Agree","Large")):
            rows.append(row(name if not j else "",arm,*(entry(h[arm],k) for k in metrics)))
        if key!="missing":rows.append(r"\midrule")
    table("absent",rows)
    rows=[]
    for m in z["students"]+[None]:
        i=z["students"].index(m) if m else None
        if not m:rows.append(r"\midrule")
        rows.append(row(labels[models.index(m)] if m else "Mean",*(entry(z["report"][a],k,i)
                        for k in metrics[:4] for a in ("Agree","Large"))))
    table("bankmodels",rows)
    state=z["report"]
    assert z["choice"]["Small"]==111
    for field in metrics:
        def level(arm):return np.array(state[arm]["levels"][field]["by_fit"])
        assert np.allclose(level("Large")-level("Agree"),level("state")+level("weights"),atol=.00003)
        assert np.allclose((level("AL")-level("Agree")+level("Large")-level("LA"))/2,level("state"),atol=.00003)
        assert np.allclose((level("LA")-level("Agree")+level("Large")-level("AL"))/2,level("weights"),atol=.00003)
    table("bankhybrid",[row(name,*(entry(state[arm],x,n=2) for x in (*metrics,"all_XCD")))
          for name,arm in [("AA","Agree"),("AL","AL"),("LA","LA"),("LL","Large"),("Bus","Small")]])
    table("bankhybridmodels",[row(label,*(entry(state[a],"X",i,2) for a in ("Agree","AL","LA","Large","Small")),
          *(number(state[a]["levels"]["X"]["by_fit"][i]) for a in ("state","weights")))
          for i,label in enumerate(labels)])
    grouped=[]
    for k,name in [("Large-Agree","LL"),("AL-Agree","AL"),("LA-Agree","LA")]:
        vals=[exposure["report"]["bank"][k],services["others"]["Large"][k]["pooled"],
              exposure["report"]["missing"][k]]
        grouped.append(row(name,*(number(v["levels"][metric]["mean"]) for v in vals
                                 for metric in ("primary","X","alignedX"))))
    table("hybridservices",grouped)
    lang=result(CLAUSE);words=result(WORDS)
    assert lang["students"] in (first,models) and words["students"] in (first,models)
    assert lang["chosen"]==["o332","Text"] and lang["gate"]["n"]==64 and lang["gate"]["unique"]==115
    assert sum(lang["gate"]["full"])==367
    rows=[]
    for where,name in (("Seen","Familiar"),("New","Reworded")):
        for i,a in enumerate(("Same","Different","Mix")):
            u=lang["report"][a]
            rows.append(row(name if not i else "",a,*(entry(u,where+"_"+k) for k in
                     ("equal_pixel","unequal_pixel","equal_other_pixel","unequal_other_pixel","valid","order","pixel","all32"))))
        if where=="Seen":rows.append(r"\midrule")
    table("clause",rows)
    table("clausemodels",[row(labels[models.index(m)],*(entry(lang["report"][a],k,i)
           for k in ("Seen_all32","New_all32","all64") for a in ("Same","Different","Mix")))
           for i,m in enumerate(lang["students"])])
    panel=words["report"]["Coin"]
    table("nameorder",[row(name,*(entry(panel,key+"_"+k) for k in ("same_pixel","diff_pixel","same_other_pixel","diff_other_pixel","excess")))
                     for key,name in (("Named","Named"),("Text","Text"))])
    a=result("1129/changes")
    rows=[]
    for m,z in a["results"].items():
        for j,fit in enumerate(z["fits"]):
            comp=z["comparison"][j]
            assert all(comp[key] for key in ("steps","bill","grad","loss","trained","padded"))
            assert not comp["identical"] and fit["params"]<=fit["raw"]
            rows.append(row(labels[models.index(m)] if not j else "",("Agree","One")[j],
                  fit["raw"],fit["params"],fit["cells"]["pixel"],number(fit["delta"]["pixel_all"])))
    table("device",rows)
