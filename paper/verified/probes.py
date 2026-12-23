"""Geographic specificity and interaction-gradient checks on verified changes."""
import numpy as np

CANDIDATES=("Shared","Self","Norm","Dot","Cosine","Loss","X3","first3")
NAMES=("Seven","Own","Norm","Dot","Cosine","Loss",r"$X_3$","First token")

def local(api):
    result,row,table,show=[api[k] for k in ("result","row","table","show")]
    data=result("1149/analysis")["panels"]
    assert data["census"]["models"]==["gr8"] and data["sample"]["models"]==api["MODELS"]
    out=[]
    for group,tag in (("census","Granite"),("sample","Seven")):
        p=data[group]["report"]
        for k,title in zip(("orientation","mixed","positive","edit","template"),
                           ("Orientation","Opposite signs","Positive","Edit","Template"),strict=True):
            z=p[k];v=z["pair"]["levels"]
            assert all(len(x["by_fit"])==len(data[group]["models"]) for x in v.values())
            for x in v.values():
                assert np.isclose(x["mean"],np.mean(x["by_fit"]),atol=2e-5)
            out.append(row(tag,title,z["pairs"],z["regions"],*(show(v["pixel_X"][a],2) for a in ("mean","lo","hi")),
                        *(show(v[a]["mean"],2) for a in ("other_pixel_X","copy_X","valid_X","pixel_M"))))
    table("locality",out)

def gradient(api):
    result,row,table,show=[api[k] for k in ("result","row","table","show")]
    maps=result("1150/maps")
    lock=result("1150/locked")
    assert maps["lock"]==lock["job"] and maps["models"]==["gr8","phi14","olmo13"]
    labels=dict(zip(api["MODELS"],api["LABEL"],strict=True))
    n=0;tested=0;errors=[]
    for m in maps["models"]:
        data=lock["values"][m]
        for k,expected in (("G",229),("D",114)):
            s=data["scores"][k]
            assert len(s["scores"])==len(data["domain"][k]["ids"])==expected
            assert s["min_eigen"]>0
            n+=s["predictions_agree"];tested+=expected;errors.append(s["error"])
            for value in s["scores"].values():
                assert set(value)==set(CANDIDATES[:5]) and abs(value["Cosine"])<=1
    assert n==1027 and tested==1029 and max(errors)<.03
    Q=maps["census"]
    prior=result("1107/granite")["results"]["gr8"]
    assert all(y["n"]==311 and y["steps"]==62 for y in Q.values())
    def fmt(key):
        out=[show(100*Q[k]["scores"][key]["concordance"],2) if key else "50.00" for k in ("copy_X","pixel_all")]
        for k in ("copy_X","pixel_X","pixel_all","valid"):
            z=Q[k]
            if key:
                x=z["scores"][key]
                assert np.isclose(x["gain"],(x["choice"]-z["uniform"])*(-1 if k=="copy_X" else 1))
                if key in CANDIDATES[-3:] and k in ("copy_X","pixel_all"):
                    assert np.isclose(x["concordance"],prior["forecast"][k]["within"]["scores"][key]["concordance"])
                out.append(show(x["choice"],2))
            else:out.append(show(z["uniform"],2))
        return out
    table("initialgrad",[row("Uniform",*fmt(None))]+[row(label,*fmt(k)) for k,label in zip(CANDIDATES,NAMES,strict=True)])
    cross=[]
    for m in maps["models"]:
        for metric,name in (("pixel_all","All eight"),("copy_X","Copy")):
            z=maps["sample"][m][metric]
            assert z["n"]==276 and z["steps"]==1
            cross.append(row(labels[m],name,*(show(100*z["scores"][k]["concordance"],2) for k in CANDIDATES)))
    table("crossgrad",cross)

