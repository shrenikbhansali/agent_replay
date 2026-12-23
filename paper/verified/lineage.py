"""Tables on the effect of an upstream intervention on downstream instruction models."""
import numpy as np

MODELS=("o37","gr8","olmo7","phi14","olmo13")
KIN={"o37","olmo7","olmo13"}
PAIRS=[(s,t) for s in MODELS for t in MODELS if s!=t]
ADJ=[(s,t) for s,t in PAIRS if (MODELS.index(t)-MODELS.index(s))%5 in (1,4)]
RULES=("Once",)

def sources(api):
    result,table,row,show=[api[k] for k in ("result","table","row","show")]
    labels=dict(zip(api["MODELS"],api["LABEL"],strict=True))
    upstream=result("1138/five")
    new=result("1141/locked")
    assert len(set(new["stream"]["keys"]))==len(new["stream"]["attempt"])==256
    assert new["bins"]=={"Once":8,"Full":4,"Unit":4}
    rows=[];counts=[]
    for m in MODELS:
        plan=new["plan"][m]
        for h in "EO":
            a=new["checks"][m+h]
            b=upstream["checks"][m]["arms"][h]
            assert a["gpu"]!=b["gpu"]
            assert a["steps"]==b["steps"] and a["trained"]==b["trained"]
        for rule,n in (("Once",256),("Full",4096),("Unit",4096)):
            z=plan[rule];e,o=[z["arms"][h] for h in "EO"]
            assert np.sum(z["attempts"])==n==z["both"]+z["neither"]+z["discordant"]
            assert e["credited"]+o["credited"]==2*z["both"]+z["discordant"]
            if rule=="Unit":
                assert e["answer_identity"]==o["answer_identity"] and e["semantic"]==o["semantic"]
                assert np.isclose(e["mass"],e["semantic"]) and np.isclose(o["mass"],o["semantic"])
            else:
                assert e["credited"]==e["mass"] and o["credited"]==o["mass"]
                diff=[100*(e["rate"]["E"]-o["rate"]["E"]),100*(o["rate"]["O"]-e["rate"]["O"])]
                assert np.allclose([*diff,np.mean(diff)],[z[k] for k in ("even","odd","interaction")])
        t=plan["Once"]
        counts.append([t[k] for k in ("both","discordant","neither")])
        rows.append(row(labels[m],*(t["arms"][h]["credited"] for h in "EO"),*counts[-1],
                         *(show(t[k],2) for k in ("even","odd","interaction"))))
    assert np.array_equal(np.sum(counts,0),[916,336,28])
    table("intermediates",rows)
    return upstream,new,labels

def tables(api):
    result,table,row,show,entry=[api[k] for k in ("result","table","row","show","entry")]
    upstream,history,labels=sources(api)
    total=[];levels=[];matrix=[]
    for rule in RULES:
        report=result(("1142/" if rule=="Once" else "1143/")+rule.lower())
        pairs=PAIRS if rule=="Once" else ADJ
        assert report["rule"]==rule
        for m in MODELS:
            model=report["checks"][m]
            origin=upstream["checks"][m]["common"]
            for k in ("initial","evaluation","indices"):
                assert model["common"][k]==origin[k]
            assert model["common"]["cost"]["steps"]==256//history["bins"][rule]
            for s in MODELS:
                if (s,m) not in pairs:
                    assert s not in model["arms"]
                    continue
                for h in "EO":
                    arm=model["arms"][s][h]
                    spec=history["plan"][s][rule]["arms"][h]
                    assert arm["cost"]["nonzero"]==spec["credited"]
                    assert np.isclose(arm["cost"]["mass"],spec["mass"])
                    assert arm["answers"]==spec["answer_identity"]
        groups={"all":pairs,"cross":[p for p in pairs if not set(p)<=KIN]}
        if rule=="Once":groups["adjacent"]=ADJ
        for q,expected in groups.items():
            data=report["totals"][q]
            assert [tuple(p) for p in data["pairs"]]==expected
            a=data["report"];eff=a["interaction"]["levels"]
            g=eff["pixel"]
            for kind,factor in (("pixel_even",1),("pixel_odd",-1)):
                delta=np.subtract(*[a[h]["levels"][kind]["by_fit"] for h in "EO"])*factor
                assert np.allclose(delta,eff[kind]["by_fit"])
            assert np.allclose(np.mean([eff[k]["by_fit"] for k in ("pixel_even","pixel_odd")],0),g["by_fit"])
            assert sum(v>0 for v in g["by_fit"])==data["positives"]
            assert np.isclose(np.mean(g["by_fit"]),g["mean"])
            label={"all":"All","cross":"Across","adjacent":"Cycle"}[q]
            total.append(row(rule,label,len(expected),data["positives"],
                 *(show(eff[k]["mean"],2) for k in ("pixel_even","pixel_odd")),
                 *(show(g[k],2) for k in ("mean","lo","hi")),show(eff["other_pixel"]["mean"],2)))
            if q!="all":continue
            for h in "EO":
                levels.append(row(rule,h,*(entry(a[h],k,n=2) for k in
                                  ("pixel_even","pixel_odd","pixel","other_pixel","valid","all32"))))
            vector=dict(zip(expected,g["by_fit"],strict=True))
            for m in MODELS:
                matrix.append(row(rule,labels[m],*(show(vector[m,j],2) if (m,j) in vector else "--" for j in MODELS),
                                  show(data["means"]["source"][m],2)))
            matrix.append(row(rule,"Recipient mean",*(show(data["means"]["recipient"][m],2) for m in MODELS),
                              show(g["mean"],2)))
    table("transmission",total)
    table("transmissionmatrix",matrix)
    table("downstream",levels)
